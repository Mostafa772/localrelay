"""
Hybrid (Gemini Task-Assigner + Local Worker) vs. Cloud-Only Benchmark.

Stdlib only (zero external packages). Requires GEMINI_API_KEY in environment
and a running local llama-server at http://127.0.0.1:8080/v1/chat/completions
(for the hybrid run).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_API = "http://127.0.0.1:8080/v1/chat/completions"
GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

WORKER_PROFILE = (
    "Local worker is Qwen3.5-4B Q4_K_M on CPU (~21 tok/s prompt, ~1.9 tok/s decode). "
    "It is reliable on small, self-contained files or boilerplate under ~120 lines "
    "when given exact IDs, class names, and function signatures. It struggles with "
    "complex multi-file state, subtle edge cases, or files over ~150 lines."
)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(enable: bool) -> None:
    if os.name != "nt":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def log(msg: str, log_file: Path | None = None) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_-]*\s*\r?\n(.*?)\r?\n```\s*$", stripped, re.DOTALL)
    if m:
        return m.group(1)
    return re.sub(r"^```[a-zA-Z0-9_-]*\s*\r?\n", "", stripped)


def extract_json_block(text: str) -> dict:
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def has_repetition_loop(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 10:
        return False
    streak = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1] and len(lines[i]) >= 8:
            streak += 1
            if streak >= 6:
                return True
        else:
            streak = 1
    return False


def call_chat(
    api_url: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    api_key: str | None = None,
    model: str = "local",
    is_local: bool = False,
    reasoning_effort: str | None = None,
    retries: int = 2,
) -> tuple[str, dict]:
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if is_local:
        payload["repeat_penalty"] = 1.08
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")

    last_exc: Exception | None = None
    attempts = 1 if is_local else (retries + 1)
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(api_url, data=data, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            elapsed = time.time() - t0
            choice = body["choices"][0]
            msg = choice.get("message", {})
            content = (msg.get("content") or "").strip()
            usage = body.get("usage") or {}
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "finish_reason": choice.get("finish_reason") or "",
                "seconds": elapsed,
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            if exc.code in {429, 500, 502, 503, 504} and attempt < attempts:
                last_exc = RuntimeError(f"HTTP {exc.code} from {model}: {err_body}")
                print(f"  [retry {attempt}/{retries}] {model} HTTP {exc.code} (transient), waiting {5 * attempt}s...", flush=True)
                time.sleep(5 * attempt)
                continue
            raise RuntimeError(f"HTTP {exc.code} from {model}: {err_body}") from exc
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            last_exc = exc
            if attempt < attempts:
                print(f"  [retry {attempt}/{retries}] {model} error: {exc}", flush=True)
                time.sleep(3 * attempt)
    raise RuntimeError(f"{model} request failed after {attempts} attempts: {last_exc}")


def extract_interface(path: Path) -> str:
    """Compact interface summary for depends_on forwarding (keeps local prompts tiny)."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    ext = path.suffix.lower()
    if ext in {".html", ".htm"}:
        ids = sorted(set(re.findall(r"""id=["']([^"']+)["']""", text)))
        classes = sorted(set(re.findall(r"""class=["']([^"']+)["']""", text)))[:15]
        return f"{path.name}: IDs={ids}, classes={classes}"
    if ext == ".js":
        fns = sorted(set(re.findall(r"\bfunction\s+([A-Za-z_]\w*)", text)))
        return f"{path.name}: functions={fns}"
    if ext == ".py":
        defs = sorted(set(re.findall(r"^\s*(?:def|class)\s+([A-Za-z_]\w*)", text, re.M)))
        return f"{path.name}: symbols={defs}"
    return f"{path.name}: ({len(text)} chars)"


def verify_file(path: Path, out_dir: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return False, ["File missing"]
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return False, ["Empty file"]
    if has_repetition_loop(text):
        errors.append("Repetition loop detected")

    ext = path.suffix.lower()
    if ext == ".js":
        try:
            proc = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, timeout=20)
            if proc.returncode != 0:
                errors.append("JS syntax error: " + (proc.stderr or proc.stdout).strip()[:200])
        except FileNotFoundError:
            pass
        # Cross-check referenced DOM IDs against any HTML files in out_dir
        html_ids: set[str] = set()
        for hp in out_dir.glob("*.html"):
            htext = hp.read_text(encoding="utf-8", errors="ignore")
            html_ids.update(re.findall(r"""id=["']([^"']+)["']""", htext))
        if html_ids:
            used_ids = set(re.findall(r"""getElementById\(\s*["']([^"']+)["']\s*\)""", text))
            missing = sorted(used_ids - html_ids)
            if missing:
                errors.append(f"JS references IDs missing in HTML: {missing}")
    elif ext == ".py":
        proc = subprocess.run([sys.executable, "-m", "py_compile", str(path)], capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            errors.append("Python syntax error: " + (proc.stderr or proc.stdout).strip()[:200])
    elif ext == ".html":
        if "<html" not in text.lower() or "</html>" not in text.lower():
            errors.append("HTML missing <html> or closing </html> tag")
    elif ext == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON: {exc}")

    return len(errors) == 0, errors


def make_metrics() -> dict:
    return {
        "wall_seconds": 0.0,
        "cloud_calls": 0,
        "cloud_prompt_tokens": 0,
        "cloud_completion_tokens": 0,
        "local_calls": 0,
        "local_prompt_tokens": 0,
        "local_completion_tokens": 0,
        "tasks_total": 0,
        "tasks_local": 0,
        "tasks_cloud": 0,
        "tasks_escalated": 0,
        "checks_passed": 0,
        "checks_failed": 0,
        "files": {},
    }


def record_usage(metrics: dict, usage: dict, is_local: bool) -> None:
    if is_local:
        metrics["local_calls"] += 1
        metrics["local_prompt_tokens"] += usage["prompt_tokens"]
        metrics["local_completion_tokens"] += usage["completion_tokens"]
    else:
        metrics["cloud_calls"] += 1
        metrics["cloud_prompt_tokens"] += usage["prompt_tokens"]
        metrics["cloud_completion_tokens"] += usage["completion_tokens"]


def create_plan(
    objective: str,
    gemini_key: str,
    gemini_model: str,
    metrics: dict,
    log_file: Path,
) -> tuple[dict, dict]:
    planner_system = (
        "You are a technical planner assigning subtasks to a hybrid team: "
        "a small local model ('local') and a strong cloud model ('cloud'). "
        "Return ONLY valid JSON matching the requested schema."
    )
    planner_user = (
        f"Objective:\n{objective}\n\n"
        f"Worker profile:\n{WORKER_PROFILE}\n\n"
        "Create a minimal, concrete plan with a shared contract so files stay consistent.\n"
        "Rules:\n"
        "- Use 'local' whenever a task is well-scoped and under ~120 lines (HTML, CSS, simple JS, boilerplate, docs).\n"
        "- Use 'cloud' ONLY for genuinely tricky integration/logic where a 4B model is likely to fail.\n"
        "- Include exact shared IDs, classes, filenames, and function names in 'contract'.\n\n"
        "JSON schema:\n"
        "{\n"
        '  "contract": {"files": ["..."], "dom_ids": ["..."], "interfaces": "..."},\n'
        '  "tasks": [\n'
        '    {"id": "t1", "title": "...", "output_file": "index.html", "worker": "local", "depends_on": [], "prompt": "..."}\n'
        "  ]\n"
        "}"
    )
    log(f"Planning with {gemini_model} ...", log_file)
    raw, usage = call_chat(
        GEMINI_API,
        planner_system,
        planner_user,
        max_tokens=1600,
        temperature=0.2,
        timeout=300,
        api_key=gemini_key,
        model=gemini_model,
        is_local=False,
        reasoning_effort="low",
    )
    record_usage(metrics, usage, is_local=False)
    plan = extract_json_block(raw)
    if "tasks" not in plan or not isinstance(plan["tasks"], list):
        raise ValueError("Planner returned JSON without a valid 'tasks' list.")
    return plan, usage


def build_task_prompt(task: dict, contract: dict, dep_interfaces: list[str]) -> str:
    parts = [
        f"Target file: {task['output_file']}",
        f"Shared contract: {json.dumps(contract, ensure_ascii=False)}",
    ]
    if dep_interfaces:
        parts.append("Completed dependencies:\n" + "\n".join(f"- {d}" for d in dep_interfaces))
    parts.append(f"Task:\n{task['prompt']}\n\nReturn ONLY the complete file contents, no explanation.")
    return "\n\n".join(parts)


def run_hybrid(
    objective: str,
    out_dir: Path,
    gemini_key: str,
    gemini_model: str,
    local_api: str,
    max_tokens: int,
    log_file: Path,
) -> tuple[dict, dict, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = make_metrics()
    t_start = time.time()

    plan, plan_usage = create_plan(objective, gemini_key, gemini_model, metrics, log_file)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    contract = plan.get("contract", {})
    tasks = plan["tasks"]
    metrics["tasks_total"] = len(tasks)
    completed_paths: dict[str, Path] = {}

    file_system = "Return ONLY the complete code/file content. No markdown prose or explanations."
    log(f"[HYBRID] Plan has {len(tasks)} tasks: " + ", ".join(f"{t['output_file']}({t.get('worker','local')})" for t in tasks), log_file)

    for idx, task in enumerate(tasks, start=1):
        worker = task.get("worker", "local").lower()
        if worker not in {"local", "cloud"}:
            worker = "local"
        out_path = out_dir / task["output_file"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        deps = [extract_interface(completed_paths[d]) for d in task.get("depends_on", []) if d in completed_paths]
        base_prompt = build_task_prompt(task, contract, [d for d in deps if d])

        if worker == "cloud":
            metrics["tasks_cloud"] += 1
            log(f"[HYBRID {idx}/{len(tasks)}] {task['output_file']} -> CLOUD ({gemini_model})", log_file)
            content, usage = call_chat(
                GEMINI_API, file_system, base_prompt, max_tokens=max(max_tokens, 4096), temperature=0.2,
                timeout=180, api_key=gemini_key, model=gemini_model, is_local=False,
                reasoning_effort="low",
            )
            record_usage(metrics, usage, is_local=False)
            out_path.write_text(strip_code_fences(content) + "\n", encoding="utf-8")
            ok, errs = verify_file(out_path, out_dir)
        else:
            metrics["tasks_local"] += 1
            prompt = base_prompt
            ok = False
            errs: list[str] = []
            for attempt in range(1, 3):
                log(f"[HYBRID {idx}/{len(tasks)}] {task['output_file']} -> LOCAL (attempt {attempt})", log_file)
                try:
                    content, usage = call_chat(
                        local_api, file_system, prompt, max_tokens=max_tokens, temperature=0.2,
                        timeout=1200, model="local", is_local=True,
                    )
                    record_usage(metrics, usage, is_local=True)
                    out_path.write_text(strip_code_fences(content) + "\n", encoding="utf-8")
                    ok, errs = verify_file(out_path, out_dir)
                except Exception as exc:
                    ok, errs = False, [str(exc)]
                if ok:
                    log(f"  OK local ({usage['seconds']:.1f}s, out={usage['completion_tokens']} tok)", log_file)
                    break
                log(f"  LOCAL CHECK FAILED: {'; '.join(errs)}", log_file)
                prompt = base_prompt + f"\n\nPrevious attempt failed checks:\n" + "\n".join(errs) + "\nFix and return the full file."

            if not ok:
                # Escalate this stuck task to Gemini
                metrics["tasks_escalated"] += 1
                log(f"  ESCALATING {task['output_file']} -> CLOUD ({gemini_model})", log_file)
                esc_prompt = base_prompt + f"\n\nLocal worker failed checks: {'; '.join(errs)}\nReturn the complete working file."
                content, usage = call_chat(
                    GEMINI_API, file_system, esc_prompt, max_tokens=max(max_tokens, 4096), temperature=0.2,
                    timeout=180, api_key=gemini_key, model=gemini_model, is_local=False,
                    reasoning_effort="low",
                )
                record_usage(metrics, usage, is_local=False)
                out_path.write_text(strip_code_fences(content) + "\n", encoding="utf-8")
                ok, errs = verify_file(out_path, out_dir)

        completed_paths[task["id"]] = out_path
        metrics["files"][task["output_file"]] = {"ok": ok, "errors": errs, "worker": worker}
        if ok:
            metrics["checks_passed"] += 1
        else:
            metrics["checks_failed"] += 1
            log(f"  FINAL FAIL {task['output_file']}: {'; '.join(errs)}", log_file)

    metrics["wall_seconds"] = round(time.time() - t_start, 1)
    return metrics, plan, plan_usage


def run_cloud_only(
    plan: dict,
    out_dir: Path,
    gemini_key: str,
    gemini_model: str,
    max_tokens: int,
    log_file: Path,
) -> dict:
    """Runs the exact same planned tasks using Gemini ONLY (fair apples-to-apples baseline)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = make_metrics()
    t_start = time.time()

    contract = plan.get("contract", {})
    tasks = plan["tasks"]
    metrics["tasks_total"] = len(tasks)
    metrics["tasks_cloud"] = len(tasks)
    completed_paths: dict[str, Path] = {}
    file_system = "Return ONLY the complete code/file content. No markdown prose or explanations."

    # Include planner cost so total cloud-only cost reflects end-to-end execution
    log(f"[CLOUD-ONLY] Running all {len(tasks)} tasks on {gemini_model} ...", log_file)
    for idx, task in enumerate(tasks, start=1):
        out_path = out_dir / task["output_file"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        deps = [extract_interface(completed_paths[d]) for d in task.get("depends_on", []) if d in completed_paths]
        prompt = build_task_prompt(task, contract, [d for d in deps if d])
        ok = False
        errs: list[str] = []
        for attempt in range(1, 3):
            log(f"[CLOUD-ONLY {idx}/{len(tasks)}] {task['output_file']} (attempt {attempt})", log_file)
            content, usage = call_chat(
                GEMINI_API, file_system, prompt, max_tokens=max(max_tokens, 4096), temperature=0.2,
                timeout=180, api_key=gemini_key, model=gemini_model, is_local=False,
                reasoning_effort="low",
            )
            record_usage(metrics, usage, is_local=False)
            out_path.write_text(strip_code_fences(content) + "\n", encoding="utf-8")
            ok, errs = verify_file(out_path, out_dir)
            if ok:
                break
            log(f"  CLOUD CHECK FAILED: {'; '.join(errs)}", log_file)
            prompt = (
                build_task_prompt(task, contract, [d for d in deps if d])
                + "\n\nPrevious attempt failed checks:\n"
                + "\n".join(errs)
                + "\nFix and return the complete file."
            )
        completed_paths[task["id"]] = out_path
        metrics["files"][task["output_file"]] = {"ok": ok, "errors": errs, "worker": "cloud"}
        if ok:
            metrics["checks_passed"] += 1
        else:
            metrics["checks_failed"] += 1
            log(f"  FINAL FAIL {task['output_file']}: {'; '.join(errs)}", log_file)

    metrics["wall_seconds"] = round(time.time() - t_start, 1)
    return metrics


def write_report(out_root: Path, objective: str, model: str, hybrid: dict, cloud: dict) -> Path:
    h_tok = hybrid["cloud_prompt_tokens"] + hybrid["cloud_completion_tokens"]
    c_tok = cloud["cloud_prompt_tokens"] + cloud["cloud_completion_tokens"]
    saved_pct = ((c_tok - h_tok) / c_tok * 100.0) if c_tok > 0 else 0.0
    local_tok = hybrid["local_prompt_tokens"] + hybrid["local_completion_tokens"]

    report = f"""# Hybrid vs. Cloud-Only Benchmark Report

- **Objective:** {objective}
- **Cloud model:** `{model}`
- **Local worker:** `Qwen3.5-4B-Q4_K_M` (`127.0.0.1:8080`)

## Side-by-Side Metrics

| Metric | Hybrid (Planner + Local) | Cloud-Only (`{model}`) |
| :--- | :---: | :---: |
| **Wall time** | {hybrid['wall_seconds']:.1f} s | {cloud['wall_seconds']:.1f} s |
| **Gemini API calls** | {hybrid['cloud_calls']} | {cloud['cloud_calls']} |
| **Gemini input tokens** | {hybrid['cloud_prompt_tokens']} | {cloud['cloud_prompt_tokens']} |
| **Gemini output tokens** | {hybrid['cloud_completion_tokens']} | {cloud['cloud_completion_tokens']} |
| **Total Gemini tokens** | **{h_tok}** | **{c_tok}** |
| **Local tokens offloaded** | {local_tok} | 0 |
| **Tasks: local / cloud / escalated** | {hybrid['tasks_local']} / {hybrid['tasks_cloud']} / {hybrid['tasks_escalated']} | 0 / {cloud['tasks_cloud']} / 0 |
| **Checks passed / failed** | {hybrid['checks_passed']} / {hybrid['checks_failed']} | {cloud['checks_passed']} / {cloud['checks_failed']} |

## Token Savings
- **Gemini tokens saved by Hybrid:** **{c_tok - h_tok} ({saved_pct:.1f}%)** *(negative means planning + escalations cost more than cloud-only on this small task!)*

## Output Folders (Compare Quality Visually)
- Hybrid: `{out_root / 'hybrid'}`
- Cloud-only: `{out_root / 'cloud_only'}`
"""
    report_path = out_root / "benchmark_report.md"
    report_path.write_text(report, encoding="utf-8")
    (out_root / "benchmark_results.json").write_text(
        json.dumps({"objective": objective, "model": model, "hybrid": hybrid, "cloud_only": cloud}, indent=2),
        encoding="utf-8",
    )
    return report_path


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark Hybrid (Gemini Planner + Local Worker) vs. Cloud-Only.")
    p.add_argument("--objective", required=True, help="Task objective text (or path to a .md/.txt file).")
    p.add_argument("--output", type=Path, default=SCRIPT_DIR / "out-benchmark", help="Output root directory.")
    p.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL, help=f"Gemini model ID (default: {DEFAULT_GEMINI_MODEL}).")
    p.add_argument("--local-api", default=LOCAL_API, help="Local llama-server chat completions URL.")
    p.add_argument("--max-tokens", type=int, default=2048, help="Max output tokens per file.")
    p.add_argument("--no-keep-awake", action="store_true", help="Do not prevent Windows sleep.")
    args = p.parse_args()

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        print("Error: GEMINI_API_KEY is not set. In PowerShell run: $env:GEMINI_API_KEY = 'your-key'", file=sys.stderr)
        return 1

    objective = args.objective
    obj_path = Path(objective)
    if obj_path.exists() and obj_path.is_file():
        objective = obj_path.read_text(encoding="utf-8").strip()

    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    log_file = out_root / "benchmark.log"

    if not args.no_keep_awake:
        set_keep_awake(True)
    try:
        hybrid_metrics, plan, plan_usage = run_hybrid(
            objective, out_root / "hybrid", gemini_key, args.gemini_model,
            args.local_api, args.max_tokens, log_file,
        )
        # Re-use the same plan for apples-to-apples comparison, adding only planner cost to cloud-only
        cloud_metrics = run_cloud_only(
            plan, out_root / "cloud_only", gemini_key, args.gemini_model,
            args.max_tokens, log_file,
        )
        record_usage(cloud_metrics, plan_usage, is_local=False)
        cloud_metrics["wall_seconds"] = round(cloud_metrics["wall_seconds"] + plan_usage["seconds"], 1)
    finally:
        if not args.no_keep_awake:
            set_keep_awake(False)

    report_path = write_report(out_root, objective, args.gemini_model, hybrid_metrics, cloud_metrics)
    log(f"Benchmark complete! Report written to: {report_path}", log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
