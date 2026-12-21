"""
localrelay: contract-first hybrid orchestrator (stdlib only).

One cheap cloud planning call (OpenRouter by default) splits an objective into
small file tasks with a shared contract. A pool of local OpenAI-compatible
workers (llama.cpp, Ollama, LM Studio, ...) writes them in parallel along the
`depends_on` DAG. Deterministic local checks gate every file; only files that
keep failing are escalated to the cloud model, within an optional budget.

    export OPENROUTER_API_KEY=...
    python relay.py --objective "Build an offline Pomodoro timer" --output out-pomodoro
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath

from checks import verify_file
from llm import (
    CLOUD_PROVIDERS,
    OPENROUTER_SUGGESTED_MODELS,
    BudgetExceeded,
    Endpoint,
    Usage,
    cloud_endpoint,
    cloud_key_env,
    extract_json_block,
    load_config,
    local_endpoints,
    log,
    strip_code_fences,
)

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_WORKER_PROFILE = (
    "Local worker is a ~4B model (Q4) on CPU (~20 tok/s prompt, ~2 tok/s decode). "
    "It is reliable on small, self-contained files or boilerplate under ~120 lines "
    "when given exact IDs, class names, and function signatures. It struggles with "
    "complex multi-file state, subtle edge cases, or files over ~150 lines."
)
FILE_SYSTEM_PROMPT = "Return ONLY the complete code/file content. No markdown prose or explanations."


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def create_plan(objective: str, cloud: Endpoint, usage: Usage, log_file: Path, worker_profile: str) -> tuple[dict, dict]:
    planner_system = (
        "You are a technical planner assigning subtasks to a hybrid team: "
        "a small local model ('local') and a strong cloud model ('cloud'). "
        "Return ONLY valid JSON matching the requested schema."
    )
    planner_user = (
        f"Objective:\n{objective}\n\n"
        f"Worker profile:\n{worker_profile}\n\n"
        "Create a minimal, concrete plan with a shared contract so files stay consistent.\n"
        "Rules:\n"
        "- Use 'local' whenever a task is well-scoped and under ~120 lines (HTML, CSS, simple JS, boilerplate, docs).\n"
        "- Use 'cloud' ONLY for genuinely tricky integration/logic where a 4B model is likely to fail.\n"
        "- Split big files into several smaller files instead of one large one.\n"
        "- Use depends_on so a file is written after the files it must match (e.g. JS after HTML).\n"
        "- Include exact shared IDs, classes, filenames, and function names in 'contract'.\n"
        "- output_file must be a relative path inside the project.\n\n"
        "JSON schema:\n"
        "{\n"
        '  "contract": {"files": ["..."], "dom_ids": ["..."], "interfaces": "..."},\n'
        '  "tasks": [\n'
        '    {"id": "t1", "title": "...", "output_file": "index.html", "worker": "local", "depends_on": [], "prompt": "..."}\n'
        "  ]\n"
        "}"
    )
    log(f"Planning with {cloud.name}:{cloud.model} ...", log_file)
    raw, plan_usage = usage.call(cloud, planner_system, planner_user, max_tokens=4096, temperature=0.2, reasoning_effort="low")
    plan = extract_json_block(raw)
    validate_plan(plan)
    return plan, plan_usage


def validate_plan(plan: dict) -> None:
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Plan has no 'tasks' list.")
    seen: set[str] = set()
    for i, t in enumerate(tasks, start=1):
        t.setdefault("id", f"t{i}")
        t["id"] = str(t["id"])
        if t["id"] in seen:
            raise ValueError(f"Duplicate task id '{t['id']}' in plan.")
        seen.add(t["id"])
        out = str(t.get("output_file") or "")
        p = PurePosixPath(out.replace("\\", "/"))
        if not out or p.is_absolute() or ".." in p.parts or (p.parts and p.parts[0].endswith(":")):
            raise ValueError(f"Task '{t['id']}' has an unsafe or empty output_file: {out!r}")
        t["output_file"] = p.as_posix()
        t["worker"] = "cloud" if str(t.get("worker", "local")).lower() == "cloud" else "local"
        t["depends_on"] = [str(d) for d in (t.get("depends_on") or [])]
        t.setdefault("title", t["output_file"])
        t.setdefault("prompt", t["title"])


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
    if ext in {".js", ".mjs", ".ts"}:
        fns = sorted(set(re.findall(r"\bfunction\s+([A-Za-z_]\w*)", text))
                     | set(re.findall(r"\b(?:const|let)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\(", text)))
        exports = sorted(set(re.findall(r"\bexport\s+(?:default\s+)?(?:function|const|class)\s+([A-Za-z_]\w*)", text)))
        return f"{path.name}: functions={fns}" + (f", exports={exports}" if exports else "")
    if ext == ".py":
        defs = sorted(set(re.findall(r"^\s*(?:def|class)\s+([A-Za-z_]\w*)", text, re.M)))
        return f"{path.name}: symbols={defs}"
    if ext == ".css":
        sels = sorted(set(re.findall(r"([#.][A-Za-z_][\w-]*)", re.sub(r"/\*.*?\*/", "", text, flags=re.S))))[:30]
        return f"{path.name}: selectors={sels}"
    return f"{path.name}: ({len(text)} chars)"


def build_task_prompt(task: dict, contract: dict, dep_interfaces: list[str]) -> str:
    parts = [
        f"Target file: {task['output_file']}",
        f"Shared contract: {json.dumps(contract, ensure_ascii=False)}",
    ]
    if dep_interfaces:
        parts.append("Completed dependencies:\n" + "\n".join(f"- {d}" for d in dep_interfaces))
    parts.append(f"Task:\n{task['prompt']}\n\nReturn ONLY the complete file contents, no explanation.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Worker pool + DAG scheduler
# ---------------------------------------------------------------------------

class WorkerPool:
    """Hands out free slots across several endpoints (each with its own concurrency)."""

    def __init__(self, endpoints: list[Endpoint]):
        self.endpoints = endpoints
        self.free = {ep.name: max(1, ep.concurrency) for ep in endpoints}
        self.cond = threading.Condition()

    @property
    def size(self) -> int:
        return sum(max(1, ep.concurrency) for ep in self.endpoints)

    def acquire(self) -> Endpoint:
        with self.cond:
            while True:
                best = max(self.endpoints, key=lambda e: self.free[e.name])
                if self.free[best.name] > 0:
                    self.free[best.name] -= 1
                    return best
                self.cond.wait()

    def release(self, ep: Endpoint) -> None:
        with self.cond:
            self.free[ep.name] += 1
            self.cond.notify()


def run_dag(tasks: list[dict], run_task, max_parallel: int) -> dict[str, dict]:
    """Run tasks whose dependencies are finished, up to max_parallel at a time."""
    ids = {t["id"] for t in tasks}
    pending = {t["id"]: t for t in tasks}
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_parallel)) as ex:
        running = {}
        while pending or running:
            ready = [t for t in pending.values() if all(d in results or d not in ids for d in t["depends_on"])]
            for t in ready:
                running[ex.submit(run_task, t)] = t["id"]
                del pending[t["id"]]
            if not running:
                for tid in list(pending):
                    results[tid] = {"ok": False, "errors": ["Dependency cycle"], "worker": "none"}
                    del pending[tid]
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                tid = running.pop(fut)
                try:
                    results[tid] = fut.result()
                except Exception as exc:  # never let one task kill the run
                    results[tid] = {"ok": False, "errors": [f"Crashed: {exc}"], "worker": "none"}
    return results


# ---------------------------------------------------------------------------
# Plan execution
# ---------------------------------------------------------------------------

def run_plan(
    plan: dict,
    out_dir: Path,
    cloud: Endpoint,
    pool: WorkerPool | None,
    usage: Usage,
    log_file: Path,
    max_tokens: int = 2048,
    local_attempts: int = 2,
    cloud_attempts: int = 2,
    escalate: bool = True,
    extra_checks: dict | None = None,
    resume: bool = False,
    label: str = "HYBRID",
) -> dict:
    """Execute a plan. pool=None means cloud-only (baseline)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    contract = plan.get("contract", {})
    tasks = plan["tasks"]
    state_file = out_dir / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if (resume and state_file.exists()) else {"completed": {}}
    lock = threading.Lock()
    cloud_slots = threading.Semaphore(max(1, cloud.concurrency))
    counts = {"tasks_local": 0, "tasks_cloud": 0, "tasks_escalated": 0, "tasks_skipped": 0}
    n = len(tasks)

    def bump(key: str) -> None:
        with lock:
            counts[key] += 1

    def generate(ep: Endpoint, prompt: str, out_path: Path) -> tuple[bool, list[str], list[str], dict]:
        if ep.is_local:
            content, u = usage.call(ep, FILE_SYSTEM_PROMPT, prompt, max_tokens=max_tokens, temperature=0.2,
                                    label=out_path.name)
        else:
            with cloud_slots:
                content, u = usage.call(ep, FILE_SYSTEM_PROMPT, prompt, max_tokens=max(max_tokens, 4096),
                                        temperature=0.2, reasoning_effort="low")
        if not content:
            hint = " (all tokens went to reasoning; disable thinking on the server)" if u.get("has_reasoning") else ""
            return False, ["Empty response" + hint], [], u
        out_path.write_text(strip_code_fences(content) + "\n", encoding="utf-8")
        ok, errs, skipped = verify_file(out_path, out_dir, extra_checks)
        if u.get("finish_reason") == "length":
            ok, errs = False, errs + [f"Truncated output (hit max_tokens={max_tokens}); keep it shorter"]
        return ok, errs, skipped, u

    def attempt_loop(ep: Endpoint, base: str, out_path: Path, attempts: int, tag: str):
        prompt, ok, errs, skipped = base, False, ["not run"], []
        for a in range(1, attempts + 1):
            log(f"[{label}] {out_path.name} -> {tag} {ep.name} (attempt {a})", log_file)
            try:
                ok, errs, skipped, u = generate(ep, prompt, out_path)
            except BudgetExceeded:
                raise
            except Exception as exc:
                msg = str(exc)[:300]
                log(f"  REQUEST FAILED {out_path.name}: {msg}", log_file)
                errs = [msg]
                if "refused" in msg.lower() or "10061" in msg:
                    log(f"  {ep.name} is not reachable; not retrying it", log_file)
                    break
                continue
            if ok:
                log(f"  OK {out_path.name} ({u.get('seconds', 0):.1f}s, out={u.get('completion_tokens', 0)} tok)"
                    + (f" [skipped: {', '.join(skipped)}]" if skipped else ""), log_file)
                break
            log(f"  CHECK FAILED {out_path.name}: {'; '.join(errs)}", log_file)
            prompt = base + "\n\nPrevious attempt failed checks:\n" + "\n".join(errs) + "\nFix and return the full file."
        return ok, errs, skipped

    def run_task(task: dict) -> dict:
        out_path = out_dir / task["output_file"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and task["id"] in state["completed"] and out_path.exists():
            ok, errs, skipped = verify_file(out_path, out_dir, extra_checks)
            if ok:
                bump("tasks_skipped")
                log(f"[{label}] {task['output_file']} already done, skipping", log_file)
                return {"ok": True, "errors": [], "skipped_checks": skipped, "worker": state["completed"][task["id"]]}

        deps = [extract_interface(out_dir / t["output_file"]) for t in tasks if t["id"] in task["depends_on"]]
        base = build_task_prompt(task, contract, [d for d in deps if d])
        worker = "cloud" if (pool is None or task["worker"] == "cloud") else "local"
        try:
            if worker == "local":
                bump("tasks_local")
                ep = pool.acquire()
                try:
                    ok, errs, skipped = attempt_loop(ep, base, out_path, local_attempts, "LOCAL")
                finally:
                    pool.release(ep)
                if not ok and escalate:
                    bump("tasks_escalated")
                    worker = "escalated"
                    esc = base + f"\n\nA smaller model failed these checks: {'; '.join(errs)}\nReturn the complete working file."
                    ok, errs, skipped = attempt_loop(cloud, esc, out_path, 1, "ESCALATE")
            else:
                bump("tasks_cloud")
                ok, errs, skipped = attempt_loop(cloud, base, out_path, cloud_attempts, "CLOUD")
        except BudgetExceeded as exc:
            log(f"  BUDGET: {exc}; leaving {task['output_file']} as is", log_file)
            ok, errs, skipped = False, [str(exc)], []

        if ok:
            with lock:
                state["completed"][task["id"]] = worker
                state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        else:
            log(f"  FINAL FAIL {task['output_file']}: {'; '.join(errs)}", log_file)
        return {"ok": ok, "errors": errs, "skipped_checks": skipped, "worker": worker}

    log(f"[{label}] {n} tasks: " + ", ".join(f"{t['output_file']}({t['worker']})" for t in tasks), log_file)
    max_parallel = (pool.size if pool else 0) + max(1, cloud.concurrency)
    results = run_dag(tasks, run_task, max_parallel)

    metrics = {
        "wall_seconds": round(time.time() - t_start, 1),
        "tasks_total": n,
        **counts,
        "checks_passed": sum(1 for r in results.values() if r["ok"]),
        "checks_failed": sum(1 for r in results.values() if not r["ok"]),
        "files": {t["output_file"]: results[t["id"]] for t in tasks},
    }
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_common_args(p: argparse.ArgumentParser) -> None:
    models = "\n".join(f"  {k}: {v}" for k, v in OPENROUTER_SUGGESTED_MODELS.items())
    p.epilog = f"Suggested OpenRouter models:\n{models}"
    p.formatter_class = argparse.RawDescriptionHelpFormatter
    p.add_argument("--objective", required=True, help="Objective text (or path to a .md/.txt file).")
    p.add_argument("--config", type=Path, help="JSON config (default: ./localrelay.json if present).")
    p.add_argument("--cloud-provider", choices=sorted(CLOUD_PROVIDERS), help="Cloud planner provider (default: openrouter).")
    p.add_argument("--cloud-model", help="Cloud model ID (default depends on provider).")
    p.add_argument("--cloud-url", help="Custom OpenAI-compatible chat completions URL.")
    p.add_argument("--cloud-key-env", help="Env var holding the cloud API key.")
    p.add_argument("--local-api", action="append",
                   help="Local worker URL or preset (llamacpp, ollama, lmstudio). Repeat for several workers.")
    p.add_argument("--concurrency", type=int, help="Parallel slots per local worker (match llama-server -np).")
    p.add_argument("--max-tokens", type=int, default=2048, help="Max output tokens per local file.")
    p.add_argument("--max-cloud-tokens", type=int, default=0, help="Stop cloud calls after this many tokens (0 = no cap).")
    p.add_argument("--max-cloud-usd", type=float, default=0.0, help="Stop cloud calls after this USD spend (0 = no cap).")
    p.add_argument("--no-keep-awake", action="store_true", help="Allow the machine to sleep during the run.")


def resolve_setup(args: argparse.Namespace) -> tuple[dict, Endpoint, list[Endpoint], str]:
    cfg = load_config(args.config)
    ccfg = dict(cfg.get("cloud", {}))
    provider = args.cloud_provider or ccfg.pop("provider", "openrouter")
    cloud = cloud_endpoint(provider, model=args.cloud_model, url=args.cloud_url,
                           key_env=args.cloud_key_env, overrides=ccfg)
    if not cloud.api_key:
        env = cloud_key_env(provider, args.cloud_key_env or cfg.get("cloud", {}).get("key_env"))
        raise SystemExit(f"Error: {env} is not set. Example: export {env}=sk-...  (PowerShell: $env:{env} = 'sk-...')")
    workers = local_endpoints(args.local_api, cfg.get("workers"), args.concurrency)
    objective = args.objective
    obj_path = Path(objective)
    if len(objective) < 260 and obj_path.is_file():
        objective = obj_path.read_text(encoding="utf-8").strip()
    return cfg, cloud, workers, objective


def summary_line(usage: Usage, metrics: dict) -> str:
    d = usage.data
    cost = f", ${d['cloud_cost_usd']:.5f}" if d["cloud_cost_usd"] else ""
    return (f"cloud calls={d['cloud_calls']} tokens={usage.cloud_tokens()}{cost} | "
            f"local tokens={d['local_prompt_tokens'] + d['local_completion_tokens']} | "
            f"passed {metrics['checks_passed']}/{metrics['tasks_total']} | {metrics['wall_seconds']}s")


def main() -> int:
    from llm import keep_awake

    p = argparse.ArgumentParser(description="Hybrid cloud-planner + local-worker relay.")
    add_common_args(p)
    p.add_argument("--output", type=Path, default=SCRIPT_DIR / "out-relay", help="Output directory.")
    p.add_argument("--plan", type=Path, help="Reuse an existing plan.json instead of calling the planner.")
    p.add_argument("--resume", action="store_true", help="Reuse output/plan.json and skip tasks that already passed.")
    p.add_argument("--no-escalate", action="store_true", help="Never send failed local tasks to the cloud.")
    args = p.parse_args()

    cfg, cloud, workers, objective = resolve_setup(args)
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "relay.log"
    usage = Usage(args.max_cloud_tokens or cfg.get("budget", {}).get("max_cloud_tokens", 0),
                  args.max_cloud_usd or cfg.get("budget", {}).get("max_cloud_usd", 0.0))

    plan_path = args.plan or (out_dir / "plan.json" if args.resume else None)
    with keep_awake(not args.no_keep_awake):
        if plan_path and plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            validate_plan(plan)
            log(f"Using existing plan {plan_path}", log_file)
        else:
            plan, _ = create_plan(objective, cloud, usage, log_file, cfg.get("worker_profile", DEFAULT_WORKER_PROFILE))
        (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        metrics = run_plan(plan, out_dir, cloud, WorkerPool(workers), usage, log_file,
                           max_tokens=args.max_tokens, escalate=not args.no_escalate,
                           extra_checks=cfg.get("checks"), resume=args.resume)

    (out_dir / "relay_results.json").write_text(json.dumps({"usage": usage.data, **metrics}, indent=2), encoding="utf-8")
    log("Done: " + summary_line(usage, metrics), log_file)
    return 0 if metrics["checks_failed"] == 0 else 2


def cli(entry) -> int:
    """Run an entry point, turning setup errors into one readable line."""
    from llm import AuthError

    try:
        return entry()
    except (AuthError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Re-run with --resume to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(cli(main))
