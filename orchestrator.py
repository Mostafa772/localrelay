"""
Preset-driven overnight orchestrator for local OpenAI-compatible servers.

Stdlib only. Keeps all state on disk (resume by re-running), sends tiny
focused prompts, saves progress after every task, never overwrites source
files, and can run several local workers in parallel. An optional cloud
reviewer (OpenRouter by default) checks and repairs local drafts, with its
token use and cost tracked and capped.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from checks import run_command
from llm import (
    CLOUD_PROVIDERS,
    BudgetExceeded,
    Endpoint,
    Usage,
    cloud_endpoint,
    cloud_key_env,
    has_repetition_loop,
    keep_awake,
    load_config,
    local_endpoints,
    log,
    strip_code_fences,
)
from relay import WorkerPool

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PRESETS = SCRIPT_DIR / "presets.json"


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def chunk_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines(keepends=True):
        if size + len(line) > max_chars and current:
            chunks.append("".join(current))
            current = []
            size = 0
        if len(line) > max_chars:
            # Hard-split very long single lines
            for i in range(0, len(line), max_chars):
                chunks.append(line[i : i + max_chars])
        else:
            current.append(line)
            size += len(line)
    if current:
        chunks.append("".join(current))
    return chunks


def build_folder_tasks(
    preset: dict,
    input_dir: Path,
    output_dir: Path,
    objective: str,
) -> list[dict]:
    globs = preset.get("globs", ["*"])
    ignore_dirs = set(preset.get("ignore_dirs", []))
    chunk_chars = int(preset.get("chunk_chars", 2000))
    output_ext = preset.get("output_ext", ".md")

    tasks: list[dict] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in ignore_dirs for part in path.relative_to(input_dir).parts):
            continue
        if not any(fnmatch.fnmatch(path.name.lower(), g.lower()) for g in globs):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            continue
        if not text:
            continue

        rel = path.relative_to(input_dir)
        chunks = chunk_text(text, chunk_chars)
        for idx, chunk in enumerate(chunks, start=1):
            suffix = f".part{idx}" if len(chunks) > 1 else ""
            chunk_label = f" (part {idx}/{len(chunks)})" if len(chunks) > 1 else ""
            out_rel = rel.with_name(f"{rel.name}{suffix}{output_ext}")
            task_id = f"{rel.as_posix()}#part{idx}"
            user_prompt = preset["user_template"].format(
                objective=objective,
                rel_path=rel.as_posix(),
                chunk_label=chunk_label,
                content=chunk,
            )
            tasks.append(
                {
                    "id": task_id,
                    "title": f"{rel.as_posix()}{chunk_label}",
                    "prompt": user_prompt,
                    "output_file": str(output_dir / out_rel),
                    "header": f"# {rel.as_posix()}{chunk_label}\n\n",
                }
            )
    return tasks


def build_queue_tasks(
    preset: dict,
    tasks_file: Path,
    output_dir: Path,
    objective: str,
) -> list[dict]:
    raw = load_json(tasks_file)
    if not isinstance(raw, list):
        raise ValueError(f"Tasks file must contain a JSON array: {tasks_file}")
    tasks: list[dict] = []
    for idx, item in enumerate(raw, start=1):
        tid = str(item.get("id") or f"task-{idx}")
        title = str(item.get("title") or tid)
        out_rel = item.get("output_file") or f"{tid}.txt"
        out_path = output_dir / out_rel
        user_prompt = preset["user_template"].format(
            objective=objective,
            title=title,
            output_file=out_rel,
            prompt=item.get("prompt", ""),
        )
        check = item.get("check")
        if check is None:
            checks_map = preset.get("checks", {})
            check = checks_map.get(out_path.suffix.lower())
        tasks.append(
            {
                "id": tid,
                "title": title,
                "prompt": user_prompt,
                "output_file": str(out_path),
                "check": check,
                "header": "",
            }
        )
    return tasks


def estimate_minutes(tasks: list[dict], max_tokens: int) -> float:
    # Based on real sustained Ryzen 7 5800U speeds: ~5.2 tok/s prefill, ~1.4 tok/s decode
    total_sec = 0.0
    for t in tasks:
        est_in_tokens = len(t["prompt"]) / 4.0
        est_out_tokens = max_tokens * 0.65
        total_sec += (est_in_tokens / 5.2) + (est_out_tokens / 1.4)
    return total_sec / 60.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preset-driven overnight orchestrator for local LLM servers.")
    p.add_argument("--preset", required=True, help="Preset name from presets.json (obsidian, code_docs, code_plan, webapp).")
    p.add_argument("--presets-file", type=Path, default=DEFAULT_PRESETS, help="Path to presets JSON.")
    p.add_argument("--config", type=Path, help="JSON config (default: ./localrelay.json if present).")
    p.add_argument("--input", type=Path, help="Input folder (for folder-mode presets).")
    p.add_argument("--tasks", type=Path, help="tasks.json path (for task-queue presets like webapp).")
    p.add_argument("--output", type=Path, default=SCRIPT_DIR / "out", help="Output directory (non-destructive).")
    p.add_argument("--objective", default="Process each item clearly and accurately.", help="Goal text or path to a markdown file.")
    p.add_argument("--api", "--local-api", dest="local_api", action="append",
                   help="Local worker URL or preset (llamacpp, ollama, lmstudio). Repeat for several workers.")
    p.add_argument("--concurrency", type=int, help="Parallel slots per local worker (match llama-server -np).")
    p.add_argument("--max-tokens", type=int, help="Override preset max_tokens.")
    p.add_argument("--temperature", type=float, help="Override preset temperature.")
    p.add_argument("--max-tasks", type=int, default=0, help="Stop after N tasks (0 = all).")
    p.add_argument("--timeout", type=int, default=1800, help="Per-request timeout in seconds for local workers.")
    p.add_argument("--no-keep-awake", action="store_true", help="Allow the machine to sleep during the run.")
    p.add_argument("--review", "--gemini-review", dest="review", action="store_true",
                   help="Have the cloud model review (and on the last attempt repair) local outputs.")
    p.add_argument("--cloud-provider", choices=sorted(CLOUD_PROVIDERS), help="Cloud reviewer provider (default: openrouter).")
    p.add_argument("--cloud-model", "--gemini-model", dest="cloud_model", help="Cloud reviewer model ID.")
    p.add_argument("--cloud-url", help="Custom OpenAI-compatible chat completions URL for the reviewer.")
    p.add_argument("--cloud-key-env", help="Env var holding the cloud API key.")
    p.add_argument("--max-cloud-tokens", type=int, default=0, help="Stop cloud reviews after this many tokens (0 = no cap).")
    p.add_argument("--max-cloud-usd", type=float, default=0.0, help="Stop cloud reviews after this USD spend (0 = no cap).")
    p.add_argument("--dry-run", action="store_true", help="List tasks and estimated duration without calling the model.")
    return p.parse_args()


def review_output(cloud: Endpoint, usage: Usage, task: dict, content: str) -> str:
    """Returns '' for PASS, else fix instructions."""
    review_prompt = (
        f"Task prompt:\n{task['prompt']}\n\n"
        f"Candidate output:\n{content}\n\n"
        "Check if the candidate output is complete, accurate, properly formatted, and fulfills the task. "
        "If it is good, reply with exactly: PASS\n"
        "If it has bugs, missing parts, or poor quality, reply with 'FIX: ' followed by short specific instructions to fix it."
    )
    verdict, _ = usage.call(cloud, "You are a strict, concise QA reviewer supervising a smaller local LLM.",
                            review_prompt, max_tokens=400, temperature=0.1, reasoning_effort="low")
    if verdict.strip().upper().startswith("PASS"):
        return ""
    return re.sub(r"^FIX:\s*", "", verdict.strip(), flags=re.IGNORECASE).strip() or "Unspecified issues"


def process_task(task: dict, ep: Endpoint, cloud: Endpoint | None, usage: Usage, opts: dict, log_file: Path) -> tuple[bool, str, dict]:
    """Run one task on a local worker with retries, checks and optional cloud review."""
    out_path = Path(task["output_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt = task["prompt"]
    last_error = ""
    max_retries = opts["max_retries"]

    for attempt in range(1, max_retries + 2):
        log(f"[{opts['idx'](task)}] {task['title']} -> {ep.name} (attempt {attempt})", log_file)
        try:
            content, u = usage.call(ep, opts["system_prompt"], prompt, max_tokens=opts["max_tokens"],
                                    temperature=opts["temperature"], label=out_path.name)
        except Exception as exc:
            last_error = f"API error: {exc}"
            log(f"  ERROR: {last_error}", log_file)
            time.sleep(2)
            continue
        elapsed = u["seconds"]
        if opts["strip_fences"]:
            content = strip_code_fences(content)

        if not content:
            last_error = ("Empty content (all tokens spent on reasoning; restart the server with --reasoning off)"
                          if u["has_reasoning"] else "Empty response")
            log(f"  WARN: {last_error} ({elapsed:.1f}s)", log_file)
            continue

        if u["finish_reason"] == "length":
            last_error = f"Truncated output (hit max_tokens={opts['max_tokens']})"
            log(f"  WARN: {last_error} ({elapsed:.1f}s), saving partial output", log_file)
            out_path.write_text(task.get("header", "") + content + "\n", encoding="utf-8")
            prompt = task["prompt"] + "\n\nKeep the output minimal and complete so it finishes well within the token limit."
            continue

        if has_repetition_loop(content):
            last_error = "Detected repetition loop"
            log(f"  WARN: {last_error} ({elapsed:.1f}s)", log_file)
            prompt = task["prompt"] + "\n\nKeep your answer concise and avoid repeating lines."
            continue

        out_path.write_text(task.get("header", "") + content + "\n", encoding="utf-8")

        check_cmd = task.get("check")
        if check_cmd:
            status, err = run_command(check_cmd, out_path)
            if status == "skipped":
                log(f"  NOTE: check skipped ({err})", log_file)
            elif status == "fail":
                last_error = f"Check failed: {err}"
                log(f"  WARN: {last_error} ({elapsed:.1f}s)", log_file)
                prompt = task["prompt"] + f"\n\nPrevious attempt failed validation with:\n{err}\nFix the issue and return the full corrected file."
                continue

        if cloud is not None:
            try:
                feedback = review_output(cloud, usage, task, content)
            except BudgetExceeded as exc:
                log(f"  NOTE: {exc}; keeping local draft without review", log_file)
                feedback = ""
            except Exception as exc:
                log(f"  WARN: cloud review failed ({exc}); keeping local draft", log_file)
                feedback = ""
            if feedback:
                if attempt <= max_retries:
                    last_error = f"Cloud review: {feedback[:200]}"
                    log(f"  REVIEW FIX -> retrying local model ({feedback[:120]})", log_file)
                    prompt = task["prompt"] + f"\n\nPrevious attempt needs these fixes:\n{feedback}\nReturn the complete corrected output."
                    continue
                log(f"  REVIEW ESCALATE -> cloud repairing directly ({cloud.model})", log_file)
                try:
                    repaired, _ = usage.call(
                        cloud, opts["system_prompt"],
                        task["prompt"] + f"\n\nPrevious draft:\n{content}\n\nIssues to fix:\n{feedback}\n\nReturn the complete corrected output.",
                        max_tokens=max(opts["max_tokens"], 2048), temperature=opts["temperature"], reasoning_effort="low",
                    )
                    if opts["strip_fences"]:
                        repaired = strip_code_fences(repaired)
                    if repaired:
                        out_path.write_text(task.get("header", "") + repaired + "\n", encoding="utf-8")
                        log(f"  ESCALATED OK -> {out_path.name}", log_file)
                except Exception as exc:
                    log(f"  WARN: cloud repair failed ({exc}); keeping local draft", log_file)

        log(f"  OK ({elapsed:.1f}s, in={u['prompt_tokens']}, out={u['completion_tokens']}) -> {out_path.name}", log_file)
        return True, "", {"output_file": str(out_path), "seconds": round(elapsed, 1), "worker": ep.name,
                          "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return False, last_error, {}


def main() -> int:
    args = parse_args()
    presets = load_json(args.presets_file)
    if not presets or args.preset not in presets:
        available = ", ".join(sorted((presets or {}).keys()))
        print(f"Unknown preset '{args.preset}'. Available: {available}", file=sys.stderr)
        return 1
    cfg = load_config(args.config)

    cloud: Endpoint | None = None
    if args.review and not args.dry_run:
        ccfg = dict(cfg.get("cloud", {}))
        provider = args.cloud_provider or ccfg.pop("provider", "openrouter")
        cloud = cloud_endpoint(provider, model=args.cloud_model, url=args.cloud_url,
                               key_env=args.cloud_key_env, overrides=ccfg)
        if not cloud.api_key:
            env = cloud_key_env(provider, args.cloud_key_env or cfg.get("cloud", {}).get("key_env"))
            print(f"Error: --review requires {env} to be set. Example: export {env}=sk-...  "
                  f"(PowerShell: $env:{env} = 'sk-...')", file=sys.stderr)
            return 1

    preset = presets[args.preset]
    objective = args.objective
    obj_path = Path(objective)
    if len(objective) < 260 and obj_path.is_file():
        objective = obj_path.read_text(encoding="utf-8").strip()

    output_dir = args.output.resolve()
    state_file = output_dir / "state.json"
    log_file = output_dir / "run.log"
    stop_file = output_dir / "STOP"

    if preset.get("mode") == "tasks":
        if not args.tasks:
            print(f"Preset '{args.preset}' requires --tasks <tasks.json>", file=sys.stderr)
            return 1
        tasks = build_queue_tasks(preset, args.tasks.resolve(), output_dir, objective)
    else:
        if not args.input:
            print(f"Preset '{args.preset}' requires --input <folder>", file=sys.stderr)
            return 1
        tasks = build_folder_tasks(preset, args.input.resolve(), output_dir, objective)

    state = load_json(state_file, default={"preset": args.preset, "completed": {}, "failed": {}})
    pending = [t for t in tasks if t["id"] not in state["completed"]]
    if args.max_tasks > 0:
        pending = pending[: args.max_tasks]

    workers = local_endpoints(args.local_api, cfg.get("workers"), args.concurrency)
    for w in workers:
        w.timeout = args.timeout
        w.repeat_penalty = float(preset.get("repeat_penalty", w.repeat_penalty))
    pool = WorkerPool(workers)

    max_tokens = args.max_tokens if args.max_tokens is not None else int(preset.get("max_tokens", 320))
    opts = {
        "max_tokens": max_tokens,
        "temperature": args.temperature if args.temperature is not None else float(preset.get("temperature", 0.25)),
        "max_retries": int(preset.get("max_retries", 2)),
        "strip_fences": bool(preset.get("strip_fences", False)),
        "system_prompt": preset["system_prompt"],
    }
    order = {t["id"]: i for i, t in enumerate(pending, start=1)}
    opts["idx"] = lambda t: f"{order[t['id']]}/{len(pending)}"

    est_min = estimate_minutes(pending, max_tokens) / max(1, pool.size)
    log(
        f"Preset='{args.preset}' | Total={len(tasks)} | Done={len(state['completed'])} | Pending={len(pending)} | "
        f"Workers={pool.size} slot(s) | Est. time ~{est_min:.0f} min ({est_min/60:.1f} h)",
        None if args.dry_run else log_file,
    )
    if args.dry_run:
        for i, t in enumerate(pending, start=1):
            print(f"  {i:>3}. {t['title']} -> {t['output_file']}")
        return 0
    if not pending:
        log("Nothing left to process.", log_file)
        return 0

    usage = Usage(args.max_cloud_tokens or cfg.get("budget", {}).get("max_cloud_tokens", 0),
                  args.max_cloud_usd or cfg.get("budget", {}).get("max_cloud_usd", 0.0))
    state_lock = threading.Lock()

    def worker_job(task: dict) -> None:
        if stop_file.exists():
            return
        ep = pool.acquire()
        try:
            if stop_file.exists():
                return
            ok, err, info = process_task(task, ep, cloud, usage, opts, log_file)
        finally:
            pool.release(ep)
        with state_lock:
            if ok:
                state["completed"][task["id"]] = info
                state["failed"].pop(task["id"], None)
            else:
                log(f"  FAILED: {task['title']} ({err})", log_file)
                state["failed"][task["id"]] = {"error": err, "failed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            save_json(state_file, state)

    with keep_awake(not args.no_keep_awake):
        with ThreadPoolExecutor(max_workers=pool.size) as ex:
            list(ex.map(worker_job, pending))
    if stop_file.exists():
        log(f"STOP file detected at {stop_file}. Exited cleanly; re-run the same command to resume.", log_file)

    d = usage.data
    cloud_note = ""
    if cloud is not None:
        cloud_note = f" | Cloud review calls={d['cloud_calls']} tokens={usage.cloud_tokens()}"
        if d["cloud_cost_usd"]:
            cloud_note += f" cost=${d['cloud_cost_usd']:.5f}"
    log(f"Run finished. Completed={len(state['completed'])}, Failed={len(state['failed'])} | "
        f"Local tokens={d['local_prompt_tokens'] + d['local_completion_tokens']}{cloud_note}", log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
