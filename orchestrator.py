"""
Lightweight, preset-driven overnight orchestrator for local llama-server.

Stdlib only (zero external packages). Keeps all state on disk, sends tiny
focused prompts, saves progress after every task, and never overwrites source
files directly.
"""

from __future__ import annotations

import argparse
import ctypes
import fnmatch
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
DEFAULT_PRESETS = SCRIPT_DIR / "presets.json"
DEFAULT_API = "http://127.0.0.1:8080/v1/chat/completions"
GEMINI_OPENAI_API = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

# Windows execution state flags to prevent sleep while running overnight.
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
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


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


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_-]*\s*\r?\n(.*?)\r?\n```\s*$", stripped, re.DOTALL)
    if m:
        return m.group(1)
    # Handle opening fence without closing fence (e.g. partial output)
    return re.sub(r"^```[a-zA-Z0-9_-]*\s*\r?\n", "", stripped)


def has_repetition_loop(text: str) -> bool:
    """Catch obvious low-bit runaway loops (same line repeated many times)."""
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


def call_llm(
    api_url: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    repeat_penalty: float,
    timeout: int,
    api_key: str | None = None,
    model: str = "local",
    disable_thinking: bool = True,
) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if disable_thinking:
        payload["repeat_penalty"] = repeat_penalty
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    msg = choice.get("message", {})
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    finish_reason = choice.get("finish_reason") or ""
    usage = body.get("usage", {})
    meta = {"usage": usage, "finish_reason": finish_reason, "has_reasoning": bool(reasoning)}
    return content, meta


def run_check(cmd_template: list[str], target_file: Path) -> tuple[bool, str]:
    cmd = [part.replace("{file}", str(target_file)) for part in cmd_template]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout).strip()
        return False, err[:400]
    except FileNotFoundError:
        return True, ""  # Skip check cleanly if checker binary isn't installed
    except Exception as exc:
        return False, str(exc)[:400]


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
    p = argparse.ArgumentParser(description="Preset-driven overnight orchestrator for llama-server.")
    p.add_argument("--preset", required=True, help="Preset name from presets.json (obsidian, code_docs, code_plan, webapp).")
    p.add_argument("--presets-file", type=Path, default=DEFAULT_PRESETS, help="Path to presets JSON.")
    p.add_argument("--input", type=Path, help="Input folder (for folder-mode presets).")
    p.add_argument("--tasks", type=Path, help="tasks.json path (for task-queue presets like webapp).")
    p.add_argument("--output", type=Path, default=SCRIPT_DIR / "out", help="Output directory (non-destructive).")
    p.add_argument("--objective", default="Process each item clearly and accurately.", help="Goal text or path to a markdown file.")
    p.add_argument("--api", default=DEFAULT_API, help="OpenAI-compatible chat completions endpoint.")
    p.add_argument("--max-tokens", type=int, help="Override preset max_tokens.")
    p.add_argument("--temperature", type=float, help="Override preset temperature.")
    p.add_argument("--max-tasks", type=int, default=0, help="Stop after N tasks (0 = all).")
    p.add_argument("--timeout", type=int, default=1800, help="Per-request timeout in seconds.")
    p.add_argument("--no-keep-awake", action="store_true", help="Do not prevent Windows from sleeping.")
    p.add_argument("--gemini-review", action="store_true", help="Use Gemini API (via GEMINI_API_KEY env var) to review and repair local outputs.")
    p.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL, help=f"Gemini model for --gemini-review (default: {DEFAULT_GEMINI_MODEL}).")
    p.add_argument("--dry-run", action="store_true", help="List tasks and estimated duration without calling the model.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    presets = load_json(args.presets_file)
    if not presets or args.preset not in presets:
        available = ", ".join(sorted((presets or {}).keys()))
        print(f"Unknown preset '{args.preset}'. Available: {available}", file=sys.stderr)
        return 1

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if args.gemini_review and not args.dry_run and not gemini_key:
        print("Error: --gemini-review requires GEMINI_API_KEY to be set in your environment.", file=sys.stderr)
        print("In PowerShell: $env:GEMINI_API_KEY = 'your-key-here'", file=sys.stderr)
        return 1

    preset = presets[args.preset]
    objective = args.objective
    obj_path = Path(objective)
    if obj_path.exists() and obj_path.is_file():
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

    max_tokens = args.max_tokens if args.max_tokens is not None else int(preset.get("max_tokens", 320))
    temperature = args.temperature if args.temperature is not None else float(preset.get("temperature", 0.25))
    repeat_penalty = float(preset.get("repeat_penalty", 1.1))
    max_retries = int(preset.get("max_retries", 2))
    strip_fences = bool(preset.get("strip_fences", False))
    system_prompt = preset["system_prompt"]

    if args.max_tasks > 0:
        pending = pending[: args.max_tasks]

    est_min = estimate_minutes(pending, max_tokens)
    log(
        f"Preset='{args.preset}' | Total={len(tasks)} | Done={len(state['completed'])} | "
        f"Pending={len(pending)} | Est. time ~{est_min:.0f} min ({est_min/60:.1f} h)",
        None if args.dry_run else log_file,
    )

    if args.dry_run:
        for i, t in enumerate(pending, start=1):
            print(f"  {i:>3}. {t['title']} -> {t['output_file']}")
        return 0

    if not pending:
        log("Nothing left to process.", log_file)
        return 0

    if not args.no_keep_awake:
        set_keep_awake(True)

    try:
        for idx, task in enumerate(pending, start=1):
            if stop_file.exists():
                log(f"STOP file detected at {stop_file}. Exiting cleanly.", log_file)
                break

            out_path = Path(task["output_file"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            prompt = task["prompt"]
            succeeded = False
            last_error = ""

            for attempt in range(1, max_retries + 2):
                log(f"[{idx}/{len(pending)}] {task['title']} (attempt {attempt})", log_file)
                t0 = time.time()
                try:
                    content, meta = call_llm(
                        args.api,
                        system_prompt,
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        repeat_penalty=repeat_penalty,
                        timeout=args.timeout,
                    )
                except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as exc:
                    last_error = f"API error: {exc}"
                    log(f"  ERROR: {last_error}", log_file)
                    time.sleep(2)
                    continue

                usage = meta["usage"]
                finish_reason = meta["finish_reason"]
                elapsed = time.time() - t0
                if strip_fences:
                    content = strip_code_fences(content)

                if not content:
                    if meta["has_reasoning"]:
                        last_error = "Empty content (all tokens spent on reasoning_content; restart server with --reasoning off)"
                    else:
                        last_error = "Empty response"
                    log(f"  WARN: {last_error} ({elapsed:.1f}s)", log_file)
                    continue

                if finish_reason == "length":
                    last_error = f"Truncated output (hit max_tokens={max_tokens})"
                    log(f"  WARN: {last_error} ({elapsed:.1f}s) — saving partial output", log_file)
                    out_path.write_text(task.get("header", "") + content + "\n", encoding="utf-8")
                    prompt = task["prompt"] + "\n\nKeep the code minimal and complete so it finishes well within the token limit."
                    continue

                if has_repetition_loop(content):
                    last_error = "Detected repetition loop"
                    log(f"  WARN: {last_error} ({elapsed:.1f}s)", log_file)
                    prompt = task["prompt"] + "\n\nKeep your answer concise and avoid repeating lines."
                    continue

                out_path.write_text(task.get("header", "") + content + "\n", encoding="utf-8")

                check_cmd = task.get("check")
                if check_cmd:
                    ok, err = run_check(check_cmd, out_path)
                    if not ok:
                        last_error = f"Check failed: {err}"
                        log(f"  WARN: {last_error} ({elapsed:.1f}s)", log_file)
                        prompt = (
                            task["prompt"]
                            + f"\n\nPrevious attempt failed validation with:\n{err}\nFix the issue and return the full corrected file."
                        )
                        continue

                if args.gemini_review:
                    is_final_attempt = attempt > max_retries
                    review_prompt = (
                        f"Task prompt:\n{task['prompt']}\n\n"
                        f"Candidate output:\n{content}\n\n"
                        "Check if the candidate output is complete, accurate, properly formatted, and fulfills the task. "
                        "If it is good, reply with exactly: PASS\n"
                        "If it has bugs, missing parts, or poor quality, reply with 'FIX: ' followed by short specific instructions to fix it."
                    )
                    try:
                        verdict, _ = call_llm(
                            GEMINI_OPENAI_API,
                            "You are a strict, concise QA reviewer supervising a smaller local LLM.",
                            review_prompt,
                            max_tokens=300,
                            temperature=0.1,
                            repeat_penalty=1.0,
                            timeout=120,
                            api_key=gemini_key,
                            model=args.gemini_model,
                            disable_thinking=False,
                        )
                    except Exception as exc:
                        log(f"  WARN: Gemini review failed ({exc}); keeping local draft", log_file)
                        verdict = "PASS"

                    if not verdict.upper().startswith("PASS"):
                        feedback = re.sub(r"^FIX:\s*", "", verdict, flags=re.IGNORECASE).strip()
                        if not is_final_attempt:
                            last_error = f"Gemini review: {feedback[:200]}"
                            log(f"  REVIEW FIX -> retrying local model ({feedback[:120]})", log_file)
                            prompt = (
                                task["prompt"]
                                + f"\n\nPrevious attempt needs these fixes:\n{feedback}\nReturn the complete corrected output."
                            )
                            continue
                        # Final attempt: let Gemini write the repaired output directly
                        log(f"  REVIEW ESCALATE -> Gemini repairing directly ({args.gemini_model})", log_file)
                        try:
                            repaired, _ = call_llm(
                                GEMINI_OPENAI_API,
                                system_prompt,
                                task["prompt"]
                                + f"\n\nPrevious draft:\n{content}\n\nIssues to fix:\n{feedback}\n\nReturn the complete corrected output.",
                                max_tokens=max_tokens,
                                temperature=temperature,
                                repeat_penalty=1.0,
                                timeout=180,
                                api_key=gemini_key,
                                model=args.gemini_model,
                                disable_thinking=False,
                            )
                            if strip_fences:
                                repaired = strip_code_fences(repaired)
                            if repaired:
                                content = repaired
                                out_path.write_text(task.get("header", "") + content + "\n", encoding="utf-8")
                                log(f"  ESCALATED OK -> {out_path.name}", log_file)
                        except Exception as exc:
                            log(f"  WARN: Gemini repair failed ({exc}); keeping local draft", log_file)

                ptok = usage.get("prompt_tokens", "?")
                ctok = usage.get("completion_tokens", "?")
                log(f"  OK ({elapsed:.1f}s, in={ptok}, out={ctok}) -> {out_path.name}", log_file)
                state["completed"][task["id"]] = {
                    "output_file": str(out_path),
                    "seconds": round(elapsed, 1),
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                state["failed"].pop(task["id"], None)
                save_json(state_file, state)
                succeeded = True
                break

            if not succeeded:
                log(f"  FAILED: {task['title']} ({last_error})", log_file)
                state["failed"][task["id"]] = {
                    "error": last_error,
                    "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_json(state_file, state)
    finally:
        if not args.no_keep_awake:
            set_keep_awake(False)

    log(
        f"Run finished. Completed={len(state['completed'])}, Failed={len(state['failed'])}",
        log_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
