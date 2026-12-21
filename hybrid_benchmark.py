"""
Hybrid (cloud planner + local workers) vs. Cloud-Only benchmark.

Stdlib only. Runs the same plan twice:
  1. Hybrid: local workers write the files, failures escalate to the cloud model.
  2. Cloud-only: the cloud model writes every file (same plan, same checks, same retries).

Planner cost is counted in both runs. Requires OPENROUTER_API_KEY (or the key
of whichever --cloud-provider you pick) and a running local server.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from llm import Usage, keep_awake, log
from relay import (
    DEFAULT_WORKER_PROFILE,
    SCRIPT_DIR,
    WorkerPool,
    add_common_args,
    cli,
    create_plan,
    prepare_outline,
    resolve_inputs,
    resolve_setup,
    review_bundle,
    run_plan,
    summary_line,
)
from sources import expand_plan


def totals(usage: Usage) -> dict:
    d = dict(usage.data)
    d["cloud_tokens"] = usage.cloud_tokens()
    d["local_tokens"] = d["local_prompt_tokens"] + d["local_completion_tokens"]
    return d


def write_report(out_root: Path, objective: str, cloud_label: str, worker_label: str,
                 h: dict, hu: dict, c: dict, cu: dict) -> Path:
    h_tok, c_tok = hu["cloud_tokens"], cu["cloud_tokens"]
    saved_pct = ((c_tok - h_tok) / c_tok * 100.0) if c_tok else 0.0
    cost_row = ""
    if hu["cloud_cost_usd"] or cu["cloud_cost_usd"]:
        cost_row = f"| **Cloud cost (USD)** | ${hu['cloud_cost_usd']:.5f} | ${cu['cloud_cost_usd']:.5f} |\n"

    report = f"""# Hybrid vs. Cloud-Only Benchmark Report

- **Objective:** {objective}
- **Cloud model:** `{cloud_label}`
- **Local workers:** {worker_label}

## Side-by-Side Metrics

| Metric | Hybrid (Planner + Local) | Cloud-Only |
| :--- | :---: | :---: |
| **Wall time** | {h['wall_seconds']:.1f} s | {c['wall_seconds']:.1f} s |
| **Cloud API calls** | {hu['cloud_calls']} | {cu['cloud_calls']} |
| **Cloud input tokens** | {hu['cloud_prompt_tokens']} | {cu['cloud_prompt_tokens']} |
| **Cloud output tokens** | {hu['cloud_completion_tokens']} | {cu['cloud_completion_tokens']} |
| **Total cloud tokens** | **{h_tok}** | **{c_tok}** |
{cost_row}| **Local tokens offloaded** | {hu['local_tokens']} | 0 |
| **Tasks: local / cloud / escalated** | {h['tasks_local']} / {h['tasks_cloud']} / {h['tasks_escalated']} | 0 / {c['tasks_cloud']} / 0 |
| **Checks passed / failed** | {h['checks_passed']} / {h['checks_failed']} | {c['checks_passed']} / {c['checks_failed']} |

## Token Savings
- **Cloud tokens saved by Hybrid:** **{c_tok - h_tok} ({saved_pct:.1f}%)** *(negative means planning + escalations cost more than cloud-only on this task)*

## Output Folders (compare quality by eye)
- Hybrid: `{out_root / 'hybrid'}`
- Cloud-only: `{out_root / 'cloud_only'}`
"""
    path = out_root / "benchmark_report.md"
    path.write_text(report, encoding="utf-8")
    (out_root / "benchmark_results.json").write_text(json.dumps({
        "objective": objective, "cloud_model": cloud_label,
        "hybrid": {**h, "usage": hu}, "cloud_only": {**c, "usage": cu},
    }, indent=2), encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark Hybrid (cloud planner + local workers) vs. Cloud-Only.")
    add_common_args(p)
    p.add_argument("--output", type=Path, default=SCRIPT_DIR / "out-benchmark", help="Output root directory.")
    p.add_argument("--no-review", action="store_true", help="Skip the final cloud review on both sides.")
    args = p.parse_args()

    cfg, cloud, workers, objective = resolve_setup(args)
    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    log_file = out_root / "benchmark.log"
    input_dir, files = resolve_inputs(args, out_root)
    if input_dir is not None and not args.allow_cloud_inputs:
        raise ValueError("The cloud-only side sends your input files to the cloud. Pass --allow-cloud-inputs to accept that.")
    extra_checks = cfg.get("checks")

    outlines, outline_text = prepare_outline(args, input_dir, files, out_root)

    hybrid_usage = Usage()  # no budget caps in a benchmark: we want the true numbers
    cloud_usage = Usage()
    with keep_awake(not args.no_keep_awake):
        plan, plan_usage = create_plan(objective, cloud, hybrid_usage, log_file,
                                       cfg.get("worker_profile", DEFAULT_WORKER_PROFILE), input_dir, files, outline_text)
        (out_root / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        plan = expand_plan(plan, files)
        shared = {"input_dir": input_dir, "allow_cloud_inputs": args.allow_cloud_inputs, "chunk_chars": args.chunk_chars,
                  "outlines": outlines}

        h = run_plan(plan, out_root / "hybrid", cloud, WorkerPool(workers), hybrid_usage, log_file,
                     max_tokens=args.max_tokens, extra_checks=extra_checks, label="HYBRID", **shared)
        if not args.no_review:
            t_rev = time.time()
            h["review"] = review_bundle(plan, out_root / "hybrid", cloud, hybrid_usage, log_file, extra_checks, "HYBRID REVIEW", args.allow_cloud_inputs)
            h["wall_seconds"] += time.time() - t_rev
        h["wall_seconds"] = round(h["wall_seconds"] + plan_usage["seconds"], 1)
        log("[HYBRID] " + summary_line(hybrid_usage, h), log_file)

        # Same plan, cloud model only; planner cost is charged to both sides.
        cloud_usage.record(plan_usage, is_local=False)
        c = run_plan(plan, out_root / "cloud_only", cloud, None, cloud_usage, log_file,
                     max_tokens=args.max_tokens, extra_checks=extra_checks, label="CLOUD-ONLY", **shared)
        if not args.no_review:
            t_rev = time.time()
            c["review"] = review_bundle(plan, out_root / "cloud_only", cloud, cloud_usage, log_file, extra_checks, "CLOUD REVIEW", args.allow_cloud_inputs)
            c["wall_seconds"] += time.time() - t_rev
        c["wall_seconds"] = round(c["wall_seconds"] + plan_usage["seconds"], 1)
        log("[CLOUD-ONLY] " + summary_line(cloud_usage, c), log_file)

    worker_label = ", ".join(f"`{w.url}` x{w.concurrency}" for w in workers)
    path = write_report(out_root, objective, f"{cloud.name}:{cloud.model}", worker_label,
                        h, totals(hybrid_usage), c, totals(cloud_usage))
    log(f"Benchmark complete! Report written to: {path}", log_file)
    return 0


if __name__ == "__main__":
    sys.exit(cli(main))
