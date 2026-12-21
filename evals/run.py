"""
Run the same varied set of jobs through localrelay and score the results.

Each job is done twice: by relay.py, and by one plain prompt to the cloud
model ("direct"), which is what you would do without localrelay.

    python evals/run.py --output out-evals
    python evals/run.py --output out-evals --run-generated-tests

Finished jobs are skipped when you run it again with the same --output.
The sample files are invented, so the direct prompt may include them.
relay.py itself keeps them local, as usual.

--run-generated-tests executes the unit tests that the models wrote, on this
computer. Read them first if that worries you; without it those checks show
as skipped.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from llm import Endpoint, Usage, keep_awake, strip_code_fences  # noqa: E402
from relay import FILE_BLOCK, RESERVED_OUTPUTS, add_common_args, cli, resolve_setup, validate_plan  # noqa: E402
from sources import list_inputs  # noqa: E402

OWN_FILES = {*RESERVED_OUTPUTS, "answer.txt"}


# --- Scoring ---------------------------------------------------------------

def output_files(folder: Path) -> dict[str, str]:
    if not folder.is_dir():
        return {}
    return {
        p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8", errors="ignore")
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.relative_to(folder).as_posix().lower() not in OWN_FILES
    }


def run_tests(test_code: str, module: Path, module_code: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / module.name).write_text(module_code, encoding="utf-8")
        (Path(tmp) / "test_generated.py").write_text(test_code, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-m", "unittest", "test_generated"], cwd=tmp,
                                  capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False
        ran = re.search(r"Ran (\d+) test", proc.stderr)
        return proc.returncode == 0 and bool(ran) and int(ran.group(1)) > 0


def check(spec: dict, files: dict[str, str], run_generated: bool) -> bool | None:
    """True, False, or None when the check was skipped."""
    hits = {f: t for f, t in files.items() if fnmatch.fnmatchcase(f.lower(), spec["files"].lower())}
    if not hits:
        return False
    kind, text = spec["type"], "\n".join(hits.values())
    found = lambda pattern: re.search(pattern, text, re.I | re.M) is not None  # noqa: E731
    if kind == "exists":
        return True
    if kind == "contains":
        return found(spec["pattern"])
    if kind == "contains_all":
        return all(found(p) for p in spec["patterns"])
    if kind == "absent":
        return not found(spec["pattern"])
    if kind == "words":
        return spec["min"] <= len(re.findall(r"\b[\w'’-]+\b", text)) <= spec["max"]
    if kind in {"tests_pass", "tests_catch"}:
        if not run_generated:
            return None
        module = HERE / spec["module"]
        good = module.read_text(encoding="utf-8")
        test_code = next(iter(hits.values()))
        if not run_tests(test_code, module, good):
            return False  # failing tests "catch" everything, so they must pass on the correct code first
        if kind == "tests_pass":
            return True
        for old, new in spec["bugs"]:
            if old not in good:
                raise ValueError(f"planted bug does not match {module.name}: {old}")
        return all(not run_tests(test_code, module, good.replace(old, new)) for old, new in spec["bugs"])
    raise ValueError(f"unknown check type {kind}")


def score(job: dict, folder: Path, run_generated: bool) -> dict[str, bool | None]:
    files = output_files(folder)
    return {spec["name"]: check(spec, files, run_generated) for spec in job["checks"]}


# --- The two ways of doing a job -------------------------------------------

def run_relay(job: dict, folder: Path, extra: list[str]) -> dict:
    cmd = [sys.executable, str(ROOT / "relay.py"), "--objective", job["objective"], "--output", str(folder), "--resume", *extra]
    if job.get("input"):
        cmd += ["--input", str(HERE / job["input"])]
    t0 = time.time()
    code = subprocess.run(cmd, cwd=ROOT).returncode
    results = folder / "relay_results.json"
    if code not in {0, 2} or not results.exists():
        raise RuntimeError(f"relay.py stopped with exit code {code}")
    data = json.loads(results.read_text(encoding="utf-8"))
    return {"usage": data["usage"], "seconds": round(time.time() - t0, 1)}


def run_direct(job: dict, folder: Path, cloud: Endpoint) -> dict:
    prompt = job["objective"]
    if job.get("input"):
        source = HERE / job["input"]
        prompt += "\n\nFiles:\n" + "\n\n".join(
            f"=== FILE: {f} ===\n{(source / f).read_text(encoding='utf-8').rstrip()}\n=== END FILE ===" for f in list_inputs(source))
    prompt += ("\n\nReturn every output file in exactly this format, and nothing else:\n"
               "=== FILE: path ===\n<full file content>\n=== END FILE ===")
    usage = Usage()
    t0 = time.time()
    answer, _ = usage.call(cloud, "You complete the user's job in one go.", prompt, max_tokens=16000,
                           temperature=0.2, reasoning_effort="low")
    seconds = round(time.time() - t0, 1)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answer.txt").write_text(answer, encoding="utf-8")
    for name, text in FILE_BLOCK.findall(answer):
        task = {"output_file": name.strip()}
        try:
            validate_plan({"tasks": [task]})  # same path safety rules as relay
        except ValueError as exc:
            print(f"  skipped a file: {exc}", flush=True)
            continue
        path = folder / task["output_file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(strip_code_fences(text) + "\n", encoding="utf-8")
    return {"usage": usage.data, "seconds": seconds}


# --- Report ----------------------------------------------------------------

def tally(checks: dict) -> str:
    done = [v for v in checks.values() if v is not None]
    skipped = len(checks) - len(done)
    return f"{sum(done)}/{len(done)}" + (f" ({skipped} skipped)" if skipped else "")


def write_report(out: Path, jobs: list[dict], results: dict, version: str, model: str) -> Path:
    lines = [
        "# localrelay job set", "", f"- Version: `{version}`", f"- Cloud model: `{model}`",
        "- Direct: one plain prompt to the same cloud model, with any input files included", "",
        "| Job | Way | Checks | Cloud tokens | Cloud cost | Local tokens | Time |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: |",
    ]
    totals: dict[str, list] = {}
    for job in jobs:
        for way, r in results.get(job["id"], {}).items():
            if "error" in r:
                lines.append(f"| {job['title']} | {way} | failed: {r['error'][:80]} | | | | |")
                continue
            u = r["usage"]
            cloud = u["cloud_prompt_tokens"] + u["cloud_completion_tokens"]
            local = u["local_prompt_tokens"] + u["local_completion_tokens"]
            lines.append(f"| {job['title']} | {way} | {tally(r['checks'])} | {cloud:,} | ${u['cloud_cost_usd']:.5f} "
                         f"| {local:,} | {r['seconds'] / 60:.1f} min |")
            totals.setdefault(job["id"], []).append((way, cloud, local, u["cloud_cost_usd"], r["seconds"]))
    both = [rows for rows in totals.values() if len(rows) == 2]
    for i in range(2 if both else 0):
        cloud, local, cost, secs = (sum(rows[i][k] for rows in both) for k in range(1, 5))
        lines.append(f"| **Total of {len(both)} jobs** | {both[0][i][0]} | | {cloud:,} | ${cost:.5f} | {local:,} | {secs / 60:.1f} min |")
    lines += ["", "The checks only catch clear misses. Judge the quality by reading the results.", ""]
    for job in jobs:
        lines += [f"## {job['title']}", "", f"Look for: {job['look_for']}", ""]
        for way, r in results.get(job["id"], {}).items():
            lines.append(f"- **{way}**: `{out / job['id'] / way}`")
            for name, ok in r.get("checks", {}).items():
                lines.append(f"  - {'skipped' if ok is None else 'pass' if ok else 'FAIL'}: {name}")
        lines.append("")
    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Other options, such as --cloud-model or --local-api, are passed to relay.py.")
    p.add_argument("--output", type=Path, default=ROOT / "out-evals")
    p.add_argument("--only", nargs="+", metavar="JOB", help="Run only these job ids.")
    p.add_argument("--no-direct", action="store_true", help="Skip the single cloud prompt.")
    p.add_argument("--run-generated-tests", action="store_true", help="Execute the unit tests that the models wrote.")
    args, extra = p.parse_known_args()

    jobs = json.loads((HERE / "jobs.json").read_text(encoding="utf-8"))
    unknown = set(args.only or []) - {j["id"] for j in jobs}
    if unknown:
        raise ValueError(f"unknown job: {', '.join(sorted(unknown))}. Choose from: {', '.join(j['id'] for j in jobs)}")

    common = argparse.ArgumentParser()
    add_common_args(common)
    known, rest = common.parse_known_args(["--objective", "job set", *extra])
    if known.input or known.allow_cloud_inputs or not set(rest) <= {"--no-review", "--no-escalate"}:
        raise ValueError(f"these options cannot be used here: {' '.join(rest) or '--input / --allow-cloud-inputs'}")
    _, cloud, _, _ = resolve_setup(known)
    if not any(a.startswith("--max-cloud-usd") for a in extra):
        extra += ["--max-cloud-usd", "0.05"]

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    git = shutil.which("git")
    version = subprocess.run([git, "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() if git else ""
    store = out / "results.json"
    saved = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    stamp = {"version": version, "options": extra}
    if saved and saved["stamp"] != stamp:
        raise ValueError(f"{out} holds results from another version or other options. Use a new --output so that runs stay comparable.")
    results = saved.get("results", {})

    with keep_awake(not known.no_keep_awake):
        for job in jobs:
            done = results.setdefault(job["id"], {})
            wanted = not args.only or job["id"] in args.only
            for way in ("relay", "direct"):
                folder = out / job["id"] / way
                if wanted and (way not in done or "error" in done[way]) and not (way == "direct" and args.no_direct):
                    print(f"\n=== {job['title']}: {way} ===", flush=True)
                    try:
                        done[way] = run_relay(job, folder, extra) if way == "relay" else run_direct(job, folder, cloud)
                    except Exception as exc:  # one failed job must not lose the others
                        print(f"  {exc}", flush=True)
                        done[way] = {"error": str(exc)}
                if way in done and "error" not in done[way]:
                    done[way]["checks"] = score(job, folder, args.run_generated_tests)
                    store.write_text(json.dumps({"stamp": stamp, "results": results}, indent=2), encoding="utf-8")

    path = write_report(out, jobs, results, version, f"{cloud.name}:{cloud.model}")
    print("\n" + path.read_text(encoding="utf-8").split("\nThe checks only")[0])
    print(f"\nFull report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(cli(main))
