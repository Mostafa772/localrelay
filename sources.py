"""
Input-folder support (stdlib only): list a folder for the planner, expand
"do this for every matching file" tasks, and split long text into chunks.

The input folder is only ever read. Results always go to the output folder.
"""

from __future__ import annotations

import copy
import fnmatch
import os
from collections import Counter
from pathlib import Path, PurePosixPath

IGNORE_DIRS = {"node_modules", "__pycache__", "dist", "build", "venv", "target", "vendor"}
SECRET_PATTERNS = ["*.env", "*.key", "*.pem", "*.pfx", "*.p12", "id_rsa*", "id_ed25519*", "*credentials*", "*secret*"]
MAX_FILE_BYTES = 1_000_000
MANIFEST_MAX_FILES = 200


def is_text_file(path: Path) -> bool:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return False
        with path.open("rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    return bool(head.strip()) and b"\0" not in head


def list_inputs(input_dir: Path, exclude: Path | None = None) -> list[str]:
    """Relative POSIX paths of usable text files. Hidden, generated, secret-looking and linked files are left out."""
    found: list[str] = []
    for root, dirs, names in os.walk(input_dir):
        base = Path(root)
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and d.lower() not in IGNORE_DIRS and not (base / d).is_symlink()
            and (exclude is None or (base / d).resolve() != exclude)
        )
        for name in sorted(names):
            path = base / name
            if name.startswith(".") or path.is_symlink():
                continue
            if any(fnmatch.fnmatch(name.lower(), pat) for pat in SECRET_PATTERNS):
                continue
            if is_text_file(path):
                found.append(path.relative_to(input_dir).as_posix())
    return found


def describe_inputs(input_dir: Path, files: list[str]) -> str:
    """File names and sizes for the planner. Never includes file contents."""
    kinds = Counter(PurePosixPath(f).suffix.lower() or "(no extension)" for f in files)
    lines = [f"{len(files)} text files. By type: " + ", ".join(f"{k} x{v}" for k, v in kinds.most_common(15))]
    lines += [f"- {f} ({(input_dir / f).stat().st_size} bytes)" for f in files[:MANIFEST_MAX_FILES]]
    if len(files) > MANIFEST_MAX_FILES:
        lines.append(f"... and {len(files) - MANIFEST_MAX_FILES} more")
    return "\n".join(lines)


def matches(rel: str, pattern: str) -> bool:
    rel, pattern = rel.lower(), pattern.replace("\\", "/").lower().removeprefix("./")
    return fnmatch.fnmatchcase(rel, pattern) or (
        pattern.startswith("**/") and fnmatch.fnmatchcase(rel, pattern[3:]))


def fill_output(template: str, rel: str) -> str:
    p = PurePosixPath(rel)
    return (template.replace("{path}", rel).replace("{stem}", p.with_suffix("").as_posix())
            .replace("{name}", p.name))


def expand_plan(plan: dict, files: list[str]) -> dict:
    """Turn each for_each task into one task per matching input file; dependants wait for all of them."""
    known = set(files)
    expanded: list[dict] = []
    groups: dict[str, list[str]] = {}
    for task in plan["tasks"]:
        missing = [f for f in task["inputs"] if f not in known]
        if missing:
            raise ValueError(f"Task '{task['id']}' uses input files that do not exist: {missing}")
        if not task["for_each"]:
            expanded.append(copy.deepcopy(task))
            continue
        hits = [f for f in files if any(matches(f, g) for g in task["for_each"])]
        if not hits:
            raise ValueError(f"Task '{task['id']}': no input file matches {task['for_each']}")
        outputs = [fill_output(task["output_file"], f) for f in hits]
        if len({o.lower() for o in outputs}) < len(outputs):  # e.g. a/x.md and b/x.md with "{name}"
            outputs = [f"{task['id']}/{f}.md" for f in hits]
        groups[task["id"]] = []
        for rel, out in zip(hits, outputs):
            t = copy.deepcopy(task)
            t.update(id=f"{task['id']}:{rel}", source=rel, output_file=out, title=f"{task['title']}: {rel}", for_each=[])
            groups[task["id"]].append(t["id"])
            expanded.append(t)
    for t in expanded:
        t["depends_on"] = [d for dep in t["depends_on"] for d in groups.get(dep, [dep])]
    outs = [t["output_file"].lower() for t in expanded]
    dupes = sorted({o for o in outs if outs.count(o) > 1})
    if dupes:
        raise ValueError(f"Several tasks write the same file: {dupes[:5]}")
    return {**plan, "tasks": expanded}


def mark_private(tasks: list[dict]) -> None:
    """A task is private if it reads input files, or depends on a task that does."""
    by_id = {t["id"]: t for t in tasks}
    for t in tasks:
        t["private"] = bool(t.get("source") or t["inputs"])
    changed = True
    while changed:
        changed = False
        for t in tasks:
            if not t["private"] and any(by_id[d]["private"] for d in t["depends_on"] if d in by_id):
                t["private"] = changed = True


def chunk_text(text: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > max_chars:  # very long single line
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        if len(current) + len(line) > max_chars and current:
            chunks.append(current)
            current = ""
        current += line
    if current.strip():
        chunks.append(current)
    return chunks


def batch_texts(texts: list[str], max_chars: int) -> list[str]:
    """Pack texts into as few batches as possible, splitting any that are too long."""
    batches: list[str] = []
    current = ""
    for piece in (c for t in texts for c in chunk_text(t, max_chars)):
        if current and len(current) + len(piece) + 2 > max_chars:
            batches.append(current)
            current = ""
        current += ("\n\n" if current else "") + piece
    if current:
        batches.append(current)
    return batches
