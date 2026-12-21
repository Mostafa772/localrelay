"""
Deterministic local verification for generated files (stdlib only).

Built-in checks per extension, plus pluggable command checks from config:

    "checks": {".py": [["python", "-m", "py_compile", "{file}"], ["ruff", "check", "{file}"]]}

A command whose binary is not installed is reported as *skipped* (not passed),
so a missing `node` can no longer hide a broken file silently.
"""

from __future__ import annotations

import json
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, unquote

from llm import has_repetition_loop

ID_ATTR = re.compile(r"""\bid\s*=\s*["']([^"']+)["']""")
JS_ID_REFS = [
    re.compile(r"""getElementById\(\s*["'`]([^"'`]+)["'`]\s*\)"""),
    re.compile(r"""querySelector(?:All)?\(\s*["'`]#([A-Za-z_][\w-]*)["'`]\s*\)"""),
]


def html_ids(out_dir: Path) -> set[str]:
    ids: set[str] = set()
    for hp in out_dir.rglob("*.htm*"):
        ids.update(ID_ATTR.findall(hp.read_text(encoding="utf-8", errors="ignore")))
    return ids


def run_command(cmd_template: list[str], target: Path, timeout: int = 60) -> tuple[str, str]:
    """Returns (status, message) where status is 'pass', 'fail' or 'skipped'."""
    cmd = [part.replace("{file}", str(target)) for part in cmd_template]
    if cmd and cmd[0] in {"python", "python3"}:
        cmd[0] = sys.executable
    if not cmd or shutil.which(cmd[0]) is None:
        return "skipped", f"'{cmd[0] if cmd else '?'}' not installed"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "fail", f"{cmd[0]} timed out after {timeout}s"
    if proc.returncode == 0:
        return "pass", ""
    return "fail", (proc.stderr or proc.stdout).strip()[:300]


def builtin_checks(path: Path, text: str, out_dir: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    skipped: list[str] = []
    ext = path.suffix.lower()

    if ext in {".js", ".mjs", ".cjs"}:
        status, msg = run_command(["node", "--check", "{file}"], path)
        if status == "fail":
            errors.append("JS syntax error: " + msg[:200])
        elif status == "skipped":
            skipped.append("JS syntax (" + msg + ")")
        ids = html_ids(out_dir)
        if ids:
            used: set[str] = set()
            for rx in JS_ID_REFS:
                used.update(rx.findall(text))
            missing = sorted(used - ids)
            if missing:
                errors.append(f"JS references IDs missing in HTML: {missing}")
    elif ext == ".py":
        status, msg = run_command([sys.executable, "-m", "py_compile", "{file}"], path)
        if status == "fail":
            errors.append("Python syntax error: " + msg[:200])
    elif ext in {".html", ".htm"}:
        low = text.lower()
        if "<html" not in low or "</html>" not in low:
            errors.append("HTML missing <html> or closing </html> tag")
    elif ext == ".css":
        no_comments = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        if no_comments.count("{") != no_comments.count("}"):
            errors.append("CSS has unbalanced braces")
    elif ext == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON: {exc}")
    return errors, skipped


def _norm(s: str) -> str:
    """Compare snippets ignoring whitespace and quote style (small models vary both)."""
    return re.sub(r"\s+", "", s).replace("'", '"').replace("`", '"')


ID_SNIPPET = re.compile(r"""^\s*id\s*=\s*["']([^"']+)["']\s*$""")


def _snippet_present(snippet: str, flat_text: str, is_html: bool) -> bool:
    """Literal match, except an HTML id="x" asked of a non-HTML file also accepts a JS/CSS reference to x."""
    if _norm(snippet) in flat_text:
        return True
    m = ID_SNIPPET.match(snippet)
    if m and not is_html:
        ident = m.group(1)
        return f'"{ident}"' in flat_text or f"#{ident}" in flat_text
    return False


MD_LINK = re.compile(r"(?<!!)\[([^\]\n]+)\]\(([^)\s]+)\)")


def fix_links(text: str, own_path: str, outputs: set[str]) -> str:
    """Repair relative Markdown links between generated files.

    A link that is wrong from this file but names a real output is rewritten.
    A link to a file that is not part of the output becomes plain text.
    """
    folder = posixpath.dirname(own_path)

    def repair(m: re.Match) -> str:
        label, link = m.groups()
        target, _, anchor = unquote(link).partition("#")
        if not target or re.match(r"[a-z][a-z0-9+.-]*:|/", target, re.I):
            return m.group(0)
        if posixpath.normpath(posixpath.join(folder, target)) in outputs:
            return m.group(0)
        wanted = posixpath.normpath(target)
        hits = [o for o in outputs if o == wanted] or [
            o for o in outputs if posixpath.basename(o) == posixpath.basename(wanted)]
        if len(hits) != 1:
            return label
        fixed = quote(posixpath.relpath(hits[0], folder or "."))
        return f"[{label}]({fixed}{'#' + anchor if anchor else ''})"

    # Leave fenced code blocks alone
    return "".join(part if part.startswith("```") else MD_LINK.sub(repair, part)
                   for part in re.split(r"(```.*?(?:```|\Z))", text, flags=re.S))


def verify_file(
    path: Path,
    out_dir: Path,
    extra_checks: dict | None = None,
    must_contain: list[str] | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Verify one generated file. Returns (ok, errors, skipped_checks)."""
    if not path.exists():
        return False, ["File missing"], []
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return False, ["Empty file"], []

    errors: list[str] = []
    if has_repetition_loop(text):
        errors.append("Repetition loop detected")
    errs, skipped = builtin_checks(path, text, out_dir)
    errors += errs

    if must_contain:
        flat = _norm(text)
        is_html = path.suffix.lower() in {".html", ".htm"}
        missing = [m for m in must_contain if not _snippet_present(m, flat, is_html)]
        if missing:
            errors.append("Missing required code: " + "; ".join(missing))

    for cmd in (extra_checks or {}).get(path.suffix.lower(), []):
        status, msg = run_command(cmd, path)
        if status == "fail":
            errors.append(f"{cmd[0]}: {msg}")
        elif status == "skipped":
            skipped.append(f"{cmd[0]} ({msg})")
    return not errors, errors, skipped
