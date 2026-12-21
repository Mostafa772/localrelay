"""
Code outlines (stdlib only): the names of classes, functions and methods in
each file. No bodies, comments, strings or default values, so a planner can
see how a program is structured without seeing its code.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path, PurePosixPath

_JS = [
    r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(class|interface|enum)\s+([A-Za-z_$][\w$]*)",
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function)\s*\*?\s*([A-Za-z_$][\w$]*)",
    r"^\s*(?:export\s+)?(const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\b|\([^)\n]*\)\s*(?::[^=\n]+)?=>|[\w$]+\s*=>)",
]
_C_LIKE = [r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|sealed|partial|data|open)\s+)*"
           r"(class|interface|enum|struct|record|trait|object)\s+([A-Za-z_]\w*)"]
_METHOD = (r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|override|virtual|async|synchronized)\s+)+"
           r"[\w<>\[\],.? ]+?\s()([A-Za-z_]\w*)\s*\(")
PATTERNS: dict[str, list[str]] = {
    **dict.fromkeys([".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue", ".svelte"], _JS),
    **dict.fromkeys([".java", ".cs"], _C_LIKE + [_METHOD]),
    ".kt": _C_LIKE + [r"^\s*(?:\w+\s+)*?(fun)\s+(?:[\w<>.]+\.)?([A-Za-z_]\w*)"],
    ".swift": _C_LIKE + [r"^\s*(?:\w+\s+)*?(func)\s+([A-Za-z_]\w*)"],
    ".go": [r"^(func)\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)", r"^(type)\s+([A-Za-z_]\w*)"],
    ".rs": [r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait|mod)\s+([A-Za-z_]\w*)"],
    ".rb": [r"^\s*(class|module|def)\s+([\w.:?!]+)"],
    ".php": _C_LIKE + [r"^\s*(?:\w+\s+)*?(function)\s+([A-Za-z_]\w*)"],
    ".dart": _C_LIKE,
    ".ps1": [r"^\s*(function)\s+([\w-]+)"],
    ".sh": [r"^\s*()([A-Za-z_][\w-]*)\s*\(\)\s*\{"],
    ".py": [r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)"],  # used only when the file does not parse
}
MAX_SYMBOLS = 60


def _python_symbols(text: str) -> list[str]:
    out: list[str] = []

    def visit(body: list, indent: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                out.append(f"{indent}class {node.name}")
                visit(node.body, indent + "  ")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = node.args
                names = [x.arg for x in a.posonlyargs + a.args]
                names += ["*" + a.vararg.arg] if a.vararg else []
                names += [x.arg for x in a.kwonlyargs]
                names += ["**" + a.kwarg.arg] if a.kwarg else []
                out.append(f"{indent}def {node.name}({', '.join(names)})")

    visit(ast.parse(text).body, "")
    return out


def symbols(rel: str, text: str) -> list[str]:
    """Outline lines for one file, or [] if it is not a supported code file."""
    ext = PurePosixPath(rel).suffix.lower()
    if ext == ".py":
        try:
            return _python_symbols(text)
        except (SyntaxError, ValueError, RecursionError):
            pass
    out: list[str] = []
    rules = [re.compile(p) for p in PATTERNS.get(ext, [])]
    for line in text.splitlines() if rules else []:
        if len(line) > 500:  # minified
            continue
        for rx in rules:
            m = rx.match(line)
            if m:
                pad = "  " if line[:1].isspace() else ""
                out.append(f"{pad}{m.group(1)} {m.group(2)}" if m.group(1) else f"{pad}{m.group(2)}()")
                break
    return out


def top_level_names(syms: list[str]) -> list[str]:
    """Public top-level names, e.g. ["Store", "load"] from ["class Store", "  def x(self)", "def load(path)"]."""
    names = []
    for s in syms:
        if not s.startswith(" "):
            name = s.split("(")[0].split()[-1]
            if not name.startswith("_") and name not in names:
                names.append(name)
    return names


def missing_names(names: list[str], text: str) -> list[str]:
    return [n for n in names if not re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text)]


def build_outlines(input_dir: Path, files: list[str]) -> dict[str, list[str]]:
    found = {}
    for rel in files:
        if PurePosixPath(rel).suffix.lower() in PATTERNS:
            syms = symbols(rel, (input_dir / rel).read_text(encoding="utf-8-sig", errors="ignore"))
            if syms:
                found[rel] = syms
    return found


def render(outlines: dict[str, list[str]], max_chars: int) -> str:
    """Outline text up to max_chars. Files that do not fit are counted, not silently dropped."""
    blocks: list[str] = []
    size = left_out = 0
    for rel, syms in outlines.items():
        more = [f"  ... +{len(syms) - MAX_SYMBOLS} more"] if len(syms) > MAX_SYMBOLS else []
        block = "\n".join([rel] + ["  " + s for s in syms[:MAX_SYMBOLS]] + more)
        if size + len(block) > max_chars:
            left_out += 1
            continue
        blocks.append(block)
        size += len(block) + 1
    if left_out:
        blocks.append(f"({left_out} more code files not outlined here)")
    return "\n".join(blocks)


def related(outlines: dict[str, list[str]], own: list[str], text: str, max_chars: int = 1500) -> str:
    """Outlines of the other files that this text mentions by module name."""
    words = set(re.findall(r"[\w-]+", text))
    hits = {r: s for r, s in outlines.items() if r not in own and PurePosixPath(r).stem in words}
    return render(hits, max_chars) if hits else ""
