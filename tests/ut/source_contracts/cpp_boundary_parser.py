#!/usr/bin/env python3
"""Small C/C++ lexical normalizer for repository boundary gates.

This is intentionally not a C++ parser. It implements only the translation
steps the gates need: backslash-newline splicing, comment removal, include
directive extraction, and token-spacing-tolerant vocabulary checks.

It also holds a small Python `ast`-based checker (mode "pyboundary") for the
project-layout Phase 6 SDK boundary: python/tapid/ (the TAPID Python SDK) must
not import or name model code (models.*) or test-owned code (pipeline_cases.*,
tests.*), the same way core C++ must not name model code.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


def normalize_source(source: str) -> str:
    source = re.sub(r"\\\r?\n", "", source)
    out: list[str] = []
    i = 0
    state = "normal"
    quote = ""
    while i < len(source):
        ch = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if state == "normal":
            if ch == "/" and nxt == "/":
                out.extend((" ", " "))
                i += 2
                state = "line-comment"
                continue
            if ch == "/" and nxt == "*":
                out.extend((" ", " "))
                i += 2
                state = "block-comment"
                continue
            if ch in ('"', "'"):
                quote = ch
                state = "literal"
            out.append(ch)
            i += 1
            continue
        if state == "line-comment":
            if ch == "\n":
                out.append(ch)
                state = "normal"
            else:
                out.append(" ")
            i += 1
            continue
        if state == "block-comment":
            if ch == "*" and nxt == "/":
                out.extend((" ", " "))
                i += 2
                state = "normal"
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        # String and character literals are preserved for include extraction.
        out.append(ch)
        i += 1
        if ch == "\\" and i < len(source):
            out.append(source[i])
            i += 1
        elif ch == quote:
            state = "normal"
    return "".join(out)


def mask_literals(source: str) -> str:
    out: list[str] = []
    i = 0
    quote = ""
    while i < len(source):
        ch = source[i]
        if not quote:
            if ch in ('"', "'"):
                quote = ch
                out.append(" ")
            else:
                out.append(ch)
            i += 1
            continue
        out.append("\n" if ch == "\n" else " ")
        i += 1
        if ch == "\\" and i < len(source):
            out.append("\n" if source[i] == "\n" else " ")
            i += 1
        elif ch == quote:
            quote = ""
    return "".join(out)


INCLUDE_RE = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]*(?:<([^>\n]+)>|"([^"\n]+)")', re.MULTILINE
)


def line_number(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def emit_includes(path: Path, source: str) -> None:
    for match in INCLUDE_RE.finditer(source):
        if match.group(1) is not None:
            kind, include = "angle", match.group(1)
        else:
            kind, include = "quote", match.group(2)
        print(f"{path}\t{line_number(source, match.start())}\t{kind}\t{include}")


CORE_PATTERNS = (
    re.compile(r"\bcommon_op\s*::\s*[A-Za-z_]"),
    re.compile(r"\bcommon_role\s*::\s*[A-Za-z_]"),
    re.compile(r"\bqwen27b\s*::\s*[A-Za-z_]"),
    re.compile(r"\bFuncType\s*::\s*[A-Z]"),
    re.compile(r"\bmodel_config\b"),
)
WEIGHT_ROLE_RE = re.compile(r"\bWeightRole\s*::\s*([A-Za-z_]\w*)")


def emit_core_violations(path: Path, source: str) -> None:
    for match in INCLUDE_RE.finditer(source):
        include = match.group(1) or match.group(2)
        if include.startswith(("models/", "kernels/")):
            print(f"{path}:{line_number(source, match.start())}: forbidden include {include}")

    tokens = mask_literals(source)
    matches: list[tuple[int, str]] = []
    for pattern in CORE_PATTERNS:
        matches.extend((m.start(), m.group(0)) for m in pattern.finditer(tokens))
    for match in WEIGHT_ROLE_RE.finditer(tokens):
        if match.group(1) != "Invalid":
            matches.append((match.start(), match.group(0)))
    for offset, token in sorted(matches):
        print(f"{path}:{line_number(tokens, offset)}: forbidden vocabulary {token}")


PY_FORBIDDEN_ROOTS = ("models", "pipeline_cases", "tests")


def _module_root(dotted: str) -> str:
    return dotted.split(".", 1)[0]


def _is_import_module_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "import_module"
    if isinstance(func, ast.Attribute):
        return (
            func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and func.value.id == "importlib"
        )
    return False


def emit_python_sdk_violations(path: Path, source: str) -> None:
    """Flag `import`/`from import`/`importlib.import_module(...)` of a
    forbidden root package (models, pipeline_cases, tests), anywhere in the
    file -- including nested inside a function, which a grep-based check
    would have to special-case indentation to find.
    """
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        print(f"{path}: syntax error while checking python SDK boundary: {exc}")
        return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _module_root(alias.name)
                if root in PY_FORBIDDEN_ROOTS:
                    print(f"{path}:{node.lineno}: forbidden import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            # node.level > 0 is a relative import (`from . import x`); those
            # cannot name models/pipeline_cases/tests from python/tapid/ at
            # all, so only absolute (level == 0) imports are in scope.
            if node.level == 0 and node.module is not None:
                root = _module_root(node.module)
                if root in PY_FORBIDDEN_ROOTS:
                    print(f"{path}:{node.lineno}: forbidden import from {node.module!r}")
        elif isinstance(node, ast.Call) and _is_import_module_call(node):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(
                node.args[0].value, str
            ):
                root = _module_root(node.args[0].value)
                if root in PY_FORBIDDEN_ROOTS:
                    print(
                        f"{path}:{node.lineno}: forbidden "
                        f"importlib.import_module({node.args[0].value!r})"
                    )


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("includes", "core", "pyboundary"):
        print(f"usage: {sys.argv[0]} includes|core|pyboundary FILE...", file=sys.stderr)
        return 2
    mode = sys.argv[1]
    for name in sys.argv[2:]:
        path = Path(name)
        if mode == "pyboundary":
            emit_python_sdk_violations(path, path.read_text(encoding="utf-8"))
            continue
        source = normalize_source(path.read_text(encoding="utf-8"))
        if mode == "includes":
            emit_includes(path, source)
        else:
            emit_core_violations(path, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
