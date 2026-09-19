#!/usr/bin/env python3
"""Small C/C++ lexical normalizer for repository boundary gates.

This is intentionally not a C++ parser. It implements only the translation
steps the gates need: backslash-newline splicing, comment removal, include
directive extraction, and token-spacing-tolerant vocabulary checks.
"""

from __future__ import annotations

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


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("includes", "core"):
        print(f"usage: {sys.argv[0]} includes|core FILE...", file=sys.stderr)
        return 2
    mode = sys.argv[1]
    for name in sys.argv[2:]:
        path = Path(name)
        source = normalize_source(path.read_text(encoding="utf-8"))
        if mode == "includes":
            emit_includes(path, source)
        else:
            emit_core_violations(path, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
