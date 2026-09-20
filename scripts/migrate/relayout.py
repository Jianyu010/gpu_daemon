#!/usr/bin/env python3
"""Mapping-driven repo relayout tool: moves files with `git mv` and rewrites
every `#include` and path literal that pointed at them, so a mechanical
"move ~150 files into a new tree" migration stays deterministic and safe to
replay on other branches.

Usage
-----
    python3 scripts/migrate/relayout.py MAP.tsv [--apply]
        [--include-roots include,.] [--repo <path>]

Default is a dry run: the plan (moves, include rewrites, path-literal
rewrites, warnings) is printed and nothing is touched. Pass `--apply` to
actually perform the moves and edits. Exit code is 0 on success and nonzero
if validation fails, a post-move include no longer resolves, or the plan
could not be computed.

MAP.tsv format
--------------
Lines are `old<TAB>new`. Blank lines and lines starting with `#` are
ignored. An entry whose `old` ends with `/` is a *directory* mapping: every
file tracked by git under `old/` moves to the same relative path under
`new/` (which must also end with `/`). An entry whose `old` does not end
with `/` is a *file* mapping. When a file also falls under a directory
mapping, the file entry wins (more specific overrides less specific),
regardless of line order.

Include resolution (emulates nvcc)
-----------------------------------
For `#include "X"`, nvcc looks first in the including file's own directory,
then in each `-I` root in the order given on the command line. For
`#include <X>`, only the `-I` roots are searched (never the includer's own
directory). A raw include string that does not resolve to a file tracked by
git is treated as a system/external header and left untouched.

Every include is resolved twice: once against the pre-move tree (to find
out which tracked file it names), and — if either the includer or the
target moved — again against the post-move tree, to compute the string that
should replace it. The replacement prefers, in order:

  1. the original string unchanged, if it still resolves to the same file
     from the includer's new location;
  2. same-directory basename, if includer and target land in the same new
     directory;
  3. the path relative to the first include root (in root order) that
     contains the target's new path;
  4. the path relative to the repo root (root `.`).

Whichever string is chosen, it is verified by resolving it again (with the
same search order) and checking the result is exactly the intended file —
so a rewrite is never emitted that would silently resolve to the wrong
header because an earlier search location shadows it.

Path-literal rewriting
-----------------------
In Makefiles, shell/python scripts, Dockerfiles and selected Markdown docs,
literal occurrences of a moved path are replaced with its new path (longest
match first, longest entries applied before shorter ones), only when the
match sits at a path boundary (not embedded in a longer identifier). This is
a textual pass, independent of the include resolver.
"""

from __future__ import annotations

import argparse
import dataclasses
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

INCLUDE_EXTS: Set[str] = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".c", ".inl"}

# Files/patterns eligible for path-literal rewriting.
LITERAL_EXACT_NAMES: Set[str] = {"Makefile", "Dockerfile", "README.md", "scripts/README.md"}
LITERAL_SUFFIXES: Tuple[str, ...] = (".mk", ".sh", ".py")
LITERAL_MD_DIRS: Tuple[str, ...] = ("scripts/", "tests/", "models/", "tools/")

_INCLUDE_LINE_RE = re.compile(
    r'^(?P<prefix>\s*#\s*include\s*)(?P<delim>"(?P<qpath>[^"]*)"|<(?P<apath>[^>]*)>)(?P<rest>.*)$'
)


# --------------------------------------------------------------------------
# Small data types
# --------------------------------------------------------------------------


@dataclasses.dataclass
class MapEntry:
    old: str
    new: str
    is_dir: bool
    line_no: int


@dataclasses.dataclass
class IncludeRewrite:
    file: str          # file's NEW path (where the edit lands)
    line_no: int
    old_text: str       # full original include line (delimited path only, not whole line)
    new_text: str
    is_quote: bool


@dataclasses.dataclass
class LiteralRewrite:
    file: str          # file's NEW path (where the edit lands)
    line_no: int
    old_text: str       # the matched old-path fragment
    new_text: str       # what it was replaced with


@dataclasses.dataclass
class Plan:
    move_map: Dict[str, str] = dataclasses.field(default_factory=dict)
    include_rewrites: List[IncludeRewrite] = dataclasses.field(default_factory=list)
    literal_rewrites: List[LiteralRewrite] = dataclasses.field(default_factory=list)
    warnings: List[str] = dataclasses.field(default_factory=list)
    errors: List[str] = dataclasses.field(default_factory=list)
    # includer_old_path -> list of (raw, is_quote, target_old_path, line_no)
    _pre_includes: Dict[str, List[Tuple[str, bool, str, int]]] = dataclasses.field(
        default_factory=dict, repr=False
    )
    # old_path -> full new text, for files whose path-literal content changed.
    _literal_content: Dict[str, str] = dataclasses.field(default_factory=dict, repr=False)


class RelayoutError(Exception):
    """Raised for hard failures that should abort before any mutation."""


# --------------------------------------------------------------------------
# git helpers
# --------------------------------------------------------------------------


def run_git(repo: str, args: Sequence[str]) -> str:
    result = subprocess.run(
        ["git", "-C", repo, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RelayoutError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def git_toplevel(start: str = ".") -> str:
    result = subprocess.run(
        ["git", "-C", start, "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RelayoutError(f"not a git repository: {result.stderr.strip()}")
    return result.stdout.strip()


def list_tracked_files(repo: str) -> Set[str]:
    out = run_git(repo, ["ls-files"])
    return {line for line in out.splitlines() if line}


def git_mv(repo: str, old: str, new: str) -> None:
    (Path(repo) / new).parent.mkdir(parents=True, exist_ok=True)
    run_git(repo, ["mv", old, new])


# --------------------------------------------------------------------------
# MAP.tsv parsing
# --------------------------------------------------------------------------


def parse_map_file(path: str) -> Tuple[List[MapEntry], List[str]]:
    entries: List[MapEntry] = []
    errors: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\n").rstrip("\r")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                errors.append(f"{path}:{line_no}: expected 'old<TAB>new', got: {line!r}")
                continue
            old, new = parts[0].strip(), parts[1].strip()
            if not old or not new:
                errors.append(f"{path}:{line_no}: empty old/new field: {line!r}")
                continue
            old_is_dir = old.endswith("/")
            new_is_dir = new.endswith("/")
            if old_is_dir != new_is_dir:
                errors.append(
                    f"{path}:{line_no}: directory/file mismatch between old and new: {line!r}"
                )
                continue
            entries.append(MapEntry(old=old, new=new, is_dir=old_is_dir, line_no=line_no))
    return entries, errors


# --------------------------------------------------------------------------
# Building the move map
# --------------------------------------------------------------------------


def build_move_map(
    entries: List[MapEntry], tracked_files: Set[str]
) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Expand directory entries against the tracked tree, then overlay file
    entries (which always win). Returns (move_map, errors, warnings).
    """
    errors: List[str] = []
    warnings: List[str] = []
    move_map: Dict[str, str] = {}
    dir_entries = [e for e in entries if e.is_dir]
    file_entries = [e for e in entries if not e.is_dir]

    for entry in dir_entries:
        prefix = entry.old
        matched = [f for f in tracked_files if f.startswith(prefix)]
        if not matched:
            warnings.append(
                f"MAP.tsv:{entry.line_no}: directory mapping {entry.old!r} matched no tracked files"
            )
            continue
        for f in matched:
            suffix = f[len(prefix):]
            move_map[f] = entry.new + suffix

    for entry in file_entries:
        if entry.old not in tracked_files:
            errors.append(f"MAP.tsv:{entry.line_no}: old path not tracked by git: {entry.old!r}")
            continue
        move_map[entry.old] = entry.new

    return move_map, errors, warnings


def validate_move_map(move_map: Dict[str, str], tracked_files: Set[str]) -> List[str]:
    errors: List[str] = []
    dest_owners: Dict[str, List[str]] = {}
    for old, new in move_map.items():
        dest_owners.setdefault(new, []).append(old)

    moving_sources = set(move_map.keys())
    for new, owners in dest_owners.items():
        if len(owners) > 1:
            errors.append(
                f"destination claimed by {len(owners)} sources: {new!r} <- {sorted(owners)}"
            )
        if new in tracked_files and new not in moving_sources:
            errors.append(f"destination already exists and is not itself moving: {new!r}")

    # Post-move basename uniqueness for *.cu files (Makefile vpath is by basename).
    post_tracked = apply_move_to_tracked(move_map, tracked_files)
    basenames: Dict[str, List[str]] = {}
    for f in post_tracked:
        if f.endswith(".cu"):
            basenames.setdefault(posixpath.basename(f), []).append(f)
    for base, paths in basenames.items():
        if len(paths) > 1:
            errors.append(
                f"basename collision after move for {base!r}: {sorted(paths)}"
            )

    return errors


def apply_move_to_tracked(move_map: Dict[str, str], tracked_files: Set[str]) -> Set[str]:
    return {move_map.get(f, f) for f in tracked_files}


# --------------------------------------------------------------------------
# Include resolution (nvcc emulation)
# --------------------------------------------------------------------------


def normalize_path(path: str) -> str:
    return posixpath.normpath(path)


def resolve_include(
    includer_dir: str,
    raw: str,
    is_quote: bool,
    include_roots: Sequence[str],
    exists: "callable",
) -> Optional[str]:
    """Resolve one include string using nvcc's search order. `exists` is a
    predicate `str -> bool` telling whether a candidate repo-relative path is
    a real (tracked) file.
    """
    candidates: List[str] = []
    if is_quote:
        candidates.append(normalize_path(posixpath.join(includer_dir, raw)))
    for root in include_roots:
        if root == ".":
            candidates.append(normalize_path(raw))
        else:
            candidates.append(normalize_path(posixpath.join(root, raw)))
    for candidate in candidates:
        if exists(candidate):
            return candidate
    return None


def parse_includes(text: str) -> List[Tuple[int, bool, str, str]]:
    """Return list of (line_no, is_quote, raw_path, delimited_text) for every
    `#include` line. `delimited_text` is the exact `"X"`/`<X>` substring.
    """
    out: List[Tuple[int, bool, str, str]] = []
    for i, line in enumerate(text.splitlines(), start=1):
        m = _INCLUDE_LINE_RE.match(line)
        if not m:
            continue
        if m.group("qpath") is not None:
            out.append((i, True, m.group("qpath"), m.group("delim")))
        else:
            out.append((i, False, m.group("apath"), m.group("delim")))
    return out


def scan_pre_move_includes(
    repo: str,
    tracked_files: Set[str],
    include_roots: Sequence[str],
) -> Dict[str, List[Tuple[str, bool, str, int]]]:
    """For every tracked source file, resolve its includes against the
    pre-move tree. Returns includer_path -> [(raw, is_quote, target_path, line_no)]
    for includes that resolve to a tracked repo file (system headers are
    skipped).
    """

    def exists(path: str) -> bool:
        return path in tracked_files

    result: Dict[str, List[Tuple[str, bool, str, int]]] = {}
    for f in sorted(tracked_files):
        if posixpath.splitext(f)[1] not in INCLUDE_EXTS:
            continue
        full = Path(repo) / f
        try:
            text = full.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        includer_dir = posixpath.dirname(f)
        hits: List[Tuple[str, bool, str, int]] = []
        for line_no, is_quote, raw, _delim in parse_includes(text):
            target = resolve_include(includer_dir, raw, is_quote, include_roots, exists)
            if target is not None:
                hits.append((raw, is_quote, target, line_no))
        if hits:
            result[f] = hits
    return result


def choose_new_include_string(
    includer_new_dir: str,
    target_new_path: str,
    is_quote: bool,
    original_raw: str,
    include_roots: Sequence[str],
    post_exists: "callable",
) -> Optional[str]:
    """Pick the include string to use post-move. Returns None only if no
    candidate (including keeping the original) resolves correctly — callers
    treat that as an error.
    """

    def verifies(candidate: str) -> bool:
        resolved = resolve_include(includer_new_dir, candidate, is_quote, include_roots, post_exists)
        return resolved == target_new_path

    # 1. keep the original string if it still resolves correctly.
    if verifies(original_raw):
        return original_raw

    candidates: List[str] = []

    # 2. same-directory basename.
    target_dir = posixpath.dirname(target_new_path)
    if target_dir == includer_new_dir:
        candidates.append(posixpath.basename(target_new_path))

    # 3. relative to the first include root that contains it (root order),
    #    trying every containing root before falling back further.
    for root in include_roots:
        if root == ".":
            continue
        root_prefix = root.rstrip("/") + "/"
        if target_new_path.startswith(root_prefix):
            candidates.append(target_new_path[len(root_prefix):])

    # 4. repo-root relative (root ".").
    if "." in include_roots:
        candidates.append(target_new_path)

    for candidate in candidates:
        if verifies(candidate):
            return candidate
    return None


def compute_include_rewrites(
    move_map: Dict[str, str],
    pre_includes: Dict[str, List[Tuple[str, bool, str, int]]],
    post_tracked: Set[str],
    include_roots: Sequence[str],
) -> Tuple[List[IncludeRewrite], List[str]]:
    rewrites: List[IncludeRewrite] = []
    errors: List[str] = []

    def post_exists(path: str) -> bool:
        return path in post_tracked

    for includer_old, hits in pre_includes.items():
        includer_new = move_map.get(includer_old, includer_old)
        includer_new_dir = posixpath.dirname(includer_new)
        includer_moved = includer_old != includer_new
        for raw, is_quote, target_old, line_no in hits:
            target_new = move_map.get(target_old, target_old)
            target_moved = target_old != target_new
            if not includer_moved and not target_moved:
                continue  # geometry unchanged; original string still valid.
            new_raw = choose_new_include_string(
                includer_new_dir, target_new, is_quote, raw, include_roots, post_exists
            )
            if new_raw is None:
                errors.append(
                    f"cannot rewrite include of {target_old!r} (-> {target_new!r}) "
                    f"in {includer_old!r} (-> {includer_new!r}): no unambiguous string found"
                )
                continue
            if new_raw == raw:
                continue  # nothing to change on disk.
            old_delim = f'"{raw}"' if is_quote else f"<{raw}>"
            new_delim = f'"{new_raw}"' if is_quote else f"<{new_raw}>"
            rewrites.append(
                IncludeRewrite(
                    file=includer_new,
                    line_no=line_no,
                    old_text=old_delim,
                    new_text=new_delim,
                    is_quote=is_quote,
                )
            )
    return rewrites, errors


def apply_include_rewrites_to_text(text: str, rewrites: List[IncludeRewrite]) -> str:
    by_line = {r.line_no: r for r in rewrites}
    if not by_line:
        return text
    lines = text.splitlines(keepends=True)
    for line_no, rewrite in by_line.items():
        idx = line_no - 1
        if idx < 0 or idx >= len(lines):
            continue
        line = lines[idx]
        m = _INCLUDE_LINE_RE.match(line.rstrip("\n").rstrip("\r"))
        if not m:
            continue
        newline_suffix = line[len(line.rstrip("\n").rstrip("\r")):]
        lines[idx] = f"{m.group('prefix')}{rewrite.new_text}{m.group('rest')}{newline_suffix}"
    return "".join(lines)


# --------------------------------------------------------------------------
# Path-literal rewriting
# --------------------------------------------------------------------------


def is_literal_target(repo_relative_path: str) -> bool:
    if repo_relative_path.startswith("docs/"):
        return False
    # scripts/migrate/ holds this tool itself, its tests/fixtures, and the
    # historical MAP.tsv files documenting past migrations. Content there
    # must never be rewritten as a side effect of running a later migration
    # (Phase 2 corrupted test_relayout.py's embedded path-literal fixtures
    # this way) — those old-path strings are the point, not stale leftovers.
    if repo_relative_path.startswith("scripts/migrate/"):
        return False
    base = posixpath.basename(repo_relative_path)
    if repo_relative_path in LITERAL_EXACT_NAMES or base in ("Makefile", "Dockerfile"):
        return True
    if repo_relative_path.endswith(LITERAL_SUFFIXES):
        return True
    if repo_relative_path.endswith(".md"):
        if repo_relative_path == "README.md" or repo_relative_path == "scripts/README.md":
            return True
        for d in LITERAL_MD_DIRS:
            if repo_relative_path.startswith(d):
                return True
    return False


_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_.\-])"
_BOUNDARY_RIGHT_FILE = r"(?![A-Za-z0-9_])"


def build_literal_pattern(old_paths: Sequence[Tuple[str, bool]]) -> Optional[re.Pattern]:
    """`old_paths` is a list of (old_string, is_dir), longest-first."""
    if not old_paths:
        return None
    parts = []
    for old, is_dir in old_paths:
        escaped = re.escape(old)
        if is_dir:
            parts.append(escaped)
        else:
            parts.append(escaped + _BOUNDARY_RIGHT_FILE)
    pattern = _BOUNDARY_LEFT + "(?:" + "|".join(parts) + ")"
    return re.compile(pattern)


def compute_literal_rewrites(
    repo: str,
    move_map: Dict[str, str],
    file_old_to_new_self: Dict[str, str],
) -> Tuple[List[LiteralRewrite], Dict[str, str]]:
    """`file_old_to_new_self` maps every tracked file's old path to its own
    new path (identity if it did not move) — used to know where to write the
    edited content, and which files to scan. Returns (rewrites,
    old_path -> new_content) for files whose text actually changed.
    """
    old_paths = sorted(move_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    if not old_paths:
        return [], {}
    lookup = {old: new for old, new in move_map.items()}
    ordered = [(old, old.endswith("/")) for old, _ in old_paths]
    pattern = build_literal_pattern(ordered)
    if pattern is None:
        return [], {}

    rewrites: List[LiteralRewrite] = []
    new_content: Dict[str, str] = {}
    for old_path, new_self_path in file_old_to_new_self.items():
        if not is_literal_target(old_path):
            continue
        full = Path(repo) / old_path
        try:
            text = full.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue

        file_hits: List[Tuple[int, str, str]] = []  # (line_no, old_fragment, new_fragment)

        def _sub(m: "re.Match") -> str:
            matched = m.group(0)
            line_no = text.count("\n", 0, m.start()) + 1
            for old, is_dir in ordered:
                if is_dir:
                    if matched.startswith(old):
                        replacement = lookup[old] + matched[len(old):]
                        file_hits.append((line_no, matched, replacement))
                        return replacement
                else:
                    if matched == old:
                        replacement = lookup[old]
                        file_hits.append((line_no, matched, replacement))
                        return replacement
            return matched

        new_text = pattern.sub(_sub, text)
        if file_hits and new_text != text:
            for line_no, old_fragment, new_fragment in file_hits:
                rewrites.append(
                    LiteralRewrite(
                        file=new_self_path,
                        line_no=line_no,
                        old_text=old_fragment,
                        new_text=new_fragment,
                    )
                )
            new_content[old_path] = new_text
    return rewrites, new_content


# --------------------------------------------------------------------------
# Residual-mention scan
# --------------------------------------------------------------------------


def _skip_residual_scan(path: str) -> bool:
    if path.startswith("docs/"):
        return True
    # Historical MAP.tsv files (e.g. scripts/migrate/p2_core.tsv) are
    # expected to keep mentioning old paths forever — that is their job as a
    # record of a past migration, not a residual leftover to flag.
    if path.startswith("scripts/migrate/") and path.endswith(".tsv"):
        return True
    return False


def scan_residual_mentions(
    repo: str, tracked_files_post: Set[str], move_map: Dict[str, str]
) -> List[str]:
    warnings: List[str] = []
    ordered = sorted(move_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    pattern = build_literal_pattern([(old, old.endswith("/")) for old, _ in ordered])
    if pattern is None:
        return warnings
    for f in sorted(tracked_files_post):
        if _skip_residual_scan(f):
            continue
        full = Path(repo) / f
        try:
            text = full.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        for m in pattern.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            warnings.append(f"residual mention of {m.group(0)!r} in {f}:{line_no}")
    return warnings


# --------------------------------------------------------------------------
# Plan orchestration
# --------------------------------------------------------------------------


def build_plan(repo: str, map_path: str, include_roots: Sequence[str]) -> Plan:
    plan = Plan()
    entries, parse_errors = parse_map_file(map_path)
    plan.errors.extend(parse_errors)

    tracked_files = list_tracked_files(repo)
    move_map, build_errors, build_warnings = build_move_map(entries, tracked_files)
    plan.errors.extend(build_errors)
    plan.warnings.extend(build_warnings)
    plan.move_map = move_map

    if plan.errors:
        return plan  # can't validate further meaningfully

    plan.errors.extend(validate_move_map(move_map, tracked_files))
    if plan.errors:
        return plan

    pre_includes = scan_pre_move_includes(repo, tracked_files, include_roots)
    plan._pre_includes = pre_includes

    post_tracked = apply_move_to_tracked(move_map, tracked_files)
    rewrites, include_errors = compute_include_rewrites(
        move_map, pre_includes, post_tracked, include_roots
    )
    plan.include_rewrites = rewrites
    plan.errors.extend(include_errors)

    file_old_to_new_self = {f: move_map.get(f, f) for f in tracked_files}
    literal_rewrites, literal_content = compute_literal_rewrites(
        repo, move_map, file_old_to_new_self
    )
    plan.literal_rewrites = literal_rewrites
    plan._literal_content = literal_content

    return plan


# --------------------------------------------------------------------------
# Applying the plan
# --------------------------------------------------------------------------


def apply_plan(repo: str, plan: Plan, include_roots: Sequence[str]) -> List[str]:
    """Performs the moves and edits. Returns post-check errors (empty if
    everything resolved correctly afterward).
    """
    # Build includer_new -> rewrite list (content is read/written at each
    # includer's NEW location, after the move below).
    rewrites_by_new_path: Dict[str, List[IncludeRewrite]] = {}
    for r in plan.include_rewrites:
        rewrites_by_new_path.setdefault(r.file, []).append(r)

    # 2. Perform moves (git mv), longest-path-first is irrelevant for mv;
    #    just do them in a stable order.
    for old, new in sorted(plan.move_map.items()):
        if old == new:
            continue
        git_mv(repo, old, new)

    # 3. Rewrite include lines at each file's NEW location.
    for new_path, rewrites in rewrites_by_new_path.items():
        full = Path(repo) / new_path
        text = full.read_text(encoding="utf-8")
        new_text = apply_include_rewrites_to_text(text, rewrites)
        if new_text != text:
            full.write_text(new_text, encoding="utf-8")

    # 4. Apply path-literal content rewrites (stashed during planning).
    literal_content = plan._literal_content
    for old_path, new_text in literal_content.items():
        new_self_path = plan.move_map.get(old_path, old_path)
        full = Path(repo) / new_self_path
        full.write_text(new_text, encoding="utf-8")

    # 5. Post-check: every pre-move include that resolved must still resolve
    #    to the moved target from the new tree.
    tracked_now = list_tracked_files(repo)

    def exists(path: str) -> bool:
        return path in tracked_now

    errors: List[str] = []
    for includer_old, hits in plan._pre_includes.items():
        includer_new = plan.move_map.get(includer_old, includer_old)
        includer_new_dir = posixpath.dirname(includer_new)
        full = Path(repo) / includer_new
        try:
            text = full.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"post-check: cannot read {includer_new!r}: {exc}")
            continue
        current = {(ln, iq): raw for ln, iq, raw, _delim in parse_includes(text)}
        for raw, is_quote, target_old, line_no in hits:
            target_new = plan.move_map.get(target_old, target_old)
            live_raw = current.get((line_no, is_quote))
            if live_raw is None:
                errors.append(
                    f"post-check: include at {includer_new}:{line_no} is missing"
                )
                continue
            resolved = resolve_include(includer_new_dir, live_raw, is_quote, include_roots, exists)
            if resolved != target_new:
                errors.append(
                    f"post-check: {includer_new}:{line_no} resolves to {resolved!r}, "
                    f"expected {target_new!r}"
                )
    return errors


def simulate_post_check(plan: Plan, tracked_files: Set[str], include_roots: Sequence[str]) -> List[str]:
    """Dry-run equivalent of the post-check: build the post-move text of
    every affected includer in memory and verify resolution, without
    touching disk.
    """
    post_tracked = apply_move_to_tracked(plan.move_map, tracked_files)

    def exists(path: str) -> bool:
        return path in post_tracked

    rewrites_by_new_path: Dict[str, List[IncludeRewrite]] = {}
    for r in plan.include_rewrites:
        rewrites_by_new_path.setdefault(r.file, []).append(r)

    errors: List[str] = []
    for includer_old, hits in plan._pre_includes.items():
        includer_new = plan.move_map.get(includer_old, includer_old)
        includer_new_dir = posixpath.dirname(includer_new)
        by_line_raw = {(ln, iq): raw for raw, iq, _t, ln in hits}
        # Apply the planned rewrites on top of the original raw strings.
        for r in rewrites_by_new_path.get(includer_new, []):
            key = (r.line_no, r.is_quote)
            if key in by_line_raw:
                inner = r.new_text[1:-1]
                by_line_raw[key] = inner
        for raw, is_quote, target_old, line_no in hits:
            target_new = plan.move_map.get(target_old, target_old)
            live_raw = by_line_raw.get((line_no, is_quote), raw)
            resolved = resolve_include(includer_new_dir, live_raw, is_quote, include_roots, exists)
            if resolved != target_new:
                errors.append(
                    f"post-check (simulated): {includer_new}:{line_no} would resolve to "
                    f"{resolved!r}, expected {target_new!r}"
                )
    return errors


# --------------------------------------------------------------------------
# Printing
# --------------------------------------------------------------------------


def print_plan(plan: Plan, apply_mode: bool) -> None:
    mode = "APPLY" if apply_mode else "DRY RUN"
    print(f"=== relayout plan ({mode}) ===")
    print(f"\nMoves ({len(plan.move_map)}):")
    for old, new in sorted(plan.move_map.items()):
        if old == new:
            continue
        print(f"  {old} -> {new}")

    print(f"\nInclude rewrites ({len(plan.include_rewrites)}):")
    for r in sorted(plan.include_rewrites, key=lambda r: (r.file, r.line_no)):
        print(f"  {r.file}:{r.line_no}: {r.old_text} -> {r.new_text}")

    print(f"\nPath-literal rewrites ({len(plan.literal_rewrites)}):")
    for r in sorted(plan.literal_rewrites, key=lambda r: (r.file, r.line_no)):
        print(f"  {r.file}:{r.line_no}: {r.old_text!r} -> {r.new_text!r}")

    if plan.warnings:
        print(f"\nWarnings ({len(plan.warnings)}):")
        for w in plan.warnings:
            print(f"  {w}")

    if plan.errors:
        print(f"\nErrors ({len(plan.errors)}):")
        for e in plan.errors:
            print(f"  {e}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mapping-driven repo relayout tool.")
    parser.add_argument("map_file", help="TSV file of old<TAB>new path mappings.")
    parser.add_argument("--apply", action="store_true", help="Perform the moves and edits.")
    parser.add_argument(
        "--include-roots",
        default="include,.",
        help="Comma-separated nvcc -I roots, in search order (default: include,.).",
    )
    parser.add_argument(
        "--repo", default=None, help="Repo root (default: git toplevel of cwd)."
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    include_roots = [r.strip() for r in args.include_roots.split(",") if r.strip()]

    try:
        repo = args.repo or git_toplevel(".")
    except RelayoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        plan = build_plan(repo, args.map_file, include_roots)
    except RelayoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if plan.errors:
        print_plan(plan, apply_mode=args.apply)
        return 1

    tracked_files = list_tracked_files(repo)
    sim_errors = simulate_post_check(plan, tracked_files, include_roots)
    if sim_errors:
        plan.errors.extend(sim_errors)
        print_plan(plan, apply_mode=args.apply)
        return 1

    if not args.apply:
        print_plan(plan, apply_mode=False)
        # Simulate the residual-mention scan against the plan's in-memory
        # edits, since nothing has actually moved on disk yet.
        residual = scan_residual_mentions_pre_move(repo, tracked_files, plan)
        if residual:
            print(f"\nResidual mentions ({len(residual)}) — human review, not errors:")
            for w in residual:
                print(f"  {w}")
        return 0

    post_errors = apply_plan(repo, plan, include_roots)
    if post_errors:
        print("Post-check FAILED after apply:", file=sys.stderr)
        for e in post_errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    print_plan(plan, apply_mode=True)
    tracked_now = list_tracked_files(repo)
    residual = scan_residual_mentions(repo, tracked_now, plan.move_map)
    if residual:
        print(f"\nResidual mentions ({len(residual)}) — human review, not errors:")
        for w in residual:
            print(f"  {w}")
    return 0


def scan_residual_mentions_pre_move(repo: str, tracked_files: Set[str], plan: Plan) -> List[str]:
    """Dry-run residual scan: simulate the edited content in memory (moved
    files read from old paths, content-rewritten files patched) and look for
    remaining old-path mentions, without writing anything.
    """
    ordered = sorted(plan.move_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    pattern = build_literal_pattern([(old, old.endswith("/")) for old, _ in ordered])
    if pattern is None:
        return []

    rewrites_by_new_path: Dict[str, List[IncludeRewrite]] = {}
    for r in plan.include_rewrites:
        rewrites_by_new_path.setdefault(r.file, []).append(r)
    literal_content = plan._literal_content

    warnings: List[str] = []
    for old_f in sorted(tracked_files):
        if _skip_residual_scan(old_f):
            continue
        new_f = plan.move_map.get(old_f, old_f)
        if old_f in literal_content:
            text = literal_content[old_f]
        else:
            full = Path(repo) / old_f
            try:
                text = full.read_text(encoding="utf-8", errors="strict")
            except (UnicodeDecodeError, OSError):
                continue
            if new_f in rewrites_by_new_path:
                text = apply_include_rewrites_to_text(text, rewrites_by_new_path[new_f])
        for m in pattern.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            warnings.append(f"residual mention of {m.group(0)!r} in {new_f}:{line_no}")
    return warnings


if __name__ == "__main__":
    sys.exit(main())
