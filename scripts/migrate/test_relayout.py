#!/usr/bin/env python3
"""Tests for scripts/migrate/relayout.py.

Runnable both as:
    python3 -m pytest -q scripts/migrate
    python3 -m unittest discover -s scripts/migrate -p 'test_*.py'

Each test builds a throwaway git repository under a tempdir, invokes the
relayout CLI against it as a subprocess (so the tests exercise exactly what
a user would run), and inspects the resulting tree / git status / stdout.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
RELAYOUT_PY = THIS_DIR / "relayout.py"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


class RelayoutTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp(prefix="relayout_test_")
        self.addCleanup(shutil.rmtree, self._tmp, ignore_errors=True)
        self.repo = Path(self._tmp) / "repo"
        self.repo.mkdir()
        r = _git(self.repo, "init", "-q", "-b", "main")
        self.assertEqual(r.returncode, 0, r.stderr)
        _git(self.repo, "config", "user.email", "test@example.com")
        _git(self.repo, "config", "user.name", "Test")

    # -- helpers ----------------------------------------------------------

    def write(self, relpath: str, content: str) -> None:
        full = self.repo / relpath
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")

    def read(self, relpath: str) -> str:
        return (self.repo / relpath).read_text(encoding="utf-8")

    def exists(self, relpath: str) -> bool:
        return (self.repo / relpath).exists()

    def commit(self, msg: str = "init") -> None:
        r = _git(self.repo, "add", "-A")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = _git(self.repo, "commit", "-q", "-m", msg)
        self.assertEqual(r.returncode, 0, r.stderr)

    def tracked(self) -> set:
        out = _git(self.repo, "ls-files").stdout
        return {line for line in out.splitlines() if line}

    def write_map(self, lines) -> Path:
        map_path = Path(self._tmp) / "map.tsv"
        map_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return map_path

    def run_tool(self, map_lines, apply: bool = False, include_roots: str = None):
        map_path = self.write_map(map_lines)
        cmd = [sys.executable, str(RELAYOUT_PY), str(map_path), "--repo", str(self.repo)]
        if include_roots is not None:
            cmd += ["--include-roots", include_roots]
        if apply:
            cmd.append("--apply")
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


# --------------------------------------------------------------------------


class DryRunTest(RelayoutTestCase):
    def test_dry_run_changes_nothing(self):
        self.write("include/x.cuh", "// x\n")
        self.commit()
        before = self.tracked()
        before_content = self.read("include/x.cuh")

        result = self.run_tool(["include/x.cuh\tinclude/core/x.cuh"], apply=False)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.tracked(), before)
        self.assertTrue(self.exists("include/x.cuh"))
        self.assertFalse(self.exists("include/core/x.cuh"))
        self.assertEqual(self.read("include/x.cuh"), before_content)
        # Working tree must be fully clean.
        status = _git(self.repo, "status", "--porcelain").stdout
        self.assertEqual(status, "")
        self.assertIn("Moves (1)", result.stdout)
        self.assertIn("include/x.cuh -> include/core/x.cuh", result.stdout)


class RootRelativeIncludeTest(RelayoutTestCase):
    def test_root_relative_include_rewritten(self):
        self.write("include/host.cuh", "// host\n")
        self.write("src/foo.cu", '#include "host.cuh"\nint main() { return 0; }\n')
        self.commit()

        result = self.run_tool(
            ["include/host.cuh\tinclude/core/host_side/host.cuh"], apply=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.exists("include/core/host_side/host.cuh"))
        self.assertFalse(self.exists("include/host.cuh"))
        new_text = self.read("src/foo.cu")
        self.assertIn('#include "core/host_side/host.cuh"', new_text)


class SiblingRelativeUnchangedTest(RelayoutTestCase):
    def test_sibling_relative_include_unchanged_when_both_move(self):
        self.write("include/a.cuh", "// a\n")
        self.write("include/b.cuh", '#include "a.cuh"\n// b\n')
        self.commit()

        result = self.run_tool(
            [
                "include/a.cuh\tinclude/core/a.cuh",
                "include/b.cuh\tinclude/core/b.cuh",
            ],
            apply=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        new_text = self.read("include/core/b.cuh")
        self.assertIn('#include "a.cuh"', new_text)
        # No rewrite should have been reported for this include (the string
        # is still valid from the file's new location).
        include_section = result.stdout.split("Path-literal rewrites")[0]
        self.assertIn("Include rewrites (0)", include_section)


class IncluderMovesTargetStaysTest(RelayoutTestCase):
    def test_includer_moves_relative_include_rewritten(self):
        self.write("include/movegroup/inner.cuh", '#include "sibling.cuh"\n')
        self.write("include/movegroup/sibling.cuh", "// sibling\n")
        self.commit()

        result = self.run_tool(
            ["include/movegroup/inner.cuh\tinclude/core/inner.cuh"],
            apply=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.exists("include/core/inner.cuh"))
        self.assertTrue(self.exists("include/movegroup/sibling.cuh"))
        new_text = self.read("include/core/inner.cuh")
        self.assertIn('#include "movegroup/sibling.cuh"', new_text)


class DirectoryMappingWithFileOverrideTest(RelayoutTestCase):
    def test_file_entry_overrides_directory_mapping(self):
        self.write("include/misc.cuh", "// misc\n")
        self.write("include/special.cuh", "// special\n")
        self.commit()

        result = self.run_tool(
            [
                "include/\tinclude/core/",
                "include/special.cuh\tinclude/core/special_side/special.cuh",
            ],
            apply=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.exists("include/core/misc.cuh"))
        self.assertTrue(self.exists("include/core/special_side/special.cuh"))
        self.assertFalse(self.exists("include/core/special.cuh"))


class AngleIncludeTest(RelayoutTestCase):
    def test_angle_include_of_project_header_rewritten(self):
        self.write("include/config.cuh", "// config\n")
        self.write("src/foo.cu", "#include <config.cuh>\n")
        self.commit()

        result = self.run_tool(
            ["include/config.cuh\tinclude/core/config.cuh"], apply=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        new_text = self.read("src/foo.cu")
        self.assertIn("#include <core/config.cuh>", new_text)


class SystemIncludeUntouchedTest(RelayoutTestCase):
    def test_system_include_left_alone(self):
        self.write("include/config.cuh", "// config\n")
        self.write("src/foo.cu", "#include <cstdio>\n#include <config.cuh>\n")
        self.commit()

        result = self.run_tool(
            ["include/config.cuh\tinclude/core/config.cuh"], apply=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        new_text = self.read("src/foo.cu")
        self.assertIn("#include <cstdio>", new_text)


class TrailingCommentPreservedTest(RelayoutTestCase):
    def test_trailing_comment_preserved(self):
        self.write("include/host.cuh", "// host\n")
        self.write(
            "src/foo.cu",
            '#include "host.cuh"  // shared scheduler state\n',
        )
        self.commit()

        result = self.run_tool(
            ["include/host.cuh\tinclude/core/host_side/host.cuh"], apply=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        new_text = self.read("src/foo.cu")
        self.assertEqual(
            new_text,
            '#include "core/host_side/host.cuh"  // shared scheduler state\n',
        )


class PathLiteralRewriteTest(RelayoutTestCase):
    def test_makefile_and_shell_and_python_rewritten_not_docs(self):
        self.write("tests/x.cu", "// test\n")
        self.write("Makefile", "RUNNER_SRC := tests/x.cu\n")
        self.write(
            "scripts/run.sh",
            "#!/bin/sh\npython3 tests/x.cu\n./tests/x.cu --flag\n",
        )
        self.write("scripts/tool.py", 'SRC = "tests/x.cu"\n')
        self.write("docs/notes.md", "See tests/x.cu for history.\n")
        self.commit()

        result = self.run_tool(["tests/x.cu\ttests/ut/x.cu"], apply=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        self.assertIn("RUNNER_SRC := tests/ut/x.cu", self.read("Makefile"))
        sh_text = self.read("scripts/run.sh")
        self.assertIn("python3 tests/ut/x.cu", sh_text)
        self.assertIn("./tests/ut/x.cu --flag", sh_text)
        self.assertIn('SRC = "tests/ut/x.cu"', self.read("scripts/tool.py"))
        # docs/ is explicitly excluded: history stays as written.
        self.assertIn("See tests/x.cu for history.", self.read("docs/notes.md"))


class MigrateToolSelfExclusionTest(RelayoutTestCase):
    """scripts/migrate/ holds this tool, its tests/fixtures, and historical
    MAP.tsv files. A later migration must never rewrite path-literal content
    there (it would corrupt test fixtures that intentionally embed old-path
    strings, as happened to test_relayout.py in Phase 2), and must not flag
    a historical TSV's old-path references as residual mentions.
    """

    def test_migrate_dir_python_not_rewritten(self):
        self.write("tests/x.cu", "// test\n")
        # Mimics a test fixture that embeds an old-path string on purpose.
        self.write("scripts/migrate/test_relayout.py", 'FIXTURE = "tests/x.cu"\n')
        self.commit()

        result = self.run_tool(["tests/x.cu\ttests/ut/x.cu"], apply=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # Content must be byte-for-byte unchanged: no literal rewrite inside
        # scripts/migrate/, even though .py is otherwise a rewrite target.
        self.assertEqual(
            self.read("scripts/migrate/test_relayout.py"), 'FIXTURE = "tests/x.cu"\n'
        )
        self.assertIn("Path-literal rewrites (0)", result.stdout)

    def test_historical_tsv_not_reported_as_residual(self):
        self.write("tests/x.cu", "// test\n")
        # A historical MAP.tsv documenting a past migration: it is *supposed*
        # to keep mentioning the old path forever.
        self.write("scripts/migrate/p_old.tsv", "tests/x.cu\ttests/ut/x.cu\n")
        self.commit()

        result = self.run_tool(["tests/x.cu\ttests/ut/x.cu"], apply=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("scripts/migrate/p_old.tsv", result.stdout)


class BasenameCollisionTest(RelayoutTestCase):
    def test_basename_collision_after_move_is_an_error(self):
        self.write("src/a/foo.cu", "// a\n")
        self.write("src/other/foo.cu", "// other\n")
        self.commit()

        result = self.run_tool(["src/a/foo.cu\tsrc/x/foo.cu"], apply=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("basename collision", result.stdout)
        # Nothing should have moved.
        self.assertTrue(self.exists("src/a/foo.cu"))
        self.assertFalse(self.exists("src/x/foo.cu"))


class DestinationExistsTest(RelayoutTestCase):
    def test_destination_already_exists_is_an_error(self):
        self.write("include/a.cuh", "// a\n")
        self.write("include/existing.cuh", "// existing\n")
        self.commit()

        result = self.run_tool(["include/a.cuh\tinclude/existing.cuh"], apply=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("destination already exists", result.stdout)


class UnresolvableAfterMoveTest(RelayoutTestCase):
    def test_unresolvable_include_after_move_is_an_error(self):
        self.write("include/orig.cuh", "// orig\n")
        self.write("src/sub/foo.cu", '#include "orig.cuh"\n')
        # Decoy file that will shadow the repo-root-relative candidate from
        # the includer's own directory.
        self.write("src/sub/z/orig.cuh", "// decoy\n")
        self.commit()

        result = self.run_tool(["include/orig.cuh\tz/orig.cuh"], apply=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot rewrite include", result.stdout)
        # Nothing should have moved.
        self.assertTrue(self.exists("include/orig.cuh"))
        self.assertFalse(self.exists("z/orig.cuh"))


class ResidualMentionWarningTest(RelayoutTestCase):
    def test_residual_mention_reported_as_warning_not_error(self):
        self.write("tests/x.cu", "// test\n")
        # .cfg is not one of the content-rewrite target types, so the tool
        # cannot safely edit it (e.g. a Makefile variable like
        # $(SRC_DIR)/x.cu would be similarly invisible to it) — but the
        # residual scan should still flag the plain leftover mention.
        self.write("tests/notes.cfg", "RUNNER := $(SRC_DIR)/x.cu\nold ref: tests/x.cu\n")
        self.commit()

        result = self.run_tool(["tests/x.cu\ttests/ut/x.cu"], apply=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Residual mentions", result.stdout)
        self.assertIn("tests/notes.cfg", result.stdout)
        self.assertIn("tests/x.cu", self.read("tests/notes.cfg"))


class RealRepoSmokeTest(unittest.TestCase):
    """Sanity-check the tool against the real repository in dry-run only."""

    def test_dry_run_against_real_repo(self):
        repo_root = subprocess.run(
            ["git", "-C", str(THIS_DIR), "rev-parse", "--show-toplevel"],
            stdout=subprocess.PIPE,
            text=True,
        ).stdout.strip()
        if not repo_root:
            self.skipTest("not inside a git repository")
        target = Path(repo_root) / "include" / "core" / "host_side" / "result_store.cuh"
        if not target.exists():
            self.skipTest("sample file include/core/host_side/result_store.cuh not present")

        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "map.tsv"
            map_path.write_text(
                "include/core/host_side/result_store.cuh\tinclude/core/host_side/result_store.cuh\n"
            )
            result = subprocess.run(
                [sys.executable, str(RELAYOUT_PY), str(map_path), "--repo", repo_root],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # Must not mutate any TRACKED file in the real repo. (The tool's
            # own not-yet-committed sources under scripts/migrate/ are
            # expected to show up as untracked and are excluded here.)
            status = subprocess.run(
                ["git", "-C", repo_root, "status", "--porcelain", "--untracked-files=no"],
                stdout=subprocess.PIPE,
                text=True,
            ).stdout
            self.assertEqual(status, "")


if __name__ == "__main__":
    unittest.main()
