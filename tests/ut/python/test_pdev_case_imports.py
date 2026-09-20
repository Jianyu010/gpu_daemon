"""pdev.sh must hand the runner a sys.path the pipeline cases can import under.

The cases moved to tests/st/models/pipeline_cases/ in project-layout Phase 6 and
import the model package (models.model_assembly.qwen3_6_27b_dense.qwen27b), while
pdev.sh runs `python3 -m tapid.bench` from python/. When PYTHONPATH carried only
python/, every case died with "ModuleNotFoundError: No module named 'models'" --
and nothing in the unit suite noticed, because pytest's conftest sets up its own
sys.path. So this test reads pdev.sh's own PYTHONPATH assignment, rebuilds that
environment, and imports each case module in a subprocess.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PDEV = REPO_ROOT / "scripts" / "pdev.sh"
CASES_DIR = REPO_ROOT / "tests" / "st" / "models" / "pipeline_cases"


def _pdev_pythonpath() -> str:
    """The PYTHONPATH pdev.sh exports, with its shell variables resolved.

    pdev.sh cds into python/ first, so $PWD is <repo>/python and $REPO is the
    repo root; ${PYTHONPATH:+:$PYTHONPATH} expands to empty in a clean env.
    """
    line = re.search(r'^PYTHONPATH="([^"]+)"', PDEV.read_text(encoding="utf-8"),
                     re.MULTILINE)
    assert line, "pdev.sh no longer assigns PYTHONPATH on its own line"
    value = line.group(1)
    value = value.replace("${PYTHONPATH:+:$PYTHONPATH}", "")
    value = value.replace("$PWD", str(REPO_ROOT / "python"))
    value = value.replace("$REPO", str(REPO_ROOT))
    assert "$" not in value, f"unresolved shell variable in {value!r}"
    return value


def test_every_pipeline_case_imports_under_pdev_pythonpath():
    modules = sorted(p.stem for p in CASES_DIR.glob("*.py")
                     if p.stem != "__init__")
    assert modules, "no pipeline cases found"
    script = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(CASES_DIR.parent)!r})\n"
        "for name in %r:\n"
        "    importlib.import_module('pipeline_cases.' + name)\n" % (modules,)
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT / "python",
        env={"PYTHONPATH": _pdev_pythonpath(), "PATH": "/usr/bin:/bin"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
