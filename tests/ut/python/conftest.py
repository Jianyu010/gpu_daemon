"""pytest bootstrap for tests/ut/python/.

This directory (and tests/ut/python/real_weights/ beside it) is collected
with NO PYTHONPATH set -- unlike python/tests/ before project-layout Phase 6,
which relied on `PYTHONPATH=python`. pytest loads this file before it imports
any test module under here, so it is the one place that needs to set up
sys.path; individual test files no longer have to.

It also loads tests/st/models/pipeline_cases/ as the `pipeline_cases` package
(the same directory tapid.bench.runner.discover() reads by default), so a
test can `import pipeline_cases.fa` or `from pipeline_cases.gdn_mlp_layer
import ...` the same way a pdev.sh run does.
"""

from __future__ import annotations

import sys
from pathlib import Path

# tests/ut/python/conftest.py -> tests/ut/python -> tests/ut -> tests -> <repo root>.
REPO_ROOT = Path(__file__).resolve().parents[3]

# This directory too, so fixture modules beside the tests (fixtures_shadow_case)
# import as top-level names. Never import them as `tests.<...>`: a machine can
# have an unrelated regular `tests` package in site-packages, which beats the
# namespace path through this repo.
for _p in (REPO_ROOT, REPO_ROOT / "python", Path(__file__).resolve().parent):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tapid.bench.runner import load_cases_package  # noqa: E402

load_cases_package(REPO_ROOT / "tests" / "st" / "models" / "pipeline_cases")
