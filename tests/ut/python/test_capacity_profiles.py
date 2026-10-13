"""Merged upstream profiles must honor explicit MoE capacity overrides."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("arguments,expected", [
    ([], (120, 10240, 16, 4)),
    (["PROFILE=a100"], (99, 2560, 8, 16)),
    (["PROFILE=a100", "N_WORKERS=98"], (98, 2560, 8, 16)),
    (["PROFILE=a100", "WORKERS=32", "MAX_TOKENS=640", "TOKEN_BUFFERS=4"], (32, 640, 4, 16)),
    (["WORKERS=80", "MAX_TOKENS=10240", "TOKEN_BUFFERS=15"], (80, 10240, 15, 4)),
])
def test_resolved_capacity_defaults_and_explicit_overrides(arguments, expected):
    makefile = "include Makefile\nprint-capacities:\n\t@printf '%s\\n' '$(WORKERS) $(MAX_TOKENS) $(TOKEN_BUFFERS) $(PYSHIM_SLABS)'\n"
    output = subprocess.check_output(["make", "--no-print-directory", "-s", "-f", "-",
        "print-capacities", *arguments], input=makefile, text=True, cwd=ROOT)
    assert tuple(map(int, output.split())) == expected
