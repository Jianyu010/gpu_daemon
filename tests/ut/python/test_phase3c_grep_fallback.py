"""The Ubuntu grep fallback must reject forbidden dependencies, not skip them."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("inject", [False, True])
def test_source_contract_without_ripgrep(tmp_path, inject):
    files = [
        "src/core/device_side/worker/workers.cu",
        "src/core/device_side/daemon/scheduler_daemons.cu",
        "src/core/device_side/daemon/coordinate_daemons.cu",
        "include/core/host_side/host_scheduler.cuh",
        "include/core/host_side/device_agent.cuh",
        "src/core/host_side/io_interface.cu",
        "tests/st/core/phase3_e2e_runner.cu",
        "tests/st/core/ipc_e2e_runner.cu",
        "tests/st/core/tapid_test_main.cu",
        "tests/ut/core/phase3_host_command_contracts.cu",
        "tests/ut/source_contracts/phase3c_source_contracts.sh",
        "Makefile",
    ]
    for relative in files:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    (tmp_path / "python").mkdir()
    if inject:
        (tmp_path / "src/forbidden.cu").write_text("StageDependency::" + "CrossStripe\n")
    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "grep").symlink_to(shutil.which("grep"))
    result = subprocess.run(
        ["/bin/bash", "tests/ut/source_contracts/phase3c_source_contracts.sh"],
        cwd=tmp_path, env={**os.environ, "PATH": str(binary)}, text=True, capture_output=True,
    )
    assert "unrecognized option" not in result.stderr
    if inject:
        assert result.returncode != 0
        assert "dependency must be removed" in result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
