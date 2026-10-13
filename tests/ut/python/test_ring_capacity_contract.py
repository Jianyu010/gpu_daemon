"""Trusted trace-capacity inspection accepts ABI data and rejects stale mirrors."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
ACCESSOR = '''
(SZ_STEP, N_TRACE) = range(2)
class Abi:
    @property
    def trace_capacity(self):
        if len(self.values) <= N_TRACE:
            raise RuntimeError("stale ABI")
        capacity = int(self.values[N_TRACE])
        if capacity <= 0:
            raise RuntimeError("invalid capacity")
        return capacity
'''


def fixture(tmp_path, *, dynamic=True):
    files = {
        "include/core/shared/buffer_types.cuh": (
            "#ifdef TAPID_TEST_WORKER_TIMELINE\nstatic const uint32_t N_TRACE = 65536;\n"
            "#else\nstatic const uint32_t N_TRACE = 4096;\n#endif\n"
            if dynamic else "static const uint32_t N_TRACE = 4096;\n"
        ),
        "scripts/benchmark/prefill_core_profile.py": (
            "ring_capacity = session.abi.trace_capacity\ntrace = session.read_trace(0, ring_capacity)\n"
            if dynamic else "ring_capacity = 4096\n"
        ),
        "python/tapid/bench/abi.py": ACCESSOR,
        "src/core/host_side/pyshim.cu": (
            "int tapid_abi_sizes(uint32_t* out, size_t n) {\n"
            "static const uint32_t kValues[] = {(uint32_t)sizeof(Step), (uint32_t)N_TRACE,};\n}\n"
            "int tapid_core_profile_layout(uint32_t* out, size_t n) {\n"
            "static const uint32_t kValues[] = {1, 32, 128};\n}\n"
        ),
    }
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    contract = tmp_path / "tests/ut/source_contracts/ring_capacity_contract.sh"
    contract.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/ut/source_contracts/ring_capacity_contract.sh", contract)
    return contract


def run(contract):
    return subprocess.run(["bash", str(contract)], text=True, capture_output=True)


@pytest.mark.parametrize("dynamic", [False, True])
def test_valid_legacy_and_compiled_abi(tmp_path, dynamic):
    result = run(fixture(tmp_path, dynamic=dynamic))
    assert result.returncode == 0, result.stderr
    assert "ring_capacity_contract: OK" in result.stdout


@pytest.mark.parametrize("path,before,after", [
    ("src/core/host_side/pyshim.cu", "(uint32_t)N_TRACE", "(uint32_t)4096"),
    ("src/core/host_side/pyshim.cu", "(uint32_t)sizeof(Step), (uint32_t)N_TRACE",
     "(uint32_t)N_TRACE, (uint32_t)sizeof(Step)"),
    ("python/tapid/bench/abi.py", "range(2)", "range(3)"),
    ("python/tapid/bench/abi.py", "int(self.values[N_TRACE])", "4096"),
    ("python/tapid/bench/abi.py", "int(self.values[N_TRACE])", "int(self.values[0])"),
    ("python/tapid/bench/abi.py", "len(self.values) <= N_TRACE", "False"),
    ("python/tapid/bench/abi.py", "capacity <= 0", "False"),
    ("python/tapid/bench/abi.py", "return capacity", "return 4096"),
    ("scripts/benchmark/prefill_core_profile.py", "read_trace(0, ring_capacity)",
     "read_trace(0, 4096)"),
    ("scripts/benchmark/prefill_core_profile.py", "trace = session.read_trace",
     "ring_capacity = 4096\ntrace = session.read_trace"),
])
def test_abi_defects_fail_closed(tmp_path, path, before, after):
    contract = fixture(tmp_path)
    source = tmp_path / path
    assert before in source.read_text()
    source.write_text(source.read_text().replace(before, after))
    result = run(contract)
    assert result.returncode != 0
    assert "ring_capacity_contract: FAIL:" in result.stderr


@pytest.mark.parametrize("native", ["4097", "0", "4096;\nstatic const uint32_t N_TRACE = 65536"])
def test_legacy_mismatch_or_conditional_capacity_fails(tmp_path, native):
    contract = fixture(tmp_path, dynamic=False)
    source = tmp_path / "include/core/shared/buffer_types.cuh"
    source.write_text(source.read_text().replace("4096", native))
    result = run(contract)
    assert result.returncode != 0
    assert "ring_capacity_contract: FAIL:" in result.stderr


def test_pr_python_is_only_parsed(tmp_path):
    contract = fixture(tmp_path)
    marker = tmp_path / "untrusted-executed"
    for relative in ("scripts/benchmark/prefill_core_profile.py", "python/tapid/bench/abi.py"):
        path = tmp_path / relative
        path.write_text(f"open({str(marker)!r}, 'w').write('bad')\n" + path.read_text())
    result = run(contract)
    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_missing_assignment_has_actionable_error(tmp_path):
    contract = fixture(tmp_path, dynamic=False)
    (tmp_path / "scripts/benchmark/prefill_core_profile.py").write_text("pass\n")
    result = run(contract)
    assert result.returncode != 0
    assert "profiler has no ring_capacity assignment" in result.stderr
