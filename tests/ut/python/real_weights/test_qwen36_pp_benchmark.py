from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "scripts/benchmark",
           REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _bench():
    return importlib.import_module("pp_2card_benchmark")


def test_latency_summary_uses_linear_percentiles_and_serial_ratio():
    bench = _bench()
    got = bench.summarize_latencies([1.0, 2.0, 3.0, 4.0], serial_mean=2.0)
    assert got == {
        "count": 4,
        "mean_seconds": 2.5,
        "p50_seconds": 2.5,
        "p95_seconds": 3.8499999999999996,
        "max_seconds": 4.0,
        "vs_serial_mean": 1.25,
    }


def test_wave_summary_reports_end_to_end_token_and_batch_throughput():
    bench = _bench()
    got = bench.summarize_wave(
        tokens=64,
        batch_count=4,
        elapsed_seconds=8.0,
        latencies=[5.0, 6.0, 7.0, 8.0],
        serial_mean=4.0,
    )
    assert got["prefill_input_tokens_per_second"] == 32.0
    assert got["tokens_per_second"] == 32.0
    assert got["batches_per_second"] == 0.5
    assert got["latency"]["mean_seconds"] == 6.5
    assert got["latency"]["vs_serial_mean"] == 1.625


@pytest.mark.parametrize("counts", ([0], [16], [2, 2]))
def test_batch_counts_must_be_unique_and_fit_terminal_capacity(counts):
    bench = _bench()
    with pytest.raises(ValueError):
        bench.validate_batch_counts(counts, capacity=15)


def test_request_ids_are_distinct_and_monotonic():
    bench = _bench()
    assert bench.request_ids(0x3600, 4) == [0x3600, 0x3601, 0x3602, 0x3603]


def test_serial_baseline_loader_requires_completed_matching_artifact(tmp_path):
    bench = _bench()
    artifact = tmp_path / "baseline.json"
    artifact.write_text(json.dumps({
        "schema": "tapid.qwen36.pp_benchmark.v1",
        "completed": True,
        "checkpoint": "/models/Qwen3.6-27B",
        "measurements": {
            "64": {"serial": {"mean_seconds": 3.25}},
            "1024": {"serial": {"mean_seconds": 11.5}},
        },
    }))

    loaded = bench.load_serial_baseline(
        artifact, expected_checkpoint=Path("/models/Qwen3.6-27B")
    )

    assert loaded["serial_means"] == {64: 3.25, 1024: 11.5}
    assert len(loaded["sha256"]) == 64


def test_serial_baseline_loader_rejects_incomplete_artifact(tmp_path):
    bench = _bench()
    artifact = tmp_path / "baseline.json"
    artifact.write_text(json.dumps({
        "schema": "tapid.qwen36.pp_benchmark.v1",
        "completed": False,
        "checkpoint": "/models/Qwen3.6-27B",
        "measurements": {},
    }))

    with pytest.raises(ValueError, match="completed"):
        bench.load_serial_baseline(
            artifact, expected_checkpoint=Path("/models/Qwen3.6-27B")
        )


def test_pyshim_concurrency_build_capacity_is_60_over_15():
    repo = Path(__file__).resolve().parents[4]
    makefile = (repo / "Makefile").read_text()
    config = (repo / "include/core/shared/config.cuh").read_text()

    for target in ("pyshim", "profilepy"):
        line = next(
            item for item in makefile.splitlines()
            if item.startswith(f"SETFLAGS_{target} :=")
        )
        assert "-DTAPID_TEST_WORK_SLABS=60" in line
        assert "-DTAPID_TEST_RECV_RING_DEPTH=15" in line
    assert "#ifdef TAPID_TEST_RECV_RING_DEPTH" in config
    assert "N_RECV_RING_DEPTH     = TAPID_TEST_RECV_RING_DEPTH" in config
    assert "N_RECV_RING_DEPTH     = 4" in config


def test_receive_ring_depth_is_exported_by_abi_append_only():
    repo = Path(__file__).resolve().parents[4]
    pyshim = (repo / "src/core/host_side/pyshim.cu").read_text()
    abi = (repo / "python/tapid/bench/abi.py").read_text()

    assert "(uint32_t)N_RECV_RING_DEPTH" in pyshim
    assert "N_RECV_RING_DEPTH," in abi
