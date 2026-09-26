from pathlib import Path

import pytest

from scripts.benchmark import qwen36_tp2_benchmark as benchmark


def test_k_scan_sizes_pools_to_admit_k_concurrent_requests():
    # I1: F*reserve_peak + combine_windows <= work_slabs; I2: depth >= 2*quota.
    assert benchmark.quota_work_slabs(8) == 8 * 4 + 2
    assert benchmark.quota_recv_ring_depth(8) == 16
    assert benchmark.quota_work_slabs(16) == 66
    assert benchmark.quota_recv_ring_depth(16) == 32


def test_tp2_benchmark_plan_sets_inflight_quota_per_k():
    assert hasattr(benchmark, "make_tp2_benchmark_deployment")

    class FakeDeployment:
        def __init__(self, **kwargs):
            self.values = kwargs

    deployment = benchmark.make_tp2_benchmark_deployment(FakeDeployment, owner=1, quota=16)

    assert deployment.values == {
        "tp_degree": 2,
        "tp_group": 0b11,
        "residual_owner": 1,
        "flags": 1,
        "inflight_quota": 16,
    }


def test_batch_capacities_reject_k_above_compiled_caps(monkeypatch):
    class FakeAbi:
        def __getitem__(self, index):
            from tapid.bench.abi import (
                MAX_RECV_RING_DEPTH_CAP, MAX_WORK_SLABS_CAP, N_TOKEN_BUFFER,
            )
            return {
                N_TOKEN_BUFFER: 16,
                MAX_WORK_SLABS_CAP: 66,
                MAX_RECV_RING_DEPTH_CAP: 32,
            }[index]

    args = benchmark.parse_args(["--output", "/tmp/tapid.json",
                                 "--batch-counts", "8", "16"])
    benchmark.check_batch_capacities(args, FakeAbi())  # no raise

    too_wide = benchmark.parse_args(["--output", "/tmp/tapid.json",
                                     "--batch-counts", "17"])
    with pytest.raises(ValueError, match="N_TOKEN_BUFFER"):
        benchmark.check_batch_capacities(too_wide, FakeAbi())


def test_reference_manifest_requires_model_revision_checkpoint_and_prompt_identity():
    expected = {
        "model_id": "Qwen/Qwen3.6-27B",
        "revision": "revision-123",
        "index_sha256": "index-sha256",
        "prompts_sha256": "prompts-sha256",
    }
    manifest = dict(expected)

    benchmark.validate_manifest_provenance(
        manifest, expected=expected, manifest_path=Path("manifest.json")
    )

    for key in expected:
        mismatch = {**manifest, key: "different"}
        with pytest.raises(ValueError, match=key):
            benchmark.validate_manifest_provenance(
                mismatch, expected=expected, manifest_path=Path("manifest.json")
            )


def test_case_summary_keeps_reference_and_prompt_provenance():
    case = {
        "tokens": 32,
        "prompt_index": 1,
        "prompt": "hello",
        "prompts_path": "/refs/prompts.json",
        "prompts_sha256": "prompt-set-hash",
        "prompt_sha256": "prompt-hash",
        "manifest_path": "/refs/manifest.json",
        "manifest_sha256": "manifest-hash",
        "artifact_path": "/refs/ref.safetensors",
        "artifact_sha256": "artifact-hash",
    }

    summary = benchmark.case_provenance(case)

    assert summary == {key: value for key, value in case.items() if key != "prompt"}
    assert "prompt" not in summary
    assert "embedding" not in summary
    assert "expected" not in summary


def test_tp2_correctness_tolerance_matches_tp_golden_gate():
    args = benchmark.parse_args(["--output", "/tmp/tapid.json"])
    assert args.rel_rms_relative_tolerance == 0.01

    with pytest.raises(SystemExit):
        benchmark.parse_args([
            "--output", "/tmp/tapid.json",
            "--rel-rms-relative-tolerance", "0.011",
        ])


def test_tp2_correctness_drift_is_reported_without_stopping_timing(monkeypatch):
    import torch

    baseline = benchmark.core_profile.EXPECTED_REL_RMS[4]
    monkeypatch.setattr(
        benchmark.common,
        "matrix_metrics",
        lambda _output, _expected: {"rel_rms": baseline * 1.011},
    )
    args = benchmark.parse_args(["--output", "/tmp/tapid.json"])
    case = {"tokens": 4, "expected": torch.empty((4, benchmark.common.HIDDEN))}

    report = benchmark.check_output(
        [0.0] * (4 * benchmark.common.HIDDEN), 4, benchmark.common.HIDDEN,
        case, args,
    )

    assert report["rel_rms_relative_delta"] > args.rel_rms_relative_tolerance
    assert report["ok"] is False
