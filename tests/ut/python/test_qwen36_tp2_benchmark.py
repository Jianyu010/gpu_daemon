from pathlib import Path

import pytest

from scripts.benchmark import qwen36_tp2_benchmark as benchmark


def test_latency_and_throughput_phases_share_one_live_session():
    events = []

    class FakeSession:
        def __enter__(self):
            events.append(("enter", id(self)))
            return self

        def __exit__(self, *_exc):
            events.append(("exit", id(self)))

    def session_factory():
        events.append(("open", None))
        return FakeSession()

    def setup(session):
        events.append(("setup", id(session)))

    def latency(session):
        events.append(("latency", id(session)))

    def throughput(session):
        events.append(("throughput", id(session)))

    assert hasattr(benchmark, "run_benchmark_phases")
    benchmark.run_benchmark_phases(session_factory, setup, latency, throughput)

    session_ids = {event[1] for event in events if event[0] != "open"}
    assert [event[0] for event in events] == [
        "open", "enter", "setup", "latency", "throughput", "exit"
    ]
    assert len(session_ids) == 1


def test_tp2_benchmark_plan_uses_verified_two_request_quota():
    assert hasattr(benchmark, "make_tp2_benchmark_deployment")

    class FakeDeployment:
        def __init__(self, **kwargs):
            self.values = kwargs

    deployment = benchmark.make_tp2_benchmark_deployment(FakeDeployment, owner=1)

    assert deployment.values == {
        "tp_degree": 2,
        "tp_group": 0b11,
        "residual_owner": 1,
        "flags": 1,
        "inflight_quota": 2,
    }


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
