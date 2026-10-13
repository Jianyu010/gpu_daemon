import json
from pathlib import Path

import pytest

from tapid.bench.moe_acceptance import (acceptance, atomic_json,
    expert_compute_evidence, recorded_run, run_provenance, sha256_file, source_manifest)
from tapid.bench.moe_metrics import Timeline


def profile(*, gate=True, down=True, sampled=True):
    op = dict(jobs_seen=2, first_start_ns=100, last_end_ns=200,
              body=dict(count=2 if sampled else 0, total_ns=80 if sampled else 0))
    return {"worker": {"ops": {
        **({"qwen35_moe_gate_up": op} if gate else {}),
        **({"qwen35_moe_down": {**op, "first_start_ns": 210, "last_end_ns": 300}} if down else {}),
        "core_ep_dispatch_scatter": op,
    }}}


def good_sample():
    numerical = dict(passed=True, finite=True)
    return dict(baseline=numerical, expanded=numerical, expansion_bitwise_identity=True,
                helper_compute=[dict(rank=1, **expert_compute_evidence(profile()))],
                retraction=dict(output=numerical, bitwise_identity=True, helpers_idle=True))


def report(*, count=2, expected=2):
    return dict(status="completed", baseline_ranks=1, delta=1,
                expected_samples=expected, retraction_checked=True,
                samples=[good_sample() for _ in range(count)],
                metrics={"metrics": {"warm_expansion": {"verdict": "insufficient_samples"}}})


@pytest.mark.parametrize("missing", ["gate", "down", "samples"])
def test_transport_or_one_matrix_stage_cannot_prove_expert_compute(missing):
    result = expert_compute_evidence(profile(gate=missing != "gate", down=missing != "down",
                                            sampled=missing != "samples"))
    assert result["passed"] is False
    assert result["first_start_ns"] is None


def test_helper_compute_timestamp_is_gate_up_after_both_stages_are_verified():
    assert expert_compute_evidence(profile())["first_start_ns"] == 100


def test_two_functional_events_do_not_pass_a_twenty_event_latency_gate():
    r = report()
    result = acceptance(r, ("warm_expansion",))
    assert result["functional_passed"] is True
    assert result["performance_budget_passed"] is False
    assert result["overall_passed"] is False
    r["metrics"]["metrics"]["warm_expansion"]["verdict"] = "pass"
    assert acceptance(r, ("warm_expansion", "missing_endpoint"))["overall_passed"] is False


def test_partial_failed_or_empty_runs_never_pass_vacuously():
    assert acceptance(report(count=0), ("warm_expansion",))["functional_passed"] is False
    assert acceptance(report(count=1), ("warm_expansion",))["functional_passed"] is False
    r = report()
    r["status"] = "failed"
    assert acceptance(r, ("warm_expansion",))["functional_passed"] is False


def test_every_added_rank_and_retraction_are_required():
    r = report()
    r["delta"] = 2
    assert acceptance(r, ("warm_expansion",))["helper_compute_passed"] is False
    r["delta"] = 1
    r["samples"][1]["retraction"]["helpers_idle"] = False
    assert acceptance(r, ("warm_expansion",))["functional_passed"] is False


def test_gpu_failure_keeps_completed_samples_and_missing_endpoints(tmp_path):
    r = dict(baseline_ranks=1, delta=1)
    with pytest.raises(RuntimeError, match="helper idle"):
        with recorded_run(tmp_path, r, repeats=2, budget_ms=10, min_samples=20,
                          required_metrics=("warm_expansion",)) as timeline:
            r.update(stage="helper_compute", repeat=1)
            r["samples"].append(good_sample())
            timeline.mark("warm-1", "scale_requested", mode="warm")
            raise RuntimeError("helper idle")
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["status"] == "failed" and saved["passed"] is False
    assert saved["error"] == dict(type="RuntimeError", message="helper idle",
                                  stage="helper_compute", repeat=1)
    assert len(saved["samples"]) == 1
    assert saved["metrics"]["metrics"]["warm_expansion"]["verdict"] == "incomplete"


def test_existing_evidence_cannot_be_overwritten_by_a_retry(tmp_path):
    evidence = tmp_path / "report.json"
    evidence.write_text("original")
    with pytest.raises(FileExistsError):
        with recorded_run(tmp_path, dict(baseline_ranks=1, delta=1), repeats=2,
                          budget_ms=10, min_samples=20, required_metrics=("warm_expansion",)):
            pass
    assert evidence.read_text() == "original"


def test_invalid_partial_timeline_does_not_mask_original_gpu_error(tmp_path):
    r = dict(baseline_ranks=1, delta=1)
    with pytest.raises(RuntimeError, match="original GPU failure"):
        with recorded_run(tmp_path, r, repeats=2, budget_ms=10, min_samples=20,
                          required_metrics=("warm_expansion",)) as timeline:
            timeline.mark("warm-0", "scale_requested", mode="warm")
            timeline.mark("warm-0", "scale_requested", mode="warm")
            raise RuntimeError("original GPU failure")
    saved = json.loads((tmp_path / "report.json").read_text())
    assert "duplicate" in saved["metrics_error"]["message"]
    assert saved["error"]["message"] == "original GPU failure"
    assert saved["overall_passed"] is False


def test_report_serialization_failure_retains_previous_report(tmp_path):
    path = tmp_path / "report.json"
    atomic_json(path, {"complete": False})
    with pytest.raises(TypeError):
        atomic_json(path, {"not_json": object()})
    assert json.loads(path.read_text()) == {"complete": False}
    atomic_json(path, {"finite": False, "rms": float("inf")})
    assert json.loads(path.read_text()) == {"finite": False, "rms": None}


def test_manifest_detects_uncommitted_build_changes_and_skips_result_files(tmp_path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "untracked.cu"
    source.write_text("original")
    before = source_manifest(tmp_path, build_only=True)
    (tmp_path / "result.json").write_text("output")
    assert source_manifest(tmp_path, build_only=True) == before
    source.write_text("modified")
    assert source_manifest(tmp_path, build_only=True)["sha256"] != before["sha256"]


def test_build_provenance_requires_both_source_and_artifact_identity(tmp_path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "kernel.cu"
    source.write_text("current source")
    library, clock = tmp_path / "lib.so", tmp_path / "clock.so"
    library.write_bytes(b"compiled library")
    clock.write_bytes(b"clock probe")
    assert run_provenance(tmp_path, library, clock, {})["build_source_verified"] is False
    atomic_json(library.with_suffix(".build.json"), dict(
        library_sha256=sha256_file(library),
        build_source_sha256=source_manifest(tmp_path, build_only=True)["sha256"]))
    assert run_provenance(tmp_path, library, clock, {})["build_source_verified"] is True
    source.write_text("uncommitted new kernel")
    assert run_provenance(tmp_path, library, clock, {})["build_source_verified"] is False
    source.write_text("current source")
    library.write_bytes(b"stale or different library")
    assert run_provenance(tmp_path, library, clock, {})["build_source_verified"] is False


def test_parent_report_reloads_child_process_timing_boundaries(tmp_path):
    r = dict(baseline_ranks=1, delta=1)
    with recorded_run(tmp_path, r, repeats=1, budget_ms=10, min_samples=1,
                      required_metrics=("cold_expansion",)) as timeline:
        timeline.mark("cold-0", "scale_requested", mode="cold", t_ns=1_000_000)
        Timeline(timeline.path).mark("cold-0", "all_added_ranks_compute_begin",
                                     mode="cold", t_ns=3_000_000)
        r["samples"].append(good_sample())
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["metrics"]["metrics"]["cold_expansion"]["p95_ms"] == 2
    assert saved["overall_passed"] is True
