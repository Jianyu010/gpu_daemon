from pathlib import Path
import math
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "scripts/benchmark",
           REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prefill_core_profile as profiler


def _required(tmp_path):
    return [
        "--checkpoint", str(tmp_path / "checkpoint"),
        "--reference-dir", str(tmp_path / "reference"),
        "--output-dir", str(tmp_path / "output"),
    ]


@pytest.mark.parametrize(
    ("mode", "value"),
    [("off", 0), ("aggregate", 1), ("sampled", 2)],
)
def test_profile_mode_mapping_and_output_name(tmp_path, mode, value):
    args = profiler.parse_args(_required(tmp_path) + ["--profile-mode", mode])
    assert profiler.PROFILE_MODES[args.profile_mode] == value
    assert profiler.output_filename(4, mode, 2) == (
        f"tokens-0004-mode-{mode}-repeat-02.json"
    )


def test_repeat_and_warmup_validation(tmp_path):
    with pytest.raises(SystemExit):
        profiler.parse_args(_required(tmp_path) + ["--repeats", "0"])
    with pytest.raises(SystemExit):
        profiler.parse_args(_required(tmp_path) + ["--warmups", "-1"])


def test_sampled_mode_rejects_non_debug_token_count():
    with pytest.raises(ValueError, match="sampled"):
        profiler.validate_profile_request("sampled", 32, sampled_max_tokens=4)
    profiler.validate_profile_request("sampled", 4, sampled_max_tokens=4)


def test_exact_token_metadata_rejects_reference_disagreement():
    assert profiler.exact_token_ids([[23066, 23066]], expected_tokens=2) == [23066, 23066]
    with pytest.raises(ValueError, match="token"):
        profiler.exact_token_ids([[23066]], expected_tokens=2)


def test_profile_mode_requires_instrumented_library_except_off():
    profiler.validate_profile_library("off", core_profile_size=0)
    with pytest.raises(ValueError, match="TAPID_TEST_CORE_PROFILE"):
        profiler.validate_profile_library("aggregate", core_profile_size=0)
    assert profiler.measured_modes("paired") == ("off", "aggregate")


def test_diagnostic_threshold_is_not_treated_as_a_correctness_failure():
    metrics = {"rel_rms": 0.0039, "rel_max": 0.0046, "max_abs": 1.0}
    assert profiler.metrics_are_finite(metrics)
    assert profiler.compare.diagnostic_trigger(metrics)
    assert not profiler.metrics_are_finite({**metrics, "rel_rms": math.nan})


def test_trace_dict_reports_ring_wrap_status():
    records = [
        type("Record", (), {
            "round": 4096, "event": 0, "node_kind": 1, "layer_idx": 0,
            "source_dblock": 2, "sink_dblock": 3, "pc": 4, "pc_out": 5,
            "batch_id": 6, "clock_ns": 100, "sm_clock": 200,
        })(),
    ]
    trace = profiler._trace_dict(records)
    assert trace["wrapped"] is True
    assert trace["overwritten_records"] == 4096
    assert trace["dropped"] == trace["overwritten_records"]
