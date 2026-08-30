import ctypes
import json
from types import SimpleNamespace as NS

import pytest

from tapid.bench.core_profile import (
    CORE_PROFILE_SCHEMA_VERSION,
    CoreProfileLayout,
    compare_scaling,
    decode_core_profile,
    dropped_events,
    duration_summary,
    format_profile_summary,
    make_core_profile_type,
    profile_to_dict,
    queue_summary,
    useful_concurrency,
    write_profile_json,
)


def _agg(count=0, total_ns=0, min_ns=0, max_ns=0):
    return NS(count=count, total_ns=total_ns, min_ns=min_ns, max_ns=max_ns)


def _synthetic_profile():
    empty = _agg()
    op0 = NS(
        dequeue_to_dispatch=_agg(2, 20, 8, 12),
        body=_agg(2, 600, 250, 350),
        retirement=_agg(2, 40, 15, 25),
        retirement_to_next_dequeue=_agg(1, 100, 100, 100),
        jobs_seen=2,
        first_start_ns=1100,
        last_end_ns=1900,
        output_elements=128,
        mnk=4096,
    )
    op1 = NS(
        dequeue_to_dispatch=empty, body=_agg(1, 400, 400, 400),
        retirement=empty, retirement_to_next_dequeue=empty,
        jobs_seen=1,
        first_start_ns=1200, last_end_ns=1600, output_elements=64, mnk=0,
    )
    states0 = NS(
        total_ns=[0, 600, 100, 50, 200, 300],
        longest_ns=[0, 600, 100, 50, 200, 300],
    )
    states1 = NS(
        total_ns=[0, 400, 0, 0, 100, 500],
        longest_ns=[0, 400, 0, 0, 100, 500],
    )
    issuer_func = NS(stage_issue_wall=_agg(2, 100), enqueue=NS(
        attempted=2, published=2, queue_full_retries=0,
        waitlist_full_retries=1, slot_contention_retries=0,
        queue_full_ns=0, waitlist_full_ns=25, slot_contention_ns=0,
    ))
    zero_enqueue = NS(**{name: 0 for name in vars(issuer_func.enqueue)})
    return NS(
        schema_version=CORE_PROFILE_SCHEMA_VERSION,
        mode=1,
        active_waitlist_jobs=0,
        capture_start_ns=1000,
        capture_end_ns=2000,
        concurrent_ctas=[0, 0],
        peak_concurrent_ctas=[4, 2],
        issuer=NS(
            phase=[_agg(1, 10, 10, 10) for _ in range(6)],
            func=[issuer_func, NS(stage_issue_wall=_agg(), enqueue=zero_enqueue)],
            source_poll_misses=3, sop_count=1,
            preissue_reserved_claim=_agg(1, 5, 5, 5),
            preissue_init_scoreboard=_agg(1, 8, 8, 8),
            preissue_threadfence=_agg(1, 2, 2, 2),
            preissue_other=_agg(1, 6, 6, 6),
        ),
        sbw=NS(
            promotion_scan=_agg(1, 50, 50, 50),
            completion_check=_agg(), cleanup=_agg(), inactive_scan=_agg(),
            active_visit_gap=_agg(), readiness_to_promotion=_agg(1, 20, 20, 20),
            promotion_enqueue=zero_enqueue,
            slots_scanned=8, dependencies_ready=1, promoted=1,
            promotion_cas_failures=0, promotion_queue_failures=0,
            all_workers_idle_ns=120, all_workers_idle_longest_ns=60,
            all_workers_idle_entries=2, all_workers_idle_entered_ns=0,
        ),
        workers=[NS(op=[op0, op1], states=states0),
                 NS(op=[op1, op1], states=states1)],
        scoreboards=[NS(peak_active_workers=4, last_visit_ns=1500)],
        events=NS(index=1, dropped=2, records=[NS(
            clock_ns=1500, duration_ns=7, subject_id=4, stage=0xffff,
            type=0, detail=0,
        )]),
    )


def test_duration_and_concurrency_math():
    assert duration_summary(_agg(2, 9, 4, 5))["mean_ns"] == 4.5
    assert duration_summary(_agg()) == {
        "count": 0, "total_ns": 0, "min_ns": 0, "max_ns": 0,
        "mean_ns": 0.0,
    }
    profile = _synthetic_profile()
    assert useful_concurrency(profile) == pytest.approx(1.8)


def test_useful_concurrency_scales_samples_after_cross_worker_aggregation():
    sampled = NS(body=_agg(1, 100), jobs_seen=8)
    unsampled = NS(body=_agg(), jobs_seen=8)
    profile = NS(
        capture_start_ns=1000,
        capture_end_ns=2000,
        workers=[NS(op=[sampled]), NS(op=[unsampled])],
    )
    assert useful_concurrency(profile) == pytest.approx(1.6)


def test_queue_summary_and_dropped_events():
    profile = _synthetic_profile()
    summary = queue_summary(profile)
    assert summary["ready_queues_empty_waitlist_empty_ns"] == 300
    assert summary["ready_queues_empty_waitlist_nonempty_ns"] == 800
    assert summary["longest_empty_waitlist_nonempty_ns"] == 500
    assert dropped_events(profile) is True


def test_profile_dict_is_sparse_named_and_json_native(tmp_path):
    report = profile_to_dict(
        _synthetic_profile(), {0: "dense", 1: "unknown-test"},
        wall_seconds=2e-6, tokens=4,
    )
    assert report["worker"]["useful_cta_concurrency"] == pytest.approx(1.8)
    assert report["worker"]["ops"]["dense"]["body"]["count"] == 3
    assert report["worker"]["ops"]["dense"]["peak_concurrent_ctas"] == 4
    assert report["worker"]["ops"]["dense"]["mean_concurrent_ctas"] == pytest.approx(1.0)
    assert report["worker"]["ops"]["dense"]["output_elements_estimate"] == 192
    assert report["worker"]["ops"]["dense"]["mnk_estimate"] == 4096
    assert report["issuer"]["functions"]["dense"]["issue_rate_jobs_s"] == 20_000_000
    assert report["events"]["dropped"] == 2
    assert json.loads(json.dumps(report))["tokens"] == 4
    assert "TAPID core profile" in format_profile_summary(report)
    out = tmp_path / "profile.json"
    write_profile_json(out, report)
    assert json.loads(out.read_text())["tokens"] == 4


def test_unknown_func_name_and_scaling_ratio():
    report = profile_to_dict(_synthetic_profile(), {}, wall_seconds=1e-6, tokens=4)
    assert "func_0" in report["worker"]["ops"]
    ratios = compare_scaling({32: {"wall_seconds": 2.0}, 64: {"wall_seconds": 5.0}})
    assert ratios["32_to_64"]["wall_ratio"] == 2.5
    assert ratios["32_to_64"]["per_token_ratio"] == 1.25


def test_ctypes_layout_roundtrip_and_schema_rejection():
    layout = CoreProfileLayout(
        schema_version=CORE_PROFILE_SCHEMA_VERSION,
        n_workers=2, func_capacity=2, event_capacity=3,
        scoreboard_map_capacity=2, n_token_buffer=1,
        max_pipeline_stages=2, max_jobs_per_stage=3,
        max_completion_row_groups=2, max_completion_col_groups=2,
    )
    profile_type = make_core_profile_type(layout)
    snapshot = profile_type()
    snapshot.schema_version = CORE_PROFILE_SCHEMA_VERSION
    snapshot.reset_epoch = 7
    snapshot.reset_acks = 3
    snapshot.reset_pause = 1
    snapshot.capture_start_ns = 100
    snapshot.capture_end_ns = 200
    raw = bytes(snapshot)
    decoded = decode_core_profile(raw, layout, expected_size=ctypes.sizeof(profile_type))
    assert decoded.capture_end_ns == 200
    assert decoded.reset_epoch == 7
    assert decoded.reset_acks == 3
    assert decoded.reset_pause == 1
    snapshot.schema_version += 1
    with pytest.raises(ValueError, match="schema"):
        decode_core_profile(bytes(snapshot), layout)


def test_ctypes_layout_decodes_v4_baseline_for_profile_ab():
    layout = CoreProfileLayout(
        schema_version=4, n_workers=2, func_capacity=2, event_capacity=3,
        scoreboard_map_capacity=2, n_token_buffer=1,
        max_pipeline_stages=2, max_jobs_per_stage=3,
        max_completion_row_groups=2, max_completion_col_groups=2,
    )
    profile_type = make_core_profile_type(layout)
    snapshot = profile_type()
    snapshot.schema_version = 4
    decoded = decode_core_profile(
        bytes(snapshot), layout, expected_size=ctypes.sizeof(profile_type))
    assert decoded.schema_version == 4
    assert not hasattr(decoded.sbw, "idle_workers_state")
    assert not hasattr(decoded.scoreboards[0], "current_active_workers")
