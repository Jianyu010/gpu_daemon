"""Decode and summarize the test-only TAPID core profiler sidecar.

The device snapshot is intentionally a plain, separately allocated blob.  This
module mirrors that blob for inspection, then converts it to sparse JSON so the
large fixed-capacity arrays do not dominate benchmark artifacts.
"""

from __future__ import annotations

import ctypes
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


CORE_PROFILE_SCHEMA_VERSION = 6

ISSUER_PHASE_NAMES = (
    "source_poll", "sink_claim", "scoreboard_claim", "plan_and_bind",
    "pre_issue", "stage_issue",
)
WORKER_STATE_NAMES = (
    "inactive", "worker_op", "promotion_ready", "job_ready",
    "ready_queues_empty_waitlist_empty",
    "ready_queues_empty_waitlist_nonempty",
)
EVENT_NAMES = (
    "job_queue_became_empty", "job_queue_became_nonempty",
    "promotion_queue_became_empty", "promotion_queue_became_nonempty",
    "waitlist_became_empty", "waitlist_became_nonempty",
    "long_issuer_wait", "long_promotion_lag", "long_worker_gap",
)
MODE_NAMES = {0: "off", 1: "aggregate", 2: "sampled_events"}


_TRACE_NAMES = {
    0: "Issue", 10: "ParkPublish", 12: "StampComplete", 14: "StampStart",
    15: "FirstJobStart", 16: "LastJobEnd",
}


def _trace_value(record, name, default=None):
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _trace_event_name(record):
    event = _trace_value(record, "event")
    if isinstance(event, str):
        return event
    if event is None:
        event = _trace_value(record, "type")
    return _TRACE_NAMES.get(int(event), f"event_{int(event)}")


def _trace_row(record):
    return {
        name: int(_trace_value(record, name, 0) or 0)
        for name in ("round", "source_dblock", "sink_dblock", "pc", "pc_out", "batch_id", "node_kind", "layer_idx", "clock_ns")
    } | {"event": _trace_event_name(record)}


def _critical_path_percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _critical_path_stats(rows):
    fields = (
        "issue_to_stamp_start_ns", "stamp_ns", "stamp_complete_to_first_job_ns",
        "worker_span_ns", "last_job_to_park_publish_ns", "ready_to_next_issue_ns",
        "last_job_to_next_issue_ns",
    )
    result = {}
    for field in fields:
        values = [int(row[field]) for row in rows if row.get(field) is not None]
        if not values:
            result[field] = None
            continue
        result[field] = {
            "count": len(values), "min_ns": min(values),
            "median_ns": statistics.median(values),
            "p95_ns": _critical_path_percentile(values, 0.95),
            "max_ns": max(values),
        }
    return result


def correlate_critical_path(records, *, token_count=None):
    """Correlate issuer, worker, and publication trace records by lineage.

    The trace ring is a concurrent stream, so round order is retained only for
    diagnostics.  All timing matches use globaltimer order plus the batch and
    block/PC lineage carried by each record.  Unmatched boundaries stay null in
    the raw rows and are counted in ``completeness``.
    """
    trace = sorted((_trace_row(record) for record in records), key=lambda row: row["clock_ns"])
    if any(row["clock_ns"] < 0 for row in trace):
        raise ValueError("critical-path trace contains a negative timestamp")

    issues = [row for row in trace if row["event"] == "Issue"]
    starts = [row for row in trace if row["event"] == "StampStart"]
    completes = [row for row in trace if row["event"] == "StampComplete"]
    first_jobs = [row for row in trace if row["event"] == "FirstJobStart"]
    last_jobs = [row for row in trace if row["event"] == "LastJobEnd"]
    publishes = [row for row in trace if row["event"] == "ParkPublish"]

    def same_step(left, right):
        return (
            left["batch_id"] == right["batch_id"] and
            left["source_dblock"] == right["source_dblock"] and
            left["sink_dblock"] == right["sink_dblock"] and
            left["pc"] == right["pc"] and left["pc_out"] == right["pc_out"]
        )

    invalid = 0xFFFFFFFF
    used = {"stamp_start": set(), "stamp_complete": set(), "first_job": set(),
            "last_job": set(), "publish": set()}

    def next_match(candidates, predicate, after, kind=None):
        for index, candidate in enumerate(candidates):
            if kind is not None and index in used[kind]:
                continue
            if candidate["clock_ns"] > after and predicate(candidate):
                if kind is not None:
                    used[kind].add(index)
                return candidate
        return None

    def worker_lineage(issue, item):
        return (
            item["batch_id"] == issue["batch_id"] and
            item["source_dblock"] in (invalid, issue["source_dblock"]) and
            item["sink_dblock"] in (invalid, issue["sink_dblock"]) and
            item["pc"] in (invalid, issue["pc"]) and
            item["pc_out"] == issue["pc_out"]
        )

    rows = []
    for issue in issues:
        matching_starts = [item for item in starts if same_step(issue, item)]
        if any(item["clock_ns"] <= issue["clock_ns"] for item in matching_starts):
            raise ValueError("critical-path trace contains a negative interval")
        matching_completes = [item for item in completes if same_step(issue, item)]
        if any(item["clock_ns"] <= issue["clock_ns"] for item in matching_completes):
            raise ValueError("critical-path trace contains a negative interval")
        start = next_match(
            starts, lambda item: same_step(issue, item), issue["clock_ns"],
            "stamp_start")
        if start is not None and any(
            item["clock_ns"] <= start["clock_ns"] for item in matching_completes
        ):
            raise ValueError("critical-path trace contains a negative interval")
        complete = next_match(
            completes,
            lambda item: same_step(issue, item),
            start["clock_ns"] if start else issue["clock_ns"],
            "stamp_complete",
        )
        worker_candidates = [item for item in first_jobs if worker_lineage(issue, item)]
        last_candidates = [item for item in last_jobs if worker_lineage(issue, item)]
        publish_candidates = [item for item in publishes if (
            item["batch_id"] == issue["batch_id"] and
            item["sink_dblock"] == issue["sink_dblock"] and
            item["pc_out"] == issue["pc_out"]
        )]
        first = next_match(
            first_jobs,
            lambda item: worker_lineage(issue, item),
            complete["clock_ns"] if complete else issue["clock_ns"],
            "first_job",
        )
        if complete is not None and any(
            item["clock_ns"] <= complete["clock_ns"] for item in worker_candidates
        ):
            raise ValueError("critical-path trace contains a negative interval")
        last = next_match(
            last_jobs,
            lambda item: worker_lineage(issue, item),
            first["clock_ns"] if first else (complete["clock_ns"] if complete else issue["clock_ns"]),
            "last_job",
        )
        if first is not None and any(
            item["clock_ns"] <= first["clock_ns"] for item in last_candidates
        ):
            raise ValueError("critical-path trace contains a negative interval")
        publish = next_match(
            publishes,
            lambda item: (
                item["batch_id"] == issue["batch_id"] and
                item["sink_dblock"] == issue["sink_dblock"] and
                item["pc_out"] == issue["pc_out"]
            ),
            last["clock_ns"] if last else (first["clock_ns"] if first else issue["clock_ns"]),
            "publish",
        )
        if last is not None and any(
            item["clock_ns"] <= last["clock_ns"] for item in publish_candidates
        ):
            raise ValueError("critical-path trace contains a negative interval")
        next_issue = None
        if publish is not None:
            next_issue = next_match(
                issues,
                lambda item: (
                    item["batch_id"] == publish["batch_id"] and
                    item["source_dblock"] == publish["sink_dblock"] and
                    (publish["pc_out"] == invalid or item["pc"] == publish["pc_out"])
                ),
                publish["clock_ns"],
                # Issue records are not consumed: one issue is the row for the
                # next SOP and also the successor anchor for its predecessor.
            )

        def delta(left, right):
            if left is None or right is None:
                return None
            value = right["clock_ns"] - left["clock_ns"]
            if value < 0:
                raise ValueError("critical-path trace contains a negative interval")
            return value

        row = {
            "batch_id": issue["batch_id"], "pc": issue["pc"], "pc_out": issue["pc_out"],
            "source_dblock": issue["source_dblock"], "sink_dblock": issue["sink_dblock"],
            "node_kind": issue["node_kind"], "layer_idx": issue["layer_idx"],
            "token_count": int(token_count) if token_count is not None else None,
            "issue_clock_ns": issue["clock_ns"],
            "issue_to_stamp_start_ns": delta(issue, start),
            "stamp_ns": delta(start, complete),
            "stamp_complete_to_first_job_ns": delta(complete, first),
            "worker_span_ns": delta(first, last),
            "last_job_to_park_publish_ns": delta(last, publish),
            "ready_to_next_issue_ns": delta(publish, next_issue),
            "last_job_to_next_issue_ns": delta(last, next_issue),
            "complete": all(value is not None for value in (
                start, complete, first, last, publish, next_issue,
            )),
        }
        rows.append(row)

    missing = {field: sum(row[field] is None for row in rows) for field in (
        "issue_to_stamp_start_ns", "stamp_ns", "stamp_complete_to_first_job_ns",
        "worker_span_ns", "last_job_to_park_publish_ns", "ready_to_next_issue_ns",
        "last_job_to_next_issue_ns",
    )}
    by_node = {}
    for node_kind in sorted({row["node_kind"] for row in rows}):
        group = [row for row in rows if row["node_kind"] == node_kind]
        by_node[str(node_kind)] = {"count": len(group), **_critical_path_stats(group)}
    by_tokens = {}
    if token_count is not None:
        by_tokens[str(int(token_count))] = {"count": len(rows), **_critical_path_stats(rows)}
    return {
        "rows": rows,
        "completeness": {
            "total": len(rows), "complete": sum(row["complete"] for row in rows),
            "incomplete": sum(not row["complete"] for row in rows),
            "missing": missing,
        },
        "summary": {"by_node_kind": by_node, "by_token_count": by_tokens},
    }


@dataclass(frozen=True)
class CoreProfileLayout:
    schema_version: int
    n_workers: int
    func_capacity: int
    event_capacity: int
    scoreboard_map_capacity: int
    n_token_buffer: int
    max_pipeline_stages: int
    max_jobs_per_stage: int
    max_completion_row_groups: int
    max_completion_col_groups: int

    @classmethod
    def from_abi(cls, abi) -> "CoreProfileLayout":
        values = abi.core_profile_layout
        if not values:
            raise ValueError("library was built without TAPID_TEST_CORE_PROFILE")
        if len(values) != 8:
            raise ValueError(f"core profile layout has {len(values)} values, expected 8")
        # The two general ABI caps are already validated by Abi.
        from .abi import N_TOKEN_BUFFER, MAX_PIPELINE_STAGES
        return cls(
            schema_version=values[0], n_workers=values[1],
            func_capacity=values[2], event_capacity=values[3],
            scoreboard_map_capacity=values[4],
            n_token_buffer=abi[N_TOKEN_BUFFER],
            max_pipeline_stages=abi[MAX_PIPELINE_STAGES],
            max_jobs_per_stage=values[5],
            max_completion_row_groups=values[6],
            max_completion_col_groups=values[7],
        )


class DurationAggregate(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint64), ("total_ns", ctypes.c_uint64),
        ("min_ns", ctypes.c_uint64), ("max_ns", ctypes.c_uint64),
    ]


class EnqueueProbe(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "attempted", "published", "queue_full_retries",
        "waitlist_full_retries", "slot_contention_retries", "queue_full_ns",
        "waitlist_full_ns", "slot_contention_ns",
    )]


class IssuerFuncProfile(ctypes.Structure):
    _fields_ = [("stage_issue_wall", DurationAggregate), ("enqueue", EnqueueProbe)]


# Issue #187 TP2 inflight: per-reason JobIssuer failure counters (H1). Mirrors
# CoreIssueFailProbe in include/core/shared/core_profile.cuh.
class IssueFailProbe(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "gather", "budget_starve", "sink_claim", "scoreboard", "bind_reserved",
        "work_slab", "fanout", "tile_plan",
    )]


# Issue #187 follow-up (tpsb-gscan): per-FetchHighestPcReady gather-readiness
# scan probe. Mirrors CoreGatherScanProbe in core_profile.cuh.
class GatherScanProbe(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "fetch_calls", "loop_iterations", "blocks_examined", "ready_candidates",
        "gather_candidates", "gather_slot_loads", "claim_slot_loads", "scan_ns",
    )]


class SbwProfile(ctypes.Structure):
    _fields_ = [
        ("promotion_scan", DurationAggregate),
        ("completion_check", DurationAggregate),
        ("cleanup", DurationAggregate),
        ("inactive_scan", DurationAggregate),
        ("active_visit_gap", DurationAggregate),
        ("readiness_to_promotion", DurationAggregate),
        ("promotion_enqueue", EnqueueProbe),
        ("slots_scanned", ctypes.c_uint64),
        ("dependencies_ready", ctypes.c_uint64),
        ("promoted", ctypes.c_uint64),
        ("promotion_cas_failures", ctypes.c_uint64),
        ("promotion_queue_failures", ctypes.c_uint64),
        ("all_workers_idle_ns", ctypes.c_uint64),
        ("all_workers_idle_longest_ns", ctypes.c_uint64),
        ("all_workers_idle_entries", ctypes.c_uint64),
        ("all_workers_idle_entered_ns", ctypes.c_uint64),
    ]


class WorkerOpProfile(ctypes.Structure):
    _fields_ = [
        ("dequeue_to_dispatch", DurationAggregate),
        ("body", DurationAggregate),
        ("retirement", DurationAggregate),
        ("retirement_to_next_dequeue", DurationAggregate),
        ("jobs_seen", ctypes.c_uint64),
        ("first_start_ns", ctypes.c_uint64),
        ("last_end_ns", ctypes.c_uint64),
        ("output_elements", ctypes.c_uint64),
        ("mnk", ctypes.c_uint64),
    ]


class StateDurations(ctypes.Structure):
    _fields_ = [
        ("total_ns", ctypes.c_uint64 * len(WORKER_STATE_NAMES)),
        ("longest_ns", ctypes.c_uint64 * len(WORKER_STATE_NAMES)),
    ]


class StateTracker(ctypes.Structure):
    _fields_ = [("state", ctypes.c_uint8), ("entered_ns", ctypes.c_uint64)]


class ScoreboardMapEntry(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_size_t), ("scoreboard_index", ctypes.c_uint16),
        ("_pad0", ctypes.c_uint16), ("_pad1", ctypes.c_uint32),
    ]


class ProfileEvent(ctypes.Structure):
    _fields_ = [
        ("clock_ns", ctypes.c_uint64), ("duration_ns", ctypes.c_uint64),
        ("subject_id", ctypes.c_uint32), ("stage", ctypes.c_uint16),
        ("type", ctypes.c_uint8), ("detail", ctypes.c_uint8),
    ]


def make_core_profile_type(layout: CoreProfileLayout):
    """Build the naturally aligned ctypes mirror for one compiled layout."""
    class IssuerProfile(ctypes.Structure):
        _fields_ = [
            ("phase", DurationAggregate * len(ISSUER_PHASE_NAMES)),
            ("func", IssuerFuncProfile * layout.func_capacity),
            ("source_poll_misses", ctypes.c_uint64),
            ("sop_count", ctypes.c_uint64),
            ("preissue_reserved_claim", DurationAggregate),
            ("preissue_init_scoreboard", DurationAggregate),
            ("preissue_threadfence", DurationAggregate),
            ("preissue_other", DurationAggregate),
            ("issue_fail", IssueFailProbe),
            ("gather_scan", GatherScanProbe),
        ]

    class WorkerProfile(ctypes.Structure):
        _fields_ = [
            ("op", WorkerOpProfile * layout.func_capacity),
            ("states", StateDurations), ("tracker", StateTracker),
            ("last_retirement_ns", ctypes.c_uint64),
            ("last_retired_func", ctypes.c_uint8),
            ("_pad", ctypes.c_uint8 * 7),
        ]

    class ScoreboardProfile(ctypes.Structure):
        _fields_ = [
            ("tile_ready_ns", (ctypes.c_uint64 * layout.max_jobs_per_stage)
                              * layout.max_pipeline_stages),
            ("row_ready_ns", (ctypes.c_uint64 * layout.max_completion_row_groups)
                             * layout.max_pipeline_stages),
            ("col_ready_ns", (ctypes.c_uint64 * layout.max_completion_col_groups)
                             * layout.max_pipeline_stages),
            ("stage_ready_ns", ctypes.c_uint64 * layout.max_pipeline_stages),
            ("first_job_start_ns", ctypes.c_uint64),
            ("last_job_end_ns", ctypes.c_uint64),
            ("last_visit_ns", ctypes.c_uint64),
            ("peak_active_workers", ctypes.c_uint32),
            ("_pad", ctypes.c_uint32),
        ]

    class EventRing(ctypes.Structure):
        _fields_ = [
            ("records", ProfileEvent * layout.event_capacity),
            ("index", ctypes.c_uint32), ("dropped", ctypes.c_uint32),
        ]

    class CoreProfile(ctypes.Structure):
        _fields_ = [
            ("schema_version", ctypes.c_uint32), ("mode", ctypes.c_uint32),
            ("active_waitlist_jobs", ctypes.c_uint32), ("_pad0", ctypes.c_uint32),
            ("capture_start_ns", ctypes.c_uint64),
            ("capture_end_ns", ctypes.c_uint64),
            ("concurrent_ctas", ctypes.c_uint32 * layout.func_capacity),
            ("peak_concurrent_ctas", ctypes.c_uint32 * layout.func_capacity),
            ("issuer", IssuerProfile), ("sbw", SbwProfile),
            ("workers", WorkerProfile * layout.n_workers),
            ("scoreboard_map", ScoreboardMapEntry * layout.scoreboard_map_capacity),
            ("scoreboards", ScoreboardProfile * layout.n_token_buffer),
            ("events", EventRing),
        ]

    CoreProfile.layout = layout
    return CoreProfile


def decode_core_profile(raw: bytes, layout: CoreProfileLayout, expected_size=None):
    profile_type = make_core_profile_type(layout)
    actual = ctypes.sizeof(profile_type)
    if expected_size is not None and actual != expected_size:
        raise ValueError(f"core profile ctypes size {actual} != library size {expected_size}")
    if len(raw) != actual:
        raise ValueError(f"core profile blob has {len(raw)} bytes, expected {actual}")
    snapshot = profile_type.from_buffer_copy(raw)
    if int(snapshot.schema_version) != layout.schema_version:
        raise ValueError(
            f"core profile schema {snapshot.schema_version} != expected "
            f"{layout.schema_version}"
        )
    return snapshot


def duration_summary(agg) -> dict:
    count = int(agg.count)
    total = int(agg.total_ns)
    return {
        "count": count, "total_ns": total, "min_ns": int(agg.min_ns),
        "max_ns": int(agg.max_ns), "mean_ns": total / count if count else 0.0,
    }


def _empty_agg():
    class _A:
        count = 0
        total_ns = 0
        min_ns = 0
        max_ns = 0
    return _A()


def _aggregate_durations(aggregates) -> dict:
    count = total = maximum = 0
    minimum = 0
    for agg in aggregates:
        n = int(agg.count)
        count += n
        total += int(agg.total_ns)
        if n:
            candidate = int(agg.min_ns)
            minimum = candidate if minimum == 0 else min(minimum, candidate)
            maximum = max(maximum, int(agg.max_ns))
    return {
        "count": count, "total_ns": total, "min_ns": minimum,
        "max_ns": maximum, "mean_ns": total / count if count else 0.0,
    }


def _enqueue_dict(probe) -> dict:
    return {name: int(getattr(probe, name)) for name, _ in EnqueueProbe._fields_}


def _func_names(registry_names) -> Mapping[int, str]:
    if registry_names is None:
        return {}
    if isinstance(registry_names, Mapping):
        return {int(k): str(v) for k, v in registry_names.items()}
    return {int(i): str(name) for plane, i, name in registry_names if plane == "WorkerOp"}


def useful_concurrency(profile) -> float:
    span = int(profile.capture_end_ns) - int(profile.capture_start_ns)
    if span <= 0:
        return 0.0
    body_ns = 0.0
    capacity = min((len(worker.op) for worker in profile.workers), default=0)
    for func in range(capacity):
        ops = [worker.op[func] for worker in profile.workers]
        samples = sum(int(op.body.count) for op in ops)
        jobs_seen = sum(int(getattr(op, "jobs_seen", op.body.count)) for op in ops)
        scale = jobs_seen / samples if samples else 0.0
        body_ns += sum(int(op.body.total_ns) for op in ops) * scale
    return body_ns / span


def queue_summary(profile) -> dict:
    empty = WORKER_STATE_NAMES.index("ready_queues_empty_waitlist_empty")
    waiting = WORKER_STATE_NAMES.index("ready_queues_empty_waitlist_nonempty")
    return {
        "ready_queues_empty_waitlist_empty_ns": sum(
            int(w.states.total_ns[empty]) for w in profile.workers),
        "ready_queues_empty_waitlist_nonempty_ns": sum(
            int(w.states.total_ns[waiting]) for w in profile.workers),
        "longest_empty_waitlist_empty_ns": max(
            (int(w.states.longest_ns[empty]) for w in profile.workers), default=0),
        "longest_empty_waitlist_nonempty_ns": max(
            (int(w.states.longest_ns[waiting]) for w in profile.workers), default=0),
    }


def _worker_state_summary(profile) -> dict:
    return {
        name: {
            "total_ns": sum(int(w.states.total_ns[index]) for w in profile.workers),
            "longest_ns": max(
                (int(w.states.longest_ns[index]) for w in profile.workers), default=0
            ),
        }
        for index, name in enumerate(WORKER_STATE_NAMES)
    }


def _scoreboard_summary(profile) -> list:
    out = []
    for i, sb in enumerate(profile.scoreboards):
        out.append({
            "scoreboard_index": i,
            "peak_active_workers": int(getattr(sb, "peak_active_workers", 0)),
            "last_visit_ns": int(getattr(sb, "last_visit_ns", 0)),
            "first_job_start_ns": int(getattr(sb, "first_job_start_ns", 0)),
            "last_job_end_ns": int(getattr(sb, "last_job_end_ns", 0)),
        })
    return out


def dropped_events(profile) -> bool:
    return int(profile.events.dropped) != 0


def _worker_ops(profile, names) -> dict:
    out = {}
    capture_span_ns = max(
        0, int(profile.capture_end_ns) - int(profile.capture_start_ns))
    capacity = min((len(w.op) for w in profile.workers), default=0)
    for func in range(capacity):
        ops = [worker.op[func] for worker in profile.workers]
        jobs_seen = sum(
            int(getattr(op, "jobs_seen", op.body.count)) for op in ops
        )
        if not jobs_seen and not any(
            int(op.body.count) or int(op.dequeue_to_dispatch.count) for op in ops
        ):
            continue
        name = names.get(func, f"func_{func}")
        first = [int(op.first_start_ns) for op in ops if int(op.first_start_ns)]
        body = _aggregate_durations(op.body for op in ops)
        sample_scale = jobs_seen / body["count"] if body["count"] else 0.0
        body_total_ns_estimate = body["total_ns"] * sample_scale
        output_elements = sum(int(op.output_elements) for op in ops)
        mnk = sum(int(op.mnk) for op in ops)
        # Issue #122 per-SOP profile: keep the 89-entry per-worker split so
        # each worker's contribution to the operator is visible. A worker
        # with no jobs on this func has count==0 and is included as a
        # zero-row, so the per_worker list always has layout.n_workers entries
        # (with NaN-safe zeros for idle workers).
        per_worker = []
        for worker_id, op in enumerate(ops):
            body_agg = op.body
            per_worker.append({
                "worker_id": worker_id,
                "jobs_seen": int(getattr(op, "jobs_seen", body_agg.count)),
                "timing_samples": int(body_agg.count),
                "body_total_ns": int(body_agg.total_ns),
                "body_min_ns": int(body_agg.min_ns),
                "body_max_ns": int(body_agg.max_ns),
                "body_mean_ns": (
                    int(body_agg.total_ns) / int(body_agg.count)
                    if body_agg.count else 0.0
                ),
                "dequeue_to_dispatch_total_ns":
                    int(op.dequeue_to_dispatch.total_ns),
                "retirement_total_ns": int(op.retirement.total_ns),
                "first_start_ns": int(op.first_start_ns),
                "last_end_ns": int(op.last_end_ns),
            })
        out[name] = {
            "func_id": func,
            "jobs_seen": jobs_seen,
            "timing_samples": body["count"],
            "sample_scale": sample_scale,
            "peak_concurrent_ctas": int(profile.peak_concurrent_ctas[func]) if func < len(profile.peak_concurrent_ctas) else 0,
            "mean_concurrent_ctas": (
                body_total_ns_estimate / capture_span_ns
                if capture_span_ns else 0.0
            ),
            "dequeue_to_dispatch": _aggregate_durations(
                op.dequeue_to_dispatch for op in ops),
            "body": body,
            "body_total_ns_estimate": body_total_ns_estimate,
            "retirement": _aggregate_durations(op.retirement for op in ops),
            "retirement_to_next_dequeue": _aggregate_durations(
                op.retirement_to_next_dequeue for op in ops),
            "first_start_ns": min(first) if first else 0,
            "last_end_ns": max((int(op.last_end_ns) for op in ops), default=0),
            "output_elements_sampled": output_elements,
            "output_elements_estimate": output_elements * sample_scale,
            "mnk_sampled": mnk,
            "mnk_estimate": mnk * sample_scale,
            "per_worker": per_worker,
        }
    return out


def _events(profile) -> dict:
    capacity = len(profile.events.records)
    written = int(profile.events.index)
    records = []
    for event in profile.events.records[:min(written, capacity)]:
        kind = int(event.type)
        records.append({
            "clock_ns": int(event.clock_ns), "duration_ns": int(event.duration_ns),
            "subject_id": int(event.subject_id), "stage": int(event.stage),
            "type": EVENT_NAMES[kind] if kind < len(EVENT_NAMES) else f"event_{kind}",
            "detail": int(event.detail),
        })
    return {"written": written, "dropped": int(profile.events.dropped), "records": records}


def profile_to_dict(profile, registry_names=None, wall_seconds=None, tokens=None) -> dict:
    schema = int(profile.schema_version)
    if schema != CORE_PROFILE_SCHEMA_VERSION:
        raise ValueError(f"unsupported core profile schema {schema}")
    names = _func_names(registry_names)
    issuer_functions = {}
    for func, item in enumerate(profile.issuer.func):
        issue = duration_summary(item.stage_issue_wall)
        enqueue = _enqueue_dict(item.enqueue)
        if issue["count"] == 0 and not any(enqueue.values()):
            continue
        key = names.get(func, f"func_{func}")
        issuer_functions[key] = {
            "func_id": func, "stage_issue_wall": issue, "enqueue": enqueue,
            "issue_rate_jobs_s": (
                enqueue["published"] * 1e9 / issue["total_ns"]
                if issue["total_ns"] else 0.0
            ),
        }
    sbw = profile.sbw
    report = {
        "schema_version": schema,
        "mode": MODE_NAMES.get(int(profile.mode), f"mode_{int(profile.mode)}"),
        "tokens": int(tokens) if tokens is not None else None,
        "wall_seconds": float(wall_seconds) if wall_seconds is not None else None,
        "capture_start_ns": int(profile.capture_start_ns),
        "capture_end_ns": int(profile.capture_end_ns),
        "capture_span_ns": max(0, int(profile.capture_end_ns) - int(profile.capture_start_ns)),
        "issuer": {
            "phases": {name: duration_summary(profile.issuer.phase[i])
                       for i, name in enumerate(ISSUER_PHASE_NAMES)},
            "source_poll_misses": int(profile.issuer.source_poll_misses),
            "sop_count": int(profile.issuer.sop_count),
            "functions": issuer_functions,
            "preissue_reserved_claim": duration_summary(
                getattr(profile.issuer, "preissue_reserved_claim", _empty_agg())),
            "preissue_init_scoreboard": duration_summary(
                getattr(profile.issuer, "preissue_init_scoreboard", _empty_agg())),
            "preissue_threadfence": duration_summary(
                getattr(profile.issuer, "preissue_threadfence", _empty_agg())),
            "preissue_other": duration_summary(
                getattr(profile.issuer, "preissue_other", _empty_agg())),
            "issue_fail": {
                name: int(getattr(profile.issuer.issue_fail, name, 0))
                for name, _ in IssueFailProbe._fields_
            } if hasattr(profile.issuer, "issue_fail") else {},
            "gather_scan": {
                name: int(getattr(profile.issuer.gather_scan, name, 0))
                for name, _ in GatherScanProbe._fields_
            } if hasattr(profile.issuer, "gather_scan") else {},
        },
        "sbw": {
            name: duration_summary(getattr(sbw, name)) for name in (
                "promotion_scan", "completion_check", "cleanup", "inactive_scan",
                "active_visit_gap", "readiness_to_promotion")
        },
        "scoreboards": _scoreboard_summary(profile),
        "worker": {
            "useful_cta_concurrency": useful_concurrency(profile),
            "ops": _worker_ops(profile, names),
            "states": _worker_state_summary(profile),
            "queue_states": queue_summary(profile),
        },
        "events": _events(profile),
    }
    report["sbw"].update({
        "promotion_enqueue": _enqueue_dict(sbw.promotion_enqueue),
        "slots_scanned": int(getattr(sbw, "slots_scanned", 0)),
        "dependencies_ready": int(getattr(sbw, "dependencies_ready", 0)),
        "promoted": int(getattr(sbw, "promoted", 0)),
        "promotion_cas_failures": int(getattr(sbw, "promotion_cas_failures", 0)),
        "promotion_queue_failures": int(getattr(sbw, "promotion_queue_failures", 0)),
        "all_workers_idle_ns": int(getattr(sbw, "all_workers_idle_ns", 0)),
        "all_workers_idle_longest_ns": int(getattr(sbw, "all_workers_idle_longest_ns", 0)),
        "all_workers_idle_entries": int(getattr(sbw, "all_workers_idle_entries", 0)),
    })
    return report


def format_profile_summary(report: dict) -> str:
    wall = report.get("wall_seconds")
    wall_text = f"{wall:.6f}s" if wall is not None else "n/a"
    queue = report["worker"]["queue_states"]
    ops = sorted(
        report["worker"]["ops"].items(),
        key=lambda item: item[1]["body"]["total_ns"], reverse=True,
    )[:8]
    lines = [
        f"TAPID core profile: {report.get('tokens', '?')} tokens, {wall_text}, "
        f"mode={report['mode']}",
        f"capture={report['capture_span_ns'] / 1e9:.6f}s, useful CTA concurrency="
        f"{report['worker']['useful_cta_concurrency']:.2f}",
        "top WorkerOP body totals:",
    ]
    lines.extend(
        f"  {name}: {item['body_total_ns_estimate'] / 1e9:.6f}s est / "
        f"{item['jobs_seen']} jobs ({item['timing_samples']} samples) / "
        f"peak {item.get('peak_concurrent_ctas', 0)} CTAs / "
        f"mean {item.get('mean_concurrent_ctas', 0.0):.2f} CTAs"
        for name, item in ops
    )
    lines.append(
        "queue-empty CTA-time: waitlist empty "
        f"{queue['ready_queues_empty_waitlist_empty_ns'] / 1e9:.6f}s, "
        f"waitlist nonempty {queue['ready_queues_empty_waitlist_nonempty_ns'] / 1e9:.6f}s"
    )
    lines.append(
        f"SBW: {report['sbw']['promoted']} promoted, "
        f"readiness lag total {report['sbw']['readiness_to_promotion']['total_ns'] / 1e9:.6f}s"
    )
    all_idle_ns = report["sbw"].get("all_workers_idle_ns", 0)
    all_idle_longest = report["sbw"].get("all_workers_idle_longest_ns", 0)
    all_idle_entries = report["sbw"].get("all_workers_idle_entries", 0)
    peak_workers = max(
        (entry["peak_active_workers"] for entry in report.get("scoreboards", [])),
        default=0,
    )
    lines.append(
        f"all-workers-idle: total {all_idle_ns / 1e9:.6f}s, "
        f"longest {all_idle_longest / 1e9:.6f}s, entries {all_idle_entries}"
    )
    lines.append(f"peak concurrent workers (any scoreboard): {peak_workers}")
    if report["events"]["dropped"]:
        lines.append(f"sampled events dropped: {report['events']['dropped']}")
    return "\n".join(lines)


def compare_scaling(reports_by_tokens: Mapping[int, dict]) -> dict:
    ordered = sorted((int(tokens), report) for tokens, report in reports_by_tokens.items())
    result = {}
    for (a_tokens, a), (b_tokens, b) in zip(ordered, ordered[1:]):
        a_wall = float(a["wall_seconds"])
        b_wall = float(b["wall_seconds"])
        result[f"{a_tokens}_to_{b_tokens}"] = {
            "wall_ratio": b_wall / a_wall if a_wall else 0.0,
            "token_ratio": b_tokens / a_tokens,
            "per_token_ratio": ((b_wall / b_tokens) / (a_wall / a_tokens))
                               if a_wall and a_tokens and b_tokens else 0.0,
        }
    return result


def write_profile_json(path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
