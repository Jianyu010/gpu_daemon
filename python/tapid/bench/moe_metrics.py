"""Auditable migration/expansion timelines. Missing boundaries never become zero.

Host wall time is CLOCK_MONOTONIC. GPU timestamps must be calibrated to that
clock (with lower/upper bounds), or paired on the same GPU clock domain.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import time

SCHEMA = "tapid.moe.timeline.v1"
SPANS = {
    "weight_transfer": ("weights_copy_begin", "weights_copy_end"),
    "weight_service_ready": ("weights_copy_begin", "router_publish_end"),
    "token_transfer": ("token_send_begin", "token_arrive"),
    "token_queue": ("token_arrive", "expert_compute_begin"),
    "hot_detection": ("hotspot_injected", "hotspot_detected"),
    "hot_decision": ("hotspot_detected", "scheduling_decision"),
    "hot_response": ("hotspot_detected", "first_helper_compute_begin"),
    "hot_end_to_end": ("hotspot_injected", "first_helper_compute_begin"),
    "warm_expansion": ("scale_requested", "all_added_ranks_compute_begin"),
    "warm_capacity_ready": ("scale_requested", "all_added_ranks_ready"),
    "cold_expansion": ("scale_requested", "all_added_ranks_compute_begin"),
    "cold_capacity_ready": ("scale_requested", "all_added_ranks_ready"),
    "cold_drain": ("old_runtime_drain_begin", "old_runtime_drain_end"),
    "cold_process_start": ("process_spawn", "process_imports_ready"),
    "cold_runtime_start": ("runtime_open_begin", "runtime_open_end"),
    "cold_weights_load": ("model_load_begin", "model_load_end"),
    "program_restore": ("program_restore_begin", "program_restore_end"),
    "capture_prepare": ("capture_prepare_begin", "capture_prepare_end"),
    "warm_ready_to_compute": ("all_added_ranks_ready", "all_added_ranks_compute_begin"),
    "replica_retract": ("replica_retract_begin", "replica_retract_end"),
}


class Timeline:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = []

    def mark(self, operation_id, event, *, t_ns=None, t_lower_ns=None,
             clock_domain="host_monotonic", **fields):
        row = dict(fields, schema=SCHEMA, operation_id=str(operation_id),
                   event=event, t_ns=time.perf_counter_ns() if t_ns is None else int(t_ns),
                   clock_domain=clock_domain)
        if t_lower_ns is not None:
            row["t_lower_ns"] = int(t_lower_ns)
        validate_event(row)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        self.events.append(row)
        return row


def validate_event(row):
    if row.get("schema") != SCHEMA or not row.get("operation_id") or not row.get("event"):
        raise ValueError("event needs schema, operation_id and event name")
    if not row.get("clock_domain") or not isinstance(row.get("t_ns"), int) or row["t_ns"] < 0:
        raise ValueError("event needs a nonnegative integer timestamp and clock domain")
    low = row.get("t_lower_ns", row["t_ns"])
    if not isinstance(low, int) or low < 0 or low > row["t_ns"]:
        raise ValueError("invalid timestamp uncertainty bounds")


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * fraction
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def distribution(values):
    return {"count": len(values), "p50_ms": percentile(values, .5),
            "p95_ms": percentile(values, .95), "p99_ms": percentile(values, .99),
            "max_ms": max(values) if values else None}


def analyse(events, *, budget_ms=10.0, min_samples=20):
    if budget_ms <= 0 or min_samples < 1:
        raise ValueError("positive budget and minimum sample count required")
    groups = defaultdict(dict)
    for row in events:
        validate_event(row)
        key, name = row["operation_id"], row["event"]
        if name in groups[key]:
            raise ValueError(f"duplicate boundary {key}/{name}; use distinct operation ids")
        groups[key][name] = row
    result = {"schema": "tapid.moe.metrics.v1", "budget_ms": budget_ms,
              "minimum_samples": min_samples, "metrics": {}}
    for metric, (start, end) in SPANS.items():
        upper, lower, raw, missing = [], [], [], []
        for key, group in groups.items():
            if metric.startswith(("warm_", "cold_")):
                mode = next(iter(group.values())).get("mode")
                if mode != metric.split("_", 1)[0]:
                    continue
            if start not in group and end not in group:
                continue
            if start not in group or end not in group:
                missing.append(key)
                continue
            a, b = group[start], group[end]
            if a["clock_domain"] != b["clock_domain"]:
                raise ValueError(f"uncalibrated cross-clock span: {key}/{metric}")
            hi = b["t_ns"] - a.get("t_lower_ns", a["t_ns"])
            lo = b.get("t_lower_ns", b["t_ns"]) - a["t_ns"]
            if hi < 0:
                raise ValueError(f"reversed boundaries: {key}/{metric}")
            upper.append(hi / 1e6); lower.append(max(0, lo) / 1e6)
            raw.append({"operation_id": key, "lower_ms": lower[-1],
                        "upper_ms": upper[-1]})
        stats = distribution(upper)
        verdict = "insufficient_samples"
        if missing:
            verdict = "incomplete"
        elif len(upper) >= min_samples:
            if stats["p95_ms"] <= budget_ms:
                verdict = "pass"
            elif percentile(lower, .95) > budget_ms:
                verdict = "fail"
            else:
                verdict = "clock_uncertainty"
        result["metrics"][metric] = dict(stats, p95_lower_ms=percentile(lower, .95),
            missing_operations=missing, verdict=verdict, samples=raw)
    return result


def imbalance(loads):
    """max/mean and population CV over ALL eligible ranks, including idle ones."""
    values = list(loads)
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("nonnegative finite loads required for eligible ranks")
    mean = statistics.mean(values)
    return {"rank_count": len(values), "total": sum(values),
            "max_over_mean": max(values) / mean if mean else None,
            "cv": statistics.pstdev(values) / mean if mean else None,
            "loads": values}


def worker_utilisation(compute_body_ns, worker_count, capture_span_ns):
    """WorkerOP compute occupancy, not physical GPU utilisation or kernel residency."""
    if (worker_count <= 0 or capture_span_ns <= 0 or compute_body_ns < 0 or
            not math.isfinite(compute_body_ns)):
        raise ValueError("invalid worker occupancy measurement")
    fraction = compute_body_ns / (worker_count * capture_span_ns)
    if fraction > 1.000001:
        raise ValueError("body time exceeds worker capacity; check clocks and sample scaling")
    return fraction


def worker_body_occupancy(profiles, worker_count):
    """All WorkerOP bodies and the model/EP split over each rank's GPU window.

    Keep the operator numerators and window denominator so exported summaries
    can be audited without interpreting persistent-kernel residency as work.
    ``worker_compute_utilisation`` retains the existing model-only definition.
    """
    if worker_count <= 0:
        raise ValueError("positive worker count required")
    result = {key: [] for key in (
        "worker_op_utilisation", "worker_compute_utilisation",
        "worker_transport_utilisation", "worker_op_body_ns",
        "model_worker_body_ns", "transport_worker_body_ns",
        "capture_span_ns", "worker_capacity_ns", "operator_body")}
    for profile in profiles:
        operators = profile["worker"]["ops"]
        bodies = {name: op["body_total_ns_estimate"] for name, op in operators.items()}
        if any(value < 0 or not math.isfinite(value) for value in bodies.values()):
            raise ValueError("invalid operator body time")
        model = sum(value for name, value in bodies.items() if not name.startswith("core_ep_"))
        transport = sum(value for name, value in bodies.items() if name.startswith("core_ep_"))
        span = profile["capture_span_ns"]
        if span < 0 or not math.isfinite(span):
            raise ValueError("invalid GPU capture span")
        for key, value in (("worker_op_utilisation", model + transport),
                           ("worker_compute_utilisation", model),
                           ("worker_transport_utilisation", transport)):
            result[key].append(worker_utilisation(value, worker_count, span) if span else None)
        for key, value in (("worker_op_body_ns", model + transport),
                           ("model_worker_body_ns", model),
                           ("transport_worker_body_ns", transport),
                           ("capture_span_ns", span),
                           ("worker_capacity_ns", worker_count * span)):
            result[key].append(value)
        result["operator_body"].append({name: {key: op.get(key) for key in (
            "jobs_seen", "timing_samples", "sample_scale", "body_total_ns_estimate")}
            for name, op in operators.items()})
    result.update(worker_count=worker_count,
        utilisation_semantics="all WorkerOP bodies/(workers*local GPU capture); model and core_ep transport shown separately; fractions",
        compute_utilisation_semantics="model WorkerOP bodies only; core_ep transport excluded; fractions")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget-ms", type=float, default=10)
    p.add_argument("--min-samples", type=int, default=20)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.events.read_text().splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(analyse(rows, budget_ms=args.budget_ms,
        min_samples=args.min_samples), indent=2) + "\n")


if __name__ == "__main__":
    main()
