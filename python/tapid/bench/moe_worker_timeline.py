"""Loss-checked actual WorkerOP body intervals from the opt-in native trace."""
from __future__ import annotations
from .moe_clock import ClockProbe

BEGIN, END = 32, 33
PAIR_FIELDS = ("reserve_peak", "free_before", "free_after", "reserved_n",
               "source_dblock", "sink_dblock", "layer_idx", "pc", "batch_id", "src_device")


def decode_worker_intervals(records, registry, rank, clock_before, clock_after, *, trace_capacity):
    """Fail on wrap, missing pairs, unknown OPs, or negative durations."""
    if trace_capacity <= 0:
        raise ValueError("invalid compiled trace capacity")
    if not records:
        return []
    rounds = sorted(int(r["round"]) for r in records)
    if rounds != list(range(len(rounds))) or rounds[-1] >= trace_capacity-1:
        raise ValueError("trace wrapped or records are missing; increase native trace capacity")
    by_round = {int(r["round"]): r for r in records}
    names = {int(i): name for plane,i,name in registry if plane == "WorkerOp"}
    results = []
    ends = set()
    for record in records:
        if record["event"] != BEGIN:
            continue
        end = by_round.get(record["round"]+1)
        if end is None or end["event"] != END or any(record[k] != end[k] for k in PAIR_FIELDS):
            raise ValueError("incomplete or inconsistent WorkerOP interval")
        if end["clock_ns"] < record["clock_ns"]:
            raise ValueError("negative WorkerOP duration")
        func = record["free_before"]
        if func not in names:
            raise ValueError(f"unregistered WorkerOP {func}")
        if record["src_device"] != rank:
            raise ValueError("trace rank mismatch")
        begin_lo, begin_hi = ClockProbe.map_event(record["clock_ns"],clock_before,clock_after)
        end_lo, end_hi = ClockProbe.map_event(end["clock_ns"],clock_before,clock_after)
        results.append(dict(rank=rank,worker=record["reserve_peak"],op=names[func],func=func,
            layer=record["layer_idx"],stage=record["reserved_n"],job=record["free_after"],
            expert=record["sink_dblock"],pc=record["pc"],request=record["batch_id"],
            device_start_ns=record["clock_ns"],device_end_ns=end["clock_ns"],
            start_ns=(begin_lo+begin_hi)//2,end_ns=(end_lo+end_hi)//2,
            start_lower_ns=begin_lo,start_upper_ns=begin_hi,
            end_lower_ns=end_lo,end_upper_ns=end_hi,
            duration_ns=end["clock_ns"]-record["clock_ns"]))
        ends.add(end["round"])
    if ends != {r["round"] for r in records if r["event"] == END}:
        raise ValueError("unpaired WorkerOP end")
    layers_by_pc = {}
    for row in results:
        previous = layers_by_pc.setdefault(row["pc"],row["layer"])
        if previous != row["layer"]:
            raise ValueError("executing PC has inconsistent layer metadata")
    return sorted(results,key=lambda r:(r["start_ns"],r["worker"]))


def union_intervals(intervals):
    result = []
    for begin,end in sorted(intervals):
        if end < begin:
            raise ValueError("negative interval")
        if result and begin <= result[-1][1]:
            result[-1][1] = max(result[-1][1],end)
        else:
            result.append([begin,end])
    return result


def active_and_wait(rows, start, end):
    """Union all actual bodies; wait means no measured WorkerOP is executing."""
    active = union_intervals((max(start,r["start_ns"]),min(end,r["end_ns"]))
                             for r in rows if r["start_ns"] < end and r["end_ns"] > start)
    wait, cursor = [], start
    for left,right in active:
        if left > cursor: wait.append([cursor,left])
        cursor = right
    if cursor < end: wait.append([cursor,end])
    return active,wait


def per_layer_utilisation(rows, windows, worker_count):
    result = []
    for layer,start,end in windows:
        selected = [r for r in rows if r["layer"] == layer]
        body = sum(max(0,min(end,r["end_ns"])-max(start,r["start_ns"])) for r in selected)
        span = end-start
        fraction = body/(worker_count*span) if span else 0.
        if not 0 <= fraction <= 1.000001:
            raise ValueError("body time exceeds worker capacity")
        active,_ = active_and_wait(selected,start,end)
        result.append(dict(layer=layer,worker_op_body_ns=body,window_ns=span,
            worker_capacity_ns=worker_count*span,worker_op_utilisation=fraction,
            any_worker_active_fraction=sum(b-a for a,b in active)/span if span else 0.))
    return result
