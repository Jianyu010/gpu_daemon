#!/usr/bin/env python3
"""Issue #122 — single-prefill latency probe + per-event trace breakdown.

Drives the same Qwen3.6-27B real-checkpoint prefill as `qwen36_prefill_tapid.py`,
but only one prompt, with the device-side trace ring reset just before submit
and read back just after fetch. The trace carries `clock_ns` from the
device-global %globaltimer (one clock domain across all SMs, so a JobIssuer
CTA timestamp is directly comparable to an SBW CTA timestamp), plus two new
test-only events:

  * StampComplete — JobIssuer thread 0 finished the parallel stamp loop for
    one PC step. Bounds the JobIssuer-side serial work + stamp phase.
  * SbwDetect     — SBW's CheckJobDoneWithDebug just returned true. Bounds
    worker compute + SBW poll gap; the following ParkPublish bounds cleanup.

Per-step and per-stage intervals are computed from these timestamps and
grouped by event type, so a 5-token prefill's ~128 s wall time can be
attributed to one of: JobIssuer serial work, worker compute, SBW detect/cleanup
latency, or frontier-scan wait (StampComplete -> next Issue).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_tapid as runner  # noqa: E402

from tapid.bench.abi import TRACE_EVENT_NAMES


def _summarize(values):
    if not values:
        return None
    return {
        "count": len(values),
        "min_us": min(values) / 1000.0,
        "max_us": max(values) / 1000.0,
        "mean_us": statistics.fmean(values) / 1000.0,
        "median_us": statistics.median(values) / 1000.0,
        "total_ms": sum(values) / 1_000_000.0,
    }


def _intervals_by_type(records, event_name):
    """Successive same-type intervals in ns (sorted by round)."""
    times = [r.clock_ns for r in records
             if TRACE_EVENT_NAMES.get(int(r.event)) == event_name
             and r.clock_ns > 0]
    return [times[i + 1] - times[i] for i in range(len(times) - 1)]


def _interval_records(records, from_event, to_event):
    """For each `from_event` record, the next `to_event` clock_ns - its clock_ns.

    Walks the records in round order; each `from_event` consumes the next
    `to_event` that appears AFTER it. Useful for cross-event gaps like
    StampComplete -> first ParkPublish after it.
    """
    from_name = from_event
    to_name = to_event
    out = []
    pending = None
    for r in records:
        name = TRACE_EVENT_NAMES.get(int(r.event))
        if name == from_name:
            pending = r.clock_ns
        elif name == to_name and pending is not None and r.clock_ns > pending:
            out.append(r.clock_ns - pending)
            pending = None
    return out


def _step_breakdown(records):
    """Per-step intervals grouped by the Issue event's node_kind.

    For each Issue record, capture (node_kind, Issue->StampComplete,
    StampComplete->next SbwDetect, SbwDetect->next ParkPublish/Terminal,
    ParkPublish/Terminal->next Issue, total Issue->next Issue).
    """
    from collections import defaultdict
    steps = []
    pending_stamp = None
    pending_sbw = None
    pending_publish = None
    last_issue_clock = None
    last_issue_kind = None
    by_kind = defaultdict(lambda: defaultdict(list))
    for r in records:
        name = TRACE_EVENT_NAMES.get(int(r.event))
        clock = r.clock_ns
        if name == "Issue":
            if last_issue_clock is not None:
                # close out the previous step
                steps.append({
                    "node_kind": last_issue_kind,
                    "total_ns": last_total - last_issue_clock_start,
                    "stamp_ns": last_stamp,
                    "worker_sbw_ns": last_sbw,
                    "sbw_cleanup_ns": last_publish,
                    "frontier_ns": (clock - last_publish_clock) if last_publish_clock else None,
                })
            last_issue_clock_start = clock
            last_issue_kind = int(r.node_kind)
            last_stamp = None
            last_sbw = None
            last_publish = None
            last_publish_clock = None
            pending_stamp = clock
        elif name == "StampComplete" and pending_stamp is not None:
            last_stamp = clock - pending_stamp
            pending_stamp = None
            pending_sbw = clock
        elif name == "SbwDetect" and pending_sbw is not None:
            last_sbw = clock - pending_sbw
            pending_sbw = None
            pending_publish = clock
        elif name in ("ParkPublish", "Terminal") and pending_publish is not None:
            last_publish = clock - pending_publish
            last_publish_clock = clock
            pending_publish = None
            last_total = clock - last_issue_clock_start
            by_kind[last_issue_kind]["total"].append(last_total)
            by_kind[last_issue_kind]["stamp"].append(last_stamp or 0)
            by_kind[last_issue_kind]["worker_sbw"].append(last_sbw or 0)
            by_kind[last_issue_kind]["sbw_cleanup"].append(last_publish or 0)
    return by_kind


def _print_per_kind(by_kind, kind_to_name):
    if not by_kind:
        return
    print()
    print("Per-step breakdown by Issue.node_kind (means, ms):")
    print(f"  {'node_kind':<24}{'n':>5}{'total_ms':>12}{'stamp_ms':>12}"
          f"{'worker+sbw_ms':>16}{'sbw_cleanup_ms':>16}{'frontier_ms':>12}")
    for kind, fields in sorted(by_kind.items()):
        name = kind_to_name.get(kind, f"id={kind}")
        n = len(fields["total"])
        total = statistics.fmean(fields["total"]) / 1e6
        stamp = statistics.fmean(fields["stamp"]) / 1e6
        worker_sbw = statistics.fmean(fields["worker_sbw"]) / 1e6
        sbw_cleanup = statistics.fmean(fields["sbw_cleanup"]) / 1e6
        # frontier = total - (stamp + worker_sbw + sbw_cleanup)
        frontier = total - stamp - worker_sbw - sbw_cleanup
        print(f"  {name:<24}{n:>5}{total:>12.2f}{stamp:>12.2f}"
              f"{worker_sbw:>16.2f}{sbw_cleanup:>16.2f}{frontier:>12.2f}")


def _print_step_timeline(records, n_head=15, n_tail=5):
    """Print first n_head and last n_tail step intervals in time order."""
    print()
    print(f"Per-step timeline (first {n_head} + last {n_tail}; ns intervals):")
    print(f"  {'#':>4}  {'node_kind':<22}{'total_ms':>12}{'stamp_ms':>12}"
          f"{'worker+sbw_ms':>16}{'sbw_cleanup_ms':>16}{'frontier_ms':>12}")
    # Walk records pairing Issue with following StampComplete / SbwDetect /
    # ParkPublish / Terminal / next Issue.
    pairs = []
    pending = None
    last_publish_clock = None
    for r in records:
        name = TRACE_EVENT_NAMES.get(int(r.event))
        if name == "Issue":
            if pending is not None:
                pairs.append(pending)
            pending = {"node_kind": int(r.node_kind), "issue_clock": r.clock_ns}
            pending["stamp"] = pending["worker_sbw"] = pending["sbw_cleanup"] = None
            last_publish_clock = None
        elif name == "StampComplete" and pending is not None and pending.get("stamp") is None:
            pending["stamp"] = r.clock_ns - pending["issue_clock"]
            pending["stamp_clock"] = r.clock_ns
        elif name == "SbwDetect" and pending is not None and pending.get("worker_sbw") is None and pending.get("stamp_clock") is not None:
            pending["worker_sbw"] = r.clock_ns - pending["stamp_clock"]
            pending["sbw_clock"] = r.clock_ns
        elif name in ("ParkPublish", "Terminal") and pending is not None and pending.get("sbw_cleanup") is None and pending.get("sbw_clock") is not None:
            pending["sbw_cleanup"] = r.clock_ns - pending["sbw_clock"]
            last_publish_clock = r.clock_ns
            pending["publish_clock"] = r.clock_ns
    if pending is not None:
        pairs.append(pending)

    # Fill total + frontier for each step by finding the next Issue's clock.
    # pairs[i].total = pairs[i+1].issue_clock - pairs[i].issue_clock (for i < n-1)
    # For the last step, total = last_publish_clock - issue_clock (no next Issue).
    for i, p in enumerate(pairs):
        if i + 1 < len(pairs):
            p["total"] = pairs[i + 1]["issue_clock"] - p["issue_clock"]
            p["frontier"] = pairs[i + 1]["issue_clock"] - (p.get("publish_clock") or p["issue_clock"])
        else:
            p["total"] = (p.get("publish_clock") or p["issue_clock"]) - p["issue_clock"]
            p["frontier"] = 0

    kind_to_name = {v: k for k, v in TRACE_EVENT_NAMES.items()}  # not what we want
    sop_names = _sop_names_from_registry()
    head = pairs[:n_head]
    tail = pairs[-n_tail:] if len(pairs) > n_head + n_tail else []
    for i, p in enumerate(head + ([{"sep": True}] if tail else []) + tail):
        if p.get("sep"):
            print(f"  {'...':>4}")
            continue
        idx = i if i < len(head) else len(pairs) - len(tail) + (i - len(head) - 1)
        name = sop_names.get(p["node_kind"], f"id={p['node_kind']}")
        total_ms = (p.get("total") or 0) / 1e6
        stamp_ms = (p.get("stamp") or 0) / 1e6
        worker_sbw_ms = (p.get("worker_sbw") or 0) / 1e6
        sbw_cleanup_ms = (p.get("sbw_cleanup") or 0) / 1e6
        frontier_ms = (p.get("frontier") or 0) / 1e6
        print(f"  {idx:>4}  {name:<22}{total_ms:>12.2f}{stamp_ms:>12.2f}"
              f"{worker_sbw_ms:>16.2f}{sbw_cleanup_ms:>16.2f}{frontier_ms:>12.2f}")


def _sop_names_from_registry():
    """Best-effort: name -> id map is in registry; we need id -> name.
    Returns {} if registry unavailable (analysis still works, just shows ids).
    """
    try:
        from tapid.bench.abi import Abi
        abi = Abi()
        return {i: n for plane, i, n in abi.registry() if plane == "Sop"}
    except Exception:
        return {}


def analyze(records, *, total_wall_seconds: float, prompt_tokens: int):
    """Print per-event interval breakdown."""
    if not records:
        print("ERROR: trace ring is empty — probe never fired.")
        return 1

    n = len(records)
    span_ns = records[-1].clock_ns - records[0].clock_ns
    if records[0].clock_ns == 0:
        print("ERROR: first record has clock_ns == 0 — globaltimer probe not stamping.")
        return 1

    counts = {}
    for r in records:
        name = TRACE_EVENT_NAMES.get(int(r.event), f"?{int(r.event)}")
        counts[name] = counts.get(name, 0) + 1

    print(f"\n=== Issue #122 latency probe ===")
    print(f"prompt tokens      : {prompt_tokens}")
    print(f"wall time          : {total_wall_seconds:.3f} s")
    print(f"trace records      : {n} ({span_ns / 1e9:.3f} s span on globaltimer)")
    print(f"events by type     : {counts}")

    if span_ns > 0 and total_wall_seconds > 0:
        ratio = (span_ns / 1e9) / total_wall_seconds
        print(f"globaltimer / wall : {ratio:.4f}  (≈1.0 means the device was busy for the whole wall)")

    print()
    print("Per-event successive intervals (within one CTA's stream):")
    for ev in ("Issue", "StampComplete", "SbwDetect", "ParkPublish", "Terminal"):
        ints = _intervals_by_type(records, ev)
        s = _summarize(ints)
        if s is None:
            continue
        print(f"  {ev:<14}: n={s['count']:>4}  "
              f"min={s['min_us']:>10.1f} us  "
              f"median={s['median_us']:>10.1f} us  "
              f"max={s['max_us']:>10.1f} us  "
              f"mean={s['mean_us']:>10.1f} us  "
              f"total={s['total_ms']:>10.1f} ms")

    print()
    print("Cross-event gaps (per PC step / per stage):")
    gaps = [
        ("Issue", "StampStart",
         "pre-stamp phase (plan/decode/validate per stage)"),
        ("StampStart", "StampComplete",
         "parallel stamp loop (try_enqueue / try_enqueue_waiting per stage)"),
        ("StampComplete", "SbwDetect",
         "worker compute + SBW poll latency (per step end -> first detection)"),
        ("SbwDetect", "ParkPublish",
         "SBW cleanup (ScoreBoardResetter + B_READY flip)"),
        ("ParkPublish", "Issue",
         "frontier scan + next claim (Mode T FetchHighestPcReady)"),
    ]
    for src, dst, label in gaps:
        ints = _interval_records(records, src, dst)
        s = _summarize(ints)
        if s is None:
            print(f"  {src:>14} -> {dst:<14}: no pairs")
            continue
        print(f"  {src:>14} -> {dst:<14}: n={s['count']:>4}  "
              f"min={s['min_us']:>10.1f} us  "
              f"median={s['median_us']:>10.1f} us  "
              f"max={s['max_us']:>10.1f} us  "
              f"mean={s['mean_us']:>10.1f} us  "
              f"total={s['total_ms']:>10.1f} ms   ({label})")

    # Per-step breakdown by Issue.node_kind and timeline.
    sop_names = _sop_names_from_registry()
    by_kind = _step_breakdown(records)
    _print_per_kind(by_kind, sop_names)
    _print_step_timeline(records)

    # CTA utilization (sm_clock_delta / wall_ns_delta). 1.5 = SM running flat-out
    # at ~1.5 GHz; <<1.0 = CTA descheduled by the GPU scheduler (e.g., pushed out
    # by 100 spinning worker CTAs competing for the same SMs).
    _print_cta_utilization(records)
    return 0


def _print_cta_utilization(records):
    """Per-event-type mean sm_clock_delta / wall_ns_delta.

    Issue and StampComplete are emitted from the JobIssuer CTA; SbwDetect and
    ParkPublish from the SBW CTA. If the JobIssuer's ratio over Issue->StampComplete
    is ~0 (vs ~1.5 expected if running flat-out), the JobIssuer CTA was
    descheduled by the GPU's CTA scheduler during the stamp phase.
    """
    # Pair successive same-type events; compute clock64 delta / wall delta.
    by_event = {}
    for r in records:
        name = TRACE_EVENT_NAMES.get(int(r.event))
        if name is None or r.clock_ns == 0:
            continue
        by_event.setdefault(name, []).append((r.clock_ns, r.sm_clock))

    print()
    print("CTA utilization (sm_clock_delta / wall_ns_delta; ~1.5 = running flat-out, ~0 = descheduled):")
    print(f"  {'event':<14}{'n':>5}{'mean_ratio':>14}{'min_ratio':>14}{'max_ratio':>14}  comment")
    for ev in ("Issue", "StampComplete", "SbwDetect", "ParkPublish", "Terminal"):
        if ev not in by_event or len(by_event[ev]) < 2:
            continue
        times = by_event[ev]
        ratios = []
        for i in range(1, len(times)):
            wall = times[i][0] - times[i - 1][0]
            sm = times[i][1] - times[i - 1][1]
            if wall > 0:
                ratios.append(sm / wall)
        if not ratios:
            continue
        mean_r = statistics.fmean(ratios)
        min_r = min(ratios)
        max_r = max(ratios)
        cta = {"Issue": "JobIssuer", "StampComplete": "JobIssuer",
               "SbwDetect": "SBW", "ParkPublish": "SBW",
               "Terminal": "SBW"}.get(ev, "?")
        print(f"  {ev:<14}{len(ratios):>5}{mean_r:>14.4f}{min_r:>14.4f}{max_r:>14.4f}  {cta}")

    # Cross-event gaps for the JobIssuer's stamp phase specifically: if the
    # JobIssuer's sm_clock barely advances while globaltimer advances a lot,
    # that's the smoking gun for CTA descheduling inside the stamp phase.
    print()
    print("JobIssuer stamp phase CTA activity (Issue -> StampComplete, per step):")
    pairs = []
    pending_issue = None
    for r in records:
        name = TRACE_EVENT_NAMES.get(int(r.event))
        if name == "Issue":
            pending_issue = (r.clock_ns, r.sm_clock, int(r.node_kind))
        elif name == "StampComplete" and pending_issue is not None:
            wall = r.clock_ns - pending_issue[0]
            sm = r.sm_clock - pending_issue[1]
            ratio = sm / wall if wall > 0 else 0
            pairs.append((pending_issue[2], wall, sm, ratio))
            pending_issue = None
    if pairs:
        kind_names = _sop_names_from_registry()
        by_kind = {}
        for kind, wall, sm, ratio in pairs:
            by_kind.setdefault(kind, []).append((wall, sm, ratio))
        for kind, vals in sorted(by_kind.items()):
            name = kind_names.get(kind, f"id={kind}")
            walls = [v[0] / 1e6 for v in vals]  # ms
            sms = [v[1] / 1e6 for v in vals]    # millions of ticks
            ratios = [v[2] for v in vals]
            print(f"  {name:<22} n={len(vals):>3}  "
                  f"wall_mean={statistics.fmean(walls):>9.1f} ms  "
                  f"sm_clock_mean={statistics.fmean(sms):>9.1f} M ticks  "
                  f"ratio_mean={statistics.fmean(ratios):>7.4f}  "
                  f"ratio_min={min(ratios):>7.4f}")


def run(args) -> int:
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = runner.required_shards(index["weight_map"])

    reference_manifest = runner._load_manifest(args.reference_dir / "manifest.json")
    prompts = common.load_prompts(args.prompts)
    selected = common.parse_prompt_indices(args.prompt_indices, len(prompts))
    expected_provenance = {
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "index_sha256": runner._sha256(index_path),
        "prompts_sha256": common.prompts_sha256(prompts),
    }
    for key, value in expected_provenance.items():
        if reference_manifest.get(key) != value:
            raise ValueError(
                f"reference manifest {key}={reference_manifest.get(key)!r}, "
                f"expected {value!r}"
            )
    prompt_index = selected[0]
    if str(prompt_index) not in reference_manifest["prompts"]:
        raise ValueError(f"reference prompt {prompt_index} has not been captured")

    abi = Abi(args.lib)
    raw = runner._load_raw(checkpoint, shards)
    weights = runner.build_dense_weights(raw, abi)
    del raw

    entry = reference_manifest["prompts"][str(prompt_index)]
    tokens = int(entry["token_count"])
    reference = common.load_reference_artifact(
        args.reference_dir / entry["artifact"], expected_tokens=tokens
    )
    embedding = reference["embedding"].contiguous()
    request_id = 0x1210_0000 + prompt_index

    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        session.bind_weights_from_host(0, weights, timeout_ms=args.timeout_ms)
        session.launch()
        time.sleep(0.3)
        pipeline = common.production_pipeline(abi, include_final_norm=True)
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)

        # Warmup run (matches the warmed-latency protocol from PR #123).
        if not args.no_warmup:
            warm_started = time.monotonic()
            session.submit(request_id, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
            session.fetch(request_id, tokens * common.HIDDEN, timeout_ms=args.timeout_ms)
            print(f"warmup prefill: {time.monotonic() - warm_started:.3f} s "
                  f"({tokens} tokens, prompt {prompt_index})")

        # Measured run with trace probes armed.
        session.reset_trace(args.gpu)
        measured_started = time.monotonic()
        session.submit(request_id, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
        values, rows, cols = session.fetch(
            request_id,
            tokens * common.HIDDEN,
            timeout_ms=args.timeout_ms,
        )
        measured_seconds = time.monotonic() - measured_started
        trace = session.read_trace(args.gpu)

    if (rows, cols) != (tokens, common.HIDDEN):
        print(f"WARNING: returned {rows}x{cols}, expected {tokens}x{common.HIDDEN}")

    print(f"\nmeasured prefill  : {measured_seconds:.3f} s ({tokens} tokens)")
    print(f"trace records     : {len(trace)}")

    if args.dump_trace:
        # Raw JSON dump for offline analysis. Each record is a dict; clock_ns is
        # the device-global timestamp, round is the cross-daemon sequence number.
        out_path = args.dump_trace
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for r in trace:
            rows.append({
                "round": int(r.round),
                "event": TRACE_EVENT_NAMES.get(int(r.event), f"?{int(r.event)}"),
                "source_pool": int(r.source_pool),
                "sink_pool": int(r.sink_pool),
                "reserved_n": int(r.reserved_n),
                "node_kind": int(r.node_kind),
                "layer_idx": int(r.layer_idx),
                "source_dblock": int(r.source_dblock),
                "sink_dblock": int(r.sink_dblock),
                "pc": int(r.pc),
                "pc_out": int(r.pc_out),
                "batch_id": int(r.batch_id),
                "clock_ns": int(r.clock_ns),
                "sm_clock": int(r.sm_clock),
            })
        out_path.write_text(
            json.dumps({"records": rows, "wall_seconds": measured_seconds,
                        "tokens": tokens}, indent=2),
            encoding="utf-8",
        )
        print(f"trace dumped to   : {out_path}")

    return analyze(trace, total_wall_seconds=measured_seconds, prompt_tokens=tokens)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("tests/golden/real/issue122-latency"))
    parser.add_argument(
        "--prompts", type=Path, default=Path(__file__).with_name("prompts.json")
    )
    parser.add_argument("--prompt-indices", default="0")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the warmup prefill (first run pays setup + cold cost)")
    parser.add_argument("--dump-trace", type=Path, default=None,
                        help="write the raw trace records as JSON to this path")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        return run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
