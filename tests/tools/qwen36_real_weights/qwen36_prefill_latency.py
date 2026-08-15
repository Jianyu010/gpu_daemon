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

try:
    from . import prefill_common as common
    from . import qwen36_prefill_tapid as runner
except ImportError:
    import prefill_common as common
    import qwen36_prefill_tapid as runner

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
        ("Issue", "StampComplete",
         "JobIssuer serial claim + operand resolve + stamp loop"),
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

    return 0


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
    return analyze(trace, total_wall_seconds=measured_seconds, prompt_tokens=tokens)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("golden/real/issue122-latency"))
    parser.add_argument(
        "--prompts", type=Path, default=Path(__file__).with_name("prompts.json")
    )
    parser.add_argument("--prompt-indices", default="0")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the warmup prefill (first run pays setup + cold cost)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        return run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
