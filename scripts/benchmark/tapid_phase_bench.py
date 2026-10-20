"""TAPID full-flow bench for ONE cell: prefill/decode split, FULL dumps.

The HF-side comparison (hf_baseline_bench.py + nsys_busy.py --phase-stats)
reports prefill and decode separately; this gives the TAPID side the same
split from the device trace ring — WITHOUT a mid-run trace reset. A reset at
the first-token barrier is unsound: the decode back edge runs autonomously on
the device (the host only drains results, through a slow Python mirror loop),
so decode steps can all retire BEFORE the host observes the last first token
— a reset there zeroes the ring and the decode window reads empty (measured:
prefill 11.5M intervals, decode 0).

Instead: ONE snapshot of the whole run, split by a DEVICE-side boundary.
The back edge stamps single-slot decode feeds with request_id = slot id
(decode_loop_daemon.cu: n_rows==1 keeps the slot handle; only multi-row
blocks enter the kDecodeBatchReqIdBase batch namespace), so decode feeds are
NOT batch-namespace marked. What IS marked: every terminal publish emits a
TraceEvent::Terminal with batch_id = (uint32_t)request_id, and per slot the
FIRST such event is its prefill terminal (the [T,2] argmax+sample block
publishes once, after the whole prefill graph retired). The boundary is
max-over-slots of that first Terminal's %globaltimer clock — the moment the
LAST prefill retired. Intervals starting before it are prefill, the rest
decode. Decode steps that early slots ran before the last prefill retired
stay labelled prefill — TAPID's frontier phases genuinely overlap, so the
split is per whole run (the honest best effort).

Output (no PNG, FULL interval dumps, compact JSON):

  <out>/<tag>_prefill.json / <tag>_decode.json
      one interval in exactly one phase file; head carries the phase's
      span / worker-busy / busy% / per-op breakdown;
  <out>/<tag>_summary.json
      the 9 comparison numbers against the HF side —
      spans (total, prefill, decode), worker-busy ms (total, prefill,
      decode), busy% (total, prefill, decode) — plus per-slot ttft/decode
      timing and decode-step markers.

Size: an interval entry is ~180 B of compact JSON. The device ring is the
REAL cap: N_TRACE = 1<<26 records = 33.5M intervals per device (4 GiB), and
it wraps SILENTLY — the monotonic `round` counter flags it ("wrapped": true;
a wrapped run is a lower bound, rerun smaller).

Build (trace instrumentation lives in the pyshim flag set; the 10240-row
prefill carrier needs the pool knobs raised/lowered together -- each DataBlock
is 680 MiB at 10240 rows, and c=4 demands 4 slabs per in-flight prefill, so
16 slabs only fits after dropping the 2 GiB MoE swap pool and shrinking the
kv max_len):
    make clean && make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100 \
        MAX_TOKENS=10240 TOKEN_BUFFERS=4 PYSHIM_SLABS=16 SKIP_SWAP_POOL=1
Run:
    CUDA_VISIBLE_DEVICES=7 python3 scripts/benchmark/tapid_phase_bench.py \
        --checkpoint /data/models/Qwen3.6-27B \
        --input-tokens 10240 --concurrency 4 --max-tokens 31 \
        --max-len 10496 --timeout-s 900 --out bench_results/tapid_phase
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import decode_smoke as ds  # noqa: E402
from tapid.bench.session import _interval_dict  # noqa: E402

# include/core/shared/buffer_types.cuh N_TRACE default (plain-decimal
# literal): two trace records per worker interval, so the default 4 GiB ring
# tops out at 33.5M intervals. A build with TRACE_RING=<n> must pass the same
# number via --trace-records or wrap detection silently lies.
DEFAULT_TRACE_RECORDS = 67108864

# Low 32 bits of kDecodeBatchReqIdBase (0xD3C0DEBA7C000000, issue #190 review
# 1.6) — the trace's batch_id field is the uint32 truncation of request_id, so
# MULTI-ROW decode feeds would carry exactly this + step. Single-slot chains
# (the only shape the back edge produces today) keep the slot handle, so the
# per-slot FIRST Terminal event is the discriminator, not this namespace.
DECODE_BATCH_LOW32 = 0x7C000000

_TRACE_EVENT_ISSUE = 0
_TRACE_EVENT_TERMINAL = 8
_MAX_SLOT_HANDLE = 64  # client request_id = slot index; well below any
                       # batch-namespace or garbage id

_INTERVAL_FIELDS = ("worker", "func_name", "func_id", "stage", "job_id",
                    "list_idx", "sb_idx", "start_ns", "end_ns", "ns")


def pair_intervals(session, trace_records: int = DEFAULT_TRACE_RECORDS):
    """Worker intervals + decode-step markers + ring-wrap flag, one snapshot.

    Same pairing rules as Session.read_worker_intervals (17/18 job pairs,
    19/20 cleanup pairs, orphan ends dropped), done here so the monotonic
    `round` counter is visible for wrap detection. Decode markers are the
    Issue/Terminal events whose batch_id sits in the back-edge batch
    namespace (DECODE_BATCH_LOW32 + step); their clock_ns are the device-side
    decode-step boundaries.
    """
    records = session.read_trace(0)
    if not records:
        return [], [], {}, False
    op_names = {rid: name for plane, rid, name in session.abi.registry()
                if plane == "WorkerOp"}
    fallback = session.FUNC_TYPE_FALLBACK_NAMES

    def op_name(func_id: int) -> str:
        return op_names.get(func_id,
                            fallback.get(func_id, f"func_{func_id}"))

    pending: dict[int, list] = {}
    pending_cleanup: dict[int, list] = {}
    intervals = []
    decode_steps = []
    term_clocks: dict[int, list[int]] = {}
    max_round = 0
    for rec in records:
        r = int(rec.round)
        if r > max_round:
            max_round = r
        ev = int(rec.event)
        if ev == 17:  # WorkerStart
            pending.setdefault(int(rec.source_pool), []).append(rec)
        elif ev == 18:  # WorkerEnd
            pend = pending.get(int(rec.source_pool))
            if not pend:
                continue  # start slot lost to ring wrap; drop the orphan end
            start = pend.pop(0)
            intervals.append(_interval_dict(start, rec,
                                            op_name(int(start.node_kind))))
        elif ev == 19:  # WorkerCleanupStart
            pending_cleanup.setdefault(int(rec.source_pool), []).append(rec)
        elif ev == 20:  # WorkerCleanupEnd
            pend = pending_cleanup.get(int(rec.source_pool))
            if not pend:
                continue  # orphan cleanup end (ring wrap); drop
            start = pend.pop(0)
            intervals.append(_interval_dict(start, rec, "CleanupTail"))
        elif ev == _TRACE_EVENT_TERMINAL:
            bid = int(rec.batch_id)
            if bid >= DECODE_BATCH_LOW32:
                decode_steps.append({"step": bid - DECODE_BATCH_LOW32,
                                     "clock_ns": int(rec.clock_ns)})
            elif bid < _MAX_SLOT_HANDLE:
                term_clocks.setdefault(bid, []).append(int(rec.clock_ns))
    intervals.sort(key=lambda i: (i["worker"], i["start_ns"]))
    decode_steps.sort(key=lambda d: d["clock_ns"])
    # Per slot, the FIRST Terminal is its prefill terminal publish ([T,2]
    # argmax+sample block, after the whole prefill graph retired); the rest
    # are that slot's decode-step terminals. The phase boundary is the LAST
    # prefill retirement: max over slots of the first-Terminal clock.
    first_terminal = {bid: min(cs) for bid, cs in term_clocks.items() if cs}
    # rounds count up from 0 across the whole device lifetime; a run whose
    # newest record is at/over N_TRACE means the ring went full circle and
    # the oldest records are gone.
    return intervals, decode_steps, first_terminal, max_round >= trace_records


def phase_stats(intervals, workers: int) -> dict:
    """span / worker-busy / busy% for one interval set (the HF-side numbers).

    span_ms is the wall denominator (first start -> last end); worker_ms is
    the summed interval duration -- over `workers` PARALLEL persistent
    workers, so the displayed numerator is worker_ms/workers (per-worker
    busy) and busy% = worker_ms/(span*workers)*100. worker_ms alone against
    span reads ~100x (9988%) because the pool runs concurrently.
    """
    if not intervals:
        return {"n_intervals": 0, "span_ms": 0.0, "worker_ms": 0.0,
                "worker_per_worker_ms": 0.0, "busy_pct": 0.0}
    span_ms = (max(iv["end_ns"] for iv in intervals)
               - min(iv["start_ns"] for iv in intervals)) / 1e6
    worker_ms = sum(iv["ns"] for iv in intervals) / 1e6
    return {"n_intervals": len(intervals), "span_ms": span_ms,
            "worker_ms": worker_ms,
            "worker_per_worker_ms": worker_ms / workers,
            "busy_pct": (worker_ms / (span_ms * workers) * 100.0
                         if span_ms > 0 else 0.0)}


def dump_phase_json(path: Path, head: dict, intervals, t0_ns: int):
    """Stream head + intervals as compact JSON, one entry at a time.

    Peak memory stays at the interval list itself: no second full copy of
    the dump, no multi-GB json.dumps string. Layout matches the
    worker-load report's intervals entries (start/end relative to the
    phase's own baseline, in microseconds).
    """
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(head, separators=(",", ":"))[:-1])  # drop final }
        f.write(',"intervals":[')
        enc = json.JSONEncoder(separators=(",", ":")).encode
        for i, iv in enumerate(intervals):
            entry = {k: iv[k] for k in _INTERVAL_FIELDS}
            entry["start_us"] = (iv["start_ns"] - t0_ns) / 1000.0
            entry["end_us"] = (iv["end_ns"] - t0_ns) / 1000.0
            del entry["start_ns"], entry["end_ns"]
            f.write(("," if i else "") + enc(entry))
        f.write("]}")


def main() -> int:
    p = argparse.ArgumentParser(
        description="TAPID one-cell bench: prefill/decode trace split, "
                    "full interval dumps, no images")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input-tokens", type=int, default=10240)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=31)
    p.add_argument("--max-len", type=int, default=10496,
                   help="kv_cache max sequence length; must exceed "
                        "input-tokens + max-tokens")
    p.add_argument("--gpu", type=int, default=0,
                   help="logical device index inside CUDA_VISIBLE_DEVICES")
    p.add_argument("--timeout-s", type=float, default=900.0,
                   help="stall guard (no token from any slot for this long)")
    p.add_argument("--out", default=str(_REPO / "bench_results" / "tapid_phase"))
    p.add_argument("--tag", default=None,
                   help="output file stem (default in{T}_c{C}_maxtok{M})")
    p.add_argument("--trace-records", type=int, default=DEFAULT_TRACE_RECORDS,
                   help="trace-ring capacity the binary was built with "
                        "(make TRACE_RING=<n>); wrap detection compares the "
                        "record round counter against this")
    p.add_argument("--workers", type=int, default=100,
                   help="persistent worker count of the build "
                        "(TAPID_WORKERS_PER_DEVICE: a100 profile 100, "
                        "dev default 120); busy% normalizes the summed "
                        "worker time by this")
    args = p.parse_args()

    if args.input_tokens + args.max_tokens > args.max_len:
        raise SystemExit(f"max_len {args.max_len} < "
                         f"{args.input_tokens} + {args.max_tokens}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"in{args.input_tokens}_c{args.concurrency}"
                       f"_maxtok{args.max_tokens}")

    print(f"arming (bind + launch + program, max_len={args.max_len})...",
          flush=True)
    # configure the kv layout for exactly the slots this cell arms: the
    # pool is worst-case per slot (1 GiB of paged pages per slot at
    # max_len 16384), and 16 configured slots next to the 54 GiB weight
    # arena + 4 GiB trace ring would not fit an 80 GB card.
    session, eos, max_slots = ds.arm_session(
        args.checkpoint, gpu=args.gpu, max_len=args.max_len,
        slots=args.concurrency)
    if args.concurrency > max_slots:
        raise SystemExit(f"{args.concurrency} sequences but only "
                         f"{max_slots} decode slots")

    try:  # actual reserve after arm -- the raise to 10240-row blocks is
        # exactly what this prints, so OOM-vs-stall tuning has a number
        import torch
        free_b, total_b = torch.cuda.mem_get_info(args.gpu)
        print(f"[mem] after arm: {free_b / (1 << 30):.1f} GiB free of "
              f"{total_b / (1 << 30):.1f} GiB", flush=True)
    except Exception:
        pass

    def barrier(slot_state):
        # host-side observation marker ONLY -- no trace ops here. The device
        # runs decode steps autonomously and may retire them all before the
        # host observes the last first token; any reset would race that.
        print(f"\n[barrier] all {len(slot_state)} first tokens observed "
              f"(host); decode steps continue device-side", flush=True)

    seqs = [("syn", args.input_tokens)] * args.concurrency
    session.reset_trace(0)
    t0 = time.perf_counter()
    try:
        slot_state = ds.run_sequences(
            session, seqs, None,
            max_tokens=args.max_tokens, max_len=args.max_len, eos=eos,
            timeout_s=args.timeout_s, on_all_first_tokens=barrier)
    except ds.StallError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    wall_s = time.perf_counter() - t0

    intervals, decode_steps, first_terminal, wrapped = pair_intervals(
        session, args.trace_records)
    print(f"[trace] {len(intervals)} intervals, "
          f"{len(decode_steps)} batch-namespace markers, "
          f"{len(first_terminal)} slots with terminals, wrapped={wrapped}",
          flush=True)
    if wrapped:
        print(f"WARNING: run WRAPPED the {args.trace_records}-record ring — "
              f"oldest events are gone; treat every number as a lower bound "
              f"or rerun smaller", flush=True)

    # ---- phase split on the device-side anchors ----
    # primary: per-slot first Terminal (the last prefill retirement);
    # fallback: batch-namespace markers (only multi-row decode feeds).
    if first_terminal:
        t_split_ns = max(first_terminal.values())
        split_src = f"max of {len(first_terminal)} per-slot first Terminals"
    elif decode_steps:
        t_split_ns = min(d["clock_ns"] for d in decode_steps)
        split_src = "batch-namespace markers"
    else:
        print("WARNING: no Terminal or decode markers found — the whole run "
              "stays in the prefill bucket and decode reports 0", flush=True)
        t_split_ns = None
        split_src = "none"
    if t_split_ns is not None:
        pre = [iv for iv in intervals if iv["start_ns"] < t_split_ns]
        dec = [iv for iv in intervals if iv["start_ns"] >= t_split_ns]
    else:
        pre, dec = intervals, []
    print(f"[split] boundary via {split_src}: prefill {len(pre)} / "
          f"decode {len(dec)} intervals", flush=True)

    stats = {"total": phase_stats(intervals, args.workers),
             "prefill": phase_stats(pre, args.workers),
             "decode": phase_stats(dec, args.workers)}
    for name in ("total", "prefill", "decode"):
        print(f"[{name}] span {stats[name]['span_ms']:.1f} ms, worker-busy "
              f"{stats[name]['worker_per_worker_ms']:.1f} ms/worker "
              f"(sum {stats[name]['worker_ms']:.1f}), busy "
              f"{stats[name]['busy_pct']:.1f}%, "
              f"{stats[name]['n_intervals']} intervals", flush=True)

    # ---- per-slot timing ----
    slots = []
    for slot, st in sorted(slot_state.items()):
        ttft = (st["t_first"] - st["t_submit"]) if st["t_first"] else None
        dec_t = (st["t_last"] - st["t_first"]) if st["t_last"] and st["t_first"] \
            else None
        n = len(st["generated"])
        slots.append({
            "slot": slot, "prompt_len": st["prompt_len"], "tokens": n,
            "ttft_ms": ttft * 1e3 if ttft else None,
            "decode_s": dec_t,
            "decode_tok_s": (n - 1) / dec_t if dec_t and n > 1 else None,
        })
    ttfts = [s["ttft_ms"] for s in slots if s["ttft_ms"]]
    rates = [s["decode_tok_s"] for s in slots if s["decode_tok_s"]]

    summary = {"tag": tag, "input_tokens": args.input_tokens,
               "concurrency": args.concurrency, "max_tokens": args.max_tokens,
               "wall_s": wall_s, "eos": eos, "slots": slots,
               "workers": args.workers,
               "trace_records": args.trace_records, "wrapped": wrapped,
               "n_decode_step_markers": len(decode_steps),
               "split_source": split_src,
               "first_terminal_ns": first_terminal,
               "t_split_ns": t_split_ns,
               "decode_steps": decode_steps}
    if ttfts:
        summary["ttft_ms_mean"] = statistics.fmean(ttfts)
        summary["ttft_ms_max"] = max(ttfts)
    if rates:
        summary["decode_tok_s_per_seq"] = statistics.fmean(rates)
    summary.update({f"{name}_{k}": v
                    for name in ("total", "prefill", "decode")
                    for k, v in stats[name].items()})

    # ---- full dumps: each interval lands in exactly one phase file ----
    for phase, ivs in (("prefill", pre), ("decode", dec)):
        n = len(ivs)
        est_gb = n * 180 / (1 << 30)
        free_gb = shutil.disk_usage(out).free / (1 << 30)
        t0_ns = min(iv["start_ns"] for iv in ivs) if ivs else 0
        op_ms = Counter()
        for iv in ivs:
            op_ms[iv["func_name"]] += iv["ns"] / 1e6
        head = {"phase": phase, "tag": tag, "wrapped": wrapped,
                "n_intervals": n, "baseline_ns": t0_ns,
                "span_ms": stats[phase]["span_ms"],
                "worker_ms": stats[phase]["worker_ms"],
                "worker_per_worker_ms": stats[phase]["worker_per_worker_ms"],
                "busy_pct": stats[phase]["busy_pct"],
                "per_op_ms": dict(op_ms.most_common())}
        print(f"[dump {phase}] {n} intervals ~= {est_gb:.2f} GB compact "
              f"JSON (disk free {free_gb:.0f} GB)", flush=True)
        if est_gb > free_gb:
            print(f"WARNING: estimated {est_gb:.1f} GB exceeds "
                  f"{free_gb:.0f} GB free at {out} — write will fail "
                  f"partway", flush=True)
        dump_phase_json(out / f"{tag}_{phase}.json", head, ivs, t0_ns)

    (out / f"{tag}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # the 9 HF-comparable numbers: spans (denominators), per-worker busy ms
    # (numerators, summed worker time / worker count), busy% —
    # total / prefill / decode.
    print(f"\nRESULT: [{tag}] spans_ms total "
          f"{stats['total']['span_ms']:.1f} "
          f"(prefill {stats['prefill']['span_ms']:.1f} + decode "
          f"{stats['decode']['span_ms']:.1f}) | worker_ms/{args.workers} total "
          f"{stats['total']['worker_per_worker_ms']:.1f} "
          f"(prefill {stats['prefill']['worker_per_worker_ms']:.1f} + decode "
          f"{stats['decode']['worker_per_worker_ms']:.1f}) | busy% total "
          f"{stats['total']['busy_pct']:.1f} "
          f"(prefill {stats['prefill']['busy_pct']:.1f} / decode "
          f"{stats['decode']['busy_pct']:.1f}) | "
          f"ttft {summary['ttft_ms_mean']:.1f} ms (max "
          f"{summary['ttft_ms_max']:.1f}) | "
          f"decode {summary.get('decode_tok_s_per_seq', 0):.1f} tok/s/seq"
          f" -> {out / (tag + '_summary.json')}", flush=True)
    for slot, st in sorted(slot_state.items()):
        session.kv_release(slot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
