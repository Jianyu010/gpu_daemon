"""TAPID-only decode smoke: prefill + device self-loop, no vLLM in the loop.

Drives the WHOLE decode path (issue #190) the way the vLLM runner does, minus
the engine: tokenize the prompt(s) host-side, kv_alloc + submit the prefill as
[T, 1] F32 token ids (review 1.3 — the program's entry Embed SOP gathers the
vocabulary rows on-device; no host-side gather, no [T, hidden] upload), then
drain the head SOP's [T,2] terminals and let the device-side decode back edge
feed step after step
until EOS or the token budget. Prints per-token timings the vLLM path does not
surface.

Only three knobs to care about: --prompt (repeatable), --max-tokens, --gpu.
Everything else has a working default.

Run (same env as the prefill tests; TAPID_PY_LIB defaults in-process):
    CUDA_VISIBLE_DEVICES=7 python3 \
        models/model_assembly/qwen3_6_27b_dense/decode_smoke.py \
        --checkpoint /data/models/Qwen3.6-27B \
        --prompt "The capital of France is" --max-tokens 16

    # two prompts in flight concurrently (each gets its own decode slot):
    ... --prompt "The capital of France is" --prompt "写一首关于秋天的诗" \
        --max-tokens 32

The heavy part of main() is factored into three reusable calls so the load
matrix runner (scripts/benchmark/decode_load_matrix.py) can arm the persistent
kernel ONCE and sweep many (input length x concurrency) cells in-process:

    session, eos, _ = arm_session(checkpoint, max_len=2048)   # bind+launch+program
    session.reset_trace(0)                                    # bound the snapshot
    slot_state = run_sequences(session, seqs, tokenizer, ...) # submit+drain one cell
    worker_load_report(session, out_dir, stem, title)         # per-cell JSON+PNG
    for slot in slot_state: session.kv_release(slot)          # slots recycle

TAPID's kernel is persistent and stays resident; nothing in the cell loop
re-binds weights or re-launches.

Classification of drained rows (head SOP contract): the prefill terminal is
[T, 2] — one per-position argmax row per prompt token, of which ONLY the last
row (pos == prompt_len-1) is the sampled token; every decode step's terminal
is [1, 2] with pos >= prompt_len. Rows are told apart by their TokenId
sidecar pos, exactly as the decode back edge (DecodeBackEdge, review 1.5)
reads the slot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Self-locating, same trick as prefill_bench.py: repo root + python/ from this
# file's own path, TAPID_PY_LIB defaulted in-process (existing env wins).
_TAPID_REPO = Path(__file__).resolve().parents[3]
for _p in (str(_TAPID_REPO), str(_TAPID_REPO / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault(
    "TAPID_PY_LIB", str(_TAPID_REPO / "build" / "libtapid_py.so")
)

from tapid.bench.abi import DTYPE_F32, N_TERMINAL, TapidError
from tapid_vllm import TapidVllmSession
from models.model_assembly.qwen3_6_27b_dense import vllm_adapter


class StallError(RuntimeError):
    """No token from any slot for the stall guard's window; dumps are printed."""


def resolve_eos(checkpoint: Path) -> int:
    """eos_token_id straight from config.json (first entry when it is a list)."""
    cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    eos = cfg.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0] if eos else None
    if eos is None:
        eos = cfg.get("text_config", {}).get("eos_token_id")
    if eos is None:
        raise SystemExit("config.json has no eos_token_id; pass --eos")
    return int(eos)


def synthetic_ids(n_tokens: int) -> list[int]:
    """Deterministic non-EOS token ids for a length-pinned synthetic prompt.

    The device gathers vocab rows from the ids themselves (review 1.3), so
    content is irrelevant to the load; ids stay in [7, 100007) — well under
    the Qwen vocab and clear of the real eos ids (151643/151645), so a
    synthetic run can never trip an early EOS stop.
    """
    return [(i * 104729 + 7) % 100000 + 7 for i in range(n_tokens)]


def arm_session(checkpoint, gpu: int = 0, max_len: int = 2048,
                eos: int | None = None, slots: int | None = None):
    """bind -> launch -> set_program -> configure_decode (the runner order).

    The expensive half of the setup (weight arena upload) happens here ONCE;
    every later run_sequences on the returned session reuses the resident
    persistent kernel. Returns (session, eos, max_slots).

    ``slots`` caps how many decode slots the kv layout is built for (default:
    the full terminal pool, N_TERMINAL). The KV pool is sized worst-case per
    configured slot — at max_len 16384 that is 1 GiB of paged pages PER SLOT
    — so a 4-sequence bench on an 80 GB card next to the 54 GiB weight arena
    must configure 4 slots (~4.3 GiB), not 16 (~17 GiB). Slot ids stay
    0..slots-1; arming fewer than the pool is fully supported by the mgr.
    """
    checkpoint = Path(checkpoint)
    eos = eos if eos is not None else resolve_eos(checkpoint)
    session = TapidVllmSession([gpu])
    # N_TERMINAL is an INDEX into the abi sizes table (see _configure_tapid_
    # decode in the vLLM runner); the pool size is the value stored at it.
    max_slots = int(session.abi[N_TERMINAL])
    cfg_slots = max(1, min(int(slots) if slots else max_slots, max_slots))
    t0 = time.perf_counter()
    weights = vllm_adapter.load_decoder_weights(checkpoint)
    tail = vllm_adapter.load_decode_tail_weights(checkpoint)
    session.bind_weights_from_host(0, weights + tail, timeout_ms=1_800_000)
    print(
        f"bind: {len(weights) + len(tail)} weights, "
        f"{vllm_adapter.arena_nbytes(weights + tail) / (1 << 30):.1f} GiB, "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    session.launch()
    time.sleep(0.3)
    session.set_program(
        vllm_adapter.decoder_program_payload(
            session.abi, output_head=True, embed_entry=True
        ),
        timeout_ms=600_000,
    )
    vllm_adapter.configure_decode(
        session, max_slots=cfg_slots, max_len=max_len, eos_id=eos
    )
    print(f"armed: eos={eos}, slots={cfg_slots} (pool {cfg_slots}/{max_slots}"
          f" of terminal depth), max_len={max_len}", flush=True)
    return session, eos, max_slots


def run_sequences(session: TapidVllmSession, seqs, tokenizer, *,
                  max_tokens: int, max_len: int, eos: int,
                  timeout_s: float = 60.0, stagger_sec: float = 0.0,
                  on_all_first_tokens=None):
    """Submit every prefill up front, then drain all slots to completion.

    ``seqs`` is a list of ("syn", n_tokens) / ("text", prompt) pairs in
    submission order — slot-level concurrency is exactly len(seqs). Returns
    the per-slot state dict; raises StallError (after dumping device state)
    when no slot produces a token for ``timeout_s``.

    ``on_all_first_tokens``, when given, is called once — right after the
    LAST slot's first sampled token arrives, i.e. at the moment every
    prefill has retired — with the slot_state dict. The phase-bench runner
    uses it to snapshot the trace ring between the prefill and decode
    phases (a trace reset inside the callback bounds the decode window).
    """
    t_arm_done = time.perf_counter()
    slot_state: dict[int, dict] = {}
    for slot, (kind, val) in enumerate(seqs):
        if stagger_sec > 0 and slot > 0:
            time.sleep(stagger_sec)
        if kind == "syn":
            ids, text = synthetic_ids(int(val)), f"<synthetic:{val}tok>"
        else:
            ids, text = tokenizer(val).input_ids, val
        prompt_len = len(ids)
        if prompt_len + max_tokens > max_len:
            print(f"[slot {slot}] WARNING: prompt_len({prompt_len}) + "
                  f"max_tokens({max_tokens}) > max_len({max_len}); "
                  f"the device budget will cut the sequence short",
                  file=sys.stderr)
        # Review 1.3: submit TOKEN IDS as [T, 1] F32 — the program's entry
        # Embed SOP gathers the vocabulary rows on-device. A plain python list
        # costs nothing at this size and JITs nothing after the persistent
        # kernel went resident.
        session.kv_alloc(slot, prompt_len, max_tokens)
        session.submit(slot, ids, prompt_len, 1, dtype=DTYPE_F32)
        slot_state[slot] = {
            "ids": ids, "prompt_len": prompt_len, "text": text,
            "generated": [], "t_submit": time.perf_counter(),
            "t_first": None, "t_last": None,
        }
        print(f"[slot {slot}] prefill submitted: prompt_len={prompt_len} "
              f"budget={max_tokens}", flush=True)

    # ---- drain loop: round-robin the slots until each is done ----
    active = set(slot_state)
    last_progress = time.perf_counter()
    barrier_fired = False
    while active:
        progressed = False
        for slot in sorted(active):
            st = slot_state[slot]
            prompt_len = st["prompt_len"]
            try:
                # The prefill terminal is [prompt_len, 2] (review 1.3: the
                # head SOP's per-position argmax rows) — the buffer must
                # cover it, not just the decode tail (long-prompt crash,
                # review #190 §3 T5).
                payload, rows, cols, mirrors = session.fetch_with_token_ids(
                    slot, 2 * (prompt_len + max_tokens + 8),
                    timeout_ms=200,
                )
            except TapidError as exc:
                if "timed out" not in str(exc):
                    raise
                continue   # nothing queued this round; next slot's turn
            if rows == 0 or cols != 2:
                print(f"[slot {slot}] unexpected terminal shape rows={rows} "
                      f"cols={cols}", file=sys.stderr)
                continue
            now = time.perf_counter()
            for r, tid in enumerate(mirrors[:rows]):
                pos, seq_rows = int(tid.pos), int(tid.seq_rows)
                token = int(payload[r * cols + 1])
                if pos < prompt_len - 1:
                    continue   # per-position argmax row — not the sample
                first = pos == prompt_len - 1
                st["generated"].append(token)
                if first or st["t_first"] is None:
                    label = "prefill" if first else "decode"
                    if st["t_first"] is None:
                        st["t_first"] = now
                        print(f"[slot {slot}] {label} tok #1 id={token} "
                              f"ttft={now - st['t_submit']:.3f}s", flush=True)
                        if (on_all_first_tokens is not None
                                and not barrier_fired
                                and all(s["t_first"]
                                        for s in slot_state.values())):
                            barrier_fired = True
                            on_all_first_tokens(slot_state)
                    else:
                        print(f"[slot {slot}] {label} tok #1 id={token} "
                              f"(late prefill result)", flush=True)
                else:
                    dt = (now - st["t_last"]) if st["t_last"] else 0.0
                    print(f"[slot {slot}] tok #{len(st['generated'])} "
                          f"id={token} dt={dt * 1e3:.1f}ms "
                          f"pos={pos}", flush=True)
                st["t_last"] = now
                progressed = True
                last_progress = now
                if token == eos:
                    print(f"[slot {slot}] EOS after "
                          f"{len(st['generated'])} tokens", flush=True)
                    active.discard(slot)
                    break
                if len(st["generated"]) >= max_tokens:
                    print(f"[slot {slot}] budget reached "
                          f"({max_tokens} tokens)", flush=True)
                    active.discard(slot)
                    break
        if not progressed and time.perf_counter() - last_progress > timeout_s:
            waiting = {s: len(slot_state[s]["generated"]) for s in sorted(active)}
            print(f"STALL: no token for {timeout_s:.0f}s; pending slots "
                  f"(generated so far): {waiting}; dumping device state",
                  file=sys.stderr)
            # Stall diagnosis: the per-slot turn ledger (feeds/turn_wm) says
            # WHERE a chain died. feeds - turn_wm == 0 with no new turns: the
            # back edge stopped feeding (starved). Stuck at 1: a step is owed
            # a turn that never settled — either the terminal never returned
            # (upstream stall) or its row resolved to no slot (identity lost,
            # turn not credited). The device dump that follows gives the
            # kernel-side view.
            try:
                print("\nkv_audit at stall:\n" + session.kv_audit(),
                      file=sys.stderr)
            except Exception as exc:
                print(f"kv_audit at stall failed: {exc}", file=sys.stderr)
            session.debug_dump()
            time.sleep(3.0)
            session.debug_dump()
            raise StallError(
                f"no token for {timeout_s:.0f}s; pending: {waiting}")

    print(f"\nall {len(slot_state)} sequence(s) done in "
          f"{time.perf_counter() - t_arm_done:.2f}s (submit+drain)",
          flush=True)
    return slot_state


def print_report(session: TapidVllmSession, slot_state: dict, tokenizer,
                 audit: bool = False) -> None:
    """Per-slot token/timing summary (same lines decode_smoke always printed)."""
    for slot, st in sorted(slot_state.items()):
        n = len(st["generated"])
        gen = (tokenizer.decode(st["generated"], skip_special_tokens=False)
               if tokenizer is not None else "<no tokenizer: synthetic ids>")
        ttft = (st["t_first"] - st["t_submit"]) if st["t_first"] else float("nan")
        decode_t = (st["t_last"] - st["t_first"]) if n > 1 else 0.0
        rate = (n - 1) / decode_t if n > 1 and decode_t > 0 else float("nan")
        print(f"\n[slot {slot}] prompt: {st['text']!r}")
        print(f"[slot {slot}] tokens ({n}): {st['generated']}")
        print(f"[slot {slot}] text: {gen!r}")
        print(f"[slot {slot}] ttft={ttft * 1e3:.1f}ms "
              f"decode={decode_t:.3f}s ({n - 1} steps, {rate:.1f} tok/s)")
    if audit:
        print("\nkv_audit:\n" + session.kv_audit())


def worker_load_report(session: TapidVllmSession, out_dir, stem: str,
                       title: str):
    """Decode the trace ring into the whole-flow load graph + busy table.

    Writes ``<stem>.json`` (intervals + stats) and ``<stem>.png`` (Gantt) into
    ``out_dir``; returns the payload dict, or None when the ring held no
    worker records.
    """
    from tapid.bench.worker_gantt import (
        format_busy_table, try_render_worker_gantt, worker_busy_stats,
    )

    intervals = session.read_worker_intervals(0)
    if not intervals:
        print("\nworker-load: no WorkerStart/WorkerEnd records in the "
              "trace ring — was the library built with "
              "TAPID_TEST_PIPELINE_TRACE, and did any job run?", flush=True)
        return None
    # Big-cell guard: a fully-captured in1024 x 8 cell carries millions of
    # intervals — the raw intervals array alone would be a multi-hundred-MB
    # JSON. Above the limit the JSON keeps stats only (it still feeds
    # summary.csv/md); the Gantt always renders — worker_gantt grid-merges
    # huge captures instead of drawing one rect per interval.
    _FULL_DUMP_INTERVAL_LIMIT = 2_000_000
    full_dump = len(intervals) <= _FULL_DUMP_INTERVAL_LIMIT
    if not full_dump:
        print(f"\nworker-load: {len(intervals)} intervals > "
              f"{_FULL_DUMP_INTERVAL_LIMIT} — JSON keeps stats only; "
              f"the Gantt renders from grid-merged bars", flush=True)
    t0_ns = min(iv["start_ns"] for iv in intervals)
    stats = worker_busy_stats(intervals)
    print("\nworker-load (prefill + decode, whole flow):\n"
          + format_busy_table(stats), flush=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gantt = try_render_worker_gantt(intervals, t0_ns, out_dir / f"{stem}.png",
                                    title)
    payload = {
        "baseline_ns": t0_ns,
        "span_ms": stats["span_ms"],
        "overall_busy_pct": stats["overall_busy_pct"],
        "workers": stats["workers"],
        "per_op_ms": stats["per_op_ms"],
        "gantt_png": str(gantt) if gantt else None,
        "intervals": [
            {
                "worker": iv["worker"], "func_name": iv["func_name"],
                "func_id": iv["func_id"], "stage": iv["stage"],
                "job_id": iv["job_id"], "sb_idx": iv["sb_idx"],
                "start_us": (iv["start_ns"] - t0_ns) / 1000.0,
                "end_us": (iv["end_ns"] - t0_ns) / 1000.0,
                "ns": iv["ns"],
            }
            for iv in intervals
        ] if full_dump else [],
    }
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"worker-load: {json_path}"
          + (f" + {gantt}" if gantt else " (matplotlib missing, no PNG)"),
          flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TAPID decode smoke: prompt in, timed tokens out, no vLLM"
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Local HF checkpoint dir of Qwen3.6-27B")
    parser.add_argument("--prompt", action="append", default=[],
                        help="Prompt text; repeat for concurrent prompts "
                             "(bounded by the terminal pool, checked after "
                             "the device opens). Default: the France one.")
    parser.add_argument("--n-input-tokens", type=int, action="append",
                        default=[],
                        help="Synthetic prompt of exactly N token ids (no "
                             "tokenizer, deterministic non-EOS ids — the "
                             "device gathers vocab rows on-device, so content "
                             "is irrelevant to the load). Repeat for "
                             "concurrent sequences; the load matrix runner "
                             "uses this to pin input length 4/16/64/1024.")
    parser.add_argument("--max-tokens", type=int, default=16,
                        help="Token budget per prompt (device EOS/budget also "
                             "stops a slot earlier)")
    parser.add_argument("--max-len", type=int, default=2048,
                        help="kv_cache max sequence length (prompt+generated)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="Logical device index inside CUDA_VISIBLE_DEVICES")
    parser.add_argument("--eos", type=int, default=None,
                        help="Override the eos id read from config.json")
    parser.add_argument("--timeout-s", type=float, default=60.0,
                        help="Stall guard: no token from any slot for this "
                             "long -> debug dump and exit 1")
    parser.add_argument("--stagger-sec", type=float, default=0.0,
                        help="Sleep this long before each prompt's "
                             "alloc+submit (except the first), emulating "
                             "real-world arrival gaps; 0 = back-to-back")
    parser.add_argument("--audit", action="store_true",
                        help="Print the kv_cache descriptor audit at the end")
    parser.add_argument("--worker-load", action="store_true",
                        help="Profile the WHOLE flow's worker occupancy: reset "
                             "the device trace ring before the prefill submit, "
                             "then after the run decode WorkerStart/WorkerEnd "
                             "(and Cleanup) intervals into a load graph PNG "
                             "and a per-worker busy-percentage table. Needs a "
                             "TAPID_TEST_PIPELINE_TRACE build (pyshim is one).")
    parser.add_argument("--worker-load-dir",
                        default=str(_TAPID_REPO / "bench_results"
                                    / "decode_smoke"),
                        help="Directory for the worker-load JSON + PNG "
                             "(default: <repo>/bench_results/decode_smoke)")
    args = parser.parse_args()

    # Sequences in submission order: synthetic token-id runs first (--n-input-
    # tokens; the load matrix runner pins input length with these), then text
    # prompts. No sequences at all -> the France default, as before; the
    # default must NOT be appended when synthetic runs were requested — that
    # would silently add an extra sequence (concurrency off by one).
    seqs: list[tuple[str, object]] = (
        [("syn", n) for n in args.n_input_tokens]
        + [("text", t) for t in (args.prompt
                                 or ([] if args.n_input_tokens
                                     else ["The capital of France is"]))]
    )
    checkpoint = Path(args.checkpoint)
    eos = args.eos if args.eos is not None else resolve_eos(checkpoint)

    tokenizer = None
    if any(kind == "text" for kind, _ in seqs):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))

    session, eos, max_slots = arm_session(checkpoint, gpu=args.gpu,
                                          max_len=args.max_len, eos=eos)
    if len(seqs) > max_slots:
        raise SystemExit(
            f"{len(seqs)} sequences but only {max_slots} decode slots; "
            f"drop some --prompt / --n-input-tokens flags"
        )

    # ---- worker-load profile: bound the trace snapshot to this run ----
    if args.worker_load:
        session.reset_trace(0)
        print("worker-load: trace ring reset", flush=True)

    try:
        slot_state = run_sequences(
            session, seqs, tokenizer,
            max_tokens=args.max_tokens, max_len=args.max_len, eos=eos,
            timeout_s=args.timeout_s, stagger_sec=args.stagger_sec,
        )
    except StallError as exc:
        print(f"decode_smoke: {exc}", file=sys.stderr)
        return 1

    print_report(session, slot_state, tokenizer, audit=args.audit)

    # ---- worker-load report: the WHOLE flow's per-worker occupancy ----
    if args.worker_load:
        worker_load_report(
            session, args.worker_load_dir,
            stem=(f"worker_load_seq{len(seqs)}_in"
                  f"{max(st['prompt_len'] for st in slot_state.values())}"
                  f"_maxtok{args.max_tokens}"),
            title=(f"worker load — {len(seqs)} seq(s), "
                   f"max {args.max_tokens} tokens"),
        )

    for slot in slot_state:
        session.kv_release(slot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
