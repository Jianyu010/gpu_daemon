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
    args = parser.parse_args()

    prompts = args.prompt or ["The capital of France is"]
    checkpoint = Path(args.checkpoint)
    eos = args.eos if args.eos is not None else resolve_eos(checkpoint)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))

    # ---- arm: bind -> launch -> program -> configure (runner order) ----
    session = TapidVllmSession([args.gpu])
    # N_TERMINAL is an INDEX into the abi sizes table (see _configure_tapid_
    # decode in the vLLM runner); the pool size is the value stored at it.
    max_slots = int(session.abi[N_TERMINAL])
    if len(prompts) > max_slots:
        raise SystemExit(
            f"{len(prompts)} prompts but only {max_slots} decode slots; "
            f"drop some --prompt flags"
        )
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
        session, max_slots=max_slots, max_len=args.max_len, eos_id=eos
    )
    print(f"armed: eos={eos}, slots={max_slots}, max_len={args.max_len}",
          flush=True)

    # ---- submit every prefill up front: real slot-level concurrency ----
    t_arm_done = time.perf_counter()
    slot_state: dict[int, dict] = {}
    for slot, text in enumerate(prompts):
        if args.stagger_sec > 0 and slot > 0:
            time.sleep(args.stagger_sec)
        ids = tokenizer(text).input_ids
        prompt_len = len(ids)
        if prompt_len + args.max_tokens > args.max_len:
            print(f"[slot {slot}] WARNING: prompt_len({prompt_len}) + "
                  f"max_tokens({args.max_tokens}) > max_len({args.max_len}); "
                  f"the device budget will cut the sequence short",
                  file=sys.stderr)
        # Review 1.3: submit TOKEN IDS as [T, 1] F32 — the program's entry
        # Embed SOP gathers the vocabulary rows on-device. A plain python list
        # costs nothing at this size and JITs nothing after the persistent
        # kernel went resident.
        session.kv_alloc(slot, prompt_len, args.max_tokens)
        session.submit(slot, ids, prompt_len, 1, dtype=DTYPE_F32)
        slot_state[slot] = {
            "ids": ids, "prompt_len": prompt_len, "text": text,
            "generated": [], "t_submit": time.perf_counter(),
            "t_first": None, "t_last": None,
        }
        print(f"[slot {slot}] prefill submitted: prompt_len={prompt_len} "
              f"budget={args.max_tokens}", flush=True)

    # ---- drain loop: round-robin the slots until each is done ----
    active = set(slot_state)
    last_progress = time.perf_counter()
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
                    slot, 2 * (prompt_len + args.max_tokens + 8),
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
                if len(st["generated"]) >= args.max_tokens:
                    print(f"[slot {slot}] budget reached "
                          f"({args.max_tokens} tokens)", flush=True)
                    active.discard(slot)
                    break
        if not progressed and time.perf_counter() - last_progress > args.timeout_s:
            waiting = {s: len(slot_state[s]["generated"]) for s in sorted(active)}
            print(f"STALL: no token for {args.timeout_s:.0f}s; pending slots "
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
            return 1

    # ---- report ----
    wall_arm = time.perf_counter() - t_arm_done
    print(f"\nall {len(slot_state)} prompt(s) done in {wall_arm:.2f}s "
          f"(incl. arm)", flush=True)
    for slot, st in sorted(slot_state.items()):
        n = len(st["generated"])
        gen = tokenizer.decode(st["generated"], skip_special_tokens=False)
        ttft = (st["t_first"] - st["t_submit"]) if st["t_first"] else float("nan")
        decode_t = (st["t_last"] - st["t_first"]) if n > 1 else 0.0
        rate = (n - 1) / decode_t if n > 1 and decode_t > 0 else float("nan")
        print(f"\n[slot {slot}] prompt: {st['text']!r}")
        print(f"[slot {slot}] tokens ({n}): {st['generated']}")
        print(f"[slot {slot}] text: {gen!r}")
        print(f"[slot {slot}] ttft={ttft * 1e3:.1f}ms "
              f"decode={decode_t:.3f}s ({n - 1} steps, {rate:.1f} tok/s)")
    if args.audit:
        print("\nkv_audit:\n" + session.kv_audit())

    for slot in slot_state:
        session.kv_release(slot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
