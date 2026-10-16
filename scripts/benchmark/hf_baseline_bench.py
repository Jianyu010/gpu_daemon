#!/usr/bin/env python3
"""HuggingFace transformers baseline for the single-card decode matrix.

This is the official-implementation side of the comparison: the real
Qwen3.6-27B (hybrid GDN + full-attention, 64 layers) loaded from the
HF-format checkpoint with `transformers`, bf16, running the SAME protocol
as the TAPID matrix:

  * one cell = (input_tokens T, concurrency C),
  * ONE prefill phase, then max_token-1 = 4 decode iterations,
  * prefill/decode/total ms, MEAN over --repeats (a --warmup pass runs
    first so the first-trace cost stays out).

Two concurrency methods (--parallel), the TAPID-comparable one second:

  * batch (default): C independent equal-length sequences through the
    batch dimension - one (C, T) prefill forward, decode steps advance
    the whole batch. Each sequence keeps its own KV/GDN cache and
    attention never crosses sequences; there is no mask packing.
  * per-request: the daemon's frontier protocol - each prompt is its OWN
    request with its own forwards and caches, no batch axis. C
    independent (1, T) prefills are issued back-to-back WITHOUT host
    syncs so their kernels interleave on the device; every decode
    iteration advances each request one token on its own cache with one
    sync at the iteration boundary (TAPID's K=1 step).

ONE CELL PER PROCESS (nsys wraps it):

  nsys profile -o hf_in64_c1 --trace=cuda,nvtx --force-overwrite=true \
      python3 scripts/benchmark/hf_baseline_bench.py \
      --model /data/models/Qwen3.6-27B --tokens 64 --concurrency 1 \
      --parallel per-request --out bench_results/hf_matrix
  nsys export --type sqlite --force-overwrite=true hf_in64_c1.nsys-rep
  python3 scripts/benchmark/nsys_busy.py hf_in64_c1.sqlite \
      --phase-stats --out-prefix bench_results/hf_matrix/in64_c1_batch.nsys

Output is the mean timing block only (no per-rep dumps, no PNGs); the
nsys side comes from `nsys_busy.py --phase-stats` and both files are
merged by `hf_sweep_summary.py`.

NVTX ranges `hf_cell` (all timed reps), `hf_prefill` / `hf_decode`
bracket the phases, identically under both methods.

Needs a transformers release with Qwen3-Next-class GDN support
(`pip install -U transformers`) and an HF-format checkpoint directory
(config.json + safetensors) or a hub id. 27B bf16 ~ 54 GiB - A100-80.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch


def _timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def _result(args, prefill_s, decode_s):
    """Mean-only timing block: no per-rep dumps, total = prefill + decode."""
    prefill_ms = statistics.fmean(prefill_s) * 1e3
    decode_ms = statistics.fmean(decode_s) * 1e3
    return {
        "input_tokens": args.tokens, "concurrency": args.concurrency,
        "max_token": args.max_token, "repeats": args.repeats,
        "parallel": args.parallel,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": prefill_ms + decode_ms,
    }


def run_cell(args, model):
    if args.parallel == "per-request":
        return _run_cell_per_request(args, model)
    return _run_cell_batch(args, model)


def _run_cell_batch(args, model):
    dev = torch.device(f"cuda:{args.gpu}")
    C, T = args.concurrency, args.tokens
    vocab = model.config.vocab_size
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    input_ids = torch.randint(0, vocab, (C, T), generator=g).to(dev)
    attn = torch.ones_like(input_ids)

    prefill_s, decode_s = [], []
    for rep in range(args.warmup + args.repeats):
        timed = rep >= args.warmup
        if timed and rep == args.warmup:
            # one NVTX bracket around exactly the timed reps, so
            # `nsys_busy.py` windows the reduction past load/warmup/
            # inter-rep bookkeeping. cudaProfilerStart/Stop lets
            # `nsys profile --capture-range=cudaProfilerApi` record
            # ONLY this region: the 13 s weight-load phase's H2D
            # records never enter the report. ORDER MATTERS: profiler
            # start/stop must sit OUTSIDE the hf_cell push/pop, or the
            # range's end event falls after capture stops and the
            # reducer finds no finished hf_cell range. No-op when nsys
            # isn't ranging on it.
            torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push("hf_cell")

        # ---- prefill: one forward on the whole (C, T) batch ----
        # logits_to_keep=1: only the last position's logits are used,
        # and the default materializes lm_head over ALL C*T positions
        # in fp32 (~15.2k vocab x 40960 pos = ~25 GB at in10240_c4) -
        # the OOM at 10K tokens. Irrelevant at 4 tokens, decisive here.
        torch.cuda.nvtx.range_push("hf_prefill")
        out, dt = _timed(lambda: model(
            input_ids=input_ids, attention_mask=attn, use_cache=True,
            logits_to_keep=1))
        torch.cuda.nvtx.range_pop()
        if timed:
            prefill_s.append(dt)

        # ---- decode: 4 steps from the prefill cache, K=1 per step ----
        past = out.past_key_values
        next_tok = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.nvtx.range_push("hf_decode")
        _, dt = _timed(lambda: _decode_steps(model, past, next_tok,
                                             args.max_token - 1))
        torch.cuda.nvtx.range_pop()
        if timed:
            decode_s.append(dt)
    if prefill_s:
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()

    return _result(args, prefill_s, decode_s)


def _run_cell_per_request(args, model):
    dev = torch.device(f"cuda:{args.gpu}")
    C, T = args.concurrency, args.tokens
    vocab = model.config.vocab_size
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    # one independent request per prompt: its own ids, its own caches
    ids = [torch.randint(0, vocab, (1, T), generator=g).to(dev)
           for _ in range(C)]

    prefill_s, decode_s = [], []
    for rep in range(args.warmup + args.repeats):
        timed = rep >= args.warmup
        if timed and rep == args.warmup:
            torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push("hf_cell")

        # ---- prefill: C independent (1,T) forwards issued without host
        #      syncs so their kernels interleave on the device.
        #      logits_to_keep=1 for the same reason as the batch path:
        #      all 4 output objects stay alive until the loop ends, so
        #      full-sequence logits (4 x 6 GB fp32 at in10240) would OOM.
        torch.cuda.nvtx.range_push("hf_prefill")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = [model(input_ids=ids[r], use_cache=True, logits_to_keep=1)
                for r in range(C)]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.cuda.nvtx.range_pop()
        if timed:
            prefill_s.append(dt)

        # ---- decode: max_token-1 iterations; every iteration advances
        #      each request one token on its own cache, one sync at the
        #      iteration boundary (TAPID's K=1 decode step) ----
        caches = [o.past_key_values for o in outs]
        toks = [o.logits[:, -1].argmax(-1, keepdim=True) for o in outs]
        torch.cuda.nvtx.range_push("hf_decode")
        t0 = time.perf_counter()
        for _ in range(args.max_token - 1):
            nxt = []
            for r in range(C):
                o = model(input_ids=toks[r], past_key_values=caches[r],
                          use_cache=True)
                caches[r] = o.past_key_values
                nxt.append(o.logits[:, -1].argmax(-1, keepdim=True))
            toks = nxt
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.cuda.nvtx.range_pop()
        if timed:
            decode_s.append(dt)
    if prefill_s:
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()

    return _result(args, prefill_s, decode_s)


def _decode_steps(model, past, next_tok, steps):
    for _ in range(steps):
        out = model(input_ids=next_tok, past_key_values=past,
                    use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1].argmax(-1, keepdim=True)
    return next_tok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True,
                   help="HF-format checkpoint dir (config.json + "
                        "safetensors) or hub id")
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--parallel", choices=("batch", "per-request"),
                   default="batch",
                   help="batch: one (C,T) forward (default); per-request: "
                        "C independent requests, no batch axis")
    p.add_argument("--out", type=Path, default=None,
                   help="write in{T}_c{C}_{parallel}.json here (for "
                        "hf_sweep_summary.py)")
    p.add_argument("--max-token", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261014)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device visible to torch")
    torch.cuda.set_device(args.gpu)

    from transformers import AutoModelForCausalLM
    print(f"[load] {args.model} -> cuda:{args.gpu} (bf16)...", flush=True)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to(f"cuda:{args.gpu}")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    print(f"[load] ready in {time.perf_counter() - t0:.1f}s "
          f"({model.__class__.__name__})", flush=True)

    result = run_cell(args, model)
    print(json.dumps(result, sort_keys=True), flush=True)
    print(f"RESULT: [{args.parallel}] prefill {result['prefill_ms']:.2f} ms, "
          f"decode {result['decode_ms']:.2f} ms, "
          f"total {result['total_ms']:.2f} ms "
          f"(means over {args.repeats} reps)", flush=True)
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / (f"in{args.tokens}_c{args.concurrency}_"
                          f"{args.parallel}.json")
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"RESULT: wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
