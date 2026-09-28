#!/usr/bin/env python3
"""vLLM BF16 small-batch baseline for Qwen3.6-27B (Qwen3_5 architecture).

Measures, on the real checkpoint with the system vLLM 0.28.0:

* prefill (time-to-first-token, ``max_tokens=1``) at batch 1 for input lengths
  1/4/16/32/64/1024, using the same token ids as TAPID (``[23066]*T``, where
  23066 is the ``" hello"`` token);
* decode time-per-output-token (TPOT) at batch sizes 1/4/16/32/64 via the
  ``(lat129 - lat1) / 128`` method with ``ignore_eos=True`` and a 32-token
  context;
* a greedy first-token sanity check against HF's BF16 greedy first token.

The model is multimodal-wrapped (``Qwen3_5ForConditionalGeneration``); text-only
mode is forced with ``limit_mm_per_prompt={"image": 0, "video": 0}`` and raw
``prompt_token_ids`` (no multimodal inputs).  CUDA graphs are left ON (vLLM
default, not ``enforce_eager``) and prefix caching is OFF.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

HELLO_TOKEN_ID = 23066  # " hello", matches the TAPID reference manifest input_ids


def _percentile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("empty sample")
    pos = (len(ordered) - 1) * fraction
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (1.0 - (pos - lower)) + ordered[upper] * (pos - lower)


def _summarize_wall(values):
    values = [float(v) for v in values]
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("wall times must be finite, positive and non-empty")
    return {
        "count": len(values),
        "median_ms": statistics.median(values) * 1000.0,
        "mean_ms": statistics.fmean(values) * 1000.0,
        "p10_ms": _percentile(values, 0.10) * 1000.0,
        "p90_ms": _percentile(values, 0.90) * 1000.0,
        "min_ms": min(values) * 1000.0,
        "max_ms": max(values) * 1000.0,
        "raw_ms": [v * 1000.0 for v in values],
    }


def _dump_config(llm):
    info = {}
    try:
        vc = llm.llm_engine.vllm_config
        mc = vc.model_config
        info["model"] = mc.model
        info["dtype"] = str(mc.dtype)
        info["max_model_len"] = int(mc.max_model_len)
        info["limit_mm_per_prompt"] = dict(
            getattr(mc, "limit_mm_per_prompt", None) or {}
        )
        info["seed"] = getattr(mc, "seed", None)
        cc = vc.cache_config
        info["block_size"] = getattr(cc, "block_size", None)
        info["num_gpu_blocks"] = getattr(cc, "num_gpu_blocks", None)
        info["kv_cache_dtype"] = str(getattr(cc, "cache_dtype", None))
        comp = getattr(vc, "compilation_config", None)
        if comp is not None:
            info["cudagraph_capture_sizes"] = list(
                getattr(comp, "cudagraph_capture_sizes", None) or []
            )
            info["cudagraph_capture_mode"] = str(
                getattr(comp, "cudagraph_capture_mode", None)
            )
        sched = getattr(vc, "scheduler_config", None)
        info["max_num_seqs"] = getattr(sched, "max_num_seqs", None)
        info["scheduler"] = type(sched).__name__ if sched is not None else None
    except Exception as exc:  # pragma: no cover - best effort metadata
        info["config_error"] = repr(exc)
    info["attention_backend"] = _guess_attention_backend(llm)
    info["enforce_eager"] = bool(_engine_arg(llm, "enforce_eager"))
    info["enable_prefix_caching"] = bool(_engine_arg(llm, "enable_prefix_caching"))
    info["vllm_version"] = None
    try:
        import vllm
        info["vllm_version"] = vllm.__version__
    except Exception:
        pass
    return info


def _engine_arg(llm, name):
    try:
        return getattr(llm.llm_engine.vllm_config, name, None)
    except Exception:
        return None


def _guess_attention_backend(llm):
    try:
        mc = llm.llm_engine.vllm_config.model_config
        attn = getattr(mc, "attn_type", None)
        if attn is not None:
            return str(attn)
    except Exception:
        pass
    try:
        comp = llm.llm_engine.vllm_config.compilation_config
        if comp is not None:
            return str(getattr(comp, "attn_backend", None))
    except Exception:
        pass
    return "unknown (see log)"


def _timed_generate(llm, sampling_params, prompts):
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
    wall = time.perf_counter() - t0
    return outputs, wall


def run_prefill(llm, args, result):
    results = {}
    for tokens in args.prefill_tokens:
        prompt = [HELLO_TOKEN_ID] * tokens
        sp = args.sampling_factory(max_tokens=1)
        for i in range(args.warmups):
            llm.generate([prompt], sampling_params=sp, use_tqdm=False)
        walls = []
        for _ in range(args.prefill_reps):
            _, wall = _timed_generate(llm, sp, [prompt])
            walls.append(wall)
        results[str(tokens)] = _summarize_wall(walls)
        print(f"[prefill tp={args.tp} tokens={tokens}] median={results[str(tokens)]['median_ms']:.3f} ms "
              f"p10={results[str(tokens)]['p10_ms']:.3f} p90={results[str(tokens)]['p90_ms']:.3f}",
              flush=True)
        result["prefill"][str(tokens)] = results[str(tokens)]
        _save(result, args)
    return results


def run_decode(args, llm, result):
    results = {}
    for batch in args.decode_batches:
        prompts = [[HELLO_TOKEN_ID] * args.decode_tokens] * batch
        lat129 = []
        lat1 = []
        sp129 = args.sampling_factory(max_tokens=129, ignore_eos=True)
        sp1 = args.sampling_factory(max_tokens=1, ignore_eos=True)
        for _ in range(args.warmups):
            llm.generate(prompts, sampling_params=sp129, use_tqdm=False)
            llm.generate(prompts, sampling_params=sp1, use_tqdm=False)
        for _ in range(args.decode_reps):
            _, w = _timed_generate(llm, sp129, prompts)
            lat129.append(w)
            _, w = _timed_generate(llm, sp1, prompts)
            lat1.append(w)
        tpots = [(a - b) / 128.0 for a, b in zip(lat129, lat1)]
        median_tpot = statistics.median(tpots)
        entry = {
            "batch": batch,
            "lat129_ms": _summarize_wall(lat129),
            "lat1_ms": _summarize_wall(lat1),
            "tpot_seconds": {
                "count": len(tpots),
                "median": median_tpot,
                "mean": statistics.fmean(tpots),
                "raw": tpots,
            },
            "tpot_ms": median_tpot * 1000.0,
            "tokens_per_second": batch / median_tpot,
        }
        results[str(batch)] = entry
        print(f"[decode tp={args.tp} batch={batch}] TPOT={median_tpot*1000:.3f} ms "
              f"tok/s={batch/median_tpot:.2f}", flush=True)
        result["decode"][str(batch)] = entry
        _save(result, args)
    return results


def run_sanity(llm, args, result):
    sp = args.sampling_factory(max_tokens=1)
    out = llm.generate([[HELLO_TOKEN_ID] * 4], sampling_params=sp, use_tqdm=False)
    vllm_first = int(out[0].outputs[0].token_ids[0]) if out and out[0].outputs else None
    hf_first = None
    if args.hf_first_token_file:
        hf_first = json.loads(Path(args.hf_first_token_file).read_text())["first_token_id"]
    entry = {
        "vllm_greedy_first_token_id": vllm_first,
        "hf_bf16_greedy_first_token_id": hf_first,
        "match": (vllm_first is not None and vllm_first == hf_first),
    }
    result["sanity"] = entry
    print(f"[sanity] vLLM first token={vllm_first} HF BF16 first token={hf_first} "
          f"match={entry['match']}", flush=True)
    return entry


def _save(result, args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.output)


def run(args):
    from vllm import LLM, SamplingParams

    def sampling_factory(max_tokens, ignore_eos=False):
        return SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=ignore_eos)

    args.sampling_factory = sampling_factory

    load_started = time.monotonic()
    llm = LLM(
        model=args.checkpoint,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        seed=args.seed,
        dtype=args.dtype,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=args.enable_prefix_caching,
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=False,
    )
    model_load_seconds = time.monotonic() - load_started

    import torch

    result = {
        "schema": "tpsb.vllm.small_batch.bf16.baseline.v1",
        "checkpoint": args.checkpoint,
        "tensor_parallel_size": args.tp,
        "config": _dump_config(llm),
        "model_load_seconds": model_load_seconds,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "gpu_names": [torch.cuda.get_device_name(d) for d in range(args.tp)],
        "note": (
            "prefill is time-to-first-token (max_tokens=1) = pure prefill + 1 decode "
            "step; decode TPOT = (lat129 - lat1)/128 with ignore_eos at 32-token ctx"
        ),
        "warmups": args.warmups,
        "prefill_reps": args.prefill_reps,
        "decode_reps": args.decode_reps,
        "prefill": {},
        "decode": {},
        "sanity": {},
        "completed": False,
    }
    _save(result, args)

    phases = set(args.phase)
    if "prefill" in phases:
        run_prefill(llm, args, result)
    if "decode" in phases:
        run_decode(args, llm, result)
    if "sanity" in phases:
        run_sanity(llm, args, result)

    result["completed"] = True
    _save(result, args)
    print(f"RESULT: wrote {args.output}", flush=True)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="/data/models/Qwen3.6-27B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--phase", nargs="+",
                        choices=("prefill", "decode", "sanity"),
                        default=["prefill", "decode", "sanity"])
    parser.add_argument("--prefill-tokens", type=int, nargs="+",
                        default=[1, 4, 16, 32, 64, 1024])
    parser.add_argument("--decode-batches", type=int, nargs="+",
                        default=[1, 4, 16, 32, 64])
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--prefill-reps", type=int, default=10)
    parser.add_argument("--decode-reps", type=int, default=5)
    parser.add_argument("--hf-first-token-file", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.tp not in (1, 2):
        parser.error("--tp must be 1 or 2")
    if args.warmups < 0 or args.prefill_reps <= 0 or args.decode_reps <= 0:
        parser.error("invalid warmup/repeat counts")
    if any(t <= 0 for t in args.prefill_tokens):
        parser.error("prefill token counts must be positive")
    if any(b <= 0 for b in args.decode_batches):
        parser.error("decode batches must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())