#!/usr/bin/env python3
"""Time official Transformers Qwen3.6-27B prefill across token counts.

This is the official-runtime comparison baseline to `prefill_core_profile.py`
(which drives TAPID). It loads the real checkpoint with the official
`AutoModelForCausalLM` once, then for every requested prompt runs a warmup plus
N timed prefill forwards (`use_cache=False`, eager attention, no generation).

Each measured repeat is written as one self-describing JSON report whose
`mode` is the literal `"off"`, so its `wall_seconds` lines up 1:1 with the TAPID
`off` reports (same output_filename layout). No Transformers run is "profiled",
so there is no aggregate/sampled counterpart here.

Fair-compare note: TAPID stores weights as BF16 but widens them to FP32 and does
FP32 matrix multiplication with FP32 activations. Transformers `dtype` controls
storage *and* compute together, so there is no native "BF16 store, FP32 compute"
mode. To make compute-cost apples-to-apples with TAPID, default to FP32 (the
official model also loads FP32 in the reference capture). A `--dtype bfloat16`
run is allowed for curiosity but is NOT comparable to the FP32 TAPID numbers on
an L20 (BF16 tensor-core GEMM is roughly 2x faster).
"""
# NOTE: when timing FP32, TF32 must be disabled or the GEMMs silently drop to
# TF32 precision. The two backend switches below are off by default; flip them
# on for a strict FP32 comparison.

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import qwen36_prefill_reference as ref  # noqa: E402

DTYPES = {
    "fp32": "float32",
    "fp16": "float16",
    "bf16": "bfloat16",
}


def output_filename(tokens: int, mode: str, repeat: int) -> str:
    return f"tokens-{tokens:04d}-mode-{mode}-repeat-{repeat:02d}.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize(values):
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("repeat wall_seconds must be finite, positive and non-empty")
    median = statistics.median(values)
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": median,
        "mean_ms": statistics.fmean(values) * 1000.0,
        "median_ms": median * 1000.0,
        "min_ms": min(values) * 1000.0,
        "max_ms": max(values) * 1000.0,
    }


def run(args) -> list[dict]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    prompts = common.load_prompts(args.prompts)
    selected = common.parse_prompt_indices(args.prompt_indices, len(prompts))
    if not selected:
        raise ValueError("at least one --prompt-indices value is required")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    dtype = getattr(torch, DTYPES[args.dtype])

    if args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    load_started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=dtype,
        device_map="balanced",
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()
    text_decoder = ref.resolve_text_decoder(model)
    model_load_seconds = time.monotonic() - load_started

    expected_provenance = {
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "checkpoint": str(checkpoint),
        "index_sha256": _sha256(index_path),
        "prompts_sha256": common.prompts_sha256(prompts),
        "weights_compute_dtype": DTYPES[args.dtype],
        "activation_controlling_dtype": DTYPES[args.dtype],
    }

    for index in selected:
        prompt = prompts[index]
        encoded = tokenizer(prompt, add_special_tokens=True, padding=False,
                            return_tensors="pt")
        input_ids = encoded["input_ids"]
        tokens = int(input_ids.shape[1])
        device = text_decoder.embed_tokens.weight.device
        input_ids = input_ids.to(device)

        for warmup in range(args.warmups):
            with torch.inference_mode():
                text_decoder(input_ids=input_ids, use_cache=False, return_dict=True)
            print(f"warmup {warmup} (prompt {index}, {tokens} tok): done", flush=True)

        for repeat in range(args.repeats):
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode():
                output = text_decoder(
                    input_ids=input_ids, use_cache=False, return_dict=True
                )
            torch.cuda.synchronize()
            wall_seconds = time.monotonic() - started

            report = {
                "mode": "off",
                "tokens": tokens,
                "wall_seconds": wall_seconds,
                "metadata": {
                    **expected_provenance,
                    "prompt_index": index,
                    "prompt": prompt,
                    "token_ids": input_ids[0].tolist(),
                    "repeat": repeat,
                    "warmups": args.warmups,
                    "model_load_seconds": model_load_seconds,
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "cuda": torch.version.cuda,
                },
                "shape": [tokens, common.HIDDEN],
                "finite": bool(torch.isfinite(output.last_hidden_state).all()),
            }
            path = args.output_dir / output_filename(tokens, "off", repeat)
            path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            reports.append(report)
            print(
                f"repeat {repeat} (prompt {index}, {tokens} tok): {wall_seconds:.6f}s "
                f"-> {path.name}",
                flush=True,
            )

    return reports


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--prompts", type=Path, default=Path(__file__).with_name("prompts.json")
    )
    parser.add_argument("--prompt-indices", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--dtype", choices=tuple(DTYPES), default="fp32",
        help="compute dtype; default fp32 keeps compute-cost comparable to TAPID",
    )
    parser.add_argument(
        "--no-tf32", action="store_true",
        help="disable TF32 for a strict FP32 GEMM comparison",
    )
    args = parser.parse_args(argv)
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    return args


def main(argv=None) -> int:
    try:
        reports = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    by_tokens = {}
    for report in reports:
        by_tokens.setdefault(report["tokens"], []).append(report["wall_seconds"])
    summary = {
        "mode": "off",
        "warmups": reports[0]["metadata"]["warmups"] if reports else None,
        "units": "prefill_forward_seconds",
        "per_token": {
            str(tokens): _summarize(values) for tokens, values in sorted(by_tokens.items())
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
