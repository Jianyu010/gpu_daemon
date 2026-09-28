#!/usr/bin/env python3
"""Time official Transformers Qwen3.6-27B prefill under NATIVE two-rank tensor
parallelism (tp_plan="auto", tp_size=2).

This is the two-card Transformers baseline for the TAPID TP2 comparison. It is
NOT device_map/model-parallel: it loads the real checkpoint with
``AutoModelForCausalLM.from_pretrained(..., tp_plan="auto", tp_size=2)``, which
uses the Qwen3_5Config nested ``text_config.base_model_tp_plan`` (full-attention
self_attn colwise/rowwise + the hybrid linear-attention ``colwise_gather_output``
plan) and torch.distributed ``init_device_mesh`` over two GPUs.

The prompts and reference artifacts are loaded through the SAME
``qwen36_tp2_benchmark.load_cases`` loader the TAPID arm uses, so both systems see
identical saved prompts, token counts and reference matrices. Each single-batch
forward is cross-checked against the saved reference ``lm_head_input`` (rel_rms)
to prove the native-TP2 baseline is computing the right thing.

Run under torchrun so each rank gets RANK/LOCAL_RANK/WORLD_SIZE:

    torchrun --nproc-per-node=2 --nnodes=1 \
        python3 scripts/benchmark/transformers_tp2_timing.py \
        --checkpoint /data/models/Qwen3.6-27B --output-dir /data/ljy/tp2-bench-k-scan/hf-tp2

Both ranks load the model (TP shards the weights across them); rank 0 drives the
timing, and every forward is bracketed by ``torch.cuda.synchronize()`` +
``torch.distributed.barrier()``. Single-batch latency follows the README protocol
(warmup + repeats); throughput measures ONE forward over a batch of K identical
sequences (the TAPID side submits K independent request IDs instead -- the two
concurrency definitions are labelled separately in the report).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights",
           REPO_ROOT / "scripts/benchmark"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_reference as ref  # noqa: E402
import qwen36_tp2_benchmark as bench  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize(values) -> dict[str, object]:
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("repeat wall_seconds must be finite, positive and non-empty")
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "mean_ms": statistics.fmean(values) * 1000.0,
        "median_ms": statistics.median(values) * 1000.0,
        "min_ms": min(values) * 1000.0,
        "max_ms": max(values) * 1000.0,
    }


def _sync(torch, dist) -> None:
    torch.cuda.synchronize()
    dist.barrier()


def _hidden_matrix(output, tokens):
    import torch

    value = output.last_hidden_state
    value = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    if tuple(value.shape) != (tokens, common.HIDDEN):
        raise ValueError(
            f"HF TP2 hidden state has shape {tuple(value.shape)}, expected "
            f"({tokens}, {common.HIDDEN})"
        )
    return value


def run(args) -> dict:
    import torch
    import torch.distributed as dist
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size != 2:
        raise RuntimeError(
            f"this is a two-rank TP2 baseline; WORLD_SIZE={world_size}, expected 2 "
            f"(run under torchrun --nproc-per-node=2)"
        )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")

    cases = bench.load_cases(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    load_started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        tp_plan="auto",
        tp_size=2,
        attn_implementation="eager",
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()
    text_decoder = ref.resolve_text_decoder(model)
    model_load_seconds = time.monotonic() - load_started

    report = {
        "schema": "tapid.qwen36.tp2.transformers_native_tp_timing.v1",
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "checkpoint": str(checkpoint),
        "index_sha256": _sha256(index_path),
        "weights_compute_dtype": "float32",
        "activation_controlling_dtype": "float32",
        "tensor_parallel": {"mode": "native_tp_plan_auto", "tp_size": 2},
        "tf32": "disabled",
        "attn_implementation": "eager",
        "world_size": world_size,
        "rank_driving_timing": rank,
        "model_load_seconds": model_load_seconds,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "batch_counts": args.batch_counts,
        "reference_cases": [bench.case_provenance(case) for case in cases],
        "latency": {},
        "throughput": {},
        "completed": False,
    }
    report_path = args.output_dir / "transformers-tp2-timing.json"

    def save_checkpoint():
        if rank == 0:
            report_path.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    for case in cases:
        prompt = case["prompt"]
        tokens = case["tokens"]
        encoded = tokenizer(prompt, add_special_tokens=True, padding=False,
                            return_tensors="pt")
        input_ids = encoded["input_ids"]
        device = text_decoder.embed_tokens.weight.device
        input_ids = input_ids.to(device)
        if int(input_ids.shape[1]) != tokens:
            raise ValueError(
                f"tokenizer produced {input_ids.shape[1]} tokens for prompt "
                f"index {case['prompt_index']}, expected {tokens}"
            )

        # single-batch latency (README protocol: warmup + repeats)
        for warmup in range(args.warmups):
            with torch.inference_mode():
                text_decoder(input_ids=input_ids, use_cache=False, return_dict=True)
            _sync(torch, dist)
        latencies = []
        output = None
        for repeat in range(args.repeats):
            _sync(torch, dist)
            started = time.monotonic()
            with torch.inference_mode():
                output = text_decoder(
                    input_ids=input_ids, use_cache=False, return_dict=True
                )
            _sync(torch, dist)
            latencies.append(time.monotonic() - started)

        hidden = _hidden_matrix(output, tokens)
        correct = bool(torch.isfinite(hidden).all())
        metrics = common.matrix_metrics(hidden, case["expected"])
        report["latency"][str(tokens)] = {
            "prompt_index": case["prompt_index"],
            "prompt": prompt,
            "token_ids": input_ids[0].tolist(),
            **_summarize(latencies),
            "raw_latencies_seconds": latencies,
            "finite": correct,
            "rel_rms_vs_reference": metrics["rel_rms"],
            "max_abs_vs_reference": metrics["max_abs"],
        }
        if rank == 0:
            print(f"[HF TP2 tokens={tokens}] latency median="
                  f"{statistics.median(latencies):.6f}s n={args.repeats} "
                  f"finite={correct} rel_rms={metrics['rel_rms']:.3e}",
                  flush=True)
        save_checkpoint()

        # batched throughput: ONE forward over K identical sequences. A K-batch at
        # long sequences can exceed the ~140 GiB L20X (FP32 weights ~50 GiB/rank +
        # quadratic attention activations), so each forward (warmup and timed) is
        # guarded and an OOM is recorded as a structured result rather than a crash.
        for batch_count in args.batch_counts:
            batched = input_ids.repeat(batch_count, 1)
            try:
                for warmup in range(args.warmups):
                    with torch.inference_mode():
                        text_decoder(input_ids=batched, use_cache=False, return_dict=True)
                    _sync(torch, dist)
                _sync(torch, dist)
                started = time.monotonic()
                with torch.inference_mode():
                    output = text_decoder(input_ids=batched, use_cache=False,
                                          return_dict=True)
                _sync(torch, dist)
                wall_seconds = time.monotonic() - started
                hidden = output.last_hidden_state
                entry = {
                    "prompt_index": case["prompt_index"],
                    "batch_count": batch_count,
                    "sequences_per_batch": batch_count,
                    "wall_seconds": wall_seconds,
                    "prefill_input_tokens_per_second": batch_count * tokens / wall_seconds,
                    "batches_per_second": batch_count / wall_seconds,
                    "shape": [int(hidden.shape[0]), int(hidden.shape[1]),
                              int(hidden.shape[2])],
                    "finite": bool(torch.isfinite(hidden).all()),
                }
            except RuntimeError as exc:
                torch.cuda.empty_cache()
                entry = {
                    "prompt_index": case["prompt_index"],
                    "batch_count": batch_count,
                    "sequences_per_batch": batch_count,
                    "oom": True,
                    "error": str(exc)[:500],
                }
            report["throughput"].setdefault(str(tokens), {})[str(batch_count)] = entry
            if rank == 0:
                print(f"[HF TP2 tokens={tokens}] K={batch_count} batch: "
                      f"{entry.get('prefill_input_tokens_per_second') if 'prefill_input_tokens_per_second' in entry else 'OOM'}"
                      f" [{entry.get('error', '')[:80] if entry.get('oom') else ''}]",
                      flush=True)
            save_checkpoint()

    report["completed"] = True
    save_checkpoint()
    if rank == 0:
        print(f"RESULT: wrote {report_path}", flush=True)
    dist.barrier()
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts-dir", type=Path,
                        default=Path("/data/ljy/issue136-waitlist-scan-bench"))
    parser.add_argument("--reference-10000-dir", type=Path,
                        default=Path("/data/ljy/baseline-benchmarks/2026-09-20-0f5f1d5-production/reference-10000"))
    parser.add_argument("--batch-counts", type=int, nargs="+", default=[8, 10, 12, 14, 16])
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    if any(k < 1 for k in args.batch_counts):
        parser.error("batch counts must be positive")
    return args


def main(argv=None) -> int:
    try:
        report = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())