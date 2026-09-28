#!/usr/bin/env python3
"""Compute ceiling for one L20X using cuBLAS GEMMs via ``torch.mm``.

Measures three GEMM shapes on a single GPU (8192 x 8192 x 8192):

* BF16 tensor-core GEMM (cuBLAS BF16, FP32 accumulate) -- the TAPID-vs-vLLM
  compute headroom at small batch.
* TF32 tensor-core GEMM (FP32 inputs, TF32 enabled).
* FP32 GEMM with TF32 disabled (plain CUDA-core FP32).

FLOPs = 2 * M * N * K.  ``torch.mm`` dispatches to cuBLAS (cuBLASLt) on CUDA.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path


def _summarize_tflops(values):
    values = [float(v) for v in values]
    if not values or any(v <= 0 for v in values):
        raise ValueError("TFLOPS samples must be finite, positive and non-empty")
    return {
        "count": len(values),
        "median_tflops": statistics.median(values),
        "mean_tflops": statistics.fmean(values),
        "min_tflops": min(values),
        "max_tflops": max(values),
    }


def _bench_gemm(a, b, m, n, k, warmups, reps):
    import torch

    for _ in range(warmups):
        torch.mm(a, b)
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.mm(a, b)
        end.record()
        torch.cuda.synchronize()
        seconds = start.elapsed_time(end) / 1000.0
        samples.append(2.0 * m * n * k / seconds / 1e12)
    return samples


def run(args):
    import torch

    torch.cuda.set_device(args.device)
    dev_name = torch.cuda.get_device_name(args.device)
    props = torch.cuda.get_device_properties(args.device)
    m = n = k = args.dim
    report = {
        "device": args.device,
        "device_name": dev_name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "total_memory_mib": props.total_memory / (1 << 20),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "dim": args.dim,
        "warmups": args.warmups,
        "reps": args.reps,
        "flops_per_gemm": 2.0 * m * n * k,
        "results": {},
    }

    a_fp32 = torch.randn(m, k, dtype=torch.float32, device="cuda")
    b_fp32 = torch.randn(k, n, dtype=torch.float32, device="cuda")
    a_bf16 = a_fp32.to(torch.bfloat16)
    b_bf16 = b_fp32.to(torch.bfloat16)

    # BF16 tensor cores (FP32 accumulate inside cuBLAS).
    samples = _bench_gemm(a_bf16, b_bf16, m, n, k, args.warmups, args.reps)
    report["results"]["bf16_tensor_core"] = _summarize_tflops(samples)
    print(f"[bf16 tensor-core] median {statistics.median(samples):.2f} TFLOPS",
          flush=True)

    # TF32 tensor cores.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    samples = _bench_gemm(a_fp32, b_fp32, m, n, k, args.warmups, args.reps)
    report["results"]["tf32_tensor_core"] = _summarize_tflops(samples)
    print(f"[tf32 tensor-core] median {statistics.median(samples):.2f} TFLOPS",
          flush=True)

    # FP32 with TF32 disabled.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    samples = _bench_gemm(a_fp32, b_fp32, m, n, k, args.warmups, args.reps)
    report["results"]["fp32_no_tf32"] = _summarize_tflops(samples)
    print(f"[fp32 (tf32 off)] median {statistics.median(samples):.2f} TFLOPS",
          flush=True)

    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dim", type=int, default=8192)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.dim <= 0 or args.warmups < 0 or args.reps <= 0:
        parser.error("invalid dim/warmup/repeat counts")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"RESULT: wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
