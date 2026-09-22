#!/usr/bin/env python3
"""Single-GPU MPMD concurrent-prefill throughput baseline for Qwen3.6-27B.

Measures how TAPID's multi-pipeline (MPMD) scheduling fills the inter-SOP
JobIssuer/worker bubbles when multiple batches are in flight at once. For each
token count it measures a serial (single-batch) latency baseline, then streams
waves of K concurrent batches (submit all K, then fetch all K) and reports:

  * aggregate prefill input tokens/sec = K * tokens / (last_fetch - first_submit)
  * per-batch latency (submit -> fetch) mean/p50/p95, and its ratio to serial

This is NOT decode throughput; no autoregressive generation is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import qwen36_prefill_tapid as tapid_runner  # noqa: E402


def _percentile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("latency list cannot be empty")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summarize_latencies(latencies):
    values = [float(v) for v in latencies]
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "p50_seconds": _percentile(values, 0.50),
        "p95_seconds": _percentile(values, 0.95),
        "max_seconds": max(values),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32, N_TOKEN_BUFFER, N_WORK_SLABS
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid_runner.required_shards(index["weight_map"])

    abi = Abi(args.lib)
    capacity = int(abi[N_TOKEN_BUFFER])
    work_slabs = int(abi[N_WORK_SLABS])
    batch_counts = sorted(set(args.batch_counts))
    if any(k < 1 or k > capacity for k in batch_counts):
        raise ValueError(f"batch counts must be in [1, {capacity}]")

    result = {
        "schema": "tapid.qwen36.mpmd_single_gpu.v1",
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": _sha256(index_path),
        "gpu": torch.cuda.get_device_name(args.gpu),
        "weight_storage_dtype": "bfloat16",
        "activation_dtype": "float32",
        "build_capacity": {"work_slabs": work_slabs, "token_buffers": capacity},
        "batch_counts": batch_counts,
        "measurements": {},
    }

    next_request_id = 0x37A0_0000

    def allocate_ids(count):
        nonlocal next_request_id
        ids = [next_request_id + i for i in range(count)]
        next_request_id += count
        return ids

    def load_case(prompts_path, refdir, prompt_index):
        manifest = tapid_runner._load_manifest(refdir / "manifest.json")
        prompts = common.load_prompts(prompts_path)
        entry = manifest["prompts"].get(str(prompt_index))
        if entry is None:
            raise ValueError(f"reference prompt {prompt_index} not captured")
        tokens = int(entry["token_count"])
        reference = common.load_reference_artifact(
            refdir / entry["artifact"], expected_tokens=tokens
        )
        embedding = reference["embedding"].contiguous()
        expected = reference["lm_head_input"].contiguous()
        return tokens, embedding, expected

    def check(values, rows, cols, expected):
        if (rows, cols) != tuple(expected.shape):
            raise RuntimeError(f"returned {rows}x{cols}, expected {tuple(expected.shape)}")
        out = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
        metrics = common.matrix_metrics(out, expected)
        if metrics["cosine_similarity"] < args.min_cosine or metrics["rel_rms"] > args.max_rel_rms:
            raise ValueError(f"correctness threshold failed: {metrics}")
        return metrics

    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        session.bind_weights_from_host(0, tapid_runner.build_dense_weights(
            tapid_runner._load_raw(checkpoint, shards), abi
        ), timeout_ms=args.timeout_ms)
        session.launch()
        time.sleep(0.3)
        session.set_program(
            common.production_pipeline(abi, include_final_norm=True).payload(),
            timeout_ms=args.timeout_ms,
        )

        for prompts_path, refdir, prompt_index in args.cases:
            tokens, embedding, expected = load_case(prompts_path, refdir, prompt_index)
            key = str(tokens)
            print(f"[tokens={tokens}] warmup", flush=True)
            wid = allocate_ids(1)[0]
            session.submit(wid, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
            session.fetch(wid, tokens * common.HIDDEN, timeout_ms=args.timeout_ms)

            # Serial (single batch) baseline.
            serial_latencies = []
            for r in range(args.serial_repeats):
                rid = allocate_ids(1)[0]
                started = time.monotonic()
                session.submit(rid, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
                values, rows, cols = session.fetch(rid, tokens * common.HIDDEN, timeout_ms=args.timeout_ms)
                serial_latencies.append(time.monotonic() - started)
                check(values, rows, cols, expected)
                del values
            serial = _summarize_latencies(serial_latencies)
            serial["raw_latencies_seconds"] = serial_latencies
            serial_mean = serial["mean_seconds"]
            result["measurements"][key] = {"serial": serial, "waves": {}}
            print(f"[tokens={tokens}] serial mean={serial_mean:.4f}s "
                  f"(n={len(serial_latencies)})", flush=True)

            for K in batch_counts:
                ids = allocate_ids(K)
                submit_started = []
                wave_started = time.monotonic()
                for rid in ids:
                    submit_started.append(time.monotonic())
                    session.submit(rid, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
                latencies = []
                first_output = None
                wave_ended = None
                for i, rid in enumerate(ids):
                    values, rows, cols = session.fetch(
                        rid, tokens * common.HIDDEN, timeout_ms=args.timeout_ms
                    )
                    wave_ended = time.monotonic()
                    latencies.append(wave_ended - submit_started[i])
                    if i == 0:
                        first_output = (values, rows, cols)
                    else:
                        del values
                elapsed = wave_ended - wave_started
                correctness = check(first_output[0], first_output[1], first_output[2], expected)
                del first_output
                wave = {
                    "batch_count": K,
                    "elapsed_seconds": elapsed,
                    "prefill_input_tokens_per_second": K * tokens / elapsed,
                    "batches_per_second": K / elapsed,
                    "latency": _summarize_latencies(latencies),
                    "vs_serial_mean": statistics.fmean(latencies) / serial_mean,
                    "correctness": correctness,
                }
                result["measurements"][key]["waves"][str(K)] = wave
                print(
                    f"[tokens={tokens}] K={K}: {wave['prefill_input_tokens_per_second']:.2f} "
                    f"tok/s, latency mean={wave['latency']['mean_seconds']:.3f}s "
                    f"({wave['vs_serial_mean']:.2f}x serial)", flush=True,
                )

    result["completed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-counts", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--serial-repeats", type=int, default=2)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-rel-rms", type=float, default=0.02)
    parser.add_argument("--prompts-dir", type=Path, default=Path("/data/ljy/issue136-waitlist-scan-bench"))
    parser.add_argument("--reference-10000-dir", type=Path,
                        default=Path("/data/ljy/baseline-benchmarks/2026-09-20-0f5f1d5-production/reference-10000"))
    args = parser.parse_args(argv)

    art = args.prompts_dir
    ref10k = args.reference_10000_dir
    args.cases = [
        (art / "prompts.json", art / "reference", 0),                 # 4
        (art / "prompts.json", art / "reference", 1),                 # 32
        (art / "prompts.json", art / "reference", 2),                 # 64
        (art / "prompts-1024.json", art / "reference-1024", 0),       # 1024
        (ref10k / "prompts-10000.json", ref10k, 0),                   # 10000
    ]
    if args.serial_repeats <= 0:
        parser.error("--serial-repeats must be positive")
    return args


def main(argv=None):
    try:
        result = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
