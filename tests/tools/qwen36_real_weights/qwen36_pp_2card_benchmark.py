#!/usr/bin/env python3
"""Benchmark serial latency and concurrent throughput of real 32+32 Qwen PP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

try:
    from . import prefill_common as common
    from . import qwen36_pp_2card_full as full_pp
    from . import qwen36_prefill_tapid as tap
except ImportError:
    import prefill_common as common
    import qwen36_pp_2card_full as full_pp
    import qwen36_prefill_tapid as tap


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


def summarize_latencies(latencies, *, serial_mean=None):
    values = [float(value) for value in latencies]
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("latencies must contain positive values")
    mean = statistics.fmean(values)
    result = {
        "count": len(values),
        "mean_seconds": mean,
        "p50_seconds": _percentile(values, 0.50),
        "p95_seconds": _percentile(values, 0.95),
        "max_seconds": max(values),
    }
    if serial_mean is not None:
        if serial_mean <= 0.0:
            raise ValueError("serial_mean must be positive")
        result["vs_serial_mean"] = mean / float(serial_mean)
    return result


def summarize_wave(*, tokens, batch_count, elapsed_seconds, latencies,
                   serial_mean):
    if tokens <= 0 or batch_count <= 0 or elapsed_seconds <= 0.0:
        raise ValueError("wave dimensions and elapsed time must be positive")
    if len(latencies) != batch_count:
        raise ValueError("one latency is required for every batch")
    prefill_input_rate = batch_count * tokens / float(elapsed_seconds)
    return {
        "batch_count": batch_count,
        "elapsed_seconds": float(elapsed_seconds),
        "prefill_input_tokens_per_second": prefill_input_rate,
        # Compatibility with the first benchmark artifact. This is an input
        # token-position rate; the benchmark performs no decode.
        "tokens_per_second": prefill_input_rate,
        "batches_per_second": batch_count / float(elapsed_seconds),
        "latency": summarize_latencies(latencies, serial_mean=serial_mean),
        "raw_latencies_seconds": [float(value) for value in latencies],
    }


def validate_batch_counts(counts, *, capacity):
    values = [int(value) for value in counts]
    if not values or len(values) != len(set(values)):
        raise ValueError("batch counts must be a non-empty unique list")
    if any(value < 1 or value > capacity for value in values):
        raise ValueError(f"batch counts must be in [1, {capacity}]")
    return values


def request_ids(base, count):
    if count <= 0:
        raise ValueError("request count must be positive")
    return [int(base) + offset for offset in range(count)]


def load_serial_baseline(path, *, expected_checkpoint):
    path = Path(path).resolve()
    raw = path.read_bytes()
    artifact = json.loads(raw)
    if artifact.get("schema") != "tapid.qwen36.pp_benchmark.v1":
        raise ValueError(f"unsupported serial baseline schema in {path}")
    if artifact.get("completed") is not True:
        raise ValueError(f"serial baseline is not completed: {path}")
    if Path(artifact.get("checkpoint", "")).resolve() != Path(expected_checkpoint).resolve():
        raise ValueError(f"serial baseline checkpoint does not match: {path}")
    serial = {}
    serial_means = {}
    for tokens in (4, 64, 1024):
        try:
            summary = artifact["measurements"][str(tokens)]["serial"]
            mean = float(summary["mean_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"serial baseline has no valid {tokens}-token summary: {path}"
            ) from exc
        if mean <= 0.0:
            raise ValueError(f"serial baseline mean must be positive: {path}")
        serial[tokens] = summary
        serial_means[tokens] = mean
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "serial": serial,
        "serial_means": serial_means,
    }


def _load_reference(path, expected_tokens):
    tensors = common.load_reference_artifact(path, expected_tokens=expected_tokens)
    return tensors["embedding"].contiguous(), tensors["lm_head_input"].contiguous()


def _check_output(values, rows, cols, expected, *, min_cosine, max_rel_rms):
    import torch

    wanted_shape = tuple(expected.shape)
    if (rows, cols) != wanted_shape:
        raise RuntimeError(f"returned {rows}x{cols}, expected {wanted_shape}")
    output = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
    metrics = common.matrix_metrics(output, expected)
    if (metrics["cosine_similarity"] < min_cosine or
            metrics["rel_rms"] > max_rel_rms):
        raise ValueError(f"correctness threshold failed: {metrics}")
    return metrics


def _write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run(args):
    import torch
    from tapid.bench.abi import (
        Abi, DTYPE_F32, N_RECV_RING_DEPTH, N_TOKEN_BUFFER, N_WORK_SLABS,
    )
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    canonical = full_pp.CANONICAL_CHECKPOINT.resolve()
    if checkpoint != canonical:
        raise ValueError(f"benchmark is locked to {canonical}, got {checkpoint}")
    if args.gpu0 == args.gpu1:
        raise ValueError("--gpu0 and --gpu1 must name distinct physical GPUs")
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path} has no weight_map object")

    references = {
        4: _load_reference(args.reference_04, 4),
        64: _load_reference(args.reference_64, 64),
        1024: _load_reference(args.reference_1024, 1024),
    }
    abi = Abi(args.lib)
    batch_counts = validate_batch_counts(
        args.batch_counts, capacity=int(abi[N_TOKEN_BUFFER])
    )
    pipeline = common.production_pp_2card_pipeline(abi)
    baseline = None
    if args.concurrent_only_baseline is not None:
        baseline = load_serial_baseline(
            args.concurrent_only_baseline, expected_checkpoint=checkpoint
        )
    result = {
        "schema": "tapid.qwen36.pp_benchmark.v1",
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": tap._sha256(index_path),
        "gpus": [torch.cuda.get_device_name(args.gpu0),
                 torch.cuda.get_device_name(args.gpu1)],
        "placement": {"gpu0": "layers 0..31",
                      "gpu1": "layers 32..63 + final_norm"},
        "weight_storage_dtype": "bfloat16",
        "activation_dtype": "float32",
        "serial_repeats": args.serial_repeats,
        "measurement_kind": "prefill_input_token_positions",
        "build_capacity": {
            "work_slabs": int(abi[N_WORK_SLABS]),
            "recv_ring_depth": int(abi[N_RECV_RING_DEPTH]),
        },
        "batch_counts": batch_counts,
        "measurements": {},
    }
    if baseline is not None:
        result["serial_repeats"] = 0
        result["serial_baseline"] = {
            "path": baseline["path"],
            "sha256": baseline["sha256"],
        }
    next_request_id = 0x3637_0000

    def allocate_ids(count):
        nonlocal next_request_id
        ids = request_ids(next_request_id, count)
        next_request_id += count
        return ids

    with Session([args.gpu0, args.gpu1], synthetic_experts=False, abi=abi) as session:
        full_pp._bind_half(
            session, 0, checkpoint, weight_map, abi, range(0, 32),
            include_final_norm=False, timeout_ms=args.timeout_ms,
        )
        full_pp._bind_half(
            session, 1, checkpoint, weight_map, abi, range(32, 64),
            include_final_norm=True, timeout_ms=args.timeout_ms,
        )
        session.launch()
        time.sleep(0.3)
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)

        for tokens in (4, 64, 1024):
            embedding, expected = references[tokens]
            print(f"[{tokens}] warmup", flush=True)
            warmup_id = allocate_ids(1)[0]
            session.submit(
                warmup_id, embedding, tokens, common.HIDDEN,
                expert_hint=1, dtype=DTYPE_F32,
            )
            values, rows, cols = session.fetch(
                warmup_id, tokens * common.HIDDEN, timeout_ms=args.timeout_ms
            )
            _check_output(
                values, rows, cols, expected,
                min_cosine=args.min_cosine, max_rel_rms=args.max_rel_rms,
            )
            del values

            if baseline is None:
                serial_latencies = []
                serial_metrics = None
                for repeat in range(args.serial_repeats):
                    request_id = allocate_ids(1)[0]
                    started = time.monotonic()
                    session.submit(
                        request_id, embedding, tokens, common.HIDDEN,
                        expert_hint=1, dtype=DTYPE_F32,
                    )
                    values, rows, cols = session.fetch(
                        request_id, tokens * common.HIDDEN, timeout_ms=args.timeout_ms
                    )
                    elapsed = time.monotonic() - started
                    serial_latencies.append(elapsed)
                    serial_metrics = _check_output(
                        values, rows, cols, expected,
                        min_cosine=args.min_cosine, max_rel_rms=args.max_rel_rms,
                    )
                    del values
                    print(f"[{tokens}] serial {repeat + 1}/{args.serial_repeats}: "
                          f"{elapsed:.6f}s", flush=True)
                serial = summarize_latencies(serial_latencies)
                serial["raw_latencies_seconds"] = serial_latencies
                serial["correctness"] = serial_metrics
            else:
                serial = dict(baseline["serial"][tokens])
                serial["source"] = "external_completed_baseline"
                print(
                    f"[{tokens}] serial baseline: {serial['mean_seconds']:.6f}s "
                    f"from {baseline['path']}", flush=True,
                )
            token_result = {"serial": serial, "waves": {}}
            result["measurements"][str(tokens)] = token_result
            _write_result(args.output, result)

            for batch_count in batch_counts:
                ids = allocate_ids(batch_count)
                submit_started = []
                wave_started = time.monotonic()
                for request_id in ids:
                    submit_started.append(time.monotonic())
                    session.submit(
                        request_id, embedding, tokens, common.HIDDEN,
                        expert_hint=1, dtype=DTYPE_F32,
                    )
                latencies = []
                first_output = None
                first_shape = None
                wave_ended = None
                for index_in_wave, request_id in enumerate(ids):
                    values, rows, cols = session.fetch(
                        request_id, tokens * common.HIDDEN,
                        timeout_ms=args.timeout_ms,
                    )
                    wave_ended = time.monotonic()
                    latencies.append(wave_ended - submit_started[index_in_wave])
                    if (rows, cols) != (tokens, common.HIDDEN):
                        raise RuntimeError(
                            f"request {request_id} returned {rows}x{cols}"
                        )
                    if index_in_wave == 0:
                        first_output = values
                        first_shape = (rows, cols)
                    else:
                        del values
                elapsed = wave_ended - wave_started
                correctness = _check_output(
                    first_output, first_shape[0], first_shape[1], expected,
                    min_cosine=args.min_cosine, max_rel_rms=args.max_rel_rms,
                )
                del first_output
                wave = summarize_wave(
                    tokens=tokens,
                    batch_count=batch_count,
                    elapsed_seconds=elapsed,
                    latencies=latencies,
                    serial_mean=serial["mean_seconds"],
                )
                wave["correctness"] = correctness
                token_result["waves"][str(batch_count)] = wave
                _write_result(args.output, result)
                print(
                    f"[{tokens}] batch={batch_count}: "
                    f"{wave['prefill_input_tokens_per_second']:.3f} input tok/s, "
                    f"latency mean={wave['latency']['mean_seconds']:.3f}s "
                    f"({wave['latency']['vs_serial_mean']:.2f}x serial)",
                    flush=True,
                )

    result["completed"] = True
    _write_result(args.output, result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=full_pp.CANONICAL_CHECKPOINT)
    parser.add_argument("--reference-04", type=Path, required=True)
    parser.add_argument("--reference-64", type=Path, required=True)
    parser.add_argument("--reference-1024", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--batch-counts", type=int, nargs="+", default=[2, 4, 8, 15])
    parser.add_argument("--serial-repeats", type=int, default=3)
    parser.add_argument(
        "--concurrent-only-baseline", type=Path,
        help="reuse serial summaries from a completed v1 artifact and skip serial runs",
    )
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-rel-rms", type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must name distinct physical GPUs")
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
