#!/usr/bin/env python3
"""Measure Qwen3.6-27B TP2 prefill latency and streamed throughput.

The case sizes, prompt sets, precision, warmup policy and wave-throughput
formula follow the TAPID/Transformers comparison at the top of README.md and
scripts/benchmark/mpmd_throughput.py. TAPID runs TP2 across two logical GPUs;
Transformers baseline timing is collected separately with
scripts/benchmark/transformers_prefill_timing.py.
"""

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
for _path in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights",
              REPO_ROOT / "scripts/benchmark"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import prefill_core_profile as core_profile  # noqa: E402
import qwen36_prefill_tapid as tapid_runner  # noqa: E402


TOKENS = (4, 32, 64, 1024, 10000)
# Match the existing TP2 golden gate. Its 1% allowance covers numerical drift
# from partitioned accumulation; the 1e-6 core-profile gate is for single-card
# bit-identity and is not the TP acceptance policy.
TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE = 0.01
CASE_PROVENANCE_FIELDS = (
    "tokens", "prompt_index", "prompts_path", "prompts_sha256",
    "prompt_sha256", "manifest_path", "manifest_sha256", "artifact_path",
    "artifact_sha256",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest_provenance(manifest, *, expected, manifest_path: Path) -> None:
    """Reject reference artifacts captured from a different model/input set."""
    for key, value in expected.items():
        observed = manifest.get(key)
        if observed != value:
            raise ValueError(
                f"reference manifest {key}={observed!r}, expected {value!r}: "
                f"{manifest_path}"
            )


def case_provenance(case) -> dict[str, object]:
    """Return serializable input identity without embedding large tensors."""
    return {key: case[key] for key in CASE_PROVENANCE_FIELDS}


def _percentile(values, fraction: float) -> float:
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


def summarize_latencies(values) -> dict[str, object]:
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("latencies must be finite, positive and non-empty")
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "p50_seconds": _percentile(values, 0.50),
        "p95_seconds": _percentile(values, 0.95),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def _case_specs(args):
    prompts = args.prompts_dir / "prompts.json"
    return [
        (prompts, args.prompts_dir / "reference", 0),
        (prompts, args.prompts_dir / "reference", 1),
        (prompts, args.prompts_dir / "reference", 2),
        (args.prompts_dir / "prompts-1024.json",
         args.prompts_dir / "reference-1024", 0),
        (args.reference_10000_dir / "prompts-10000.json",
         args.reference_10000_dir, 0),
    ]


def load_cases(args):
    checkpoint_index = Path(args.checkpoint).resolve() / "model.safetensors.index.json"
    if not checkpoint_index.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {checkpoint_index}")
    checkpoint_index_sha256 = _sha256(checkpoint_index)
    cases = []
    for prompts_path, reference_dir, prompt_index in _case_specs(args):
        reference_dir = Path(reference_dir)
        prompts_path = Path(prompts_path)
        manifest_path = reference_dir / "manifest.json"
        if not prompts_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"benchmark inputs missing: prompts={prompts_path}, manifest={manifest_path}"
            )
        manifest = tapid_runner._load_manifest(manifest_path)
        prompts = common.load_prompts(prompts_path)
        expected_provenance = {
            "model_id": common.MODEL_ID,
            "revision": common.REVISION,
            "index_sha256": checkpoint_index_sha256,
            "prompts_sha256": common.prompts_sha256(prompts),
        }
        validate_manifest_provenance(
            manifest, expected=expected_provenance, manifest_path=manifest_path
        )
        entry = manifest.get("prompts", {}).get(str(prompt_index))
        if entry is None:
            raise ValueError(f"reference prompt {prompt_index} missing in {reference_dir}")
        prompt = prompts[prompt_index]
        if entry.get("prompt") != prompt:
            raise ValueError(f"reference prompt text mismatch: {manifest_path}")
        tokens = int(entry["token_count"])
        if tokens not in TOKENS:
            raise ValueError(f"unexpected token count {tokens} in {manifest_path}")
        artifact_path = reference_dir / entry["artifact"]
        if not artifact_path.is_file():
            raise FileNotFoundError(f"reference artifact missing: {artifact_path}")
        tensors = common.load_reference_artifact(artifact_path, expected_tokens=tokens)
        embedding = tensors["embedding"].contiguous()
        expected = tensors["lm_head_input"].contiguous()
        if tuple(embedding.shape) != (tokens, common.HIDDEN):
            raise ValueError(f"bad embedding shape {tuple(embedding.shape)} for {tokens} tokens")
        if tuple(expected.shape) != (tokens, common.HIDDEN):
            raise ValueError(f"bad expected shape {tuple(expected.shape)} for {tokens} tokens")
        cases.append({
            "tokens": tokens,
            "prompt_index": prompt_index,
            "prompt": prompt,
            "prompts_path": str(prompts_path),
            "prompts_sha256": expected_provenance["prompts_sha256"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "artifact_path": str(artifact_path),
            "artifact_sha256": _sha256(artifact_path),
            "embedding": embedding,
            "expected": expected,
        })
    cases.sort(key=lambda case: case["tokens"])
    observed = tuple(case["tokens"] for case in cases)
    if observed != TOKENS:
        raise ValueError(f"expected token cases {TOKENS}, got {observed}")
    return cases


def check_output(values, rows, cols, case, args):
    import torch

    expected = case["expected"]
    if (rows, cols) != tuple(expected.shape):
        raise RuntimeError(f"returned {rows}x{cols}, expected {tuple(expected.shape)}")
    output = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
    metrics = common.matrix_metrics(output, expected)
    baseline = core_profile.EXPECTED_REL_RMS.get(case["tokens"])
    if baseline is None:
        raise ValueError(f"no recorded strict rel_rms baseline for {case['tokens']} tokens")
    relative_delta = abs((float(metrics["rel_rms"]) - baseline) / baseline)
    ok = bool(torch.isfinite(output).all()) and relative_delta <= args.rel_rms_relative_tolerance
    report = {
        **metrics,
        "expected_dev_rel_rms": baseline,
        "rel_rms_relative_delta": relative_delta,
        "relative_tolerance": args.rel_rms_relative_tolerance,
        "ok": ok,
    }
    return report


def _load_model_weights(args, abi, deployment):
    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid_runner.required_shards(index["weight_map"])
    raw = tapid_runner._load_raw(checkpoint, shards)
    bundles = tapid_runner.build_deployment_weights(raw, abi, deployment)
    del raw
    return index_path, bundles


# Work slabs one TP2 request reserves (README/G1.2: F*reserve_peak + MAX_COMBINE_WINDOWS
# <= work_slabs). 4 is the Qwen3.6 dense pipeline's entry suffix-max; MAX_COMBINE_WINDOWS
# is 2 in include/core/shared/config.cuh.
TP2_RESERVE_PEAK = 4
TP2_COMBINE_WINDOWS = 2


def quota_work_slabs(quota: int) -> int:
    """Minimum work slabs so I1 admits `quota` genuinely-in-flight TP2 requests."""
    return quota * TP2_RESERVE_PEAK + TP2_COMBINE_WINDOWS


def quota_recv_ring_depth(quota: int) -> int:
    """Minimum per-sender recv-ring depth so I2 [depth >= 2*quota] holds."""
    return 2 * quota


def snapshot_gpu_memory(device_indices) -> dict[str, dict[str, float]]:
    """torch.cuda.mem_get_info for the allocated devices (allocator condition)."""
    import torch

    out = {}
    for device in device_indices:
        total, free = torch.cuda.mem_get_info(device)
        out[str(device)] = {
            "total_mib": total / (1 << 20),
            "free_mib": free / (1 << 20),
            "used_mib": (total - free) / (1 << 20),
        }
    return out


def make_tp2_benchmark_deployment(deployment_type, owner: int, quota: int, flags: int = 1):
    """TP2 deployment whose in-flight quota admits `quota` concurrent requests.

    Unlike the first TP2 benchmark (quota=2 for every K), each K gets its own
    quota so a K-wave is K truly outstanding request IDs, not K queued behind a
    smaller admission cap. `flags` is the plan deployment flags; bit 0
    (PLAN_VERIFY_REPLICAS) is set by default (the golden gate runs it on).
    """
    return deployment_type(
        tp_degree=2,
        tp_group=0b11,
        residual_owner=owner,
        flags=flags,
        inflight_quota=quota,
    )


def check_batch_capacities(args, abi):
    """Fail fast (before any CUDA) if a K exceeds the compiled ABI capacities."""
    from tapid.bench.abi import (
        MAX_RECV_RING_DEPTH_CAP, MAX_WORK_SLABS_CAP, N_TOKEN_BUFFER,
    )

    token_buffers = int(abi[N_TOKEN_BUFFER])
    max_work_slabs = int(abi[MAX_WORK_SLABS_CAP])
    max_depth = int(abi[MAX_RECV_RING_DEPTH_CAP])
    for batch_count in args.batch_counts:
        if batch_count > token_buffers:
            raise ValueError(
                f"K={batch_count} exceeds N_TOKEN_BUFFER={token_buffers}; raise the "
                f"terminal-pool count to admit that many concurrent requests"
            )
        need_slabs = quota_work_slabs(batch_count)
        need_depth = quota_recv_ring_depth(batch_count)
        if need_slabs > max_work_slabs:
            raise ValueError(
                f"K={batch_count} needs work_slabs>={need_slabs}, but this binary caps "
                f"work_slabs at {max_work_slabs} (MAX_WORK_SLABS_CAP)"
            )
        if need_depth > max_depth:
            raise ValueError(
                f"K={batch_count} needs recv_ring_depth>={need_depth}, but this binary "
                f"caps it at {max_depth} (MAX_RECV_RING_DEPTH_CAP)"
            )


def run(args):
    import torch
    from tapid.bench.abi import (
        Abi, DTYPE_F32, MAX_RECV_RING_DEPTH_CAP, MAX_WORK_SLABS_CAP,
        N_TOKEN_BUFFER, N_WORK_SLABS,
    )
    from tapid.bench.session import Deployment, Session

    cases = load_cases(args)
    if args.check_only:
        print(json.dumps({
            "check_only": True,
            "checkpoint_index": str(Path(args.checkpoint).resolve() / "model.safetensors.index.json"),
            "checkpoint_index_sha256": _sha256(
                Path(args.checkpoint).resolve() / "model.safetensors.index.json"
            ),
            "cases": [case_provenance(case) for case in cases],
        }, indent=2, sort_keys=True))
        return {"check_only": True}

    checkpoint = args.checkpoint.resolve()
    abi = Abi(args.lib)
    check_batch_capacities(args, abi)
    # Weight sharding depends only on the TP layout (degree/group/rank), never on
    # the in-flight quota, so the per-rank host bundles are built once and bound
    # into each phase's session. Quota is a load-time plan field (re-published per
    # session), while work_slabs / recv_ring_depth are launch-time (Session ctor).
    weights_deployment = make_tp2_benchmark_deployment(Deployment, args.owner, 2)
    index_path, bundles = _load_model_weights(args, abi, weights_deployment)
    pipeline = common.production_pipeline(abi, include_final_norm=True)

    latency_quota = args.latency_quota
    latency_work_slabs = max(args.latency_work_slabs, quota_work_slabs(latency_quota))
    latency_depth = max(args.latency_recv_depth, quota_recv_ring_depth(latency_quota))

    result = {
        "schema": "tapid.qwen36.tp2.prefill_latency_mpmd.v1",
        "concurrency_model": (
            "throughput K-wave = K independent request IDs admitted with "
            "inflight_quota=K, work_slabs=K*4+2, recv_ring_depth=2*K (I1/I2 held)"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": _sha256(index_path),
        "worktree_commit": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        "hardware": {
            "gpu0": torch.cuda.get_device_name(args.gpu0),
            "gpu1": torch.cuda.get_device_name(args.gpu1),
            "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "runtime": {
            "weight_storage_dtype": "bfloat16",
            "activation_dtype": "float32",
            "tp_degree": 2,
            "tp_group": weights_deployment.tp_group,
            "residual_owner": weights_deployment.residual_owner,
            "verify_replicas": True,
            "compiled_work_slabs": int(abi[N_WORK_SLABS]),
            "token_buffers": int(abi[N_TOKEN_BUFFER]),
            "max_work_slabs_cap": int(abi[MAX_WORK_SLABS_CAP]),
            "max_recv_ring_depth_cap": int(abi[MAX_RECV_RING_DEPTH_CAP]),
            "reserve_peak_per_request": TP2_RESERVE_PEAK,
            "combine_windows": TP2_COMBINE_WINDOWS,
            "latency_phase": {
                "inflight_quota": latency_quota,
                "work_slabs": latency_work_slabs,
                "recv_ring_depth": latency_depth,
            },
        },
        "warmups": 1,
        "serial_repeats": {"tokens_le_64": args.small_repeats,
                            "tokens_gt_64": args.large_repeats},
        "batch_counts": args.batch_counts,
        "reference_cases": [case_provenance(case) for case in cases],
        "correctness": {
            "relative_tolerance": args.rel_rms_relative_tolerance,
            "policy": "TP2 golden gate: all outputs must be within 1% of dev rel_rms",
        },
        "measurements": {"single_batch": {}, "multi_batch": {}},
        "gpu_memory": {},
        "completed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint():
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")

    save_checkpoint()

    next_request_id = 0x1872_7000
    correctness_checks = []

    def allocate_ids(count):
        nonlocal next_request_id
        ids = [next_request_id + index for index in range(count)]
        next_request_id += count
        return ids

    def warmup(session, case):
        wid = allocate_ids(1)[0]
        session.submit(wid, case["embedding"], case["tokens"], common.HIDDEN,
                       dtype=DTYPE_F32)
        values, rows, cols = session.fetch(
            wid, case["tokens"] * common.HIDDEN, timeout_ms=args.timeout_ms,
        )
        check = check_output(values, rows, cols, case, args)
        correctness_checks.append(check)
        del values
        return check

    def run_latency_phase():
        with Session([args.gpu0, args.gpu1], synthetic_experts=False, abi=abi,
                     work_slabs=latency_work_slabs,
                     recv_ring_depth=latency_depth) as session:
            session.launch()
            session.load_model(
                pipeline, lambda _deployment: bundles,
                make_tp2_benchmark_deployment(Deployment, args.owner, latency_quota),
                timeout_ms=args.timeout_ms,
            )
            result["gpu_memory"]["latency"] = snapshot_gpu_memory(
                [args.gpu0, args.gpu1]
            )
            for case in cases:
                tokens = case["tokens"]
                key = str(tokens)
                warm_check = warmup(session, case)
                repeats = args.small_repeats if tokens <= 64 else args.large_repeats
                latencies = []
                checks = []
                for _ in range(repeats):
                    request_id = allocate_ids(1)[0]
                    started = time.monotonic()
                    session.submit(request_id, case["embedding"], tokens,
                                   common.HIDDEN, dtype=DTYPE_F32)
                    values, rows, cols = session.fetch(
                        request_id, tokens * common.HIDDEN,
                        timeout_ms=args.timeout_ms,
                    )
                    latencies.append(time.monotonic() - started)
                    checks.append(check_output(values, rows, cols, case, args))
                    correctness_checks.extend(checks[-1:])
                    del values
                result["measurements"]["single_batch"][key] = {
                    "warmup_correctness": warm_check,
                    "single_batch_latency": {
                        **summarize_latencies(latencies),
                        "raw_latencies_seconds": latencies,
                        "correctness": checks,
                    },
                }
                print(f"[TP2 tokens={tokens}] latency median="
                      f"{statistics.median(latencies):.6f}s n={repeats}",
                      flush=True)
                save_checkpoint()

    def run_throughput_phase():
        for batch_count in args.batch_counts:
            ws = quota_work_slabs(batch_count)
            depth = quota_recv_ring_depth(batch_count)
            wave_deployment = make_tp2_benchmark_deployment(
                Deployment, args.owner, batch_count
            )
            with Session([args.gpu0, args.gpu1], synthetic_experts=False, abi=abi,
                         work_slabs=ws, recv_ring_depth=depth) as session:
                session.launch()
                session.load_model(
                    pipeline, lambda _deployment: bundles, wave_deployment,
                    timeout_ms=args.timeout_ms,
                )
                result["gpu_memory"][f"K={batch_count}"] = snapshot_gpu_memory(
                    [args.gpu0, args.gpu1]
                )
                for case in cases:
                    tokens = case["tokens"]
                    key = str(tokens)
                    warm_check = warmup(session, case)
                    multi = result["measurements"]["multi_batch"].setdefault(
                        key, {"waves": {}}
                    )
                    multi.setdefault("warmup_correctness", {})[str(batch_count)] = warm_check
                    request_ids = allocate_ids(batch_count)
                    submit_times = []
                    wave_started = time.monotonic()
                    for request_id in request_ids:
                        submit_times.append(time.monotonic())
                        session.submit(request_id, case["embedding"], tokens,
                                       common.HIDDEN, dtype=DTYPE_F32)
                    latencies = []
                    checks = []
                    wave_ended = None
                    for i, request_id in enumerate(request_ids):
                        values, rows, cols = session.fetch(
                            request_id, tokens * common.HIDDEN,
                            timeout_ms=args.timeout_ms,
                        )
                        wave_ended = time.monotonic()
                        latencies.append(wave_ended - submit_times[i])
                        checks.append(check_output(values, rows, cols, case, args))
                        del values
                    correctness_checks.extend(checks)
                    elapsed = wave_ended - wave_started
                    wave_result = {
                        "batch_count": batch_count,
                        "inflight_quota": batch_count,
                        "work_slabs": ws,
                        "recv_ring_depth": depth,
                        "elapsed_seconds": elapsed,
                        "prefill_input_tokens_per_second": batch_count * tokens / elapsed,
                        "batches_per_second": batch_count / elapsed,
                        "latency": summarize_latencies(latencies),
                        "correctness": checks,
                    }
                    multi["waves"][str(batch_count)] = wave_result
                    print(f"[TP2 tokens={tokens}] K={batch_count} "
                          f"(quota={batch_count}, ws={ws}, depth={depth}): "
                          f"{wave_result['prefill_input_tokens_per_second']:.2f} tok/s, "
                          f"batch p50={wave_result['latency']['p50_seconds']:.3f}s",
                          flush=True)
                    save_checkpoint()

    if not args.skip_latency:
        run_latency_phase()
    else:
        result["measurements"]["single_batch"] = {}
    if not args.skip_throughput:
        run_throughput_phase()
    else:
        result["measurements"]["multi_batch"] = {}
    failed_checks = [check for check in correctness_checks if not check["ok"]]
    result["correctness"].update({
        "ok": not failed_checks,
        "check_count": len(correctness_checks),
        "failed_check_count": len(failed_checks),
    })
    result["completed"] = True
    save_checkpoint()
    print(f"RESULT: wrote {args.output}", flush=True)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts-dir", type=Path,
                        default=Path("/data/ljy/issue136-waitlist-scan-bench"))
    parser.add_argument("--reference-10000-dir", type=Path,
                        default=Path("/data/ljy/baseline-benchmarks/2026-09-20-0f5f1d5-production/reference-10000"))
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--owner", type=int, choices=(0, 1), default=1)
    parser.add_argument("--batch-counts", type=int, nargs="+", default=[8, 10, 12, 14, 16],
                        help="K values for the throughput scan; each K is run with "
                             "inflight_quota=K (K genuinely concurrent request IDs)")
    parser.add_argument("--latency-quota", type=int, default=2,
                        help="in-flight quota for the single-batch latency phase")
    parser.add_argument("--latency-work-slabs", type=int, default=16,
                        help="launch-time work slabs for the latency session "
                             "(raised to the I1 floor if larger)")
    parser.add_argument("--latency-recv-depth", type=int, default=4,
                        help="launch-time recv-ring depth for the latency session")
    parser.add_argument("--small-repeats", type=int, default=3)
    parser.add_argument("--large-repeats", type=int, default=2)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--rel-rms-relative-tolerance", type=float,
                        default=TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="validate the checkpoint/reference input mapping without CUDA")
    parser.add_argument("--skip-latency", action="store_true",
                        help="skip the single-batch latency phase (throughput only). "
                             "Use with a single K so the process opens exactly one live "
                             "session; launching multiple HostSchedulers in one process "
                             "reuses device statics (g_recv_claimed) whose ring credit is "
                             "reserved for a fresh recv_released array.")
    parser.add_argument("--skip-throughput", action="store_true",
                        help="skip the throughput phase (latency only)")
    args = parser.parse_args(argv)
    if args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must be different logical GPU indices")
    if any(k < 1 for k in args.batch_counts):
        parser.error("batch counts must be positive")
    if len(set(args.batch_counts)) != len(args.batch_counts):
        parser.error("batch counts must be unique")
    if args.latency_work_slabs < 1 or args.latency_recv_depth < 1:
        parser.error("latency work slabs and recv depth must be positive")
    if args.latency_quota < 1:
        parser.error("--latency-quota must be positive")
    if args.small_repeats <= 0 or args.large_repeats <= 0:
        parser.error("repeat counts must be positive")
    if args.timeout_ms <= 0 or args.rel_rms_relative_tolerance < 0:
        parser.error("timeout must be positive and relative tolerance non-negative")
    if args.rel_rms_relative_tolerance > TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE:
        parser.error(
            "relative tolerance cannot be looser than the existing TP2 golden gate "
            f"({TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE:g})"
        )
    return args


def main(argv=None):
    try:
        result = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0 if result.get("correctness", {}).get("ok", True) else 3


if __name__ == "__main__":
    raise SystemExit(main())
