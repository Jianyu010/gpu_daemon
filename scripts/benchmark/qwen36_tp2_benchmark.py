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
    "tokens", "prompt_index", "prompt", "prompts_path", "prompts_sha256",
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


def run_benchmark_phases(session_factory, setup, latency, throughput):
    """Run serial and concurrent measurements without resetting device ring state."""
    with session_factory() as session:
        setup(session)
        latency(session)
        throughput(session)


def make_tp2_benchmark_deployment(deployment_type, owner: int):
    """Use the TP2 in-flight cap already exercised by gate G1.2."""
    return deployment_type(
        tp_degree=2,
        tp_group=0b11,
        residual_owner=owner,
        flags=1,
        inflight_quota=2,
    )


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32, N_TOKEN_BUFFER, N_WORK_SLABS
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
    deployment = make_tp2_benchmark_deployment(Deployment, args.owner)
    index_path, bundles = _load_model_weights(args, abi, deployment)
    pipeline = common.production_pipeline(abi, include_final_norm=True)
    session_work_slabs = max(args.latency_work_slabs, args.throughput_work_slabs)

    result = {
        "schema": "tapid.qwen36.tp2.prefill_latency_mpmd.v1",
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
            "tp_group": deployment.tp_group,
            "residual_owner": deployment.residual_owner,
            "inflight_quota": deployment.inflight_quota,
            "verify_replicas": True,
            "compiled_work_slabs": int(abi[N_WORK_SLABS]),
            "session_work_slabs": session_work_slabs,
            "token_buffers": int(abi[N_TOKEN_BUFFER]),
            "requested_latency_work_slabs": args.latency_work_slabs,
            "requested_throughput_work_slabs": args.throughput_work_slabs,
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
        "completed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint():
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")

    save_checkpoint()

    next_request_id = 0x1872_7000

    def allocate_ids(count):
        nonlocal next_request_id
        ids = [next_request_id + index for index in range(count)]
        next_request_id += count
        return ids

    def setup_session(session):
        session_started = time.monotonic()
        session.launch()
        session.load_model(
            pipeline, lambda _deployment: bundles, deployment,
            timeout_ms=args.timeout_ms,
        )
        result["session_setup_seconds"] = time.monotonic() - session_started

    def run_phase(session, *, do_latency: bool, section: str):
        measurements = result["measurements"][section]
        for case in cases:
            tokens = case["tokens"]
            key = str(tokens)
            wid = allocate_ids(1)[0]
            session.submit(wid, case["embedding"], tokens, common.HIDDEN,
                           dtype=DTYPE_F32)
            warm_values, warm_rows, warm_cols = session.fetch(
                wid, tokens * common.HIDDEN, timeout_ms=args.timeout_ms,
            )
            warm_check = check_output(warm_values, warm_rows, warm_cols, case, args)
            del warm_values

            case_result = {"warmup_correctness": warm_check}
            if do_latency:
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
                    del values
                case_result["single_batch_latency"] = {
                    **summarize_latencies(latencies),
                    "raw_latencies_seconds": latencies,
                    "correctness": checks,
                }
                print(f"[TP2 tokens={tokens}] latency median="
                      f"{statistics.median(latencies):.6f}s n={repeats}",
                      flush=True)
            else:
                case_result["waves"] = {}
                for batch_count in args.batch_counts:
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
                    elapsed = wave_ended - wave_started
                    wave_result = {
                        "batch_count": batch_count,
                        "elapsed_seconds": elapsed,
                        "prefill_input_tokens_per_second": batch_count * tokens / elapsed,
                        "batches_per_second": batch_count / elapsed,
                        "latency": summarize_latencies(latencies),
                        "correctness": checks,
                    }
                    case_result["waves"][str(batch_count)] = wave_result
                    print(f"[TP2 tokens={tokens}] K={batch_count}: "
                          f"{wave_result['prefill_input_tokens_per_second']:.2f} tok/s, "
                          f"batch p50={wave_result['latency']['p50_seconds']:.3f}s",
                          flush=True)
            measurements[key] = case_result
            save_checkpoint()
        return measurements

    def run_latency_phase(session):
        return run_phase(session, do_latency=True, section="single_batch")

    def run_throughput_phase(session):
        return run_phase(session, do_latency=False, section="multi_batch")

    run_benchmark_phases(
        lambda: Session([args.gpu0, args.gpu1], synthetic_experts=False, abi=abi,
                        work_slabs=session_work_slabs),
        setup_session,
        run_latency_phase,
        run_throughput_phase,
    )
    correctness_checks = []
    for section in result["measurements"].values():
        for case_result in section.values():
            correctness_checks.append(case_result["warmup_correctness"])
            correctness_checks.extend(case_result.get("single_batch_latency", {}).get(
                "correctness", []
            ))
            for wave in case_result.get("waves", {}).values():
                correctness_checks.extend(wave["correctness"])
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
    parser.add_argument("--batch-counts", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--latency-work-slabs", type=int, default=4)
    parser.add_argument("--throughput-work-slabs", type=int, default=16)
    parser.add_argument("--small-repeats", type=int, default=3)
    parser.add_argument("--large-repeats", type=int, default=2)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--rel-rms-relative-tolerance", type=float,
                        default=TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="validate the checkpoint/reference input mapping without CUDA")
    args = parser.parse_args(argv)
    if args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must be different logical GPU indices")
    if any(k < 1 or k > 15 for k in args.batch_counts):
        parser.error("batch counts must be between 1 and the 15 active request buffers")
    if args.latency_work_slabs < 1 or args.throughput_work_slabs < 1:
        parser.error("work slab counts must be positive")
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
