#!/usr/bin/env python3
"""Profile one real Qwen3.6-27B TAPID prefill with paired repeat support."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_compare as compare  # noqa: E402
import qwen36_prefill_tapid as tapid_runner  # noqa: E402


PROFILE_MODES = {"off": 0, "aggregate": 1, "sampled": 2}
PROFILE_MODE_CHOICES = (*PROFILE_MODES, "paired")
BASELINE_JOBQUEUE_CAPACITY = 1024
BASELINE_WAITLIST_CAPACITY = 1024
BASELINE_WORKERS = 90

# Bit-identity acceptance values for the current reference artifacts (issue #172).
# These are dev's rel_rms values per token count, recorded in the issue #172
# results (docs/results/2026-09-20-issue172-e2e-profile-summary.json,
# docs/superpowers/specs/2026-09-13-issue161-hbm-stop-word-results.md). rel_rms
# reproduces to ~12 significant figures across independent builds (e.g. 32 tokens
# is 0.003859058477547916 every single time), so a run that is bit-identical to
# dev lands on these numbers and any real numeric change perturbs them far more
# than the tolerance below. The 10000-token value is recorded to 7 significant
# figures in the results; the rest are full precision.
EXPECTED_REL_RMS = {
    4: 0.003905662999636448,
    32: 0.003859058477547916,
    64: 0.0042287608123476525,
    1024: 0.019233004852520413,
    10000: 0.008811115123328918,
}

# Relative tolerance on |measured - expected| / |expected| for the identity check.
# Bit-identity reproduces to ~12 significant figures (relative spread < ~1e-12),
# and even the coarsest recorded value above (10000 tokens, 7 significant
# figures) is uncertain to only ~6e-8 relative, so 1e-6 sits comfortably above
# all representation noise. It stays tight enough to catch a real numeric change:
# a one-ULP change in a single intermediate layer cascades through the 64-layer
# network into many output elements and moves rel_rms by well over 1e-6 (the
# smallest genuinely different baseline vs dev recorded in the repo is ~6e-6
# relative at 32 tokens).
REL_RMS_REL_TOLERANCE = 1e-6


def output_filename(tokens: int, mode: str, repeat: int) -> str:
    return f"tokens-{tokens:04d}-mode-{mode}-repeat-{repeat:02d}.json"


def validate_profile_request(mode: str, tokens: int, sampled_max_tokens: int) -> None:
    if mode == "sampled" and tokens > sampled_max_tokens:
        raise ValueError(
            f"sampled profile is limited to {sampled_max_tokens} tokens, got {tokens}"
        )


def validate_profile_library(mode: str, core_profile_size: int) -> None:
    if mode != "off" and core_profile_size <= 0:
        raise ValueError(
            f"profile mode {mode} requires a TAPID_TEST_CORE_PROFILE library"
        )


def measured_modes(mode: str) -> tuple[str, ...]:
    return ("off", "aggregate") if mode == "paired" else (mode,)


def metrics_are_finite(metrics: dict) -> bool:
    return all(
        math.isfinite(float(value))
        for value in metrics.values()
        if isinstance(value, (int, float))
    )


def rel_rms_identity_check(measured_rel_rms: float, tokens: int) -> dict:
    """Compare a measured rel_rms against the recorded dev value for `tokens`.

    Returns a dict with the expected value, the relative delta, and the pass
    boolean. A token count with no recorded dev value reports
    ``has_expectation=False`` with ``None`` for the comparison fields so it is
    never mistaken for a pass.
    """
    expected = EXPECTED_REL_RMS.get(tokens)
    if expected is None:
        return {
            "has_expectation": False,
            "expected": None,
            "relative_delta": None,
            "ok": None,
        }
    relative_delta = (measured_rel_rms - expected) / expected
    ok = abs(relative_delta) <= REL_RMS_REL_TOLERANCE
    return {
        "has_expectation": True,
        "expected": expected,
        "relative_delta": relative_delta,
        "ok": ok,
    }


def rel_rms_policy(identity: dict, mode: str) -> str:
    """Map an identity result to an action under ``--expect-rel-rms``.

    Returns "pass", "fail" (strict), "warn" (warn), "no_expectation", or "off".
    """
    if mode == "off":
        return "off"
    if not identity["has_expectation"]:
        return "no_expectation"
    if identity["ok"]:
        return "pass"
    return "fail" if mode == "strict" else "warn"


def _correctness_report(metrics, correctness_ok, diagnostic_trigger, mode, identity):
    """Build the report's ``correctness`` object, adding identity fields on top
    of the existing finiteness check (never replacing it)."""
    report = {
        "ok": correctness_ok,
        "diagnostic_trigger": diagnostic_trigger,
        "diagnostic_policy_is_pass_fail": False,
    }
    if mode != "off":
        report.update({
            "expect_rel_rms_mode": mode,
            "rel_rms_measured": metrics["rel_rms"],
            "rel_rms_expected": identity["expected"],
            "rel_rms_relative_delta": identity["relative_delta"],
            "rel_rms_identity_ok": identity["ok"],
            "rel_rms_has_expectation": identity["has_expectation"],
        })
    report.update(metrics)
    return report


def exact_token_ids(input_ids, expected_tokens: int) -> list[int]:
    if hasattr(input_ids, "reshape"):
        values = input_ids.reshape(-1).tolist()
    else:
        values = [item for row in input_ids for item in row]
    values = [int(value) for value in values]
    if len(values) != expected_tokens:
        raise ValueError(
            f"reference token ids contain {len(values)} tokens, expected {expected_tokens}"
        )
    return values


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    override = os.environ.get("TAPID_GIT_COMMIT")
    if override:
        return override
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _trace_dict(records) -> dict:
    from tapid.bench.abi import TRACE_EVENT_NAMES
    rows = []
    for record in records:
        rows.append({
            "round": int(record.round),
            "event": TRACE_EVENT_NAMES.get(int(record.event), f"event_{int(record.event)}"),
            "node_kind": int(record.node_kind),
            "layer_idx": int(record.layer_idx),
            "source_dblock": int(record.source_dblock),
            "sink_dblock": int(record.sink_dblock),
            "pc": int(record.pc), "pc_out": int(record.pc_out),
            "batch_id": int(record.batch_id),
            "clock_ns": int(record.clock_ns), "sm_clock": int(record.sm_clock),
        })
    clocks = [row["clock_ns"] for row in rows if row["clock_ns"]]
    rounds = [row["round"] for row in rows]
    # Mirror of include/core/shared/buffer_types.cuh::N_TRACE (1 << 26); kept
    # as a plain literal because ring_capacity_contract.sh greps both values
    # with a digits-only regex.
    ring_capacity = 67108864
    highest_round = max(rounds, default=-1)
    wrapped = highest_round >= ring_capacity
    overwritten = max(0, highest_round + 1 - len(rows)) if wrapped else 0
    return {
        "count": len(rows),
        "span_ns": max(clocks) - min(clocks) if clocks else 0,
        "ring_capacity": ring_capacity,
        "wrapped": wrapped,
        "overwritten_records": overwritten,
        "dropped": overwritten,
        "records": rows,
    }


def _unprofiled_report(mode: str, wall_seconds: float, tokens: int) -> dict:
    return {
        "schema_version": None, "mode": mode, "tokens": tokens,
        "wall_seconds": wall_seconds, "profile_available": False,
        "capture_start_ns": 0, "capture_end_ns": 0, "capture_span_ns": 0,
    }


def run(args) -> list[dict]:
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32, N_WORK_SLABS
    from tapid.bench.core_profile import (
        CoreProfileLayout, format_profile_summary, profile_to_dict,
        correlate_critical_path, write_profile_json,
    )
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid_runner.required_shards(
        index["weight_map"], include_lm_head=args.output_head
    )

    reference_manifest = tapid_runner._load_manifest(args.reference_dir / "manifest.json")
    prompts = common.load_prompts(args.prompts)
    selected = common.parse_prompt_indices(args.prompt_indices, len(prompts))
    if len(selected) != 1:
        raise ValueError("core profiling requires exactly one --prompt-indices value")
    prompt_index = selected[0]
    expected_provenance = {
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "index_sha256": tapid_runner._sha256(index_path),
        "prompts_sha256": common.prompts_sha256(prompts),
    }
    for key, value in expected_provenance.items():
        if reference_manifest.get(key) != value:
            raise ValueError(
                f"reference manifest {key}={reference_manifest.get(key)!r}, "
                f"expected {value!r}"
            )
    entry = reference_manifest["prompts"].get(str(prompt_index))
    if entry is None:
        raise ValueError(f"reference prompt {prompt_index} has not been captured")
    tokens = int(entry["token_count"])
    validate_profile_request(args.profile_mode, tokens, args.sampled_max_tokens)

    abi = Abi(args.lib)
    validate_profile_library(args.profile_mode, abi.core_profile_size)
    reference = common.load_reference_artifact(
        args.reference_dir / entry["artifact"], expected_tokens=tokens
    )
    token_ids = exact_token_ids(reference["input_ids"], tokens)
    embedding = reference["embedding"].contiguous()
    want = reference["lm_head_input"].contiguous()
    terminal_cols = 2 if args.output_head else common.HIDDEN

    load_started = time.monotonic()
    raw = tapid_runner._load_raw(checkpoint, shards)
    weights = tapid_runner.build_dense_weights(raw, abi, output_head=args.output_head)
    del raw
    weight_prepare_seconds = time.monotonic() - load_started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    layout = CoreProfileLayout.from_abi(abi) if abi.core_profile_size else None

    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        bind_started = time.monotonic()
        session.bind_weights_from_host(0, weights, timeout_ms=args.timeout_ms)
        bind_seconds = time.monotonic() - bind_started
        session.launch()
        time.sleep(0.3)
        session.set_program(
            common.production_pipeline(
                abi, include_final_norm=True, output_head=args.output_head
            ).payload(),
            timeout_ms=args.timeout_ms,
        )

        for warmup in range(args.warmups):
            request_id = 0x1220_0000 + warmup
            started = time.monotonic()
            session.submit(request_id, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
            session.fetch(
                request_id, tokens * terminal_cols, timeout_ms=args.timeout_ms
            )
            print(f"warmup {warmup}: {time.monotonic() - started:.6f}s")

        for repeat in range(args.repeats):
            for mode_index, mode in enumerate(measured_modes(args.profile_mode)):
                request_id = 0x1221_0000 + repeat * 4 + mode_index
                session.reset_trace(0)
                if abi.core_profile_size:
                    session.reset_core_profile(PROFILE_MODES[mode], 0)
                started = time.monotonic()
                session.submit(
                    request_id, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32
                )
                values, rows, cols = session.fetch(
                    request_id, tokens * terminal_cols, timeout_ms=args.timeout_ms,
                )
                wall_seconds = time.monotonic() - started
                if (rows, cols) != (tokens, terminal_cols):
                    raise RuntimeError(
                        f"repeat {repeat}/{mode} returned {rows}x{cols}, expected "
                        f"{tokens}x{terminal_cols}"
                    )
                output = torch.tensor(values, dtype=torch.float32).reshape(
                    tokens, terminal_cols
                )
                if not bool(torch.isfinite(output).all()):
                    raise ValueError(
                        f"repeat {repeat}/{mode} output contains non-finite values"
                    )
                if args.output_head:
                    # Head mode: the reference artifact carries the fp32 HF
                    # argmax — token ids must match exactly, and the per-row
                    # max logit feeds the usual matrix metrics.
                    if "argmax_ids" not in reference or "max_logit" not in reference:
                        raise ValueError(
                            "reference artifact lacks argmax_ids/max_logit; "
                            "re-run tests/st/real_weights/qwen36_prefill_reference.py "
                            "to capture the output-head references"
                        )
                    argmax_ids = output[:, 1].round().to(torch.int64)
                    want_ids = reference["argmax_ids"].reshape(-1)
                    argmax_match = bool(torch.equal(argmax_ids, want_ids))
                    metrics = common.matrix_metrics(
                        output[:, :1].contiguous(), reference["max_logit"]
                    )
                    correctness_ok = argmax_match and metrics_are_finite(metrics)
                    diagnostic_trigger = compare.diagnostic_trigger(metrics)
                    identity = {
                        "has_expectation": False, "expected": None,
                        "relative_delta": None, "ok": None,
                    }
                    identity_action = "off"
                else:
                    metrics = common.matrix_metrics(output, want)
                    correctness_ok = metrics_are_finite(metrics)
                    diagnostic_trigger = compare.diagnostic_trigger(metrics)
                    identity = rel_rms_identity_check(metrics["rel_rms"], tokens)
                    identity_action = rel_rms_policy(identity, args.expect_rel_rms)
                # explicit small cap: this report only needs the newest
                # records, and the default resolves to TRACE_READ_CAP
                # (1<<26) — a 4 GiB host alloc per read plus the whole
                # ring embedded in the report JSON
                trace = session.read_trace(0, max_n=4096)
                if abi.core_profile_size:
                    snapshot = session.read_core_profile(0)
                    report = profile_to_dict(
                        snapshot, abi.registry(), wall_seconds=wall_seconds, tokens=tokens,
                    )
                    report["profile_available"] = True
                else:
                    report = _unprofiled_report(mode, wall_seconds, tokens)
                report.update({
                "metadata": {
                    **expected_provenance,
                    "git_commit": _git_commit(),
                    "checkpoint": str(checkpoint), "prompt_index": prompt_index,
                    "prompt": prompts[prompt_index], "token_ids": token_ids,
                    "repeat": repeat, "warmups": args.warmups,
                    "requested_profile_mode": args.profile_mode,
                    "python": platform.python_version(), "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(args.gpu),
                    "tapid_library": str(abi.path.resolve()),
                    "tapid_library_sha256": _sha256(abi.path),
                    "core_profile_size": abi.core_profile_size,
                    "core_profile_layout": vars(layout) if layout else None,
                    "build_flags": {
                        "TAPID_TEST_CORE_PROFILE": bool(abi.core_profile_size),
                        "TAPID_TEST_PIPELINE_TRACE": True,
                    },
                    "jobqueue_capacity": BASELINE_JOBQUEUE_CAPACITY,
                    "promotionqueue_capacity": BASELINE_JOBQUEUE_CAPACITY,
                    "waitlist_capacity": BASELINE_WAITLIST_CAPACITY,
                    "workers": layout.n_workers if layout else BASELINE_WORKERS,
                    "work_slabs": abi[N_WORK_SLABS],
                    "weight_prepare_seconds": weight_prepare_seconds,
                    "weight_bind_seconds": bind_seconds,
                },
                "correctness": (
                    {
                        "ok": correctness_ok,
                        "mode": "head_argmax",
                        "argmax_match": argmax_match,
                        "argmax_last_token": int(argmax_ids[-1]),
                        **metrics,
                    }
                    if args.output_head
                    else _correctness_report(
                        metrics, correctness_ok, diagnostic_trigger,
                        args.expect_rel_rms, identity,
                    )
                ),
                "pipeline_trace": _trace_dict(trace),
                "critical_path": correlate_critical_path(trace, token_count=tokens),
                })
                path = args.output_dir / output_filename(tokens, mode, repeat)
                write_profile_json(path, report)
                reports.append(report)
                print(
                    f"measured repeat {repeat}/{mode}: {wall_seconds:.6f}s; "
                    f"report={path}"
                )
                if abi.core_profile_size:
                    print(format_profile_summary(report))
                if not correctness_ok:
                    if args.output_head:
                        mismatched = int((argmax_ids != want_ids).sum())
                        raise ValueError(
                            f"repeat {repeat}/{mode} head output wrong: "
                            f"{mismatched}/{tokens} argmax token ids differ from "
                            f"the reference (last token measured "
                            f"{int(argmax_ids[-1])}, expected "
                            f"{int(want_ids[-1])})"
                        )
                    raise ValueError(
                        f"repeat {repeat}/{mode} produced non-finite comparison metrics"
                    )
                if identity_action == "fail":
                    raise ValueError(
                        f"repeat {repeat}/{mode} rel_rms identity mismatch: measured "
                        f"{metrics['rel_rms']!r}, expected {identity['expected']!r}, "
                        f"relative delta {identity['relative_delta']:+.3g}"
                    )
                if identity_action == "warn":
                    print(
                        f"WARNING: repeat {repeat}/{mode} produced the wrong numbers: "
                        f"rel_rms={metrics['rel_rms']!r} but dev's reference value for "
                        f"{tokens} tokens is {identity['expected']!r} (relative delta "
                        f"{identity['relative_delta']:+.3g})",
                        file=sys.stderr,
                    )
    return reports


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prompts", type=Path, default=Path(__file__).with_name("prompts.json")
    )
    parser.add_argument("--prompt-indices", default="0")
    parser.add_argument(
        "--profile-mode", choices=PROFILE_MODE_CHOICES, default="aggregate"
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sampled-max-tokens", type=int, default=4)
    parser.add_argument(
        "--expect-rel-rms", choices=("strict", "warn", "off"), default="warn"
    )
    parser.add_argument(
        "--output-head", action="store_true",
        help="end the pipeline on the head SOP (norm+lm_head+argmax); the "
             "terminal becomes [tokens, 2] and no logits reference comparison "
             "runs",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    args = parser.parse_args(argv)
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    if args.sampled_max_tokens <= 0:
        parser.error("--sampled-max-tokens must be positive")
    if args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")
    return args


def main(argv=None) -> int:
    try:
        reports = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "runs": len(reports),
        "wall_seconds": [report["wall_seconds"] for report in reports],
        "correct": all(report["correctness"]["ok"] for report in reports),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
