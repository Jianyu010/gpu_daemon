#!/usr/bin/env python3
"""Run the full Qwen3.6-27B TP2/TP4 prefill against saved HF references."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights",
              REPO_ROOT / "scripts/benchmark"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import prefill_core_profile as core_profile  # noqa: E402
import qwen36_prefill_tapid as tapid  # noqa: E402


REQUIRED_TOKEN_COUNTS = (4, 32, 64, 1024)
DEFAULT_PROMPTS = REPO_ROOT / "tests/golden/real/issue122-core-profile-prompts.json"
DEFAULT_PROMPTS_1024 = REPO_ROOT / "tests/golden/real/issue122-megasop-1024/prompts-1024.json"


@dataclass(frozen=True)
class GateCase:
    reference_dir: Path
    prompt_index: int
    prompt: str
    tokens: int
    artifact: str


def collect_gate_cases(reference_sets, *, expected_provenance):
    cases = []
    seen_tokens = set()
    required = set(REQUIRED_TOKEN_COUNTS)
    for reference_dir, prompts_path, prompt_indices in reference_sets:
        reference_dir = Path(reference_dir)
        prompts_path = Path(prompts_path)
        manifest = tapid._load_manifest(reference_dir / "manifest.json")
        prompts = common.load_prompts(prompts_path)
        for key, expected in expected_provenance.items():
            if manifest.get(key) != expected:
                raise ValueError(
                    f"reference manifest {key}={manifest.get(key)!r}, "
                    f"expected {expected!r}: {reference_dir}"
                )
        expected_prompts_hash = common.prompts_sha256(prompts)
        if manifest.get("prompts_sha256") != expected_prompts_hash:
            raise ValueError(
                f"reference manifest prompt hash does not match {prompts_path}"
            )
        for index in common.parse_prompt_indices(prompt_indices, len(prompts)):
            entry = manifest["prompts"].get(str(index))
            if entry is None:
                raise ValueError(f"reference prompt {index} is missing in {reference_dir}")
            if entry.get("prompt") != prompts[index]:
                raise ValueError(f"reference prompt text mismatch at index {index}")
            tokens = int(entry["token_count"])
            if tokens not in required:
                raise ValueError(f"unexpected reference token count {tokens}")
            if tokens in seen_tokens:
                raise ValueError(f"duplicate token count {tokens} in TP2 gate references")
            seen_tokens.add(tokens)
            cases.append(GateCase(
                reference_dir=reference_dir,
                prompt_index=index,
                prompt=prompts[index],
                tokens=tokens,
                artifact=entry["artifact"],
            ))
    missing = required - seen_tokens
    if missing:
        raise ValueError(f"TP2 gate references are missing token counts {sorted(missing)}")
    return sorted(cases, key=lambda case: case.tokens)


def strict_rel_rms_accepts(measured, tokens, *, relative_tolerance):
    expected = core_profile.EXPECTED_REL_RMS.get(tokens)
    if expected is None or not math.isfinite(float(measured)) or relative_tolerance < 0:
        return False
    return abs((float(measured) - expected) / expected) <= relative_tolerance


def _tp_deployment(owner, *, tp_degree=2, inflight_quota=0, tp_group=None):
    from tapid.bench.session import Deployment

    if tp_group is None:
        tp_group = (1 << tp_degree) - 1
    return Deployment(tp_degree=tp_degree, tp_group=tp_group,
                      residual_owner=owner, flags=1,
                      inflight_quota=inflight_quota)  # PLAN_VERIFY_REPLICAS


def _single_deployment_bundles(single_weights, active_devices):
    """Bind a small valid weight source on idle ranks in the two-GPU session.

    The shim requires every launched logical device to have a weight source,
    even when the current single-card plan routes this request to device 0.
    Reuse the final norm tensor as a harmless bound source for spare ranks.
    """
    if not single_weights:
        raise ValueError("single-card weight bundle is empty")
    bundles = {0: single_weights}
    for logical_id in range(1, active_devices):
        bundles[logical_id] = [single_weights[-1]]
    return bundles


def _report_output(session, case, expected, request_id, *, scenario,
                   timeout_ms, relative_tolerance):
    import torch

    values, rows, cols = session.fetch(
        request_id, case.tokens * common.HIDDEN, timeout_ms=timeout_ms
    )
    if (rows, cols) != (case.tokens, common.HIDDEN):
        raise RuntimeError(
            f"{scenario} returned {rows}x{cols}, expected "
            f"{case.tokens}x{common.HIDDEN}"
        )
    output = torch.tensor(values, dtype=torch.float32).reshape(rows, cols).contiguous()
    metrics = common.matrix_metrics(output, expected)
    baseline = core_profile.EXPECTED_REL_RMS.get(case.tokens)
    delta = (metrics["rel_rms"] - baseline) / baseline if baseline is not None else None
    ok = (
        bool(torch.isfinite(output).all()) and
        strict_rel_rms_accepts(metrics["rel_rms"], case.tokens,
                               relative_tolerance=relative_tolerance)
    )
    report = {
        "scenario": scenario,
        "request_id": request_id,
        "prompt_index": case.prompt_index,
        "token_count": case.tokens,
        **metrics,
        "expected_dev_rel_rms": baseline,
        "rel_rms_relative_delta": delta,
        "relative_tolerance": relative_tolerance,
        "ok": ok,
    }
    print(json.dumps(report, sort_keys=True), flush=True)
    return report


def _run_tp_quota_pair(session, pipeline, tp_bundles, tp_deployment,
                       case, embedding, expected, args):
    from tapid.bench.abi import CONFIG_SCHED_MODE, DTYPE_F32

    quota_deployment = _tp_deployment(
        args.owner, tp_degree=tp_deployment.tp_degree, inflight_quota=2,
        tp_group=tp_deployment.tp_group,
    )
    session.load_model(pipeline, lambda _deployment: tp_bundles, quota_deployment,
                       timeout_ms=args.timeout_ms)
    session.set_config_verified(CONFIG_SCHED_MODE, 0, timeout_ms=args.timeout_ms)
    quota_request_ids = (0x1872_3010, 0x1872_3011, 0x1872_3012)
    for request_id in quota_request_ids[:2]:
        session.submit(request_id, embedding, case.tokens, common.HIDDEN,
                       dtype=DTYPE_F32)
    print("[quota] submitted two requests before fetching either", flush=True)
    reports = []
    for request_id in quota_request_ids[:2]:
        reports.append(_report_output(
            session, case, expected, request_id, scenario="quota-pair",
            timeout_ms=args.timeout_ms,
            relative_tolerance=args.rel_rms_relative_tolerance,
        ))

    session.submit(quota_request_ids[2], embedding, case.tokens, common.HIDDEN,
                   dtype=DTYPE_F32)
    reports.append(_report_output(
        session, case, expected, quota_request_ids[2],
        scenario="quota-reused-after-terminal",
        timeout_ms=args.timeout_ms,
        relative_tolerance=args.rel_rms_relative_tolerance,
    ))
    return reports


def _run_runtime_sequence(session, pipeline, single_weights, tp_bundles,
                          tp_deployment, case, reference, args):
    from tapid.bench.abi import DTYPE_F32
    from tapid.bench.session import Deployment

    reports = []
    embedding = reference["embedding"].contiguous()
    expected = reference["lm_head_input"].contiguous()
    strict_tolerance = core_profile.REL_RMS_REL_TOLERANCE
    single_bundles = _single_deployment_bundles(
        single_weights, session.active_device_count
    )

    session.load_model(pipeline, lambda _deployment: single_bundles, Deployment(),
                       timeout_ms=args.timeout_ms)
    session.submit(0x1872_3000, embedding, case.tokens, common.HIDDEN,
                   dtype=DTYPE_F32)
    reports.append(_report_output(
        session, case, expected, 0x1872_3000, scenario="single-before-tp2",
        timeout_ms=args.timeout_ms, relative_tolerance=strict_tolerance,
    ))

    session.load_model(pipeline, lambda _deployment: tp_bundles, tp_deployment,
                       timeout_ms=args.timeout_ms)
    session.submit(0x1872_3001, embedding, case.tokens, common.HIDDEN,
                   dtype=DTYPE_F32)
    reports.append(_report_output(
        session, case, expected, 0x1872_3001, scenario="tp2",
        timeout_ms=args.timeout_ms,
        relative_tolerance=args.rel_rms_relative_tolerance,
    ))

    session.load_model(pipeline, lambda _deployment: single_bundles, Deployment(),
                       timeout_ms=args.timeout_ms)
    session.submit(0x1872_3002, embedding, case.tokens, common.HIDDEN,
                   dtype=DTYPE_F32)
    reports.append(_report_output(
        session, case, expected, 0x1872_3002, scenario="single-after-tp2",
        timeout_ms=args.timeout_ms, relative_tolerance=strict_tolerance,
    ))

    reports.extend(_run_tp_quota_pair(
        session, pipeline, tp_bundles, tp_deployment, case, embedding, expected, args
    ))
    return reports


def _run_reload_race(session, pipeline, single_weights, tp_bundles,
                     tp_deployment, case, reference, args):
    """Issue #187 F2/F3 regression: submit under single-card, reload to TP2
    BEFORE fetching, then fetch the single-card request.

    Pre-fix this races two bugs: (F2) the single batch can still be computing
    when the plan swaps, so its owner-only residual add is dropped and the
    result is wrong; (F3) the reload rewrites the ResultStore replica policy to
    2 copies, so the fetch of the single-card request times out waiting for a
    second copy. Post-fix the install drains the old batch and the fetch uses
    the request's own policy, so the result equals the single-card golden.
    """
    from tapid.bench.abi import CONFIG_SCHED_MODE, DTYPE_F32
    from tapid.bench.session import Deployment

    embedding = reference["embedding"].contiguous()
    expected = reference["lm_head_input"].contiguous()
    single_bundles = _single_deployment_bundles(
        single_weights, session.active_device_count
    )

    session.load_model(pipeline, lambda _deployment: single_bundles, Deployment(),
                       timeout_ms=args.timeout_ms)
    session.set_config_verified(CONFIG_SCHED_MODE, 0, timeout_ms=args.timeout_ms)
    session.submit(0x1872_4000, embedding, case.tokens, common.HIDDEN,
                   dtype=DTYPE_F32)
    # Reload to TP2 before fetching the single-card request — the F2/F3 race.
    session.load_model(pipeline, lambda _deployment: tp_bundles, tp_deployment,
                       timeout_ms=args.timeout_ms)
    report = _report_output(
        session, case, expected, 0x1872_4000, scenario="reload-race-single",
        timeout_ms=args.reload_race_timeout_ms,
        relative_tolerance=core_profile.REL_RMS_REL_TOLERANCE,
    )
    return [report]


def run(args):
    from tapid.bench.abi import Abi, CONFIG_SCHED_MODE, DTYPE_F32
    from tapid.bench.session import Deployment, Session

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid.required_shards(index["weight_map"])
    provenance = {
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "index_sha256": tapid._sha256(index_path),
    }
    cases = collect_gate_cases(
        (
            (args.reference_dir, args.prompts, args.prompt_indices),
            (args.reference_1024_dir, args.prompts_1024,
             args.prompt_index_1024),
        ),
        expected_provenance=provenance,
    )

    abi = Abi(args.lib)
    started = time.monotonic()
    raw = tapid._load_raw(checkpoint, shards)
    tp_group = 0b110 if (args.runtime_sequence or args.reload_race) else (1 << args.tp_degree) - 1
    deployment = _tp_deployment(
        args.owner, tp_degree=args.tp_degree, tp_group=tp_group
    )
    bundles = tapid.build_deployment_weights(raw, abi, deployment)
    single_weights = tapid.build_dense_weights(raw, abi) if (args.runtime_sequence or args.reload_race) else None
    del raw
    print(f"[weights] built requested bundles in {time.monotonic() - started:.1f}s", flush=True)

    pipeline = common.production_pipeline(abi, include_final_norm=True)
    reports = []
    session_gpus = [args.gpu0, args.gpu1]
    if args.runtime_sequence or args.reload_race:
        session_gpus.append(args.gpu2)
    elif args.tp_degree == 4:
        session_gpus.extend((args.gpu2, args.gpu3))
    with Session(session_gpus, synthetic_experts=False, abi=abi,
                 work_slabs=10, recv_ring_depth=4) as session:
        session.launch()
        if args.runtime_sequence:
            session.set_config_verified(CONFIG_SCHED_MODE, 0,
                                        timeout_ms=args.timeout_ms)
            case = cases[0]
            reference = common.load_reference_artifact(
                case.reference_dir / case.artifact, expected_tokens=case.tokens
            )
            reports = _run_runtime_sequence(
                session, pipeline, single_weights, bundles, deployment,
                case, reference, args,
            )
        elif args.reload_race:
            session.set_config_verified(CONFIG_SCHED_MODE, 0,
                                        timeout_ms=args.timeout_ms)
            # Longest case: the largest compute window for the single batch, so
            # the pre-fix plan swap is as likely as possible to land mid-compute.
            case = max(cases, key=lambda c: c.tokens)
            reference = common.load_reference_artifact(
                case.reference_dir / case.artifact, expected_tokens=case.tokens
            )
            reports = _run_reload_race(
                session, pipeline, single_weights, bundles, deployment,
                case, reference, args,
            )
        else:
            session.load_model(pipeline, lambda _deployment: bundles, deployment,
                               timeout_ms=args.timeout_ms)
            for case_number, case in enumerate(cases):
                reference = common.load_reference_artifact(
                    case.reference_dir / case.artifact, expected_tokens=case.tokens
                )
                embedding = reference["embedding"].contiguous()
                expected = reference["lm_head_input"].contiguous()
                request_id = 0x1872_1000 + case_number
                session.submit(request_id, embedding, case.tokens, common.HIDDEN,
                               dtype=DTYPE_F32)
                reports.append(_report_output(
                    session, case, expected, request_id,
                    scenario=f"tp{args.tp_degree}-golden",
                    timeout_ms=args.timeout_ms,
                    relative_tolerance=args.rel_rms_relative_tolerance,
                ))
            case = cases[0]
            reference = common.load_reference_artifact(
                case.reference_dir / case.artifact, expected_tokens=case.tokens
            )
            reports.extend(_run_tp_quota_pair(
                session, pipeline, bundles, deployment, case,
                reference["embedding"].contiguous(),
                reference["lm_head_input"].contiguous(), args,
            ))

    print("RESULT:", "PASS" if all(row["ok"] for row in reports) else "FAIL",
          flush=True)
    return all(row["ok"] for row in reports)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="saved 4/32/64-token HF references")
    parser.add_argument("--reference-1024-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--prompts-1024", type=Path, default=DEFAULT_PROMPTS_1024)
    parser.add_argument("--prompt-indices", default="0,1,2")
    parser.add_argument("--prompt-index-1024", default="0")
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--gpu2", type=int, default=2,
                        help="third logical device for TP4 or --runtime-sequence")
    parser.add_argument("--gpu3", type=int, default=3,
                        help="fourth logical device for TP4")
    parser.add_argument("--tp-degree", type=int, choices=(2, 4), default=2)
    parser.add_argument("--owner", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--runtime-sequence", action="store_true",
                        help="run G1.2 and single→TP2→single in one process")
    parser.add_argument("--reload-race", action="store_true",
                        help="F2/F3 regression: submit single, reload TP2 before "
                             "fetching, then fetch the single request")
    parser.add_argument("--reload-race-timeout-ms", type=int, default=30_000,
                        help="fetch timeout for the reload-race fetch (short; "
                             "pre-fix it times out on F3)")
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--rel-rms-relative-tolerance", type=float, default=0.01,
                        help="allowed relative drift from dev's recorded rel_rms")
    args = parser.parse_args(argv)
    if args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must name different logical devices")
    if args.runtime_sequence and len({args.gpu0, args.gpu1, args.gpu2}) != 3:
        parser.error("--runtime-sequence needs three distinct logical devices")
    if args.runtime_sequence and args.tp_degree != 2:
        parser.error("--runtime-sequence currently covers TP2 only")
    if args.reload_race and len({args.gpu0, args.gpu1, args.gpu2}) != 3:
        parser.error("--reload-race needs three distinct logical devices")
    if args.reload_race and args.tp_degree != 2:
        parser.error("--reload-race currently covers TP2 only")
    if args.tp_degree == 4 and len({args.gpu0, args.gpu1, args.gpu2, args.gpu3}) != 4:
        parser.error("TP4 needs four distinct logical devices")
    tp_group = 0b110 if (args.runtime_sequence or args.reload_race) else (1 << args.tp_degree) - 1
    if not (tp_group & (1 << args.owner)):
        parser.error("--owner must be a logical device in the selected TP group")
    if args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")
    if args.rel_rms_relative_tolerance < 0:
        parser.error("--rel-rms-relative-tolerance cannot be negative")
    return args


def main(argv=None):
    try:
        ok = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
