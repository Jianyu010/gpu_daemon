#!/usr/bin/env python3
"""Issue #187 TP2 inflight profile: attribute where a K-wave's time goes.

One process == one (token, K, deployment) configuration == one Session (the
runtime keeps per-process device statics such as g_recv_claimed, so a second
Session in the same process deadlocks -- see the K-scan doc). Each run:

  * loads the model, opens a Session sized for this config (quota/pool knobs),
  * warms up once,
  * for n repeats: resets the pipeline-trace ring and the core-profiler sidecar
    on every device, submits K requests, fetches all K, then reads the trace
    ring and core profile off both devices.

The instrumented library must be built with TAPID_TEST_CORE_PROFILE (and
TAPID_TEST_PIPELINE_TRACE): point --lib at build/libtapid_profile_py.so.

Deployment: --tp2 opens two GPUs in a TP group (tp_degree=2); without it the run
is the single-card control (one GPU, tp_degree=1) with the SAME quota/pool
sizing, so the single-card / TP comparison isolates the TP contribution.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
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
import qwen36_prefill_tapid as tapid_runner  # noqa: E402
import qwen36_tp2_benchmark as bench  # noqa: E402


TOKENS = (4, 32, 64, 1024, 10000)
PROFILE_MODES = {"off": 0, "aggregate": 1, "sampled": 2}

# Trace-event ids (mirror include/core/shared/buffer_types.cuh TraceEvent).
_EV = {
    0: "Issue", 1: "BudgetAdmit", 2: "BudgetShrink", 3: "BudgetRelease",
    4: "ReservedSetClaim", 5: "ReservedSetDrop", 6: "BoundaryLeave",
    7: "BoundaryArrive", 8: "Terminal", 9: "IssueFail", 10: "ParkPublish",
    11: "ReadyEmit", 12: "StampComplete", 13: "SbwDetect", 14: "StampStart",
    15: "FirstJobStart", 16: "LastJobEnd",
}
_KEEP = {"Issue", "IssueFail", "BudgetAdmit", "BoundaryLeave", "BoundaryArrive"}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True, cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return "unknown"


def _trace_rows(session, logical_id):
    from tapid.bench.abi import TRACE_EVENT_NAMES
    records = session.read_trace(logical_id, max_n=1 << 20)
    rows = []
    for r in records:
        event = TRACE_EVENT_NAMES.get(int(r.event), f"event_{int(r.event)}")
        row = {
            "event": event,
            "clock_ns": int(r.clock_ns),
            "batch_id": int(r.batch_id),
            "pc": int(r.pc),
            "pc_out": int(r.pc_out),
            "source_dblock": int(r.source_dblock),
            "sink_dblock": int(r.sink_dblock),
            "source_pool": int(r.source_pool),
            "sink_pool": int(r.sink_pool),
            "reserve_peak": int(r.reserve_peak),
            "free_before": int(r.free_before),
            "free_after": int(r.free_after),
            "node_kind": int(r.node_kind),
            "layer_idx": int(r.layer_idx),
            "src_device": int(r.src_device),
            "dst_device": int(r.dst_device),
            "round": int(r.round),
        }
        rows.append(row)
    counts = {}
    for row in rows:
        counts[row["event"]] = counts.get(row["event"], 0) + 1
    kept = [r for r in rows if r["event"] in _KEEP]
    return {
        "count": len(rows),
        "event_counts": counts,
        "records": kept,
    }


def _core_report(session, logical_id, abi, wall_seconds, tokens):
    from tapid.bench.core_profile import profile_to_dict
    snapshot = session.read_core_profile(logical_id)
    return profile_to_dict(
        snapshot, abi.registry(), wall_seconds=wall_seconds, tokens=tokens)


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32, CONFIG_FRONTIER_PRIORITY_POLICY
    from tapid.bench.session import Deployment, Session

    if args.tokens not in TOKENS:
        raise ValueError(f"--tokens must be one of {TOKENS}")

    cases = bench.load_cases(args)
    case = next(c for c in cases if c["tokens"] == args.tokens)

    abi = Abi(args.lib)
    # Issue #187 follow-up: allow a production lib (no core-profile / trace
    # sidecar) so the SAME harness measures production tok/s (A/B/C policy knob)
    # and the profile build's trace metrics. With the production lib the
    # core_profile / trace payloads are emitted empty.
    have_profile = abi.core_profile_size > 0

    n_gpus = 2 if args.tp2 else 1
    gpu_ids = [args.gpu0, args.gpu1] if args.tp2 else [args.gpu0]
    if args.tp2:
        weights_deployment = bench.make_tp2_benchmark_deployment(
            Deployment, args.owner, args.quota, args.flags)
    else:
        weights_deployment = Deployment(tp_degree=1, inflight_quota=args.quota)

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid_runner.required_shards(index["weight_map"])
    raw = tapid_runner._load_raw(checkpoint, shards)
    bundles = tapid_runner.build_deployment_weights(raw, abi, weights_deployment)
    del raw

    pipeline = common.production_pipeline(abi, include_final_norm=True)
    work_slabs = args.work_slabs if args.work_slabs is not None else bench.quota_work_slabs(args.quota)
    recv_depth = args.recv_depth if args.recv_depth is not None else bench.quota_recv_ring_depth(args.quota)

    result = {
        "schema": "tapid.qwen36.tp2.inflight_profile.v1",
        "worktree_commit": _git_commit(),
        "config": {
            "tokens": args.tokens,
            "K": args.K,
            "tp2": args.tp2,
            "gpu_ids": gpu_ids,
            "owner": args.owner,
            "inflight_quota": args.quota,
            "flags": args.flags,
            "work_slabs": work_slabs,
            "recv_ring_depth": recv_depth,
            "frontier_priority_policy": args.policy,
            "warmups": args.warmups,
            "repeats": args.repeats,
        },
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": bench._sha256(index_path),
        "hardware": {"gpus": [torch.cuda.get_device_name(g) for g in gpu_ids],
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "runtime": {
            "weight_storage_dtype": "bfloat16",
            "activation_dtype": "float32",
            "tp_degree": 2 if args.tp2 else 1,
            "verify_replicas": bool(args.flags & 1),
        },
        "waves": [],
        "completed": False,
    }

    with Session(gpu_ids, synthetic_experts=False, abi=abi,
                 work_slabs=work_slabs, recv_ring_depth=recv_depth) as session:
        session.launch()
        # Issue #187 follow-up: select the frontier-priority policy on every
        # device before any fabric enters its JobIssuer. 0 (A) = unchanged.
        session.set_config_verified(
            CONFIG_FRONTIER_PRIORITY_POLICY, args.policy)
        load_ms = args.timeout_ms
        session.load_model(
            pipeline, lambda _dep: bundles, weights_deployment,
            timeout_ms=load_ms)
        result["gpu_memory"] = {
            str(g): {k: v for k, v in mem.items()}
            for g, mem in bench.snapshot_gpu_memory(gpu_ids).items()
        }

        # Warm up (advances ring credit / backoff state to steady state).
        for w in range(args.warmups):
            wid = 0x1000_0000 + w
            session.submit(wid, case["embedding"], args.tokens, common.HIDDEN,
                           dtype=DTYPE_F32)
            session.fetch(wid, args.tokens * common.HIDDEN, timeout_ms=args.timeout_ms)

        next_id = 0x1873_0000
        for rep in range(args.repeats):
            if have_profile:
                for logical in range(n_gpus):
                    session.reset_trace(logical)
                    session.reset_core_profile(PROFILE_MODES["aggregate"], logical)

            ids = [next_id + i for i in range(args.K)]
            next_id += args.K
            submit_times = []
            wall_started = time.monotonic()
            for i, rid in enumerate(ids):
                submit_times.append(time.monotonic())
                session.submit(rid, case["embedding"], args.tokens,
                               common.HIDDEN, dtype=DTYPE_F32)
            latencies = []
            checks = []
            wall_ended = None
            for i, rid in enumerate(ids):
                values, rows, cols = session.fetch(
                    rid, args.tokens * common.HIDDEN, timeout_ms=args.timeout_ms)
                wall_ended = time.monotonic()
                latencies.append(wall_ended - submit_times[i])
                checks.append(bench.check_output(values, rows, cols, case, args))
            del values
            wall = wall_ended - wall_started
            wave = {
                "repeat": rep,
                "loadavg": _loadavg(),
                "wall_seconds": wall,
                "prefill_input_tokens_per_second": args.K * args.tokens / wall,
                "latency": {
                    "raw_seconds": latencies,
                    "mean": statistics.fmean(latencies),
                    "median": statistics.median(latencies),
                    "min": min(latencies),
                    "max": max(latencies),
                },
                "correctness": checks,
                "core_profile": ([dict(_core_report(
                    session, logical, abi, wall, args.tokens))
                    for logical in range(n_gpus)] if have_profile else []),
                "trace": ([dict(_trace_rows(session, logical))
                          for logical in range(n_gpus)] if have_profile else []),
            }
            result["waves"].append(wave)
            print(f"[{'tp2' if args.tp2 else 'single'} "
                  f"tokens={args.tokens} K={args.K} rep={rep}] "
                  f"{args.K * args.tokens / wall:.2f} tok/s, wall={wall:.4f}s "
                  f"p50={statistics.median(latencies):.4f}s", flush=True)

    result["completed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"RESULT: wrote {args.output}", flush=True)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    p.add_argument("--prompts-dir", type=Path,
                   default=Path("/data/ljy/issue136-waitlist-scan-bench"))
    p.add_argument("--reference-10000-dir", type=Path,
                   default=Path("/data/ljy/baseline-benchmarks/2026-09-20-0f5f1d5-production/reference-10000"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--K", type=int, required=True,
                   help="requests in one wave")
    p.add_argument("--tp2", action="store_true", dest="tp2",
                   help="two-GPU tensor parallel (default: single-card control)")
    p.add_argument("--gpu0", type=int, default=0)
    p.add_argument("--gpu1", type=int, default=1)
    p.add_argument("--owner", type=int, choices=(0, 1), default=1)
    p.add_argument("--flags", type=int, default=1,
                   help="plan deployment flags (bit 0 = PLAN_VERIFY_REPLICAS; "
                        "default 1 = replica verification on)")
    p.add_argument("--quota", type=int, default=None,
                   help="inflight_quota (default: K)")
    p.add_argument("--work-slabs", type=int, default=None,
                   help="launch-time work slabs (default: quota*4+2)")
    p.add_argument("--recv-depth", type=int, default=None,
                   help="launch-time recv ring depth (default: 2*quota)")
    p.add_argument("--policy", type=int, choices=(0, 1, 2), default=0,
                   help="frontier-priority policy: 0=A (default), 1=B, 2=C")
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout-ms", type=int, default=3_600_000)
    p.add_argument("--lib", type=Path,
                   help="libtapid_profile_py.so (profile build)")
    p.add_argument("--rel-rms-relative-tolerance", type=float,
                   default=bench.TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE)
    args = p.parse_args(argv)
    if args.quota is None:
        args.quota = args.K
    if args.tp2 and args.gpu0 == args.gpu1:
        p.error("--gpu0 and --gpu1 must differ for --tp2")
    if args.quota < 1:
        p.error("--quota must be positive")
    if args.K < 1:
        p.error("--K must be positive")
    return args


def main(argv=None):
    try:
        result = run(parse_args(argv))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    ok = all(all(c["ok"] for c in w["correctness"]) for w in result["waves"])
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())