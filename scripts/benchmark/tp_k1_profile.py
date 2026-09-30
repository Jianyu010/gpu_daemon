#!/usr/bin/env python3
"""Issue #187 follow-up (tpsb-k1): tensor parallelism at SMALL batch (decode-like).

TAPAID decode = one request whose rows are the batched sequences, with K=1 busy
request. This harness measmes that regime: one request submitted, fetched, then
repeated, at token counts T in {1, 4, 16, 64} and deployments
tp_degree in {1 (single card), 2 (TP2), 4 (TP4)}. One process == one
(tokens, tp_degree) config == one Session (device statics make a second session
deadlock).

Reference/correctness policy:
  * T=4 and T=64 have saved dev goldens -> compare against the recorded dev
    rel_rms with the existing TP2 gate (1% relative drift), as in
    qwen36_tp2_benchmark.
  * T=1 and T=16 have no golden. The first single-card run of this build SAVES
    its output as the reference (--reference-dir); later TP runs load that
    reference and must match it within 1% rel_rms (rel_rms(TP, single) <= 0.01).

Each repeat resets the pipeline-trace ring and the core-profiler sidecar on every
device, submits ONE request, fetches it, then reads trace + core profile off all
devices. Both device ranks' traces keep every event (Issue, StampStart,
StampComplete, FirstJobStart, LastJobEnd, BoundaryLeave, BoundaryArrive, ...) so
the critical-path decomposition can reconstruct per-step spans on one rank's
%globaltimer clock.

The instrumented library must be built with TAPID_TEST_CORE_PROFILE AND
TAPID_TEST_PIPELINE_TRACE (tapid-profile-pyshim -> build/libtapid_profile_py.so)
for the full trace; the production build (tapid-pyshim) still works for the
latency table but cannot emit FirstJobStart/LastJobEnd.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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

TOKENS = (1, 4, 16, 64)
PROFILE_MODES = {"off": 0, "aggregate": 1, "sampled": 2}

# 64 / 65 / 66 from include/core/shared/parallel_strategies.cuh.
CORE_TP_BCAST = 64
CORE_TP_SUM = 65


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trace_rows(session, logical_id):
    records = session.read_trace(logical_id, max_n=1 << 20)
    rows = []
    for r in records:
        rows.append({
            "event": int(r.event),
            "clock_ns": int(r.clock_ns),
            "batch_id": int(r.batch_id),
            "pc": int(r.pc),
            "pc_out": int(r.pc_out),
            "source_dblock": int(r.source_dblock),
            "sink_dblock": int(r.sink_dblock),
            "source_pool": int(r.source_pool),
            "sink_pool": int(r.sink_pool),
            "node_kind": int(r.node_kind),
            "layer_idx": int(r.layer_idx),
            "src_device": int(r.src_device),
            "dst_device": int(r.dst_device),
            "round": int(r.round),
        })
    rows.sort(key=lambda row: row["clock_ns"])
    counts = {}
    for row in rows:
        counts[row["event"]] = counts.get(row["event"], 0) + 1
    return {"count": len(rows), "event_counts": counts, "records": rows}


def _core_report(session, logical_id, abi, wall_seconds, tokens):
    from tapid.bench.core_profile import profile_to_dict
    snapshot = session.read_core_profile(logical_id)
    return profile_to_dict(
        snapshot, abi.registry(), wall_seconds=wall_seconds, tokens=tokens)


def _weight_bytes_by_node_kind(bundles, deployment):
    """Per-rank network weight bytes grouped by compute node type.

    Roles -> node mapping follows the model assembly:
      Mlp{...} -> qwen27b_mlp, Attn{...}/NormScale -> qwen27b_fa,
      Gdn{...} -> qwen27b_gdn, the extra (63, GdnNormScale) -> qwen27b_final_norm.
    Only the sharded bytes THIS deployment assigns to each rank are counted.
    """
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import QWEN27B_WEIGHT_ROLES

    mlp_roles = {
        "MlpNormScale", "MlpGate", "MlpUp", "MlpDown",
    }
    fa_roles = {
        "NormScale", "AttnQ", "AttnK", "AttnV", "AttnO",
        "AttnQNorm", "AttnKNorm",
    }
    gdn_roles = {
        "GdnNormScale", "GdnInputQkvz", "GdnInputBa", "GdnConv",
        "GdnALog", "GdnDtBias", "GdnGateNorm", "GdnOut",
    }

    role_id_to_name = {int(rid): name for name, rid in QWEN27B_WEIGHT_ROLES.items()}

    if isinstance(bundles, dict):
        bundles = bundles
    else:
        bundles = {0: bundles}

    out = {}
    for logical_id, weights in bundles.items():
        per_node = {"qwen27b_mlp": 0, "qwen27b_fa": 0,
                    "qwen27b_gdn": 0, "qwen27b_final_norm": 0}
        total = 0
        for w in weights:
            byte_count = int(w.data.numel()) * int(w.data.element_size())
            total += byte_count
            role_name = role_id_to_name.get(int(w.role), str(int(w.role)))
            if role_name in mlp_roles:
                per_node["qwen27b_mlp"] += byte_count
            elif role_name in fa_roles:
                per_node["qwen27b_fa"] += byte_count
            elif role_name == "GdnNormScale" and int(w.layer_idx) == 63:
                per_node["qwen27b_final_norm"] += byte_count
            elif role_name in gdn_roles:
                per_node["qwen27b_gdn"] += byte_count
            else:
                per_node.setdefault("other", 0)
                per_node["other"] += byte_count
        out[str(logical_id)] = {"per_node": per_node, "total_bytes": total}
    return out


def _synthesize_case(base_case, tokens):
    """Truncate the 32-token case's saved embedding to `tokens` rows."""
    import torch

    embedding = base_case["embedding"][:tokens].contiguous()
    return dict(base_case, tokens=tokens, embedding=embedding)


def _load_single_ref(reference_dir, tokens):
    import torch
    from safetensors import safe_open

    path = Path(reference_dir) / f"ref-tokens-{tokens}.safetensors"
    if not path.is_file():
        raise FileNotFoundError(
            f"single-card reference {path} missing; run the single-card T={tokens} "
            f"config first (it saves the reference)")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if meta.get("schema") != common.TAPID_ARTIFACT_SCHEMA:
            raise ValueError(f"reference schema {meta.get('schema')!r} != output schema")
        ref = handle.get_tensor("output")
    if tuple(ref.shape) != (tokens, common.HIDDEN):
        raise ValueError(f"reference shape {tuple(ref.shape)} != ({tokens}, {common.HIDDEN})")
    return ref


def _save_single_ref(reference_dir, tokens, output):
    reference_dir = Path(reference_dir)
    reference_dir.mkdir(parents=True, exist_ok=True)
    common.save_tensor_artifact(
        reference_dir / f"ref-tokens-{tokens}.safetensors", {"output": output},
        schema=common.TAPID_ARTIFACT_SCHEMA)


def _check_k1(output, case, args, reference_tensor):
    """Correctness for the synthesized token counts (T=1,16) or the goldens."""
    import torch

    expected = reference_tensor
    metrics = common.matrix_metrics(output, expected)
    if case["tokens"] in (4, 64):
        baseline = __import__(
            "prefill_core_profile", fromlist=["EXPECTED_REL_RMS"]).EXPECTED_REL_RMS[case["tokens"]]
        delta = abs((float(metrics["rel_rms"]) - baseline) / baseline)
        ok = bool(torch.isfinite(output).all()) and delta <= args.rel_rms_relative_tolerance
        report = {**metrics, "expected_dev_rel_rms": baseline,
                  "rel_rms_relative_delta": delta,
                  "relative_tolerance": args.rel_rms_relative_tolerance, "ok": ok}
    else:
        rel_rms = float(metrics["rel_rms"])
        ok = bool(torch.isfinite(output).all()) and rel_rms <= args.rel_rms_relative_tolerance
        report = {**metrics, "rel_rms_vs_single_card": rel_rms,
                  "relative_tolerance": args.rel_rms_relative_tolerance, "ok": ok}
    return report


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Deployment, Session

    if args.tokens not in TOKENS:
        raise ValueError(f"--tokens must be one of {TOKENS}")
    if args.tp_degree not in (1, 2, 4):
        raise ValueError("--tp-degree must be 1, 2 or 4")

    cases = bench.load_cases(args)
    by_tokens = {c["tokens"]: c for c in cases}
    base32 = by_tokens[32]
    if args.tokens in (4, 64):
        case = dict(by_tokens[args.tokens])
    else:
        case = _synthesize_case(base32, args.tokens)

    abi = Abi(args.lib)
    has_core_profile = abi.core_profile_size > 0
    node_kind_names = {id_: name for plane, id_, name in abi.registry() if plane == "Sop"}

    tp_degree = args.tp_degree
    gpu_ids = [args.gpu0, args.gpu1, args.gpu2, args.gpu3][:tp_degree]
    if len(set(gpu_ids)) != tp_degree:
        raise SystemExit("gpu ids must be distinct for the requested tp-degree")

    if tp_degree == 1:
        weights_deployment = Deployment(tp_degree=1, inflight_quota=args.quota)
    else:
        weights_deployment = Deployment(
            tp_degree=tp_degree, tp_group=(1 << tp_degree) - 1,
            residual_owner=args.owner, flags=1, inflight_quota=args.quota)

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid_runner.required_shards(index["weight_map"])
    raw = tapid_runner._load_raw(checkpoint, shards)
    bundles = tapid_runner.build_deployment_weights(raw, abi, weights_deployment)
    weight_bytes_by_node = _weight_bytes_by_node_kind(bundles, weights_deployment)
    del raw

    pipeline = common.production_pipeline(abi, include_final_norm=True,
                                          merged=args.merged)
    work_slabs = args.work_slabs if args.work_slabs is not None else bench.quota_work_slabs(args.quota)
    recv_depth = args.recv_depth if args.recv_depth is not None else bench.quota_recv_ring_depth(args.quota)

    # Resolve the correctness reference for T=1/16.
    if args.tokens in (1, 16):
        if tp_degree == 1:
            reference_tensor = None  # this run IS the reference generator
        else:
            reference_tensor = _load_single_ref(args.reference_dir, args.tokens)
    else:
        reference_tensor = case["expected"]

    result = {
        "schema": "tapid.qwen36.tp_k1.profile.v1",
        "worktree_commit": _git_commit(),
        "config": {
            "tokens": args.tokens, "tp_degree": tp_degree, "gpu_ids": gpu_ids,
            "owner": args.owner, "inflight_quota": args.quota,
            "work_slabs": work_slabs, "recv_ring_depth": recv_depth,
            "warmups": args.warmups, "repeats": args.repeats,
            "lib": str(args.lib), "has_core_profile": has_core_profile,
        },
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": bench._sha256(index_path),
        "hardware": {"gpus": [torch.cuda.get_device_name(g) for g in gpu_ids],
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "runtime": {
            "weight_storage_dtype": "bfloat16",
            "activation_dtype": "float32",
            "tp_degree": tp_degree,
            "tp_group": weights_deployment.tp_group,
            "residual_owner": weights_deployment.residual_owner,
            "verify_replicas": True,
        },
        "reference": {
            "tokens": args.tokens,
            "policy": ("golden-dev-rel-rms" if args.tokens in (4, 64)
                       else "single-card-output"),
            "reference_dir": str(args.reference_dir),
        },
        "weight_bytes_by_node_kind": weight_bytes_by_node,
        "node_kind_names": {str(k): v for k, v in node_kind_names.items()},
        "waves": [],
        "completed": False,
    }

    with Session(gpu_ids, synthetic_experts=False, abi=abi,
                 work_slabs=work_slabs, recv_ring_depth=recv_depth) as session:
        session.launch()
        load_ms = args.timeout_ms
        session.load_model(
            pipeline, lambda _dep: bundles, weights_deployment,
            timeout_ms=load_ms)
        result["gpu_memory"] = {
            str(g): {k: v for k, v in mem.items()}
            for g, mem in bench.snapshot_gpu_memory(gpu_ids).items()
        }

        # Serial K=1 warmup.
        for w in range(args.warmups):
            wid = 0x1000_0000 + w
            session.submit(wid, case["embedding"], args.tokens, common.HIDDEN,
                           dtype=DTYPE_F32)
            session.fetch(wid, args.tokens * common.HIDDEN, timeout_ms=args.timeout_ms)

        next_id = 0x1873_0000
        for rep in range(args.repeats):
            for logical in range(tp_degree):
                session.reset_trace(logical)
                if has_core_profile:
                    session.reset_core_profile(PROFILE_MODES["aggregate"], logical)

            rid = next_id
            next_id += 1
            started = time.monotonic()
            session.submit(rid, case["embedding"], args.tokens, common.HIDDEN,
                           dtype=DTYPE_F32)
            values, rows, cols = session.fetch(
                rid, args.tokens * common.HIDDEN, timeout_ms=args.timeout_ms)
            latency = time.monotonic() - started
            output = torch.tensor(values, dtype=torch.float32).reshape(
                rows, cols).contiguous()

            if args.tokens in (1, 16) and tp_degree == 1:
                ref_tensor_for_check = output
                _save_single_ref(args.reference_dir, args.tokens, output)
            else:
                ref_tensor_for_check = reference_tensor
            check = _check_k1(output, case, args, ref_tensor_for_check)
            del values

            wave = {
                "repeat": rep,
                "loadavg": _loadavg(),
                "latency_seconds": latency,
                "correctness": check,
                "core_profile": ([dict(_core_report(
                    session, logical, abi, latency, args.tokens))
                    for logical in range(tp_degree)]
                    if has_core_profile else []),
                "trace": [dict(_trace_rows(session, logical))
                          for logical in range(tp_degree)],
            }
            result["waves"].append(wave)
            print(f"[tp{tp_degree} tokens={args.tokens} rep={rep}] "
                  f"lat={latency:.6f}s ok={check['ok']}", flush=True)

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
    p.add_argument("--reference-dir", type=Path, default=Path("/data/ljy/tpsb-k1/reference"),
                   help="dir for saving/loading the single-card T=1/16 references")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True, choices=TOKENS)
    p.add_argument("--tp-degree", type=int, default=1, choices=(1, 2, 4))
    p.add_argument("--gpu0", type=int, default=0)
    p.add_argument("--gpu1", type=int, default=1)
    p.add_argument("--gpu2", type=int, default=2)
    p.add_argument("--gpu3", type=int, default=3)
    p.add_argument("--owner", type=int, choices=(0, 1, 2, 3), default=1)
    p.add_argument("--quota", type=int, default=1)
    p.add_argument("--work-slabs", type=int, default=None,
                   help="launch-time work slabs (default: quota*4+2 -> 6 at K=1)")
    p.add_argument("--recv-depth", type=int, default=None,
                   help="launch-time recv ring depth (default: 2*quota -> 2 at K=1)")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--timeout-ms", type=int, default=3_600_000)
    p.add_argument("--lib", type=Path,
                   help="libtapid_profile_py.so (profile) or libtapid_py.so (production)")
    p.add_argument("--merged", action="store_true",
                   help="use the merged GDN+MLP / FA+MLP SOP program (needs a "
                        "TAPID_MAX_STAGES_PER_NODE>=10 build)")
    p.add_argument("--rel-rms-relative-tolerance", type=float,
                   default=bench.TP_GOLDEN_REL_RMS_RELATIVE_TOLERANCE)
    args = p.parse_args(argv)
    if args.quota < 1:
        p.error("--quota must be positive")
    if args.tp_degree == 1 and args.owner not in (0, 1, 2, 3):
        p.error("--owner must be a valid logical device index")
    return args


def main(argv=None):
    try:
        result = run(parse_args(argv))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    ok = all(w["correctness"]["ok"] for w in result["waves"])
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())