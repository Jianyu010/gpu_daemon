#!/usr/bin/env python3
"""Real BF16 one-layer n -> n+1/n+2 warm provider benchmark.

All ranks are started before the request. Only baseline ranks initially own
routed experts. Binding drains admission; results are for quiescent replication,
not asynchronous in-flight migration. A detected top-k expert is copied through
the real CUDA binding API, then every added rank must execute that expert.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
import torch
from safetensors import safe_open
from tapid.bench.abi import Abi, DTYPE_F32, MAX_DEVICES, N_ROWS_BUFFER
from tapid.bench.core_profile import CoreProfileLayout, profile_to_dict
from tapid.bench.expert_migration import replicate_expert, reserve_migration_slot
from tapid.bench.moe_acceptance import (WARM_BUDGET_METRICS, atomic_json,
    expert_compute_evidence, expert_job_count, recorded_run, run_provenance,
    write_run_report)
from tapid.bench.moe_balance import Demand, Helper, HotReplicaPolicy
from tapid.bench.moe_clock import ClockProbe
from tapid.bench.moe_metrics import Timeline, analyse, imbalance, worker_body_occupancy
from tapid.bench.pipeline import Node, Pipeline
from tapid.bench.session import Deployment, LoadedModel, Session
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_1 as g21
import qwen35_122b_g2_multi as multi

REQUESTS = itertools.count(0x74000000)


def load_layer(checkpoint, layer=0):
    weight_map = json.loads((checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    by_shard = {}
    for name in loader.tensor_names(layer).values():
        by_shard.setdefault(weight_map[name], []).append(name)
    raw = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as handle:
            raw.update((name, handle.get_tensor(name)) for name in names)
    return raw


def layer_pipeline(abi, layer=0, *, router_only=False):
    mixer = "qwen35_122b_fa_mixer" if layer % 4 == 3 else "qwen35_122b_gdn_mixer"
    nodes = [Node(mixer, layer), Node("qwen35_122b_router_topk", layer,
        marks=0 if router_only else loader.EP_DISPATCH_MARK)]
    if not router_only:
        nodes.append(Node("qwen35_122b_moe_expert", layer, marks=loader.EP_RETURN_MARK))
    return Pipeline(nodes, abi)


def submit_fetch(session, hidden, cols=loader.HIDDEN, timeout_ms=120000):
    request = next(REQUESTS)
    session.submit(request, hidden, len(hidden), loader.HIDDEN, dtype=DTYPE_F32)
    values, rows, width = session.fetch(request, len(hidden)*cols, timeout_ms=timeout_ms)
    if (rows, width) != (len(hidden), cols):
        raise ValueError(f"unexpected terminal shape: {(rows,width)}")
    return torch.tensor(values, dtype=torch.float32).reshape(rows, width)


def compare(actual, golden):
    close = torch.isclose(actual, golden, atol=.01, rtol=.01)
    return dict(g21.error_metrics(actual, golden), finite=bool(torch.isfinite(actual).all()),
                mismatched_elements=int((~close).sum()), passed=bool(close.all()),
                sha256=multi.bitwise_sha256(actual))


def capture(session, hidden, gpu_ids, *, timeout_ms=120000, timeline=None,
            operation_id=None, fields=None):
    fields = fields or {}
    if timeline is not None:
        timeline.mark(operation_id, "capture_prepare_begin", **fields)
    explicit_window = session.supports_core_profile_window
    for rank in range(len(gpu_ids)):
        session.reset_core_profile(3 if explicit_window else 1, rank)
        session.reset_trace(rank)
    if timeline is not None:
        timeline.mark(operation_id, "capture_prepare_end", **fields)
        timeline.mark(operation_id, "request_submit_begin", **fields)
    start = time.perf_counter()
    output = submit_fetch(session, hidden, timeout_ms=timeout_ms)
    wall = time.perf_counter()-start
    if explicit_window:
        for rank in range(len(gpu_ids)):
            session.finish_core_profile_window(rank)
    profiles = [profile_to_dict(session.read_core_profile(rank), session.registry(),
                    wall_seconds=wall, tokens=len(hidden)) for rank in range(len(gpu_ids))]
    traces = [[{name: int(getattr(record, name)) for name, _ in record._fields_
                if not name.startswith("_")} for record in session.read_trace(rank, 16384)]
              for rank in range(len(gpu_ids))]
    return output, profiles, traces, wall


def expert_ops(profile):
    return {name: op for name, op in profile["worker"]["ops"].items()
            if "moe_gate_up" in name or "moe_down" in name}


def compute_start(profile):
    return expert_compute_evidence(profile)["first_start_ns"]


def load_summary(profiles, workers):
    expert_loads = [sum(op["body_total_ns_estimate"] for op in expert_ops(p).values())
                   for p in profiles]
    return dict(worker_body_occupancy(profiles, workers),
                expert_worker_body_ns=expert_loads, imbalance=imbalance(expert_loads))


def run(args):
    report = dict(schema="tapid.qwen35_122b.warm_scale.v2", mode="warm",
                  baseline_ranks=args.baseline_ranks, delta=args.delta,
                  tokens=args.tokens, retraction_checked=True)
    with recorded_run(args.output_dir, report, repeats=args.repeats,
                      budget_ms=args.budget_ms, min_samples=args.min_samples,
                      required_metrics=WARM_BUDGET_METRICS) as timeline:
        _run(args, report, timeline)
    return report


def _run(args, report, timeline):
    provenance = run_provenance(ROOT, args.lib, args.clock_lib,
        {name: str(value) if isinstance(value, Path) else value
         for name, value in vars(args).items()})
    atomic_json(args.output_dir / "provenance.json", provenance)
    if args.require_build_provenance and not provenance["build_source_verified"]:
        raise ValueError("library build manifest is missing or does not match current build sources")
    report["build_source_verified"] = provenance["build_source_verified"]
    torch.set_num_threads(4)
    n = args.baseline_ranks
    total = n+args.delta
    if len(args.gpus) != total or len(set(args.gpus)) != total or not 1 <= n <= 7:
        raise ValueError("distinct GPUs must match baseline_ranks + delta")
    abi = Abi(args.lib)
    if total > abi[MAX_DEVICES] or args.tokens*(loader.TOPK+2) > abi[N_ROWS_BUFFER]:
        raise ValueError("GPU count or combine rows exceed compiled capacity")
    manifest = json.loads((args.reference_dir/"manifest.json").read_text())
    entry = manifest["artifacts"][str(args.tokens)]
    reference_path = args.reference_dir/entry["file"]
    if multi._sha256(reference_path) != entry["sha256"]:
        raise ValueError("reference artifact checksum mismatch")
    with safe_open(str(reference_path), framework="pt", device="cpu") as ref:
        embed = ref.get_tensor("embed_out")
        golden = ref.get_tensor("layer.0.residual_out")
    report["stage"] = "load_weights_and_preallocate"
    raw = load_layer(args.checkpoint)
    dense = loader.build_dense_weights(raw, layers=[0], include_final=False)
    model = LoadedModel(dense={rank: dense for rank in range(total)}, experts={
        rank: loader.build_expert_bindings(raw, device=f"cuda:{args.gpus[rank]}",
                expert_ids=[e for e in range(loader.NUM_EXPERTS) if e % n == rank],
                layers=[0], include_shared=True) if rank < n else []
        for rank in range(total)})
    del raw
    template = next(binding for binding in model.experts[0] if binding.expert_id < loader.NUM_EXPERTS)
    migration_slots = {helper: reserve_migration_slot(template,args.gpus[helper]) for helper in range(n,total)}
    pipe, detector = layer_pipeline(abi), layer_pipeline(abi, router_only=True)
    deployment = Deployment(ep_group=(1<<total)-1, mixer_group=1, inflight_quota=1)
    detector_deployment = Deployment(ep_group=1, mixer_group=1, inflight_quota=1)
    probe = ClockProbe(args.clock_lib)
    # Load/probe this independent kernel before the persistent launch. Lazy
    # module initialization can otherwise synchronize an already resident GPU.
    startup_clocks = [probe.calibrate(gpu) for gpu in args.gpus]
    report.update(
        semantics="prestarted ranks, quiescent bind/drain, first added-rank expert computation",
        baseline_ranks=n, delta=args.delta, physical_pool_size=total, tokens=args.tokens,
        source_git=multi._git_sha(), library_sha256=multi._sha256(args.lib),
        checkpoint_revision=manifest.get("checkpoint_revision"),
        reference_manifest_sha256=multi._sha256(args.reference_dir/"manifest.json"),
        torch=torch.__version__, python=platform.python_version(), cuda=torch.version.cuda,
        gpu_names=[torch.cuda.get_device_name(gpu) for gpu in args.gpus])
    report.update(work_slabs=args.work_slabs, recv_ring_depth=args.recv_ring_depth,
                  startup_clocks=startup_clocks)
    report["helper_memory_semantics"] = "one unbound preallocated/warmed migration slot per helper; cleared and drained before overwrite"
    with Session(args.gpus, synthetic_experts=False, abi=abi, work_slabs=args.work_slabs,
                 recv_ring_depth=args.recv_ring_depth) as session:
        report["stage"] = "bind_and_install"
        print("binding layer and installing program",flush=True)
        session.load_model(pipe, lambda _: model, deployment, timeout_ms=args.timeout_ms)
        workers = CoreProfileLayout.from_abi(abi).n_workers
        for repeat in range(args.repeats):
            report.update(repeat=repeat, stage="baseline")
            for rank in range(n,total):
                session.clear_expert_weights(rank, timeout_ms=args.timeout_ms)
            session.load_program(pipe.payload(), deployment, timeout_ms=args.timeout_ms)
            print(f"repeat={repeat} capturing baseline",flush=True)
            baseline, before_profile, before_trace, before_wall = capture(
                session, embed, args.gpus, timeout_ms=args.timeout_ms)
            if any(expert_job_count(before_profile[rank]) for rank in range(n, total)):
                raise RuntimeError("unbound helper executed expert jobs before replication")
            # Calibration is outside the measured hotspot interval; probe leaves
            # persistent kernels running and reports conservative timestamp bounds.
            clocks_before = [probe.calibrate(gpu) for gpu in args.gpus]
            print(f"repeat={repeat} clocks calibrated; probing router",flush=True)
            op = f"warm-{repeat}"
            fields = dict(mode="warm", baseline_ranks=n, delta=args.delta, tokens=args.tokens)
            report["stage"] = "hotspot_detection"
            timeline.mark(op,"hotspot_injected", stimulus="same deterministic token workload; observed top-k frequency",**fields)
            session.load_program(detector.payload(),detector_deployment,timeout_ms=args.timeout_ms)
            carrier = submit_fetch(session,embed,2*loader.HIDDEN+30,args.timeout_ms)
            ids = carrier[:,2*loader.HIDDEN::3].contiguous().view(torch.int32)[:,:loader.TOPK]
            counts = torch.bincount(ids.flatten().long(),minlength=loader.NUM_EXPERTS)
            expert = int(counts.argmax())
            timeline.mark(op,"hotspot_detected",layer=0,expert=expert,
                          selected_tokens=int(counts[expert]),detector="completed router-only request",**fields)
            timeline.mark(op,"scale_requested",**fields)
            source_rank = expert % n
            source = next(b for b in model.experts[source_rank] if b.expert_id == expert)
            timeline.mark(op,"scheduling_decision",layer=0,expert=expert,source_rank=source_rank,
                          policy="explicit scale-request functional benchmark",**fields)
            report["stage"] = "restore_program_and_replicate"
            timeline.mark(op,"program_restore_begin",**fields)
            session.load_program(pipe.payload(),deployment,timeout_ms=args.timeout_ms)
            timeline.mark(op,"program_restore_end",**fields)
            migrations = []
            for helper in range(n,total):
                _, info = replicate_expert(session,source,helper,[],timeline,
                    f"{op}-weight-{helper}",timeout_ms=args.timeout_ms,slot=migration_slots[helper])
                migrations.append(info)
            timeline.mark(op,"all_added_ranks_ready",**fields)
            report["stage"] = "helper_compute"
            after, after_profile, after_trace, after_wall = capture(session,embed,args.gpus,
                timeout_ms=args.timeout_ms,timeline=timeline,operation_id=op,fields=fields)
            clocks_after = [probe.calibrate(gpu) for gpu in args.gpus]
            helper_compute = [dict(rank=helper, bound_experts=[[0, expert]],
                **expert_compute_evidence(after_profile[helper])) for helper in range(n,total)]
            atomic_json(args.output_dir/f"postcopy-{repeat}.json", dict(
                baseline=compare(baseline,golden),expanded=compare(after,golden),
                profiles=after_profile,traces=after_trace,hot_expert=expert,
                router_counts=counts.tolist(),migrations=migrations,helper_compute=helper_compute))
            added = []
            for helper in range(n,total):
                start = compute_start(after_profile[helper])
                if start is None:
                    raise RuntimeError(f"added rank {helper} did not execute a routed expert")
                low, high = probe.map_event(start,clocks_before[helper],clocks_after[helper])
                added.append((low,high))
                token_op = f"{op}-token-{helper}"
                send_ops = [p for name,p in after_profile[0]["worker"]["ops"].items()
                            if "dispatch_scatter" in name and p["first_start_ns"]]
                arrivals = [r["clock_ns"] for r in after_trace[helper]
                            if r["event"] == 0 and r["node_kind"] == session.node_kind("qwen35_122b_moe_expert")
                            and r["layer_idx"] == 0]
                if send_ops:
                    a,b=probe.map_event(min(p["first_start_ns"] for p in send_ops),clocks_before[0],clocks_after[0])
                    timeline.mark(token_op,"token_send_begin",t_ns=b,t_lower_ns=a,**fields)
                if arrivals:
                    a,b=probe.map_event(min(arrivals),clocks_before[helper],clocks_after[helper])
                    timeline.mark(token_op,"token_arrive",t_ns=b,t_lower_ns=a,
                        endpoint="receiver issuer observes expert input; includes transport/publication/observation",**fields)
                timeline.mark(token_op,"expert_compute_begin",t_ns=high,t_lower_ns=low,**fields)
            timeline.mark(op,"first_helper_compute_begin",t_ns=min(b for a,b in added),
                          t_lower_ns=min(a for a,b in added),**fields)
            timeline.mark(op,"all_added_ranks_compute_begin",t_ns=max(b for a,b in added),
                          t_lower_ns=max(a for a,b in added),**fields)
            report["stage"] = "retract_and_verify"
            timeline.mark(op,"replica_retract_begin",**fields)
            for helper in range(n,total):
                session.clear_expert_weights(helper,timeout_ms=args.timeout_ms)
            timeline.mark(op,"replica_retract_end",**fields)
            restored, restored_profile, _, _ = capture(session,embed,args.gpus,
                                                       timeout_ms=args.timeout_ms)
            retraction = dict(output=compare(restored,golden),
                bitwise_identity=multi.bitwise_sha256(restored)==multi.bitwise_sha256(baseline),
                helpers_idle=all(expert_job_count(restored_profile[h])==0 for h in range(n,total)),
                helper_expert_jobs=[expert_job_count(restored_profile[h]) for h in range(n,total)])
            atomic_json(args.output_dir/f"retraction-{repeat}.json",dict(
                **retraction,profiles=restored_profile))
            if not retraction["helpers_idle"]:
                raise RuntimeError("retracted helper still executed an expert")
            prefix=args.output_dir/f"sample-{repeat}"
            Path(f"{prefix}-baseline.f32").write_bytes(multi._raw_bytes(baseline))
            Path(f"{prefix}-expanded.f32").write_bytes(multi._raw_bytes(after))
            before_load,after_load=load_summary(before_profile,workers),load_summary(after_profile,workers)
            # Cost-aware scheduling is evaluated with measured service and copy
            # costs separately from the explicit functional scale request. It may
            # correctly decline copying for a short queue; no benefit is invented.
            weight_bytes=migrations[0]["bytes"]
            demand_ms=before_load["expert_worker_body_ns"][source_rank]/workers/1e6
            demand_ms *= int(counts[expert])/int(counts.sum())
            helpers=[Helper(info["helper_rank"],torch.cuda.mem_get_info(args.gpus[info["helper_rank"]])[0],
                0,weight_bytes/max(info["cuda_copy_ms"],.000001),
                copy_fixed_ms=max(0,info["service_ready_ms"]-info["cuda_copy_ms"])) for info in migrations]
            choice=HotReplicaPolicy().choose([Demand(0,expert,source_rank,demand_ms,weight_bytes)],
                helpers,before_load["expert_worker_body_ns"],time.perf_counter_ns())
            case=dict(repeat=repeat,hot_expert=expert,router_counts=counts.tolist(),migrations=migrations,
                baseline=compare(baseline,golden),expanded=compare(after,golden),
                expansion_bitwise_identity=multi.bitwise_sha256(baseline)==multi.bitwise_sha256(after),
                baseline_wall_seconds=before_wall,expanded_wall_seconds=after_wall,
                before_load=before_load,after_load=after_load,clocks_before=clocks_before,
                clocks_after=clocks_after,profile_before=before_profile,profile_after=after_profile,
                traces_after=after_trace,helper_compute=helper_compute,retraction=retraction,
                cost_policy_decision=asdict(choice) if choice else None,
                cost_policy_queue_semantics="estimated one measured request, not a persistent backlog",
                cost_policy_transfer_semantics="measured copy plus quiescent bind/publication; GPU copy alone is insufficient")
            report["samples"].append(case)
            write_run_report(args.output_dir/"report.json",report,timeline.events,
                budget_ms=args.budget_ms,min_samples=args.min_samples,required_metrics=WARM_BUDGET_METRICS)
            print(f"repeat={repeat} expert={expert} helper_compute=True bitwise={case['expansion_bitwise_identity']} retraction={retraction}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--reference-dir",type=Path,required=True)
    p.add_argument("--lib",type=Path,required=True)
    p.add_argument("--clock-lib",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    p.add_argument("--baseline-ranks",type=int,default=1)
    p.add_argument("--delta",type=int,choices=(1,2),required=True)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--min-samples",type=int,default=20)
    p.add_argument("--budget-ms",type=float,default=10)
    p.add_argument("--timeout-ms",type=int,default=120000)
    p.add_argument("--work-slabs",type=int,default=16)
    p.add_argument("--recv-ring-depth",type=int,default=1)
    p.add_argument("--require-build-provenance",action="store_true")
    p.add_argument("--require-performance-budget",action="store_true",
                   help="exit nonzero unless all required p95 latency gates pass")
    a=p.parse_args()
    if a.repeats<2:p.error("at least two repeats required")
    report=run(a)
    return 0 if report["overall_passed" if a.require_performance_budget else "functional_passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
