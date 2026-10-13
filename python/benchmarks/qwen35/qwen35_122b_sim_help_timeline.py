#!/usr/bin/env python3
"""Resident real MoE help loop using the committed simulation's HelpManager.

Copies/bindings occur between fully fetched requests. Extra GPUs are prestarted;
base weights remain allocated and helped keys route exclusively to providers.
This records actual per-worker intervals, not simulated operator durations.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import csv
import gzip
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]


def main():
    import torch
    from safetensors import safe_open
    from tapid.bench.abi import Abi, N_ROWS_BUFFER, N_TOKEN_BUFFER
    from tapid.bench.core_profile import CoreProfileLayout, profile_to_dict
    from tapid.bench.expert_migration import reserve_migration_slot
    from tapid.bench.moe_acceptance import atomic_json, run_provenance, sha256_file
    from tapid.bench.moe_clock import ClockProbe
    from tapid.bench.moe_metrics import Timeline, worker_body_occupancy
    from tapid.bench.moe_sim_help import SimulationHelpPolicy
    from tapid.bench.moe_worker_timeline import decode_worker_intervals, per_layer_utilisation
    from tapid.bench.pipeline import Pipeline, Node
    from tapid.bench.session import Session, LoadedModel, Deployment, ExpertWeightBinding
    from qwen35_122b_native_common import load_layer, submit_fetch, compare, loader
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","reference-dir","lib","clock-lib","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpus",type=int,nargs="+",default=[0,1])
    p.add_argument("--physical-gpu-labels",nargs="+")
    p.add_argument("--base-ranks",type=int,default=1)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--pool-slots",type=int,default=16)
    p.add_argument("--help-steps",type=int,default=4)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--work-slabs",type=int,default=9)
    p.add_argument("--recv-ring-depth",type=int,default=1)
    p.add_argument("--timeout-ms",type=int,default=180000)
    a=p.parse_args()
    world,n=len(a.gpus),a.base_ranks
    if not 1<=n<world or len(set(a.gpus))!=world or not 1<=a.layers<=4 or a.repeats<2 or not 1<=a.help_steps<=a.pool_slots:
        p.error("distinct base+helper GPUs, 1..4 resident layers, two repeats and enough pool slots required")
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    report=dict(schema="tapid.moe.original_sim_real_help.v1",status="running",passed=False,steps=[],
        semantics="fixed prestarted world; original HelpManager; real CUDA copy completion; fetched-request boundary publication; base tensors retained",
        policy_source="scripts/research/eplb_sim/tapid_sim.py:HelpManager.step",
        selection="GPU-level 1.5*mean trigger; least-busy unhelped (token_count,layer,expert); exclusive provider routing",
        retraction="original 0.8*mean trigger enabled; explicit end-of-run cleanup also verified",
        simulated_delay_used=False,base_ranks=n,world=world,layers=a.layers,tokens=a.tokens,
        pool_capacity=[0]*n+[a.pool_slots]*(world-n),physical_gpu_labels=a.physical_gpu_labels or [str(g) for g in a.gpus])
    atomic_json(a.output_dir/"report.json",report)
    try:
        torch.set_num_threads(4)
        abi=Abi(a.lib)
        provenance=run_provenance(ROOT,a.lib,a.clock_lib,{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
        atomic_json(a.output_dir/"provenance.json",provenance)
        if not provenance["build_source_verified"]: raise ValueError("native build provenance mismatch")
        build=json.loads(a.lib.with_suffix(".build.json").read_text())
        if not build["flags"].get("WORKER_TIMELINE"): raise ValueError("build with --worker-timeline")
        if a.tokens*(loader.TOPK+2)>abi[N_ROWS_BUFFER]: raise ValueError("combine exceeds row capacity")
        if world>build["flags"]["MAX_DEVICES"]: raise ValueError("compiled device capacity exceeded")
        for x in a.gpus:
            for y in a.gpus:
                if x!=y and not torch.cuda.can_device_access_peer(x,y): raise ValueError("mutual P2P required")
        manifest=json.loads((a.reference_dir/"manifest.json").read_text())
        artifact=a.reference_dir/manifest["artifacts"][str(a.tokens)]["file"]
        if sha256_file(artifact)!=manifest["artifacts"][str(a.tokens)]["sha256"]: raise ValueError("reference checksum")
        with safe_open(str(artifact),framework="pt",device="cpu") as ref:
            hidden=ref.get_tensor("embed_out")
            golden=ref.get_tensor(f"layer.{a.layers-1}.residual_out")
        owners=[[e%n for e in range(loader.NUM_EXPERTS)] for _ in range(a.layers)]
        cols=int(re.search(r"TOKEN_COL_CAP\s*=\s*(\d+)\s*;",(ROOT/"include/core/shared/config.cuh").read_text())[1])
        pool_bytes=(2*abi[N_TOKEN_BUFFER]+a.work_slabs+world*a.recv_ring_depth)*abi[N_ROWS_BUFFER]*cols*4
        expert_bytes=3*loader.HIDDEN*loader.MOE_INTERMEDIATE*2
        report["memory_preflight"]=[]
        for rank,gpu in enumerate(a.gpus):
            entries=sum(layer.count(rank) for layer in owners)+a.layers*(rank==0) if rank<n else a.pool_slots
            required=entries*expert_bytes+pool_bytes+4*1024**3
            free,_=torch.cuda.mem_get_info(gpu)
            report["memory_preflight"].append(dict(rank=rank,free_bytes=free,required_bytes=required))
            if free<required: raise ValueError(f"rank {rank}: {free} free, {required} required")
        dense,base=[],{r:[] for r in range(world)}
        for layer in range(a.layers):
            raw=load_layer(a.checkpoint,layer)
            dense.extend(loader.build_dense_weights(raw,num_layers=4,layers=[layer],include_final=False))
            for rank in range(n):
                base[rank].extend(loader.build_expert_bindings(raw,device=f"cuda:{a.gpus[rank]}",
                    num_layers=4,layers=[layer],expert_ids=[e for e,r in enumerate(owners[layer]) if r==rank],include_shared=rank==0))
            del raw
        lookup={(b.layer,b.expert_id):b for r in range(n) for b in base[r]}
        template=lookup[(0,0)]
        slots={r:[reserve_migration_slot(template,a.gpus[r]) for _ in range(a.pool_slots)] for r in range(n,world)}
        for gpu in a.gpus:
            with torch.cuda.device(gpu):
                torch.cuda.synchronize();torch.cuda.empty_cache()
        probe=ClockProbe(a.clock_lib)
        startup=[probe.calibrate(gpu) for gpu in a.gpus]
        pipe=Pipeline([node for layer in range(a.layers) for node in (
            Node("qwen35_122b_fa_mixer" if layer%4==3 else "qwen35_122b_gdn_mixer",layer),
            Node("qwen35_122b_router_topk",layer,marks=loader.EP_DISPATCH_MARK),
            Node("qwen35_122b_moe_expert",layer,marks=loader.EP_RETURN_MARK))],abi)
        deployment=Deployment(ep_group=(1<<world)-1,mixer_group=1,inflight_quota=1)
        workers=CoreProfileLayout.from_abi(abi).n_workers
        report.update(worker_count=workers,library_sha256=sha256_file(a.lib),build_source_verified=True,
            checkpoint_revision=manifest["checkpoint_revision"],reference_manifest_sha256=sha256_file(a.reference_dir/"manifest.json"),startup_clocks=startup)
        all_rows=[]
        timeline=Timeline(a.output_dir/"control_events.jsonl")
        with Session(a.gpus,synthetic_experts=False,abi=abi,work_slabs=a.work_slabs,recv_ring_depth=a.recv_ring_depth) as session:
            # The existing submit readiness guard requires one bound weight
            # source on every prestarted rank, including an empty helper.
            # Replicate dense descriptors as in the established warm runner;
            # mixer_group=1 still executes mixer/router only on rank zero.
            session.load_model(pipe,lambda _:LoadedModel(dense={r:dense for r in range(world)},experts=base),deployment,timeout_ms=a.timeout_ms)
            bindings={r:list(b) for r,b in base.items()}
            allocated={}
            def bind(rank,entries):
                if entries: session.bind_expert_weights(rank,entries,timeout_ms=a.timeout_ms)
                else: session.clear_expert_weights(rank,timeout_ms=a.timeout_ms)
            def publish(active,pending,retracted):
                previous={r:list(b) for r,b in bindings.items()}
                target=[*active,*pending]
                desired_keys={(s.layer_idx,s.expert_id,s.provider_gpu) for s in target}
                previous_allocated=dict(allocated)
                try:
                    # Restore before removing provider references. No request can
                    # enter this serial harness during a publication transaction.
                    for s in retracted:
                        bind(s.requester_gpu,[*bindings[s.requester_gpu],lookup[(s.layer_idx,s.expert_id)]])
                        bindings[s.requester_gpu].append(lookup[(s.layer_idx,s.expert_id)])
                    for rank in {s.provider_gpu for s in retracted}:
                        removed={(s.layer_idx,s.expert_id) for s in retracted if s.provider_gpu==rank}
                        remaining=[b for b in bindings[rank] if (b.layer,b.expert_id) not in removed]
                        bind(rank,remaining)
                        bindings[rank]=remaining
                    for s in pending:
                        rank=s.provider_gpu;key=(s.layer_idx,s.expert_id,rank)
                        used={slot for (_,_,r),(slot,_) in allocated.items() if r==rank}
                        slot_id=next(i for i in range(a.pool_slots) if i not in used)
                        slot=slots[rank][slot_id];source=lookup[(s.layer_idx,s.expert_id)]
                        operation=f"copy-{len(report['steps'])}-{s.layer_idx}-{s.expert_id}-{rank}"
                        begin=timeline.mark(operation,"weights_copy_begin",layer=s.layer_idx,expert=s.expert_id,provider=rank,
                            bytes=expert_bytes,slot=slot_id)
                        with torch.cuda.device(a.gpus[rank]),torch.cuda.stream(slot.stream):
                            slot.start.record(slot.stream)
                            slot.gate_up.copy_(source.gate_up,non_blocking=True)
                            slot.down.copy_(source.down,non_blocking=True)
                            slot.end.record(slot.stream)
                        slot.end.synchronize()
                        timeline.mark(operation,"weights_copy_end",cuda_copy_ms=slot.start.elapsed_time(slot.end),host_begin_ns=begin["t_ns"])
                        allocated[key]=(slot_id,ExpertWeightBinding(s.layer_idx,s.expert_id,slot.gate_up,slot.down))
                    # Retired slots cannot be reused during this transaction:
                    # rollback bindings still refer to their previous matrix bytes.
                    for key in list(allocated):
                        if key not in desired_keys: del allocated[key]
                    hidden_keys={(s.layer_idx,s.expert_id) for s in target}
                    desired={r:[b for b in base[r] if (b.layer,b.expert_id) not in hidden_keys] for r in range(world)}
                    for (_,_,rank),(_,b) in allocated.items(): desired[rank].append(b)
                    timeline.mark("publish","router_publish_begin",active=[asdict(s) for s in target])
                    # Provider matrices are complete before provider publication;
                    # hide primaries only once providers are published.
                    for rank in [*range(n,world),*range(n)]: bind(rank,desired[rank])
                    bindings.update(desired)
                    timeline.mark("publish","router_publish_end")
                    return time.perf_counter_ns()/1e6
                except BaseException:
                    for rank in range(world): bind(rank,previous[rank])
                    bindings.update(previous)
                    allocated.clear();allocated.update(previous_allocated)
                    raise
            def capture_step(label,repeat,policy):
                clocks_before=[probe.calibrate(gpu) for gpu in a.gpus]
                for rank in range(world): session.reset_core_profile(3,rank);session.reset_trace(rank)
                output=submit_fetch(session,hidden,timeout_ms=a.timeout_ms)
                for rank in range(world): session.finish_core_profile_window(rank)
                profiles=[profile_to_dict(session.read_core_profile(r),session.registry()) for r in range(world)]
                traces=[[{k:int(getattr(v,k)) for k,_ in v._fields_ if not k.startswith("_")}
                         for v in session.read_trace(r,abi.trace_capacity)] for r in range(world)]
                clocks_after=[probe.calibrate(gpu) for gpu in a.gpus]
                atomic_json(a.output_dir/f"step-{len(report['steps'])}-trace.json",dict(registry=session.registry(),traces=traces))
                atomic_json(a.output_dir/f"step-{len(report['steps'])}-profile.json",dict(profiles=profiles,clocks_before=clocks_before,clocks_after=clocks_after))
                rows=[row for rank in range(world) for row in decode_worker_intervals(traces[rank],session.registry(),rank,clocks_before[rank],clocks_after[rank],trace_capacity=abi.trace_capacity)]
                for rank in range(world):
                    recorded=sum(r["duration_ns"] for r in rows if r["rank"]==rank)
                    aggregated=sum(o["body_total_ns_estimate"] for o in profiles[rank]["worker"]["ops"].values())
                    if recorded!=aggregated: raise ValueError(f"rank {rank}: trace body sum {recorded} != profiler {aggregated}")
                windows=[(layer,min(r["start_ns"] for r in rows if r["layer"]==layer),max(r["end_ns"] for r in rows if r["layer"]==layer)) for layer in range(a.layers)]
                numeric=compare(output,golden)
                step=dict(index=len(report["steps"]),label=label,repeat=repeat,output=numeric,
                    start_ns=min(r["start_ns"] for r in rows),end_ns=max(r["end_ns"] for r in rows),layer_windows=windows,
                    profiles=profiles,clocks_before=clocks_before,clocks_after=clocks_after,
                    occupancy=worker_body_occupancy(profiles,workers),active_help=[asdict(s) for s in policy.manager.active],
                    per_layer_utilisation=[per_layer_utilisation([r for r in rows if r["rank"]==rank],windows,workers) for rank in range(world)])
                for row in rows: row.update(step=step["index"],label=label,repeat=repeat)
                all_rows.extend(rows)
                report["steps"].append(step)
                atomic_json(a.output_dir/"report.json",report)
                if not numeric["passed"] or not numeric["finite"]: raise ValueError("original FP32 numerical tolerance failed")
                counts=[[sum(p["expert_telemetry"].get(str(l),{}).get(str(e),{}).get("routed_tokens",0) for p in profiles) for e in range(loader.NUM_EXPERTS)] for l in range(a.layers)]
                if any(sum(c)!=a.tokens*loader.TOPK for c in counts): raise ValueError("routed-token conservation failed")
                step["router_counts"]=counts
                if not policy.manager.active and any(
                    entry.get("jobs",0) for rank in range(n,world)
                    for layer in profiles[rank]["expert_telemetry"].values() for entry in layer.values()):
                    raise ValueError("unbound helper executed expert work")
                for s in policy.manager.active:
                    entry=profiles[s.provider_gpu]["expert_telemetry"].get(str(s.layer_idx),{}).get(str(s.expert_id),{})
                    if entry.get("jobs",0)==0: raise ValueError("helped expert did not run on provider")
                    source=profiles[s.requester_gpu]["expert_telemetry"].get(str(s.layer_idx),{}).get(str(s.expert_id),{})
                    if source.get("jobs",0): raise ValueError("hidden primary still computed helped expert")
                print(label,"passed",numeric["sha256"],"intervals",len(rows),flush=True)
                return counts,numeric["sha256"]
            for repeat in range(a.repeats):
                policy=SimulationHelpPolicy(owners,world,report["pool_capacity"])
                counts,baseline_digest=capture_step("baseline",repeat,policy)
                for help_step in range(a.help_steps):
                    timeline.mark(f"help-{repeat}-{help_step}","hotspot_detected",router_counts=counts,
                        raw_gpu_load=[sum(counts[l][e] for l in range(a.layers) for e in range(loader.NUM_EXPERTS)
                                          if owners[l][e]==rank) for rank in range(world)])
                    grants,retracted=policy.update(counts,time.perf_counter_ns()/1e6,publish)
                    if not grants: raise ValueError("workload did not trigger the original help policy")
                    policy.assert_exclusive_layout(bindings,loader.NUM_EXPERTS)
                    counts,digest=capture_step(f"help-{help_step+1}",repeat,policy)
                    if digest!=baseline_digest: raise ValueError("cross-GPU help changed output bytes")
                # Explicit lifecycle cleanup is separately labelled; it is not
                # misrepresented as a load-triggered automatic retraction.
                publish([],[],list(policy.manager.active))
                policy=SimulationHelpPolicy(owners,world,report["pool_capacity"])
                policy.assert_exclusive_layout(bindings,loader.NUM_EXPERTS)
                _,digest=capture_step("retracted",repeat,policy)
                if digest!=baseline_digest: raise ValueError("restored base output changed")
                if any(allocated): raise ValueError("pool not released")
        if len({s["output"]["sha256"] for s in report["steps"]})!=1:
            raise ValueError("repeat/layout bitwise identity failed")
        with gzip.open(a.output_dir/"worker_intervals.csv.gz","wt",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
        report.update(status="completed",passed=True,session_closed=True,total_worker_intervals=len(all_rows),
            trace_integrity="unwrapped complete begin/end pairs; per-rank duration sum equals existing core profile exactly",
            repeated_layout_bitwise_identity=True,all_expanded_outputs_bitwise_equal_baseline=True)
    except BaseException as error:
        report.update(status="failed",error=dict(type=type(error).__name__,message=str(error)))
        raise
    finally:
        atomic_json(a.output_dir/"report.json",report)
    return 0


if __name__=="__main__": raise SystemExit(main())
