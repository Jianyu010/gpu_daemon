#!/usr/bin/env python3
"""Cold expansion via a measured controlled restart of a real BF16 layer.

The current runtime has fixed process membership. This measures n -> n+delta
as old-runtime drain/close + new process/imports/context/peer/model/start/compute.
It does not claim uninterrupted live rank joining. Warm and cold use separate
timelines and statistics. Only processes started by this harness are stopped.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import (COLD_BUDGET_METRICS, atomic_json,
    expert_compute_evidence, recorded_run, run_provenance, write_run_report)


def child(a):
    report = dict(status="running", stage="imports", child=a.child, repeat=a.repeat)
    path = a.output_dir/f"{a.child}-{a.repeat}.json"
    try:
        _child(a, report)
    except BaseException as error:
        report.update(status="failed", error=dict(type=type(error).__name__,
            message=str(error), stage=report.get("stage")))
        raise
    else:
        report.update(status="completed", stage="complete")
    finally:
        atomic_json(path, report)
    return 0


def _child(a, report):
    import torch
    from safetensors import safe_open
    from qwen35_122b_warm_scale import (Abi, CoreProfileLayout, ClockProbe,
        Deployment, LoadedModel, Session, Timeline, capture, compare, compute_start,
        layer_pipeline, load_layer, load_summary, loader, multi)
    fields=dict(mode="cold",expansion_method="controlled_restart",
                baseline_ranks=a.baseline_ranks,delta=a.delta,tokens=a.tokens)
    timeline=Timeline(a.output_dir/"events.jsonl")
    op=f"cold-{a.repeat}"
    if a.child=="new":timeline.mark(op,"process_imports_ready",**fields)
    report["stage"] = "preflight"
    torch.set_num_threads(4)
    gpus=a.gpus[:a.baseline_ranks] if a.child=="old" else a.gpus
    abi=Abi(a.lib)
    probe=ClockProbe(a.clock_lib)
    startup_clocks=[probe.calibrate(gpu) for gpu in gpus]
    manifest=json.loads((a.reference_dir/"manifest.json").read_text())
    entry=manifest["artifacts"][str(a.tokens)]
    path=a.reference_dir/entry["file"]
    if multi._sha256(path)!=entry["sha256"]:raise ValueError("reference checksum mismatch")
    with safe_open(str(path),framework="pt",device="cpu") as ref:
        hidden=ref.get_tensor("embed_out")
        golden=ref.get_tensor("layer.0.residual_out")
        hot_ids=ref.get_tensor("layer.0.router_topk_ids").long().flatten()
        hot_expert=int(torch.bincount(hot_ids,minlength=loader.NUM_EXPERTS).argmax())
    if a.child=="new":timeline.mark(op,"runtime_open_begin",**fields)
    report["stage"] = "runtime_open"
    with Session(gpus,synthetic_experts=False,abi=abi,work_slabs=a.work_slabs,
                 recv_ring_depth=a.recv_ring_depth) as session:
        if a.child=="new":timeline.mark(op,"runtime_open_end",**fields)
        if a.child=="new":timeline.mark(op,"model_load_begin",**fields)
        report["stage"] = "load_and_bind_weights"
        raw=load_layer(a.checkpoint)
        dense=loader.build_dense_weights(raw,layers=[0],include_final=False)
        count=len(gpus)
        def expert_ids(rank):
            if a.child=="new" and a.new_placement=="replicas":
                return ([e for e in range(loader.NUM_EXPERTS) if e%a.baseline_ranks==rank]
                        if rank<a.baseline_ranks else [hot_expert])
            return [e for e in range(loader.NUM_EXPERTS) if e%count==rank]
        model=LoadedModel(dense={rank:dense for rank in range(count)},experts={rank:
            loader.build_expert_bindings(raw,device=f"cuda:{gpu}",layers=[0],
                expert_ids=expert_ids(rank),include_shared=rank<a.baseline_ranks or a.new_placement=="sharded")
            for rank,gpu in enumerate(gpus)})
        del raw
        pipe=layer_pipeline(abi)
        session.load_model(pipe,lambda _:model,Deployment(ep_group=(1<<count)-1,mixer_group=1,inflight_quota=1),timeout_ms=a.timeout_ms)
        if a.child=="new":
            timeline.mark(op,"model_load_end",**fields)
            timeline.mark(op,"all_added_ranks_ready",**fields)
        before=[probe.calibrate(gpu) for gpu in gpus] if a.child=="new" else []
        report["stage"] = "capture_output"
        output,profiles,traces,wall=capture(session,hidden,gpus,timeout_ms=a.timeout_ms)
        report.update(output=compare(output,golden),library_sha256=multi._sha256(a.lib),
            checkpoint_revision=manifest.get("checkpoint_revision"),gpus=gpus,
            gpu_names=[torch.cuda.get_device_name(gpu) for gpu in gpus],torch=torch.__version__,
            cuda=torch.version.cuda,wall_seconds=wall,profiles=profiles,traces=traces,
            load=load_summary(profiles,CoreProfileLayout.from_abi(abi).n_workers),
            startup_clocks=startup_clocks,new_placement=a.new_placement,
            selected_hot_expert=hot_expert if a.new_placement=="replicas" else None)
        if a.child=="old":
            ready=a.output_dir/f"old-{a.repeat}.json"
            report.update(status="ready", stage="wait_for_parent_stop")
            atomic_json(ready,report)
            if sys.stdin.readline().strip()!="STOP":raise RuntimeError("missing parent STOP command")
        else:
            after=[probe.calibrate(gpu) for gpu in gpus]
            report["stage"] = "verify_new_rank_compute"
            report["helper_compute"] = [dict(rank=rank,
                **expert_compute_evidence(profiles[rank]),
                bound_experts=[[b.layer,b.expert_id] for b in model.experts[rank]])
                for rank in range(a.baseline_ranks,count)]
            atomic_json(a.output_dir/f"new-{a.repeat}.json",report)
            starts=[]
            for rank in range(a.baseline_ranks,count):
                device_ns=compute_start(profiles[rank])
                if device_ns is None:raise RuntimeError(f"new rank {rank} did not compute")
                starts.append(probe.map_event(device_ns,before[rank],after[rank]))
            timeline.mark(op,"all_added_ranks_compute_begin",t_ns=max(hi for lo,hi in starts),
                t_lower_ns=max(lo for lo,hi in starts),**fields)
            report.update(clocks_before=before,clocks_after=after,
                          added_ranks=list(range(a.baseline_ranks,count)))
            atomic_json(a.output_dir/f"new-{a.repeat}.json",report)


def command(a,kind,repeat):
    return [sys.executable,"-u",str(Path(__file__).resolve()),"--child",kind,
        "--repeat",str(repeat),"--checkpoint",str(a.checkpoint.resolve()),
        "--reference-dir",str(a.reference_dir.resolve()),"--lib",str(a.lib.resolve()),
        "--clock-lib",str(a.clock_lib.resolve()),"--output-dir",str(a.output_dir.resolve()),
        "--baseline-ranks",str(a.baseline_ranks),"--delta",str(a.delta),"--tokens",str(a.tokens),
        "--timeout-ms",str(a.timeout_ms),"--work-slabs",str(a.work_slabs),
        "--recv-ring-depth",str(a.recv_ring_depth),
        "--new-placement",a.new_placement,
        "--gpus",*[str(g) for g in a.gpus]]


def parent(a):
    root=Path(__file__).resolve().parents[4]
    sys.path.insert(0,str(root/"python"))
    from tapid.bench.moe_metrics import Timeline,analyse
    if len(a.gpus)!=a.baseline_ranks+a.delta or len(set(a.gpus))!=len(a.gpus):
        raise ValueError("GPU list must match baseline + delta")
    report=dict(schema="tapid.qwen35_122b.cold_scale.v2",mode="cold",
        expansion_method="controlled_restart",live_rank_join_supported=False,
        timing_semantics="request -> old drain/close -> new process imports/context/peer/load/program -> every added rank computes",
        baseline_ranks=a.baseline_ranks,delta=a.delta,tokens=a.tokens,
        work_slabs=a.work_slabs,recv_ring_depth=a.recv_ring_depth,
        new_placement=a.new_placement)
    with recorded_run(a.output_dir,report,repeats=a.repeats,budget_ms=a.budget_ms,
                      min_samples=a.min_samples,required_metrics=COLD_BUDGET_METRICS) as timeline:
        provenance=run_provenance(ROOT,a.lib,a.clock_lib,
            {name:str(value) if isinstance(value,Path) else value
             for name,value in vars(a).items()})
        atomic_json(a.output_dir/"provenance.json",provenance)
        report["build_source_verified"]=provenance["build_source_verified"]
        if a.require_build_provenance and not provenance["build_source_verified"]:
            raise ValueError("library build manifest is missing or does not match current build sources")
        _parent(a,report,timeline)
    return 0 if report["overall_passed" if a.require_performance_budget else "functional_passed"] else 1


def _parent(a,report,timeline):
    for repeat in range(a.repeats):
        report.update(repeat=repeat,stage="old_process_start")
        op=f"cold-{repeat}"
        fields=dict(mode="cold",expansion_method="controlled_restart",baseline_ranks=a.baseline_ranks,delta=a.delta)
        with (a.output_dir/f"old-{repeat}.log").open("w") as old_log:
            old=subprocess.Popen(command(a,"old",repeat),stdin=subprocess.PIPE,stdout=old_log,stderr=subprocess.STDOUT,text=True)
            try:
                deadline=time.monotonic()+a.timeout_ms/1000
                ready=a.output_dir/f"old-{repeat}.json"
                while not ready.exists():
                    if old.poll() is not None:raise RuntimeError(f"old process failed: {old.returncode}; see {old_log.name}")
                    if time.monotonic()>deadline:raise TimeoutError("old baseline did not become ready")
                    time.sleep(.1)
                before=json.loads(ready.read_text())
                if before.get("status")=="failed":raise RuntimeError(f"old child failed: {before['error']}")
                if not before["output"]["passed"]:raise RuntimeError("old baseline numerical gate failed")
                timeline.mark(op,"scale_requested",**fields)
                timeline.mark(op,"old_runtime_drain_begin",**fields)
                report["stage"]="old_process_drain"
                old.stdin.write("STOP\n");old.stdin.flush()
                old.wait(timeout=a.timeout_ms/1000)
                if old.returncode:raise RuntimeError(f"old drain failed: {old.returncode}")
                timeline.mark(op,"old_runtime_drain_end",**fields)
            finally:
                if old.poll() is None:old.terminate();old.wait(timeout=30)
        with (a.output_dir/f"new-{repeat}.log").open("w") as new_log:
            report["stage"]="new_process_start_and_compute"
            timeline.mark(op,"process_spawn",**fields)
            new=subprocess.Popen(command(a,"new",repeat),stdout=new_log,stderr=subprocess.STDOUT)
            try:
                new.wait(timeout=a.timeout_ms/1000)
                if new.returncode:raise RuntimeError(f"new process failed: {new.returncode}; see {new_log.name}")
            finally:
                if new.poll() is None:new.terminate();new.wait(timeout=30)
        after=json.loads((a.output_dir/f"new-{repeat}.json").read_text())
        report["samples"].append(dict(repeat=repeat,before=before,after=after,
            expansion_bitwise_identity=before["output"]["sha256"]==after["output"]["sha256"]))
        rows=[json.loads(line) for line in timeline.path.read_text().splitlines()]
        write_run_report(a.output_dir/"report.json",report,rows,budget_ms=a.budget_ms,
                         min_samples=a.min_samples,required_metrics=COLD_BUDGET_METRICS)
        print(f"repeat={repeat} numerical_pass={after['output']['passed']} bitwise={report['samples'][-1]['expansion_bitwise_identity']}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","reference-dir","lib","clock-lib","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    p.add_argument("--baseline-ranks",type=int,default=1)
    p.add_argument("--delta",type=int,choices=(1,2),required=True)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--min-samples",type=int,default=20)
    p.add_argument("--budget-ms",type=float,default=10)
    p.add_argument("--timeout-ms",type=int,default=180000)
    p.add_argument("--work-slabs",type=int,default=16)
    p.add_argument("--recv-ring-depth",type=int,default=1)
    p.add_argument("--new-placement",choices=("sharded","replicas"),default="sharded")
    p.add_argument("--child",choices=("old","new"))
    p.add_argument("--repeat",type=int,default=0)
    p.add_argument("--require-build-provenance",action="store_true")
    p.add_argument("--require-performance-budget",action="store_true")
    a=p.parse_args()
    if not a.child and a.repeats<2:p.error("at least two repeats required")
    return child(a) if a.child else parent(a)


if __name__=="__main__":raise SystemExit(main())
