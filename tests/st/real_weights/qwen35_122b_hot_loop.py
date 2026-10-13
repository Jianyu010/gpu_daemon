#!/usr/bin/env python3
"""Real two-rank EP control loop with changing token streams and measured backlog.

Every batch runs the full layer, records dispatch counts and expert body time,
then a policy automatically replicates or retracts at a drained batch boundary.
All inputs have independently captured HF layer-0 outputs. No golden router ID
is fed to the controller. Performance and numerical acceptance remain separate.
"""
from __future__ import annotations
import argparse
from collections import deque
import gc
import itertools
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import atomic_json,expert_compute_evidence,run_provenance,sha256_file
from tapid.bench.moe_controller import ReplicaController
from tapid.bench.moe_metrics import Timeline,analyse


def prepare_workloads(args,report):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    import qwen35_122b_reference as reference
    manifest=json.loads((args.reference_dir/'manifest.json').read_text())
    item=manifest['artifacts'][str(args.tokens)]
    source=args.reference_dir/item['file']
    if sha256_file(source)!=item['sha256']: raise ValueError('reference checksum mismatch')
    if args.workload_dir is not None:
        previous=json.loads((args.workload_dir/'report.json').read_text())
        if previous['checkpoint_revision']!=manifest.get('checkpoint_revision'):
            raise ValueError('cached workloads use a different checkpoint')
        selected=[]
        for i,entry in enumerate(previous['workloads']):
            file=args.workload_dir/f'workload-{i}.safetensors'
            if sha256_file(file)!=entry['fixture_sha256']: raise ValueError('cached workload checksum mismatch')
            with safe_open(str(file),framework='pt',device='cpu') as f:
                value={k:f.get_tensor(k) for k in f.keys()}
            if tuple(value['embed_out'].shape)!=(args.tokens,3072): raise ValueError('cached workload shape mismatch')
            save_file(value,str(args.output_dir/f'workload-{i}.safetensors'))
            selected.append(value)
        report.update(workloads=previous['workloads'],checkpoint_revision=previous['checkpoint_revision'],
                      workload_source=str(args.workload_dir))
        return selected
    with safe_open(str(source),framework='pt',device='cpu') as f:
        base={k:f.get_tensor(k) for k in ('input_ids','embed_out','layer.0.residual_out','layer.0.router_topk_ids')}
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    hf,_,_,types,_=reference._load_text_model(args.checkpoint,'cuda:0',load_weights=True,layer_count=1)
    prompts=[
        'Explain how a compiler translates a program into machine instructions.',
        'Calculate the derivative of x squared plus three x and explain each step.',
        'Describe the route of a cargo ship from Singapore to Rotterdam.',
        '请详细说明神经网络中的梯度下降和反向传播。']
    candidates=[base]
    for text in prompts:
        ids=reference.build_fixture_token_ids(tokenizer,[text],args.tokens)
        capture=reference.capture_reference_dumps(hf,ids,types)
        candidates.append({k:capture[k] for k in base})
    # Controlled repeated real-token streams produce a measurable hot-expert
    # change; normal prompts can share tied dominant experts and legitimately
    # leave the old replica useful in both phases.
    for word in ('compiler','derivative','Singapore','network','temperature','苹果','代码','energy'):
        token=tokenizer.encode(word,add_special_tokens=False)[-1]
        ids=[token]*args.tokens
        capture=reference.capture_reference_dumps(hf,ids,types)
        candidates.append({k:capture[k] for k in base})
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    from qwen35_122b_warm_scale import loader
    counts=[torch.bincount(x['layer.0.router_topk_ids'].flatten(),minlength=loader.NUM_EXPERTS) for x in candidates]
    # Curate two different real token streams for reproducible load variation;
    # the live controller reads only actual GPU telemetry, never these HF IDs.
    def shift_margin(ij):
        a,b=counts[ij[0]],counts[ij[1]]
        ea,eb=int(a.argmax()),int(b.argmax())
        return min(int(a[ea]-a[eb]),int(b[eb]-b[ea]))
    pair=max(((i,j) for i in range(len(candidates)) for j in range(i+1,len(candidates))),key=shift_margin)
    if shift_margin(pair)<=0: raise RuntimeError('prepared workloads do not exhibit a genuine dominant-expert shift')
    selected=[candidates[i] for i in pair]
    for i,value in enumerate(selected): save_file(value,str(args.output_dir/f'workload-{i}.safetensors'))
    report['workloads']=[dict(index=i,candidate_index=source_index,
        fixture_sha256=sha256_file(args.output_dir/f'workload-{i}.safetensors'),
        hf_top_expert=int(counts[source_index].argmax()),
        hf_router_counts=counts[source_index].tolist()) for i,source_index in enumerate(pair)]
    report['checkpoint_revision']=manifest.get('checkpoint_revision')
    report['workload_semantics']='controlled repetition of real tokenizer tokens; HF-curated load variation, not production request distribution'
    return selected


def run(args,report,timeline):
    import torch
    from tapid.bench.abi import Abi,DTYPE_F32,N_TOKEN_BUFFER,N_ROWS_BUFFER,MAX_WORK_SLABS_CAP
    from tapid.bench.core_profile import CoreProfileLayout,profile_to_dict
    from tapid.bench.expert_migration import reserve_migration_slot,replicate_expert
    from tapid.bench.session import Session,LoadedModel,Deployment
    from tapid.bench.moe_clock import ClockProbe
    from qwen35_122b_warm_scale import load_layer,layer_pipeline,loader,compare,multi,capture,load_summary
    from qwen35_122b_help_ab import measured_batch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    provenance=run_provenance(ROOT,args.lib,args.clock_lib,{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    atomic_json(args.output_dir/'provenance.json',provenance)
    if not provenance['build_source_verified']: raise ValueError('build/source provenance mismatch')
    abi=Abi(args.lib)
    layout=CoreProfileLayout.from_abi(abi)
    if layout.schema_version<6 or layout.expert_capacity<loader.NUM_EXPERTS:
        raise ValueError('EP telemetry schema 6 is required')
    if args.quota>=abi[N_TOKEN_BUFFER] or args.work_slabs>abi[MAX_WORK_SLABS_CAP]:
        raise ValueError('EP needs a spare scoreboard and valid work pool')
    if args.tokens*(loader.TOPK+2)>abi[N_ROWS_BUFFER]: raise ValueError('carrier row capacity exceeded')
    report['stage']='prepare_hf_workloads'
    workloads=prepare_workloads(args,report)
    raw=load_layer(args.checkpoint)
    dense=loader.build_dense_weights(raw,layers=[0],include_final=False)
    owners=loader.build_expert_bindings(raw,device='cuda:0',expert_ids=range(loader.NUM_EXPERTS),layers=[0],include_shared=True)
    model=LoadedModel(dense={0:dense,1:dense},experts={0:owners,1:[]})
    del raw
    template=next(b for b in owners if b.expert_id<loader.NUM_EXPERTS)
    slot=reserve_migration_slot(template,args.gpus[1])
    weight_bytes=sum(t.numel()*t.element_size() for t in (template.gate_up,template.down))
    queue=deque(workload for _ in range(args.cycles) for workload in (0,1) for __ in range(args.phase_requests))
    request_ids=itertools.count(0x76000000)
    baseline_digests={}
    probe=ClockProbe(args.clock_lib)
    clocks_before=[probe.calibrate(gpu) for gpu in args.gpus]
    pending_service=None
    current_hot=None
    detected_at=None
    stimulus_at=None
    with Session(args.gpus,synthetic_experts=False,abi=abi,work_slabs=args.work_slabs,
                 recv_ring_depth=args.recv_ring_depth) as session:
        if not session.supports_core_profile_window: raise ValueError('explicit profile windows required')
        session.load_model(layer_pipeline(abi),lambda _:model,Deployment(ep_group=3,mixer_group=1,inflight_quota=args.quota),timeout_ms=args.timeout_ms)
        for index,workload in enumerate(workloads):
            output,profiles,_,_=capture(session,workload['embed_out'],args.gpus,timeout_ms=args.timeout_ms)
            output_gate=compare(output,workload['layer.0.residual_out'])
            if not output_gate['passed']: raise RuntimeError(f'workload {index} baseline HF gate failed')
            baseline_digests[index]=multi.bitwise_sha256(output)
            report.setdefault('baseline_gates',[]).append(output_gate)
        # Calibrate complete copy+publication on the real safe binding path.
        _,cost=replicate_expert(session,template,1,[],timeline,'calibration',slot=slot,timeout_ms=args.timeout_ms)
        session.clear_expert_weights(1,timeout_ms=args.timeout_ms)
        controller=ReplicaController({(0,e):0 for e in range(loader.NUM_EXPERTS)},
            {1:torch.cuda.mem_get_info(args.gpus[1])[0]+weight_bytes},weight_bytes=weight_bytes,
            copy_cost_ms=cost['service_ready_ms'],workers=layout.n_workers,
            alpha=args.alpha,cooldown_ms=args.cooldown_ms,hbm_reserve_bytes=args.hbm_reserve_mib*1024*1024)
        report.update(calibration=cost,queue_semantics='actual waiting host requests; per-expert service forecast from measured completed work',
                      control_semantics='automatic batch-boundary safe drain/copy/publication; fixed physical members')
        frame=0
        while queue:
            index=queue[0]
            batch_count=0
            while queue and queue[0]==index and batch_count<args.quota:
                queue.popleft();batch_count+=1
            workload=workloads[index]
            for rank in range(2): session.reset_core_profile(3,rank);session.reset_trace(rank)
            op=f'frame-{frame}'
            submitted=timeline.mark(op,'request_submit_begin',workload=index,waiting_requests=len(queue))
            def verify(values):
                output=torch.tensor(values,dtype=torch.float32).reshape(args.tokens,loader.HIDDEN)
                return (compare(output,workload['layer.0.residual_out'])['passed'] and
                        multi.bitwise_sha256(output)==baseline_digests[index])
            result=measured_batch(session,workload['embed_out'],tokens=args.tokens,width=loader.HIDDEN,
                quota=batch_count,dtype=DTYPE_F32,next_request=lambda:next(request_ids),
                verify_output=verify,timeout_ms=args.timeout_ms)
            for rank in range(2): session.finish_core_profile_window(rank)
            profiles=[profile_to_dict(session.read_core_profile(rank),session.registry(),
                wall_seconds=result['wall_seconds'],tokens=args.tokens*batch_count) for rank in range(2)]
            counts=sum(v['routed_tokens'] for e,v in profiles[0]['expert_telemetry'].get('0',{}).items() if int(e)<loader.NUM_EXPERTS)
            if counts!=args.tokens*batch_count*loader.TOPK: raise RuntimeError('actual route counters do not cover this complete batch')
            occupancy=load_summary(profiles,layout.n_workers)
            if any(u is None for u in occupancy['worker_compute_utilisation']): raise RuntimeError('missing worker capture denominator')
            action=controller.observe(profiles,completed_requests=batch_count,waiting_requests=len(queue),now_ns=time.perf_counter_ns())
            observed_hot=(action['observation']['hot_layer'],action['observation']['hot_expert'])
            if current_hot!=observed_hot:
                current_hot=observed_hot
                detected_at=time.perf_counter_ns()
                stimulus_at=submitted['t_ns']
            record=dict(frame=frame,workload=index,requests=batch_count,waiting_requests=len(queue),
                result=result,occupancy=occupancy,action=action,helper_bindings=dict(controller.bindings),
                telemetry=[p['expert_telemetry'] for p in profiles])
            if controller.bindings:
                record['helper_compute']=expert_compute_evidence(profiles[1])
                key=controller.bindings[1]
                routed=profiles[0]['expert_telemetry'].get(str(key[0]),{}).get(str(key[1]),{}).get('routed_tokens',0)
                record['bound_expert_routed_tokens']=routed
                if routed and not record['helper_compute']['passed']:
                    raise RuntimeError('a demanded resident helper did not execute both expert stages')
                if pending_service is not None and record['helper_compute']['passed']:
                    pending_service['first_compute_device_ns']=record['helper_compute']['first_start_ns']
                    pending_service['served_frame']=frame
                    pending_service['helper_compute']=record['helper_compute']
                    pending_service=None
            if not result['numerical_passed']: raise RuntimeError('live-loop numerical/bitwise gate failed')
            report['frames'].append(record)
            report['stage']='apply_policy'
            if action['kind']=='retract':
                timeline.mark(op,'replica_retract_begin',**{k:v for k,v in action.items() if k!='observation'})
                session.clear_expert_weights(action['helper'],timeout_ms=args.timeout_ms)
                controller.retracted(action,time.perf_counter_ns())
                timeline.mark(op,'replica_retract_end')
                report['actions'].append(dict(frame=frame,**action))
                if action['reason']=='hotspot_shift':
                    action=controller.plan(action['observation'],time.perf_counter_ns())
                    record['replacement_action']=action
            if action['kind']=='replicate':
                decision=controller.reserve(action)
                source=next(b for b in owners if b.expert_id==decision.expert and b.layer==decision.layer)
                hot_op=f'hot-{frame}'
                timeline.mark(hot_op,'hotspot_injected',t_ns=stimulus_at,stimulus='real changed token stream submitted')
                timeline.mark(hot_op,'hotspot_detected',t_ns=detected_at,layer=decision.layer,expert=decision.expert,detector='actual EP routed tokens and expert body EWMA')
                timeline.mark(hot_op,'scale_requested')
                timeline.mark(hot_op,'scheduling_decision',**action['observation'])
                try:
                    _,migration=replicate_expert(session,source,decision.helper,[],timeline,
                        f'migration-{frame}',slot=slot,timeout_ms=args.timeout_ms)
                except Exception:
                    controller.published(decision,time.perf_counter_ns(),success=False)
                    raise
                controller.published(decision,time.perf_counter_ns(),success=True)
                timeline.mark(hot_op,'all_added_ranks_ready')
                pending_service=dict(frame=frame,operation_id=hot_op,**action,migration=migration)
                report['actions'].append(pending_service)
            atomic_json(args.output_dir/'report.json',report)
            print(f'frame={frame} workload={index} queued={len(queue)} action={action["kind"]} U={occupancy["worker_compute_utilisation"]}',flush=True)
            frame+=1
        # Queue exhaustion automatically releases the replica. Recheck output
        # and zero helper expert work after that actual action.
        if controller.bindings: raise RuntimeError('controller retained a replica after backlog drained')
        output,profiles,_,_=capture(session,workloads[0]['embed_out'],args.gpus,timeout_ms=args.timeout_ms)
        from tapid.bench.moe_acceptance import expert_job_count
        report['retraction_gate']=dict(output=compare(output,workloads[0]['layer.0.residual_out']),
            bitwise_identity=multi.bitwise_sha256(output)==baseline_digests[0],helpers_idle=expert_job_count(profiles[1])==0)
        clocks_after=[probe.calibrate(gpu) for gpu in args.gpus]
        report['clocks']=dict(before=clocks_before,after=clocks_after)
        for action in report['actions']:
            if action['kind']=='replicate' and 'first_compute_device_ns' in action:
                low,high=probe.map_event(action['first_compute_device_ns'],clocks_before[1],clocks_after[1])
                timeline.mark(action['operation_id'],'first_helper_compute_begin',t_ns=high,t_lower_ns=low)
                timeline.mark(action['operation_id'],'all_added_ranks_compute_begin',t_ns=high,t_lower_ns=low)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference-dir','lib','clock-lib','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs=2,required=True)
    p.add_argument('--tokens',type=int,default=64)
    p.add_argument('--quota',type=int,default=2)
    p.add_argument('--cycles',type=int,default=10)
    p.add_argument('--phase-requests',type=int,default=8)
    p.add_argument('--work-slabs',type=int,default=16)
    p.add_argument('--recv-ring-depth',type=int,default=2)
    p.add_argument('--timeout-ms',type=int,default=120000)
    p.add_argument('--alpha',type=float,default=.75)
    p.add_argument('--cooldown-ms',type=float,default=50)
    p.add_argument('--hbm-reserve-mib',type=int,default=256)
    p.add_argument('--workload-dir',type=Path,help='reuse independently captured, hash-verified HF inputs/outputs')
    args=p.parse_args()
    if (args.cycles<1 or args.phase_requests<args.quota or args.quota<1 or len(set(args.gpus))!=2
            or args.gpus[0]!=0):p.error('positive cycles, phase >= quota, and logical source GPU 0 required')
    if args.output_dir.exists():raise FileExistsError('use a fresh result directory')
    args.output_dir.mkdir(parents=True)
    report=dict(schema='tapid.qwen35_122b.hot_loop.v1',status='running',stage='preflight',passed=False,frames=[],actions=[])
    timeline=Timeline(args.output_dir/'events.jsonl')
    try:run(args,report,timeline)
    except BaseException as error:
        report.update(status='failed',error=dict(type=type(error).__name__,message=str(error),stage=report['stage']))
        raise
    else:
        gate=report['retraction_gate']
        replicas=[action for action in report['actions'] if action['kind']=='replicate']
        control_gate=dict(
            distinct_served_experts=len({(a['decision']['layer'],a['decision']['expert']) for a in replicas if 'served_frame' in a}),
            all_publications_served=bool(replicas) and all('served_frame' in a for a in replicas),
            automatic_hotspot_retractions=sum(a.get('reason')=='hotspot_shift' for a in report['actions']),
            automatic_backlog_retractions=sum(a.get('reason')=='backlog_drained' for a in report['actions']))
        control_gate['passed']=(control_gate['distinct_served_experts']>=2 and control_gate['all_publications_served'] and
            control_gate['automatic_hotspot_retractions']>0 and control_gate['automatic_backlog_retractions']==1)
        report.update(status='completed',stage='complete',control_gate=control_gate,
            passed=control_gate['passed'] and gate['output']['passed'] and gate['bitwise_identity'] and gate['helpers_idle'])
    finally:
        report['metrics']=analyse(timeline.events,budget_ms=10,min_samples=20)
        atomic_json(args.output_dir/'report.json',report)
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
