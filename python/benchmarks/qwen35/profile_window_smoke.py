#!/usr/bin/env python3
"""Real-weight prefill Window check: two requests, actual bodies and closed capture."""
from pathlib import Path
import argparse,csv,json,sys,time
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(Path(__file__).parent)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference-dir','lib','clock-lib','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--physical-gpu-label',default='0')
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError('use a fresh output directory')
    from safetensors import safe_open
    import torch
    from tapid.bench.abi import Abi
    from tapid.bench.core_profile import CoreProfileLayout,profile_to_dict
    from tapid.bench.moe_clock import ClockProbe
    from tapid.bench.moe_acceptance import atomic_json,run_provenance
    from tapid.bench.session import Session,Deployment,LoadedModel
    from qwen35_122b_native_common import load_layer,layer_pipeline,submit_fetch,compare,loader
    torch.set_num_threads(4)
    abi=Abi(a.lib);seal=json.loads(a.lib.with_suffix('.build.json').read_text())
    if not seal['flags'].get('WORKER_TIMELINE') or abi.trace_capacity!=65536:
        raise ValueError('WORKER_TIMELINE=1 build with exported 65536 ring is required')
    manifest=json.loads((a.reference_dir/'manifest.json').read_text())
    with safe_open(str(a.reference_dir/manifest['artifacts']['4']['file']),framework='pt',device='cpu') as ref:
        hidden=ref.get_tensor('embed_out');golden=ref.get_tensor('layer.0.residual_out')
    raw=load_layer(a.checkpoint,0)
    dense=loader.build_dense_weights(raw,num_layers=4,layers=[0],include_final=False)
    experts=loader.build_expert_bindings(raw,device=f'cuda:{a.gpu}',num_layers=4,layers=[0])
    del raw
    clock=ClockProbe(a.clock_lib);before=clock.calibrate(a.gpu)
    pipe=layer_pipeline(abi,0)
    model=LoadedModel(dense={0:dense},experts={0:experts})
    a.output_dir.mkdir(parents=True)
    with Session([a.gpu],synthetic_experts=False,abi=abi,work_slabs=9,recv_ring_depth=1) as session:
        session.load_model(pipe,lambda _:model,Deployment(inflight_quota=1),timeout_ms=180000)
        submit_fetch(session,hidden,timeout_ms=180000) # warmup, excluded
        session.reset_core_profile(3,0);session.reset_trace(0)
        start=time.monotonic()
        outputs=[submit_fetch(session,hidden,timeout_ms=180000) for _ in range(2)]
        session.finish_core_profile_window(0)
        wall=time.monotonic()-start
        after=clock.calibrate(a.gpu)
        profile=profile_to_dict(session.read_core_profile(0),session.registry(),wall_seconds=wall,tokens=8)
        intervals=session.read_worker_intervals(0,before,after)
    comparisons=[compare(o,golden) for o in outputs]
    total=sum(row['duration_ns'] for row in intervals)
    ops=profile['worker']['ops']
    aggregate=sum(op['body_total_ns_estimate'] for op in ops.values())
    jobs=sum(op['jobs_seen'] for op in ops.values())
    counts={}
    for row in intervals:counts[row['request']]=counts.get(row['request'],0)+1
    passed=(len(counts)==2 and len(intervals)==jobs and total==aggregate
        and all(c['passed'] and c['finite'] for c in comparisons)
        and len({c['sha256'] for c in comparisons})==1)
    report=dict(schema='tapid.moe.window_smoke.v1',phase='prefill',layers=1,tokens=4,requests=2,
        gpu_name=torch.cuda.get_device_name(a.gpu),physical_gpu=a.physical_gpu_label,
        source=run_provenance(ROOT,a.lib,a.clock_lib,{}),trace_capacity=abi.trace_capacity,
        worker_count=CoreProfileLayout.from_abi(abi).n_workers,actual_body_intervals=len(intervals),
        aggregate_jobs=jobs,interval_body_ns=total,aggregate_body_ns=aggregate,
        requests_observed=counts,comparisons=comparisons,profile=profile,passed=passed)
    atomic_json(a.output_dir/'report.json',report)
    for row in intervals:row.update(phase='prefill',physical_gpu=a.physical_gpu_label)
    with (a.output_dir/'worker_intervals.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(intervals[0]) if intervals else ['rank'],lineterminator='\n')
        writer.writeheader();writer.writerows(intervals)
    print(json.dumps({k:report[k] for k in ('passed','trace_capacity','actual_body_intervals','aggregate_jobs','interval_body_ns','aggregate_body_ns','requests_observed')},indent=2))
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
