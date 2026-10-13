#!/usr/bin/env python3
"""Warm prefill timings and WorkerOP body times, separate from precision gates."""
import argparse
from datetime import datetime,timezone
import json
import random
import statistics
import subprocess
import sys
import time

from ablate import BASE,SRC,OUT,PY,CHECKPOINT,REFERENCE,VARIANTS,sha,save,modules

def gpu_state():
    command=['nvidia-smi','--query-gpu=index,uuid,memory.free,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu','--format=csv,noheader']
    return subprocess.run(command,capture_output=True,text=True,check=True).stdout

def child(name,round_no):
    sys.path[:0]=[str(SRC),str(SRC/'python'),str(SRC/'tests/st/real_weights')]
    import torch
    from safetensors import safe_open
    from tapid.bench.abi import Abi
    from tapid.bench.session import Session,Deployment
    from tapid.bench.pipeline import Node,Pipeline
    from tapid.bench.core_profile import profile_to_dict
    from models.model_assembly.qwen3_5_122b_moe import loader
    from qwen35_122b_native_common import submit_fetch,compare
    from qwen35_122b_g2_multi import bitwise_sha256
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    lib=OUT/'builds'/name/'libtapid_profile_py.so'
    build=json.loads(lib.with_suffix('.build.json').read_text())
    assert build['library_sha256']==sha(lib) and build['build_source_sha256']==modules()(SRC,build_only=True)['sha256']
    directory=OUT/'performance'/f'round-{round_no}'/name
    assert not directory.exists()
    directory.mkdir(parents=True)
    abi=Abi(lib)
    manifest=json.loads((REFERENCE/'manifest.json').read_text())
    fixtures={}
    for tokens in (64,1024):
        entry=manifest['artifacts'][str(tokens)]
        assert sha(REFERENCE/entry['file'])==entry['sha256']
        with safe_open(str(REFERENCE/entry['file']),framework='pt',device='cpu') as f:
            embed=f.get_tensor('embed_out');prev=f.get_tensor('layer.2.residual_out')
            fixtures[tokens]={
                'four_layer':(embed,f.get_tensor('layer.3.residual_out')),
                'gdn_layer0':(embed,embed+f.get_tensor('layer.0.mixer_out')),
                'attention_layer3':(prev,prev+f.get_tensor('layer.3.mixer_out'))}
    before=gpu_state()
    model=loader.stream_loaded_model(CHECKPOINT,[0],num_layers=4)
    programs={
        'four_layer':loader.ep_pipeline(abi,through_layer=3,stop='moe',num_layers=4),
        'gdn_layer0':Pipeline([Node('qwen35_122b_gdn_mixer',0)],abi),
        'attention_layer3':Pipeline([Node('qwen35_122b_fa_mixer',3)],abi)}
    report=dict(schema='tapid.moe.prefill_ablation_performance.v1',phase='prefill',variant=name,round=round_no,
        physical_gpu=__import__("settings").GPU_LABEL,worker_count=80,library_sha256=sha(lib),flags=VARIANTS[name],
        reference_manifest_sha256=sha(REFERENCE/'manifest.json'),gpu_state_before=before,
        semantics='fresh process per variant/round; weights/runtime setup excluded; fixed prefill input; unprofiled submit-to-fetch host wall; separate all-job WorkerOP capture; four real layers only, not full48 latency',
        isolated_mixer_semantics='GDN uses identical HF embedding; attention uses identical saved HF L2 output ONLY for microbench, not for full-model precision propagation',
        warmups=2,unprofiled_samples_per_case=7,profiled_samples_per_case=1,cases={})
    plan=Deployment(inflight_quota=1)
    with Session([0],synthetic_experts=False,abi=abi,work_slabs=9,recv_ring_depth=1) as session:
        session.load_model(programs['four_layer'],lambda _:model,plan,timeout_ms=180000)
        kinds=list(programs)
        random.Random(20261013+round_no).shuffle(kinds)
        for kind in kinds:
            session.load_program(programs[kind].payload(),plan,timeout_ms=180000)
            lengths=(64,1024) if round_no%2==0 else (1024,64)
            for tokens in lengths:
                incoming,golden=fixtures[tokens][kind]
                session.reset_core_profile(0,0)
                for _ in range(2):submit_fetch(session,incoming,timeout_ms=180000)
                walls=[];digests=[];numeric=None
                for repeat in range(7):
                    start=time.perf_counter_ns()
                    actual=submit_fetch(session,incoming,timeout_ms=180000)
                    walls.append((time.perf_counter_ns()-start)/1e6)
                    digests.append(bitwise_sha256(actual))
                    if numeric is None:numeric=compare(actual,golden)
                    if not torch.isfinite(actual).all():raise ValueError('non-finite benchmark output')
                session.reset_core_profile(3,0)
                profiled=submit_fetch(session,incoming,timeout_ms=180000)
                session.finish_core_profile_window(0)
                profile=profile_to_dict(session.read_core_profile(0),session.registry())
                assert bitwise_sha256(profiled)==digests[0],'profiling changed output'
                operations=profile['worker']['ops']
                assert all(op['jobs_seen']==op['body']['count'] for op in operations.values()),'not all WorkerOP bodies sampled'
                record=dict(wall_ms=walls,wall_median_ms=statistics.median(walls),numerical=numeric,
                    repeat_identity=len(set(digests))==1,output_sha256=digests[0],profile=profile,
                    gpu_state_after=gpu_state())
                if not record['repeat_identity']:raise ValueError('benchmark repeat bytes differ')
                report['cases'][f'{kind}-T{tokens}']=record
                save(directory/'report.json',report)
                print('BENCH',round_no,name,kind,tokens,round(record['wall_median_ms'],3),'ms',flush=True)
    report.update(completed=True,completed_utc=datetime.now(timezone.utc).isoformat())
    save(directory/'report.json',report)

def run_all():
    # A first failed layer rejects the original gate, but the user also needs
    # the actual final-output error. Finish failed long cases before timings.
    from ablate import continue_long
    for name in VARIANTS:
        save(OUT/'long_completion_status.json',dict(status='running',variant=name,phase='prefill'))
        continue_long(name)
    save(OUT/'long_completion_status.json',dict(status='completed',phase='prefill'))
    report=dict(schema='tapid.moe.prefill_benchmark_suite.v1',phase='prefill',status='running',rounds=[],
        random_seed=20261013,variants=list(VARIANTS),sample_count_per_case=21)
    for round_no in range(3):
        names=list(VARIANTS)
        random.Random(20261013+round_no).shuffle(names)
        report['rounds'].append(dict(index=round_no,order=names,completed=[]))
        save(OUT/'benchmark_suite.json',report)
        for name in names:
            # Allocation is private to GPU3; record others but never alter them.
            command=[str(PY),'-u',__file__,'child','--variant',name,'--round',str(round_no)]
            log=OUT/f'bench-round{round_no}-{name}.log'
            with log.open('w') as f:
                p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
            if p.returncode:
                report.update(status='failed',failure=dict(round=round_no,variant=name,returncode=p.returncode))
                save(OUT/'benchmark_suite.json',report)
                raise RuntimeError(f'benchmark {name} failed; see {log}')
            report['rounds'][-1]['completed'].append(name)
            save(OUT/'benchmark_suite.json',report)
            print('BENCH ROUND PASS',round_no,name,flush=True)
    report.update(status='completed',passed=True)
    save(OUT/'benchmark_suite.json',report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['all','child'])
    p.add_argument('--variant',choices=list(VARIANTS))
    p.add_argument('--round',type=int,default=0)
    a=p.parse_args()
    if a.action=='child':child(a.variant,a.round)
    else:run_all()

if __name__=='__main__':main()
