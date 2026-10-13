#!/usr/bin/env python3
"""Additional per-PR ablations; preserve the original October 13 evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import ablate
import bench
import bench_native

ORIGINAL_OUT=ablate.OUT
ORIGINAL_SRC=ablate.SRC
OUT=ORIGINAL_OUT/'supplement'
SRC=ablate.BASE/'src-precision-ablation-supplement-20261013'
EXISTING=('full','no_gdn_operands','no_gdn_chunk','no_gdn','no_attention','no_expert_ffn','no_combine')
NEW={
    'full_patch_control':dict(ablate.flags(),ABLATION_TOPK_TIES=1),
    'no_router_norm':dict(ablate.flags(r=0),ABLATION_TOPK_TIES=1),
    'no_topk_ties':dict(ablate.flags(),ABLATION_TOPK_TIES=0),
}
VARIANTS={**{n:ablate.VARIANTS[n] for n in EXISTING},**NEW}
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-a5cde4be-5c7b-eaf0-a2a6-3602e57d808d',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_MODULE_LOADING='EAGER',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
    PYTHONDONTWRITEBYTECODE='1',LD_PRELOAD='/usr/lib/x86_64-linux-gnu/libstdc++.so.6')
ENV.pop('PYTORCH_CUDA_ALLOC_CONF',None)

def setup():
    assert not OUT.exists() and not SRC.exists(),'do not overwrite an experiment'
    OUT.mkdir(parents=True)
    shutil.copytree(ORIGINAL_SRC,SRC)
    source_manifest=ablate.modules()
    before=source_manifest(SRC,build_only=True)
    assert before['sha256']=='f4b5d0516aa96c088c8a9073ed808cf94e35c786df189b6c40f11cc5f52cd7a4'
    diffs=[]
    path=SRC/'Makefile';old=path.read_text()
    new=old.replace('ABLATION_EXPERT_FFN ?= $(MOE_HF_FFN)\n',
        'ABLATION_EXPERT_FFN ?= $(MOE_HF_FFN)\nABLATION_TOPK_TIES ?= $(MOE_HF_FFN)\n',1)
    new=new.replace('-DTAPID_ABLATION_EXPERT_FFN=$(ABLATION_EXPERT_FFN)',
        '-DTAPID_ABLATION_EXPERT_FFN=$(ABLATION_EXPERT_FFN) -DTAPID_ABLATION_TOPK_TIES=$(ABLATION_TOPK_TIES)',1)
    assert new!=old;path.write_text(new)
    diffs.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/Makefile',tofile='b/Makefile'))
    path=SRC/'models/workerop/qwen3_5_122b_moe/router_topk.cu';old=path.read_text()
    guard='#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN\n        qwen35_122b::accuracy::Topk256Eight(logits,top_val,top_id);'
    assert old.count(guard)==1
    new=old.replace(guard,'#if defined(TAPID_ABLATION_TOPK_TIES) && TAPID_ABLATION_TOPK_TIES\n        qwen35_122b::accuracy::Topk256Eight(logits,top_val,top_id);')
    path.write_text(new)
    diffs.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
        fromfile='a/'+path.relative_to(SRC).as_posix(),tofile='b/'+path.relative_to(SRC).as_posix()))
    (OUT/'ablation_topk.patch').write_text(''.join(diffs))
    ablate.save(OUT/'experiment.json',dict(phase='prefill',pr_head=ablate.CONTROL,variants=VARIANTS,
        original_experimental_source=before,supplement_source=source_manifest(SRC,build_only=True),
        new_variants=list(NEW),existing_variants=list(EXISTING),gpu_uuid=ENV['CUDA_VISIBLE_DEVICES'],
        semantics='same resident four-layer native C-ABI protocol; independent tie-only guard; router0 restores the legacy row router and normalization as a group, and its warp-only HF tie helper is inapplicable; does not measure any intermediate PR head',
        accuracy_semantics='new variants use the original every-layer gate and actual native propagation, then continue rejected T1024 outputs to final norm; old-variant accuracy evidence is reused by exact library SHA'))
    builds=OUT/'builds';builds.mkdir()
    for name in EXISTING:(builds/name).symlink_to(ORIGINAL_OUT/'builds'/name,target_is_directory=True)
    print('SUPPLEMENT PREPARED',flush=True)

def configure_build():
    ablate.SRC=SRC;ablate.OUT=OUT;ablate.VARIANTS=NEW

def prepare_and_build():
    setup();configure_build()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name in pool.map(ablate.build,NEW):print('SUPPLEMENT BUILD',name,flush=True)

def child(name,round_no):
    source=SRC if name in NEW else ORIGINAL_SRC
    bench.SRC=source;ablate.SRC=source;bench.OUT=OUT;bench.VARIANTS=VARIANTS
    sys.path[:0]=[str(source),str(source/'python'),str(source/'tests/st/real_weights')]
    import qwen35_122b_native_common
    qwen35_122b_native_common.submit_fetch=bench_native.fast_submit_fetch
    bench.child(name,round_no)
    path=OUT/'performance'/f'round-{round_no}'/name/'report.json'
    r=json.loads(path.read_text())
    r.update(schema='tapid.moe.native_prefill_supplement.v1',
        fetch_materialization='public tapid_fetch into preallocated contiguous CPU F32; no Python output float list or Torch construction in timing',
        source_path=str(source),source_sha256=ablate.modules()(source,build_only=True)['sha256'])
    ablate.save(path,r)

def performance():
    report=dict(status='running',phase='prefill',random_seed=20261014,samples_per_case=21,rounds=[],variants=list(VARIANTS))
    for round_no in range(3):
        names=list(VARIANTS);random.Random(20261014+round_no).shuffle(names)
        report['rounds'].append(dict(index=round_no,order=names,completed=[]))
        ablate.save(OUT/'benchmark_suite.json',report)
        for name in names:
            with (OUT/f'bench-round{round_no}-{name}.log').open('w') as log:
                result=subprocess.run([str(ablate.PY),'-u',__file__,'child','--variant',name,'--round',str(round_no)],
                    env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
            if result.returncode:raise RuntimeError(f'benchmark failed: {name} round {round_no}')
            report['rounds'][-1]['completed'].append(name);ablate.save(OUT/'benchmark_suite.json',report)
            print('SUPPLEMENT BENCH PASS',round_no,name,flush=True)
    report.update(status='completed',passed=True);ablate.save(OUT/'benchmark_suite.json',report)

def accuracy():
    configure_build()
    for name in NEW:
        ablate.save(OUT/'accuracy_status.json',dict(status='running',variant=name,phase='prefill'))
        passed=ablate.accuracy(name)
        if name=='full_patch_control' and not passed:raise RuntimeError('new default-on control failed')
        ablate.continue_long(name)
    ablate.save(OUT/'accuracy_status.json',dict(status='completed',phase='prefill'))

def run():
    os.environ.update(ENV)
    os.environ.pop('PYTORCH_CUDA_ALLOC_CONF',None)
    OUT.mkdir(parents=True,exist_ok=True)
    with (ORIGINAL_OUT.parent/'precision_ablation_gpu3.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert json.loads((ORIGINAL_OUT/'native_latency_status.json').read_text())['status']=='completed'
        ablate.save(OUT/'status.json',dict(status='running',phase='prefill',stage='native_performance'))
        performance()
        ablate.save(OUT/'status.json',dict(status='running',phase='prefill',stage='full48_accuracy'))
        accuracy()
        ablate.save(OUT/'status.json',dict(status='completed',phase='prefill'))
    print('SUPPLEMENT COMPLETE',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare-build','run','child'])
    p.add_argument('--variant',choices=list(VARIANTS));p.add_argument('--round',type=int,default=0)
    a=p.parse_args()
    if a.action=='prepare-build':prepare_and_build()
    elif a.action=='child':child(a.variant,a.round)
    else:run()

if __name__=='__main__':main()
