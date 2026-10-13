#!/usr/bin/env python3
"""Isolated prefill precision ablations of the posted PR stack; no PR edits."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path('/datapool/BESTTOOLBOX/gpu-daemon')
SRC = BASE/'src-precision-ablation-variants-20261013'
OUT = BASE/'data/results/precision_ablation_20261013'
PY = BASE/'.conda/bin/python'
CCCL = BASE/'toolchain/cccl/nvidia/cuda_cccl/include'
CHECKPOINT = BASE/'data/Qwen3.5-122B-A10B'
REFERENCE = BASE/'data/reference48'
CONTROL = '7cb27b743abe75ab74adb41277d2276c0af60ce3'

def flags(g=1,c=1,a=1,m=1,e=1,o=1,p=8,r=5):
    return dict(GDN_HF_OPERANDS=g,GDN_HF_CHUNK=c,FA_HF_OPERANDS=a,MOE_HF_FFN=m,
                ABLATION_EXPERT_FFN=e,ABLATION_MOE_ORDER=o,EP_SUM_PREFIX=p,ROUTER_ACCUM=r)

VARIANTS = {
    'full': flags(),
    'order_only_router5': flags(g=0,c=0,a=0,m=0,e=0,o=1,p=8),
    'order_only_router0': flags(g=0,c=0,a=0,m=0,e=0,o=1,p=8,r=0),
    'legacy_router5': flags(g=0,c=0,a=0,m=0,e=0,o=0,p=0),
    'no_gdn_operands': flags(g=0),
    'no_gdn_chunk': flags(c=0),
    'no_gdn': flags(g=0,c=0),
    'no_attention': flags(a=0),
    'no_expert_ffn': flags(e=0),
    'no_combine': flags(o=0,p=0),
}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)

def modules():
    sys.path.insert(0,str(SRC/'python'))
    from tapid.bench.moe_acceptance import source_manifest
    return source_manifest

def patch_source():
    source_manifest=modules()
    original=source_manifest(SRC,build_only=True)
    assert original['sha256']=='3dd4f0bb8cb30e97b41a02a0e2a8712ee7adff80348d6a5fd3a7ccc44d18f766'
    changes=[]
    path=SRC/'Makefile';before=path.read_text()
    after=before.replace('MOE_HF_FFN ?= 0\n','MOE_HF_FFN ?= 0\nABLATION_MOE_ORDER ?= $(MOE_HF_FFN)\nABLATION_EXPERT_FFN ?= $(MOE_HF_FFN)\n',1)
    after=after.replace('-DTAPID_MOE_HF_FFN=$(MOE_HF_FFN)','-DTAPID_MOE_HF_FFN=$(MOE_HF_FFN) -DTAPID_ABLATION_MOE_ORDER=$(ABLATION_MOE_ORDER) -DTAPID_ABLATION_EXPERT_FFN=$(ABLATION_EXPERT_FFN)',1)
    assert before!=after;path.write_text(after);changes.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/Makefile',tofile='b/Makefile'))
    path=SRC/'models/workerop/qwen3_5_122b_moe/router_topk.cu';before=path.read_text()
    old='#if !defined(TAPID_MOE_HF_FFN) || !TAPID_MOE_HF_FFN'
    assert before.count(old)==1
    after=before.replace(old,'#if !defined(TAPID_ABLATION_MOE_ORDER) || !TAPID_ABLATION_MOE_ORDER')
    path.write_text(after);changes.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+path.relative_to(SRC).as_posix(),tofile='b/'+path.relative_to(SRC).as_posix()))
    path=SRC/'models/workerop/qwen3_5_122b_moe/moe_expert.cu';before=path.read_text()
    assert before.count('TAPID_MOE_HF_FFN')==6
    after=before.replace('TAPID_MOE_HF_FFN','TAPID_ABLATION_EXPERT_FFN')
    path.write_text(after);changes.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+path.relative_to(SRC).as_posix(),tofile='b/'+path.relative_to(SRC).as_posix()))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'ablation_switches.patch').write_text(''.join(changes))
    native=source_manifest(SRC,build_only=True)
    save(OUT/'experiment.json',dict(phase='prefill',pr_head=CONTROL,original_native_source=original,
        experimental_native_source=native,variants=VARIANTS,physical_gpu=3,
        gpu_uuid='GPU-a5cde4be-5c7b-eaf0-a2a6-3602e57d808d',atol=.01,rtol=.01,
        semantics='current functional/runtime stack held fixed; router5 retained unless explicitly router0; independent switches isolate ordinal/combine and expert kernels; no golden IDs or HF intermediate outputs supplied to native propagation'))
    print('Prepared independent ablation switches',native['sha256'],flush=True)

def build(name):
    f=dict(MODEL='qwen3_5_122b_moe',ARCH='sm_80',WORKERS=80,MAX_DEVICES=8,MAX_TOKENS=10240,
        TOKEN_BUFFERS=15,GDN_ACCUM=0,WORKER_TIMELINE=0,EP_ROUTE_DEBUG=0,CCCL_INCLUDE=str(CCCL),**VARIANTS[name])
    directory=OUT/'builds'/name
    if directory.exists():raise FileExistsError(directory)
    directory.mkdir(parents=True)
    f['BUILD_DIR']=str(directory)
    command=['make','-j4',*[f'{k}={v}' for k,v in f.items()],'tapid-profile-pyshim']
    before=modules()(SRC,build_only=True)
    start=time.monotonic()
    env=dict(os.environ,PATH='/usr/local/cuda-12.6/bin:'+os.environ['PATH'],CUDA_HOME='/usr/local/cuda-12.6')
    with (directory/'build.log').open('w') as log:
        result=subprocess.run(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        save(directory/'failure.json',dict(returncode=result.returncode,command=command))
        raise RuntimeError(name+' build failed')
    assert before==modules()(SRC,build_only=True),'sources changed during compilation'
    lib=directory/'libtapid_profile_py.so'
    save(lib.with_suffix('.build.json'),dict(schema='tapid.moe.build.v1',flags=f,command=command,
        built_at_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-start,
        build_source_sha256=before['sha256'],build_sources=before['files'],library_sha256=sha(lib),build_log_sha256=sha(directory/'build.log')))
    print('BUILD PASS',name,round(time.monotonic()-start,1),'s',flush=True)
    return name

def accuracy(name):
    lib=OUT/'builds'/name/'libtapid_profile_py.so'
    seal=json.loads(lib.with_suffix('.build.json').read_text())
    assert seal['library_sha256']==sha(lib) and seal['build_source_sha256']==modules()(SRC,build_only=True)['sha256']
    directory=OUT/'accuracy'/name
    if directory.exists():raise FileExistsError(directory)
    directory.mkdir(parents=True)
    report=dict(schema='tapid.moe.precision_ablation.v1',phase='prefill',variant=name,flags=VARIANTS[name],
        library_sha256=sha(lib),reference_manifest_sha256=sha(REFERENCE/'manifest.json'),layers_requested=48,
        token_lengths=[4,32,64,1024],repeats=2,atol=.01,rtol=.01,status='running',passed=False,
        stop_rule='first elementwise-tolerance/finite/repeat failure proves the every-layer gate fails; continue through router-only mismatches',
        completed_layers=0,cases={},first_router_set_mismatch=None,first_router_order_mismatch=None)
    save(directory/'report.json',report)
    script=SRC/'tests/st/real_weights/qwen35_122b_streamed.py'
    for layer in range(48):
        command=[str(PY),'-u',str(script),'--child-layer',str(layer),'--checkpoint',str(CHECKPOINT),
            '--reference-dir',str(REFERENCE),'--lib',str(lib),'--layers','48','--gpu','0',
            '--token-lengths','4,32,64,1024','--repeats','2','--candidate','hf-moe-ffn',
            '--work-slabs','9','--timeout-ms','180000','--output-dir',str(directory)]
        with (directory/f'layer-{layer}.log').open('w') as log:
            result=subprocess.run(command,cwd=SRC,stdout=log,stderr=subprocess.STDOUT,timeout=360)
        if result.returncode:
            report.update(status='runtime_failed',runtime_error_layer=layer,returncode=result.returncode)
            save(directory/'report.json',report);print('ACCURACY RUNTIME FAIL',name,layer,flush=True);return False
        result=json.loads((directory/f'layer-{layer}.json').read_text())
        failures=[]
        for key,entry in result['cases'].items():
            report['cases'].setdefault(key,dict(layers={},final=None))['layers'][str(layer)]=entry['layer']
            report['cases'][key]['final']=entry['final']
            output=entry['layer']['output']
            assert sha(entry['layer']['raw_output'])==output['sha256']
            if not output['passed'] or not output['finite']:failures.append(dict(case=key,layer=layer,output=output))
            if entry['layer']['router_set_mismatch_rows'] and report['first_router_set_mismatch'] is None:
                report['first_router_set_mismatch']=dict(layer=layer,case=key,rows=entry['layer']['router_set_mismatch_rows'])
            if entry['layer']['router_order_mismatch_rows'] and report['first_router_order_mismatch'] is None:
                report['first_router_order_mismatch']=dict(layer=layer,case=key,rows=entry['layer']['router_order_mismatch_rows'])
        for tokens in report['token_lengths']:
            entries=[report['cases'][f'{tokens}-r{r}']['layers'][str(layer)]['output'] for r in range(2)]
            if len({e['sha256'] for e in entries})!=1:failures.append(dict(layer=layer,tokens=tokens,repeat_identity=False))
        report['completed_layers']=layer+1
        if failures:
            report.update(status='stopped_at_first_numerical_failure',first_failures=failures,
                          remaining_layers_unexecuted=47-layer)
            save(directory/'report.json',report)
            print('ACCURACY FAIL',name,'layer',layer,'max_abs',max(f.get('output',{}).get('max_abs',0) for f in failures),flush=True)
            return False
        save(directory/'report.json',report)
        print('ACCURACY LAYER PASS',name,layer,flush=True)
    final=all(c['final']['passed'] and c['final']['finite'] for c in report['cases'].values())
    identity=all(len({report['cases'][f'{t}-r{r}']['final']['sha256'] for r in range(2)})==1 for t in report['token_lengths'])
    report.update(status='completed',passed=final and identity,final_numerical_passed=final,final_repeat_identity=identity)
    save(directory/'report.json',report)
    print('ACCURACY COMPLETE',name,report['passed'],flush=True)
    return report['passed']

def continue_long(name):
    """After a failed layer, measure the final long output without hiding failure."""
    directory=OUT/'accuracy'/name
    path=directory/'report.json'
    report=json.loads(path.read_text())
    if report['status']!='stopped_at_first_numerical_failure':return
    if (directory/'first_gate_failure.json').exists():raise RuntimeError('continuation already attempted')
    save(directory/'first_gate_failure.json',report)
    lengths=sorted({int(v['case'].split('-r')[0]) for v in report['first_failures'] if 'case' in v}|{1024})
    first=report['completed_layers']
    report.update(status='continuing_failed_long_input',continuation_token_lengths=lengths,
        continuation_semantics='preserve original every-layer failure; propagate actual saved native outputs to final norm; short non-failing cases stay partial')
    save(path,report)
    lib=OUT/'builds'/name/'libtapid_profile_py.so'
    for layer in range(first,48):
        command=[str(PY),'-u',str(SRC/'tests/st/real_weights/qwen35_122b_streamed.py'),
            '--child-layer',str(layer),'--checkpoint',str(CHECKPOINT),'--reference-dir',str(REFERENCE),
            '--lib',str(lib),'--layers','48','--gpu','0','--token-lengths',','.join(map(str,lengths)),
            '--repeats','2','--candidate','hf-moe-ffn','--work-slabs','9','--timeout-ms','180000','--output-dir',str(directory)]
        with (directory/f'layer-{layer}.log').open('w') as log:
            result=subprocess.run(command,cwd=SRC,stdout=log,stderr=subprocess.STDOUT,timeout=360)
        if result.returncode:
            report.update(status='continuation_runtime_failed',runtime_error_layer=layer,returncode=result.returncode)
            save(path,report);raise RuntimeError(name+' continuation failed')
        result=json.loads((directory/f'layer-{layer}.json').read_text())
        for key,entry in result['cases'].items():
            report['cases'][key]['layers'][str(layer)]=entry['layer']
            report['cases'][key]['final']=entry['final']
            assert sha(entry['layer']['raw_output'])==entry['layer']['output']['sha256']
        report['completed_layers']=layer+1
        report['completed_layers_per_case']={k:len(c['layers']) for k,c in report['cases'].items()}
        save(path,report)
        print('CONTINUE FAILED INPUT',name,layer,flush=True)
    report['final_numerical']={str(t):{f'r{r}':report['cases'][f'{t}-r{r}']['final'] for r in range(2)} for t in lengths}
    report.update(status='completed_long_after_layer_failure',passed=False,
        final_long_repeat_identity=all(len({report['cases'][f'{t}-r{r}']['final']['sha256'] for r in range(2)})==1 for t in lengths))
    save(path,report)
    print('LONG FINAL',name,{t:{k:v for k,v in values['r0'].items() if k in ('max_abs','rel_rms','mismatched_elements','passed','finite')} for t,values in report['final_numerical'].items()},flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','build','accuracy'])
    p.add_argument('variants',nargs='*')
    a=p.parse_args()
    if a.action=='prepare':patch_source();return 0
    variants=a.variants or list(VARIANTS)
    assert all(v in VARIANTS for v in variants)
    if a.action=='build':
        with ThreadPoolExecutor(max_workers=3) as pool:
            for future in as_completed([pool.submit(build,name) for name in variants]):future.result()
        return 0
    for name in variants:accuracy(name)
    return 0

if __name__=='__main__':raise SystemExit(main())
