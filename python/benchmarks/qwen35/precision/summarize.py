#!/usr/bin/env python3
"""Collect measured precision/performance facts without promoting partial runs."""
import argparse
from pathlib import Path
import json
import statistics
import tarfile
from ablate import OUT,VARIANTS,save,sha


def pct(values, fraction):
    values=sorted(values);p=(len(values)-1)*fraction;lo=int(p);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(p-lo)


def summarize():
    summary=dict(schema='tapid.precision_ablation.summary.v1',phase='prefill',
        platform=(json.loads((OUT/'summary.json').read_text())['platform'] if (OUT/'summary.json').is_file()
                  else __import__('settings').GPU_LABEL),accuracy={},performance={},
        full48_latency_measured=False,eight_gpu_execution=False)
    for name in VARIANTS:
        path=OUT/'accuracy'/name/'report.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        entry={k:r.get(k) for k in ('status','passed','completed_layers','first_failures',
            'first_router_set_mismatch','first_router_order_mismatch','final_numerical',
            'final_long_repeat_identity','token_lengths','flags','library_sha256')}
        entry['case_layer_coverage']={k:len(c['layers']) for k,c in r['cases'].items()}
        entry['finals']={k:c['final'] for k,c in r['cases'].items() if c.get('final')}
        entry['report_sha256']=sha(path)
        summary['accuracy'][name]=entry
    for name in VARIANTS:
        reports=[OUT/'performance'/f'round-{i}'/name/'report.json' for i in range(3)]
        if not all(p.exists() for p in reports):continue
        rs=[json.loads(p.read_text()) for p in reports]
        if not all(r.get('completed') for r in rs):continue
        cases={}
        for case in rs[0]['cases']:
            vals=[v for r in rs for v in r['cases'][case]['wall_ms']]
            assert len(vals)==21
            ops={}
            for r in rs:
                for op,data in r['cases'][case]['profile']['worker']['ops'].items():
                    assert data['jobs_seen']==data['body']['count']
                    ops.setdefault(op,[]).append(data['body']['total_ns']/1e6)
            cases[case]=dict(unprofiled_wall_ms=vals,median_ms=statistics.median(vals),
                p95_ms=pct(vals,.95),round_medians_ms=[r['cases'][case]['wall_median_ms'] for r in rs],
                worker_op_body_sum_ms={op:statistics.median(v) for op,v in ops.items()},
                worker_op_body_raw_ms=ops,all_four_layer_golden_checks_passed=all(r['cases'][case]['numerical']['passed'] for r in rs),
                repeat_byte_identity=all(r['cases'][case]['repeat_identity'] for r in rs))
        summary['performance'][name]=cases
    if 'full' in summary['performance']:
        for name,cases in summary['performance'].items():
            for case,data in cases.items():
                base=summary['performance']['full'][case]
                data['wall_ratio_vs_full']=data['median_ms']/base['median_ms']
                data['paired_round_wall_ratio_vs_full']=[v/b for v,b in zip(data['round_medians_ms'],base['round_medians_ms'])]
    summary['all_performance_variants_complete']=len(summary['performance'])==len(VARIANTS)
    summary['native_performance']={}
    for name in ('full','no_gdn','no_attention'):
        paths=[OUT/'native_latency/performance'/f'round-{i}'/name/'report.json' for i in range(3)]
        if not all(p.exists() for p in paths):continue
        rs=[json.loads(p.read_text()) for p in paths]
        if not all(r.get('completed') and r.get('fetch_materialization') for r in rs):continue
        cases={}
        for case in rs[0]['cases']:
            vals=[v for r in rs for v in r['cases'][case]['wall_ms']]
            assert len(vals)==21
            ops={}
            for r in rs:
                for op,data in r['cases'][case]['profile']['worker']['ops'].items():
                    assert data['jobs_seen']==data['body']['count']
                    ops.setdefault(op,[]).append(data['body']['total_ns']/1e6)
            cases[case]=dict(native_wall_ms=vals,median_ms=statistics.median(vals),p95_ms=pct(vals,.95),
                round_medians_ms=[r['cases'][case]['wall_median_ms'] for r in rs],
                worker_op_body_sum_ms={op:statistics.median(v) for op,v in ops.items()},
                worker_op_body_raw_ms=ops,
                numerical_passed=all(r['cases'][case]['numerical']['passed'] for r in rs),
                repeat_byte_identity=all(r['cases'][case]['repeat_identity'] for r in rs))
        summary['native_performance'][name]=cases
    summary['native_performance_complete']=len(summary['native_performance'])==3
    control=OUT/'full_control/report.json'
    if control.exists():
        r=json.loads(control.read_text());summary['unmodified_pr_harness_control']={k:r.get(k) for k in ('passed','status','completed_layers','library_sha256','build_source_verified')}
    identity=OUT/'full_control/identity-audit.json'
    if identity.exists():
        r=json.loads(identity.read_text());summary['control_saved_identity']={k:{x:v[x] for x in ('all_repeats_bitwise_identical','all_hf_bitwise_identical')} for k,v in r['cases'].items()}
    save(OUT/'summary.json',summary)
    return summary


def bundle():
    archive=OUT/'reports.tar.gz'
    selected=[]
    for f in OUT.rglob('*'):
        if not f.is_file() or f.name in ('reports.tar.gz','reports.tar.gz.sha256'):continue
        if f.suffix not in ('.json','.log','.py','.md','.patch'):continue
        if 'o-profilepy' in f.parts:continue
        selected.append(f)
    with tarfile.open(archive,'w:gz') as t:
        for f in selected:t.add(f,arcname=f.relative_to(OUT).as_posix(),recursive=False)
    archive.with_name(archive.name+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    return archive


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',action='store_true');a=p.parse_args()
    s=summarize()
    print(json.dumps({name:{k:v[k] for k in ('status','passed','completed_layers')} for name,v in s['accuracy'].items()},indent=2))
    print('Performance complete:',s['all_performance_variants_complete'])
    print('Native C ABI timing complete:',s['native_performance_complete'])
    if a.bundle:print(bundle())
