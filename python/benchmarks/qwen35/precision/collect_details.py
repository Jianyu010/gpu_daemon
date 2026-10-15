#!/usr/bin/env python3
"""Collect the supplemental measurements and full per-layer numerical tables."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import tarfile

from ablate import OUT,save,sha

def percentile(v,q):
    v=sorted(v);p=(len(v)-1)*q;i=int(p);j=min(i+1,len(v)-1)
    return v[i]+(v[j]-v[i])*(p-i)

def accuracy(path):
    r=json.loads(path.read_text())
    assert r['status'] in ('completed','completed_long_after_layer_failure')
    assert all(len(r['cases'][f'1024-r{i}']['layers'])==48 for i in (0,1))
    assert r['cases']['1024-r0']['final']['sha256']==r['cases']['1024-r1']['final']['sha256']
    return dict(status=r['status'],passed=r['passed'],flags=r['flags'],library_sha256=r['library_sha256'],
        report_sha256=sha(path),first_failures=r.get('first_failures'),
        first_router_set_mismatch=r.get('first_router_set_mismatch'),
        first_router_order_mismatch=r.get('first_router_order_mismatch'),
        case_layer_coverage={k:len(v['layers']) for k,v in r['cases'].items()},
        finals={k:v['final'] for k,v in r['cases'].items() if v.get('final')},
        final_repeat_identical=True)

def performance(root,names):
    result={}
    for name in names:
        paths=[root/'performance'/f'round-{i}'/name/'report.json' for i in range(3)]
        rs=[json.loads(p.read_text()) for p in paths]
        assert all(r.get('completed') and r.get('fetch_materialization') for r in rs)
        cases={}
        for key in rs[0]['cases']:
            records=[r['cases'][key] for r in rs]
            samples=[t for r in records for t in r['wall_ms']]
            assert len(samples)==21 and all(r['repeat_identity'] for r in records)
            body={};counts={}
            for record in records:
                for op,d in record['profile']['worker']['ops'].items():
                    assert d['jobs_seen']==d['body']['count']
                    body.setdefault(op,[]).append(d['body']['total_ns']/1e6)
                    counts.setdefault(op,[]).append(d['jobs_seen'])
            cases[key]=dict(median_ms=statistics.median(samples),p95_ms=percentile(samples,.95),
                samples_ms=samples,round_medians_ms=[r['wall_median_ms'] for r in records],
                numerical_passed=all(r['numerical']['passed'] for r in records),repeat_identical=True,
                output_sha256=[r['output_sha256'] for r in records],
                worker_body_ms={op:statistics.median(v) for op,v in body.items()},
                worker_body_samples_ms=body,worker_job_counts=counts,
                report_sha256=[sha(p) for p in paths],library_sha256=rs[0]['library_sha256'])
        result[name]=cases
    return result

def collect():
    main=OUT/'supplement';prefix=OUT/'supplement_prefix'
    assert json.loads((main/'status.json').read_text())['status']=='completed'
    assert json.loads((prefix/'status.json').read_text())['status']=='completed'
    e=json.loads((main/'experiment.json').read_text())
    pe=json.loads((prefix/'experiment.json').read_text())
    base=json.loads((OUT/'summary.json').read_text())
    result=dict(schema='tapid.precision_pr_details.v1',phase='prefill',date='2026-10-13',
        platform=base['platform'],pr_head=e['pr_head'],original=base,
        supplement_experiment=e,prefix_experiment=pe,
        performance=performance(main,e['variants']),prefix_performance=performance(prefix,pe['variants']),
        accuracy=dict(base['accuracy']),new_accuracy={})
    for name in e['new_variants']:
        value=accuracy(main/'accuracy'/name/'report.json')
        result['accuracy'][name]=value;result['new_accuracy'][name]=value
    result['accuracy']['no_sum_prefix']=accuracy(prefix/'accuracy/no_sum_prefix/report.json')
    result['new_accuracy']['no_sum_prefix']=result['accuracy']['no_sum_prefix']
    # Default-on switch patch must reproduce the existing control bytes in
    # every measured stage as well as the full48 long final output.
    for case in result['performance']['full']:
        original=result['performance']['full'][case]['output_sha256']
        patched=result['performance']['full_patch_control'][case]['output_sha256']
        assert len(set(original+patched))==1
    assert result['accuracy']['full_patch_control']['passed']
    assert result['accuracy']['full_patch_control']['finals']['1024-r0']['sha256']==base['accuracy']['full']['finals']['1024-r0']['sha256']
    original_control=json.loads((OUT/'accuracy/full/report.json').read_text())
    patched_control=json.loads((main/'accuracy/full_patch_control/report.json').read_text())
    for key in original_control['cases']:
        for layer in range(48):
            original=original_control['cases'][key]['layers'][str(layer)]['output']['sha256']
            patched=patched_control['cases'][key]['layers'][str(layer)]['output']['sha256']
            assert original==patched,'default-on patch changed an original layer output'
        assert original_control['cases'][key]['final']['sha256']==patched_control['cases'][key]['final']['sha256']
    result['default_on_patch_control_matches_original']=True
    save(OUT/'details_summary.json',result)
    fields=('variant','tokens','repeat','endpoint','layer','passed','finite','max_abs','rel_rms',
        'mismatched_elements','router_set_mismatch_rows','router_order_mismatch_rows','sha256')
    rows=[]
    for name in result['accuracy']:
        root=prefix if name=='no_sum_prefix' else main if name in e['new_variants'] else OUT
        report=json.loads((root/'accuracy'/name/'report.json').read_text())
        for case,c in report['cases'].items():
            tokens,repeat=case.split('-r')
            for layer,data in sorted(c['layers'].items(),key=lambda v:int(v[0])):
                d=data['output']
                rows.append(dict(variant=name,tokens=tokens,repeat=repeat,endpoint='layer',layer=layer,
                    **{k:d.get(k) for k in ('passed','finite','max_abs','rel_rms','mismatched_elements','sha256')},
                    router_set_mismatch_rows=len(data['router_set_mismatch_rows']),
                    router_order_mismatch_rows=data['router_order_mismatch_rows']))
            if c.get('final'):
                d=c['final'];rows.append(dict(variant=name,tokens=tokens,repeat=repeat,endpoint='final_norm',layer=48,
                    **{k:d.get(k) for k in ('passed','finite','max_abs','rel_rms','mismatched_elements','sha256')}))
        for tokens in (4,32,64,1024):
            a=report['cases'][f'{tokens}-r0'];b=report['cases'][f'{tokens}-r1']
            assert set(a['layers'])==set(b['layers'])
            assert all(a['layers'][layer]['output']['sha256']==b['layers'][layer]['output']['sha256'] for layer in a['layers'])
    with (OUT/'accuracy_by_layer.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    perf_rows=[]
    for suite,data in [('main',result['performance']),('prefix',result['prefix_performance'])]:
        for name,cases in data.items():
            for key,c in cases.items():
                scope,tokens=key.split('-T')
                perf_rows.append(dict(suite=suite,variant=name,scope=scope,tokens=tokens,
                    median_ms=c['median_ms'],p95_ms=c['p95_ms'],samples=21,
                    round0_ms=c['round_medians_ms'][0],round1_ms=c['round_medians_ms'][1],round2_ms=c['round_medians_ms'][2],
                    four_layer_or_mixer_numerical_passed=c['numerical_passed'],repeat_identical=c['repeat_identical']))
    with (OUT/'native_performance_cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(perf_rows[0]),lineterminator='\n');w.writeheader();w.writerows(perf_rows)
    print('Collected',len(result['accuracy']),'accuracy variants,',len(rows),'endpoint rows,',len(perf_rows),'timing cases')
    return result

def bundle():
    archive=OUT/'supplement_reports.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for root in (OUT/'supplement',OUT/'supplement_prefix'):
            for p in root.rglob('*'):
                if p.is_file() and p.suffix in ('.json','.log','.patch') and 'o-profilepy' not in p.parts:
                    t.add(p,arcname=p.relative_to(OUT).as_posix(),recursive=False)
        for p in Path(__file__).parent.glob('*.py'):
            t.add(p,arcname='reproduction_scripts/'+p.name,recursive=False)
        for name in ('supplement_all.log','prefix_supplement.log'):
            p=OUT/name
            if p.is_file():t.add(p,arcname=name,recursive=False)
    (OUT/(archive.name+'.sha256')).write_text(sha(archive)+'  '+archive.name+'\n')
    print(archive)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',action='store_true');a=p.parse_args()
    collect()
    if a.bundle:bundle()
