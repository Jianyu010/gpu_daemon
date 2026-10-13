#!/usr/bin/env python3
"""Render final measured facts. Run locally after collecting reports.tar.gz."""
import argparse
import json
from pathlib import Path
import statistics

LABELS={
 'full':'All precision fixes',
 'order_only_router5':'Combine only + router/norm fix',
 'order_only_router0':'Combine only + old router/norm',
 'legacy_router5':'Legacy operators + router/norm fix',
 'no_gdn_operands':'Remove GDN operands/projection fix',
 'no_gdn_chunk':'Remove GDN chunk fix',
 'no_gdn':'Remove both GDN fixes',
 'no_attention':'Remove attention fix',
 'no_expert_ffn':'Remove expert FFN fix',
 'no_combine':'Remove combine-order fix',
}

def final_long(entry):
    return entry.get('finals',{}).get('1024-r0')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();s=json.loads(a.summary.read_text());a.output.mkdir(parents=True,exist_ok=True)
    assert s['all_performance_variants_complete'],'do not render partial performance as final'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    names=list(LABELS)
    colors=['#237a3b' if s['accuracy'][n]['passed'] else '#bc3a3a' for n in names]
    fig,axes=plt.subplots(1,2,figsize=(16,6.5),layout='constrained')
    for ax,tokens in zip(axes,(64,1024)):
        values=[s['performance'][n][f'four_layer-T{tokens}']['median_ms'] for n in names]
        ax.barh(range(len(names)),values,color=colors)
        ax.set_yticks(range(len(names)),[LABELS[n] for n in names]);ax.invert_yaxis()
        ax.set_xlabel('Python-interface submit-to-fetch wall time (ms)')
        ax.set_title(f'Four resident real MoE layers — T{tokens}')
        for i,v in enumerate(values):ax.text(v,i,f' {v:.2f}',va='center',fontsize=9)
        ax.set_xlim(0,max(values)*1.18)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Python-interface prefill cost — includes float-list materialization\n21 warmed samples; three fresh processes per variant. Color is full48 numerical gate status.',fontsize=12)
    fig.legend(handles=[Patch(facecolor='#237a3b',label='Original precision gate passed'),Patch(facecolor='#bc3a3a',label='Original precision gate failed')],loc='outside lower center',ncol=2,frameon=False)
    fig.savefig(a.output/'prefill_precision_cost.png',dpi=180);fig.savefig(a.output/'prefill_precision_cost.pdf');plt.close(fig)
    comparisons=[('gdn_layer0','no_gdn'),('attention_layer3','no_attention')]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,(kind,old) in zip(axes,comparisons):
        for offset,name in ((-.18,old),(.18,'full')):
            values=[s['performance'][name][f'{kind}-T{t}']['median_ms'] for t in (64,1024)]
            ax.bar([i+offset for i in (0,1)],values,width=.35,label='Fix enabled' if name=='full' else 'Fix disabled')
        ax.set_xticks((0,1),('T64','T1024'));ax.set_ylabel('Median warm submit-to-fetch (ms)')
        ax.set_title('GDN L0 mixer' if kind=='gdn_layer0' else 'Attention L3 mixer')
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Python-interface mixers — includes float-list materialization\nIdentical stage inputs; setup excluded; 21 profile-off samples per setting.',fontsize=12)
    fig.savefig(a.output/'prefill_mixer_cost.png',dpi=180);fig.savefig(a.output/'prefill_mixer_cost.pdf');plt.close(fig)
    lines=['# Precision PR ablation results','',
      'Measured on October 13, 2026: one A800 80GB PCIe, physical GPU3. All experiments cover prefill.',
      '', 'The unmodified posted PR harness and independently switched FULL build both reproduce the passing 48-layer control. The fixed reference remains FP32 with exact widening of real BF16 checkpoint weights. Original atol=.01/rtol=.01 and repeat byte determinism are retained.',
      '', '## Decision', '',
      'MoE combine order alone does not meet the current precision acceptance criterion. Both isolated GDN changes and the attention change are necessary in the tested full configuration: removing either GDN change or the attention change fails the original every-layer gate. Removing the expert FFN reductions or combine-order fix also fails. This is numerical fidelity to the pinned HF FP32 oracle; it does not measure language-model task accuracy or establish that every legacy operator is mathematically incorrect.',
      '', 'Keep the tested precision path for this acceptance target. Optimize its expensive operators while retaining the same numerical gate. The existing GDN_HF_OPERANDS, GDN_HF_CHUNK, FA_HF_OPERANDS and MOE_HF_FFN Makefile defaults are zero, so these optional paths can coexist with the original fast paths. This experiment does not prove the entire PR stack has zero default-build overhead, or establish a minimum sufficient subset for every input and device.',
      '', 'The combine-only variant that retains the router/norm fix first changes an expert set at L15/token row834, before its first elementwise gate failure at L22. Removing both GDN changes first changes a route at L6/row380; removing attention first changes a route at L22/row896. These observed discrete route changes help explain why fixing only the final summation order does not restore the propagated hidden states.',
      '', '## Numerical necessity','',
      '| Variant | Original every-layer gate | First failing layer / input | Final T1024 max abs | Final T1024 relRMS | Final out-of-tolerance elements |',
      '|---|---|---|---:|---:|---:|']
    for n in names:
        r=s['accuracy'][n];fail=r.get('first_failures') or []
        numeric=next((v for v in fail if 'case' in v),None)
        first=f"L{numeric['layer']} / {numeric['case']}" if numeric else 'none'
        f=final_long(r)
        lines.append(f"| {LABELS[n]} | {'PASS' if r['passed'] else 'FAIL'} | {first} | {f['max_abs']:.7g} | {f['rel_rms']:.7g} | {f['mismatched_elements']} |" if f else f"| {LABELS[n]} | {'PASS' if r['passed'] else 'FAIL'} | {first} | not measured | not measured | not measured |")
    lines += ['', 'All layer indices are zero based. A first failed layer remains a failed gate even if a final output later falls within tolerance. After a failure, its input length plus T1024 are propagated through layer48/final norm; other short lengths may remain partial. Exact per-case layer coverage is in summary.json. No HF intermediate states or golden routes are inserted into these native propagation runs.',
      '', '## Python-interface four-layer warm prefill cost','',
      '| Variant | T64 median ms | T1024 median ms | T1024 ratio to FULL | Paired round ratios to FULL |',
      '|---|---:|---:|---:|---|']
    for n in names:
        p64=s['performance'][n]['four_layer-T64'];p1024=s['performance'][n]['four_layer-T1024']
        ratios=', '.join(f'{v:.3f}' for v in p1024['paired_round_wall_ratio_vs_full'])
        lines.append(f"| {LABELS[n]} | {p64['median_ms']:.3f} | {p1024['median_ms']:.3f} | {p1024['wall_ratio_vs_full']:.3f} | {ratios} |")
    lines += ['', 'These Python-interface times include Session.fetch float-list creation and Torch tensor construction. That cost dominates the long-input mixer measurements; use the preallocated C-ABI section for operator latency conclusions. Lower latency from a failed-accuracy configuration does not establish equal-quality acceleration. These are first-four-layer resident timings, not complete48 latency or tokens-out throughput. Fresh-process/checkpoint initialization is excluded. Twenty-one samples come from seven warmed profile-off requests in each of three randomized rounds.',
      '', '## Isolated mixers and actual WorkerOP costs','',
      '| Mixer | Tokens | Fix-off wall ms | Fix-on wall ms | Wall cost change | Fix-off total worker body ms | Fix-on total worker body ms |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for kind,old in comparisons:
        for t in (64,1024):
            off=s['performance'][old][f'{kind}-T{t}'];on=s['performance']['full'][f'{kind}-T{t}']
            boff=sum(off['worker_op_body_sum_ms'].values());bon=sum(on['worker_op_body_sum_ms'].values())
            delta=100*(on['median_ms']/off['median_ms']-1)
            lines.append(f"| {kind} | {t} | {off['median_ms']:.3f} | {on['median_ms']:.3f} | {delta:+.1f}% | {boff:.3f} | {bon:.3f} |")
    lines += ['', 'Mixer microbenchmarks use fixed, identical stage inputs. HF L2 hidden states are used only for isolated attention timing; they are never fed into the full-model accuracy chain. Worker body time is the sum across all persistent workers, captured in a separate explicit profile window with every job timed. It is not GPU elapsed time, kernel residence or Nsight utilization. All measured outputs remain repeat identical and profiling preserves their bytes.',
      '', '## Evidence and scope','',
      '- [Machine-readable results](summary.json)',
      '- [Experiment and independent-switch definitions](EXPERIMENT.md)',
      '- [Detailed collected reports](reports.tar.gz)',
      '- [Native mixer performance figure](native_prefill_mixer_cost.png)',
      '- [Exact native latency comparisons](native_comparisons.json)',
      '- Posted precision PRs: [#216](https://github.com/Jianyu010/gpu_daemon/pull/216), [#217](https://github.com/Jianyu010/gpu_daemon/pull/217), [#218](https://github.com/Jianyu010/gpu_daemon/pull/218), [#219](https://github.com/Jianyu010/gpu_daemon/pull/219), [#220](https://github.com/Jianyu010/gpu_daemon/pull/220), [#221](https://github.com/Jianyu010/gpu_daemon/pull/221), [#222](https://github.com/Jianyu010/gpu_daemon/pull/222).',
      '', 'The collected archive contains JSON reports, saved-byte identity audits, build/profiling logs, scripts and the isolated switch patch. The large raw F32 activation files and shared libraries remain at the server evidence root documented in EXPERIMENT.md; the archive retains their hashes and does not contain model weights.',
      '', 'No posted PR branch is changed by these ablations. Current native source matches the frozen combined implementation before adding independent experimental switches. Eight-A100 results, full48 resident timing and generation quality are outside the measured scope.']
    assert s.get('native_performance_complete'),'native C ABI timing not complete'
    native=s['native_performance']
    native_lines=['', '## Native interface latency with preallocated output','',
        'The public tapid_fetch C ABI writes into preallocated contiguous CPU F32 tensors. No Python float list or Torch tensor construction is included in the timing window. This benchmark-only helper preserves inputs, native kernels and output-byte checks; production Session is unchanged.', '',
        '| Scope | Tokens | Fix off median ms | Fix on median ms | Cost change | Paired round ratios on/off |',
        '|---|---:|---:|---:|---:|---|']
    comparison_rows=[]
    for kind,off_name,title in [('four_layer','no_gdn','Four layers: GDN changes'),
        ('four_layer','no_attention','Four layers: attention changes'),
        ('gdn_layer0','no_gdn','Isolated GDN mixer'),('attention_layer3','no_attention','Isolated attention mixer')]:
        for t in (64,1024):
            off=native[off_name][f'{kind}-T{t}'];on=native['full'][f'{kind}-T{t}']
            ratio=on['median_ms']/off['median_ms']
            paired=[a/b for a,b in zip(on['round_medians_ms'],off['round_medians_ms'])]
            native_lines.append(f"| {title} | {t} | {off['median_ms']:.3f} | {on['median_ms']:.3f} | {100*(ratio-1):+.1f}% | {', '.join(f'{v:.3f}' for v in paired)} |")
            comparison_rows.append(dict(scope=title,tokens=t,off_ms=off['median_ms'],on_ms=on['median_ms'],ratio=ratio,paired_ratios=paired))
    native_lines += ['', 'Twenty-one samples per case in three fresh processes. Native wall includes runtime scheduling and host/device transfers; WorkerOP body sums independently isolate GPU work. A configuration that fails the full48 numerical gate is not an equal-quality speedup baseline.']
    native_lines += ['', 'For T1024, the GDN fixes increase the isolated mixer median by 35.0% and the first-four-layer median by 6.8%. The attention fixes increase the isolated mixer median by 69.1% and the first-four-layer median by 3.9%. Short T64 attention shows no material slowdown in these samples; the observed -1.1% mixer difference is not claimed as an acceleration.',
        '', '| T1024 WorkerOP | Fix off body sum ms | Fix on body sum ms | Ratio on/off |',
        '|---|---:|---:|---:|']
    for kind,off_name,op in [('gdn_layer0','no_gdn','qwen27b_gdn_scan'),
        ('attention_layer3','no_attention','qwen27b_full_attn_prefill')]:
        off=native[off_name][f'{kind}-T1024']['worker_op_body_sum_ms'][op]
        on=native['full'][f'{kind}-T1024']['worker_op_body_sum_ms'][op]
        native_lines.append(f'| {op} | {off:.3f} | {on:.3f} | {on/off:.3f} |')
    native_lines += ['', 'Body sums are medians of three separate profiled requests, summed across persistent workers. They are not elapsed GPU milliseconds or a utilization percentage. Raw samples, counts and clock telemetry are retained in the collected reports.']
    # Insert before the evidence footer so the main latency conclusion uses
    # native timings, while interface materialization costs remain auditable.
    location=lines.index('## Python-interface four-layer warm prefill cost')
    lines[location:location]=native_lines+['']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,(kind,off_name,title) in zip(axes,[('gdn_layer0','no_gdn','GDN L0'),('attention_layer3','no_attention','Attention L3')]):
        for offset,name,label in ((-.18,off_name,'Fix disabled'),(.18,'full','Fix enabled')):
            values=[native[name][f'{kind}-T{t}']['median_ms'] for t in (64,1024)]
            bars=ax.bar([i+offset for i in (0,1)],values,width=.35,label=label)
            ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=3,fontsize=9)
        ax.set_xticks((0,1),('T64','T1024'));ax.set_ylabel('Native submit-to-fetch (ms)');ax.set_title(title)
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0,max(native[n][f'{kind}-T{t}']['median_ms'] for n in (off_name,'full') for t in (64,1024))*1.2)
    fig.suptitle('Native prefill mixer cost — preallocated C-ABI output\nIdentical stage inputs, setup excluded; 21 warmed samples per setting.',fontsize=12)
    fig.savefig(a.output/'native_prefill_mixer_cost.png',dpi=180);fig.savefig(a.output/'native_prefill_mixer_cost.pdf');plt.close(fig)
    (a.output/'native_comparisons.json').write_text(json.dumps(comparison_rows,indent=2)+'\n')
    (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
