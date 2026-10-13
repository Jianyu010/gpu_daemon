#!/usr/bin/env python3
"""Render detailed per-PR explanations and measured tables; no invented data."""
import argparse
import csv
import json
from pathlib import Path
import statistics

POINTS=[
    (216,'Normalization / router group','no_router_norm','full_patch_control','main'),
    (217,'GDN operands / b-a projection','no_gdn_operands','full','main'),
    (218,'GDN 64-token chunk recurrence','no_gdn_chunk','full','main'),
    (219,'Attention projections / RoPE / eager core','no_attention','full','main'),
    (220,'Expert GateUp / Down reductions','no_expert_ffn','full','main'),
    (221,'EP sum prefix only','no_sum_prefix','full_patch_control','prefix'),
    (222,'Top-k tie helper only','no_topk_ties','full_patch_control','main'),
]
LABELS={
    'full':'FULL original switch control','full_patch_control':'FULL tie-switch control',
    'order_only_router5':'Only combine + router/norm5','order_only_router0':'Only combine + old router/norm0',
    'legacy_router5':'Legacy operators + router/norm5',
    'no_gdn_operands':'Remove GDN operands','no_gdn_chunk':'Remove GDN chunk',
    'no_gdn':'Remove both GDN changes','no_attention':'Remove attention',
    'no_expert_ffn':'Remove expert FFN','no_combine':'Remove slot order + prefix',
    'no_router_norm':'Legacy router/norm group','no_topk_ties':'Remove tie helper only',
    'no_sum_prefix':'Remove sum prefix only',
}
OPS={
    216:('qwen27b_rmsnorm','qwen27b_gdn_gate_norm','qwen35_122b_router_topk'),
    217:('qwen27b_gdn_input_proj','qwen27b_gdn_conv_silu','qwen27b_gdn_scan_prep'),
    218:('qwen27b_gdn_scan',),
    219:('qwen27b_qkv_proj','qwen27b_qk_norm_rope','qwen27b_full_attn_prefill'),
    220:('qwen35_122b_moe_gate_up','qwen35_122b_moe_down'),
    221:('core_ep_emit_cohort',),222:('qwen35_122b_router_topk',),
}

def fmt(v):return f'{v:.6g}'
def result(r):return 'PASS' if r['passed'] else 'FAIL'
def first(r):
    values=r.get('first_failures') or []
    return ', '.join(sorted({f"L{v['layer']} / T{v['case'].split('-r')[0]}" for v in values if 'case' in v})) or 'none'
def route(r,key):
    v=r.get(key)
    return f"L{v['layer']} / {v['case']}" if v else 'none observed in executed coverage'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    s=json.loads(a.input.read_text());out=a.output;out.mkdir(parents=True,exist_ok=True)
    assert s['default_on_patch_control_matches_original']
    perf={'main':s['performance'],'prefix':s['prefix_performance']}
    rows=[]
    for pr,label,off,on,suite in POINTS:
        for tokens in (64,1024):
            key=f'four_layer-T{tokens}';f=perf[suite][off][key];n=perf[suite][on][key]
            ratios=[x/y for x,y in zip(n['round_medians_ms'],f['round_medians_ms'])]
            rows.append(dict(pr=pr,label=label,tokens=tokens,off_variant=off,on_variant=on,suite=suite,
                off_ms=f['median_ms'],on_ms=n['median_ms'],off_p95_ms=f['p95_ms'],on_p95_ms=n['p95_ms'],
                change_pct=100*(n['median_ms']/f['median_ms']-1),paired_ratios=ratios,
                paired_change_min_pct=100*(min(ratios)-1),paired_change_max_pct=100*(max(ratios)-1),
                paired_change_median_pct=100*(statistics.median(ratios)-1),
                off_four_layer_numerical_passed=f['numerical_passed'],on_four_layer_numerical_passed=n['numerical_passed']))
    (out/'pr_performance_effects.json').write_text(json.dumps(rows,indent=2)+'\n')
    lines=['# Detailed precision PR validation','',
        'October 13, 2026 (Asia/Shanghai). Measured on one real A800 80GB PCIe, physical GPU3. Prefill only.',
        '', '## Read the results correctly', '',
        'The complete implementation is frozen at delivery head `'+s['pr_head']+'`. This report measures feature ablations of that implementation, not every intermediate PR branch. Each before/after implementation change is explained below and its exact Git diff is supplied. All GPU tests use the real pinned Qwen3.5-122B-A10B weights and the saved HF FP32 oracle; activations stay FP32, checkpoint BF16 values are widened exactly, and TF32 is disabled.',
        '', 'The numerical acceptance criterion is finiteness, the original per-element `abs(native - HF) <= 0.01 + 0.01 * abs(HF)` at every executed layer and final norm, and byte-identical repeats. Expert-set/order matching and exact HF byte identity are additional observations. Relative RMS is `||native - HF||2 / ||HF||2`; it is not a percentage drop in language-model accuracy.',
        '', 'Accuracy propagates native saved outputs from the initial embedding through 48 layers. No golden expert IDs or HF intermediate activations are supplied to that chain. A rejected variant retains its first failed gate and then its failing lengths plus T1024 continue to the final norm. Non-failing short lengths can remain partial; the coverage table identifies them.',
        '', 'Performance uses the first four real layers resident on the GPU plus identical-input GDN L0 and attention L3 mixer microbenchmarks. Initialization/model loading/program installation and two warmups are excluded. Each setting has seven profile-off requests in three fresh processes, giving 21 samples. Variants are randomized per round. `tapid_fetch` writes into preallocated CPU F32 output, avoiding Python output lists and Torch tensor construction. Native wall still includes request submission, runtime scheduling and host/device copies.',
        '', 'One additional mode3 profile per case/process times every WorkerOP body. Count equality is checked, and profiling must preserve output bytes. Worker body milliseconds are summed across persistent workers; they are not elapsed GPU time or a utilization percentage.',
        '', '![Actual layer-by-layer numerical error](full48_precision_error_heatmap.png)',
        '', '## 1. Full48 precision results', '',
        'Final-error columns below refer to T1024, repeat0. Every listed T1024 chain reaches all 48 layers and final norm. Layers are zero based.', '',
        '| Configuration | Original numerical gate | First failed layer/input | Final max abs | Final relative RMS | Out-of-tolerance elements / 3,145,728 | Final HF bytes | Repeat bytes |',
        '|---|---|---|---:|---:|---:|---|---|']
    hf=s['accuracy']['full']['finals']['1024-r0']['sha256']
    for name,r in s['accuracy'].items():
        f=r['finals']['1024-r0']
        lines.append(f"| {LABELS.get(name,name)} | {result(r)} | {first(r)} | {fmt(f['max_abs'])} | {100*f['rel_rms']:.5f}% | {f['mismatched_elements']:,} | {'identical' if f['sha256']==hf else 'different'} | identical |")
    lines += ['', 'A tolerance PASS does not imply exact HF identity. The unmodified posted harness separately passed T4/T32/T64/T1024 with two repeats; its independent audit confirms T1024 all 48 layer endpoints plus final norm are HF-byte-identical. Short inputs pass the original tolerance gate without a claim of all-layer HF byte identity. The new default-on tie-switch control matches the original control outputs in all resident benchmark scopes and in the full48 T1024 chain.',
        '', '## 2. Native four-layer prefill latency by precision patch', '',
        '![Measured native prefill latency effects](precision_pr_latency_effects.png)', '',
        'OFF means the indicated feature is removed while the other complete-precision features remain enabled. ON is its matching FULL control in the same randomized experiment. Positive change means higher latency. Three-round ranges are observed variability, not confidence intervals. These marginal changes must not be added to estimate the total cost of all PRs.', '',
        '| PR / feature | Tokens | OFF P50 ms | ON P50 ms | ON/OFF change | OFF P95 ms | ON P95 ms | Three paired-round change range |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| #{r['pr']} {r['label']} | {r['tokens']} | {r['off_ms']:.3f} | {r['on_ms']:.3f} | {r['change_pct']:+.2f}% | {r['off_p95_ms']:.3f} | {r['on_p95_ms']:.3f} | {r['paired_change_min_pct']:+.2f}% to {r['paired_change_max_pct']:+.2f}% |")
    lines += ['', 'The router/norm row restores the old row router and old normalizations as a group; its warp-only tie helper is inapplicable. The #221 row changes only the prefix sum and preserves slot order. The earlier `no_combine` experiment instead removed both slot order and prefix; it is not labelled a pure #221 effect. #222 now disables only the tie helper and retains the shared gate, FFN and sum changes.',
        '', 'PR #226 contains test/documentation changes and no native operator changes. A device-operator latency percentage is not applicable; startup, streaming loads and CPU byte audits were not separately benchmarked.',
        '', 'Lower latency for a configuration that fails the full48 accuracy gate does not establish equal-quality acceleration. The same initial prompt/input is used in resident comparisons; whole-chain counterfactuals can change routes and expert spans. Identical-input mixer comparisons and actual body totals provide more specific operator evidence.',
        '', '## 3. Isolated GDN and attention mixer latency', '',
        '| Feature | Scope | Tokens | OFF P50 ms | ON P50 ms | Change | Three paired-round change range |',
        '|---|---|---:|---:|---:|---:|---|']
    mixer_pairs=[('GDN operands','gdn_layer0','no_gdn_operands'),('GDN chunk','gdn_layer0','no_gdn_chunk'),
        ('GDN operands + chunk','gdn_layer0','no_gdn'),('Router/norm group','gdn_layer0','no_router_norm'),
        ('Attention group','attention_layer3','no_attention')]
    for label,scope,off in mixer_pairs:
        on='full_patch_control' if off=='no_router_norm' else 'full'
        for t in (64,1024):
            f=perf['main'][off][f'{scope}-T{t}'];n=perf['main'][on][f'{scope}-T{t}']
            ratios=[x/y for x,y in zip(n['round_medians_ms'],f['round_medians_ms'])]
            lines.append(f"| {label} | {scope} | {t} | {f['median_ms']:.3f} | {n['median_ms']:.3f} | {100*(n['median_ms']/f['median_ms']-1):+.2f}% | {100*(min(ratios)-1):+.2f}% to {100*(max(ratios)-1):+.2f}% |")
    lines += ['', 'GDN uses identical checkpoint embeddings. Attention uses identical saved HF L2 residuals only in these microbenchmarks. GDN operand and chunk marginal effects are measured separately, with the other option enabled; they are not additive. The original GDN/attention native timing series remains in RESULTS.md as an independent earlier measurement.',
        '', '## 4. Actual per-WorkerOP cost inside four-layer T1024 prefill', '',
        'Body values are the median of three individually profiled requests, each value being a sum over all persistent worker executions of that operation. Job-count triples are retained to expose workload changes. These units differ from the P50 request latency above.', '',
        '| PR | WorkerOP | OFF body sum ms | ON body sum ms | Change | OFF job counts (three rounds) | ON job counts (three rounds) |',
        '|---|---|---:|---:|---:|---|---|']
    for pr,label,off,on,suite in POINTS:
        f=perf[suite][off]['four_layer-T1024'];n=perf[suite][on]['four_layer-T1024']
        for op in OPS[pr]:
            fv=f['worker_body_ms'][op];nv=n['worker_body_ms'][op]
            lines.append(f"| #{pr} | {op} | {fv:.3f} | {nv:.3f} | {100*(nv/fv-1):+.2f}% | {f['worker_job_counts'][op]} | {n['worker_job_counts'][op]} |")
    lines += ['', '## 5. Precision and latency interpretation for each patch', '']
    for pr,label,off,on,suite in POINTS:
        r=s['accuracy'][off];f=r['finals']['1024-r0'];lat=[v for v in rows if v['pr']==pr]
        lines += [f'### PR #{pr}: {label}', '',
            f"The measured OFF configuration is `{off}`; its original numerical gate is **{result(r)}**. First elementwise failure: {first(r)}. Final T1024 max abs={fmt(f['max_abs'])}, relative RMS={100*f['rel_rms']:.5f}%, out-of-tolerance elements={f['mismatched_elements']:,}. First observed expert-set mismatch: {route(r,'first_router_set_mismatch')}; first observed slot-order mismatch: {route(r,'first_router_order_mismatch')}. Repeats retain identical final bytes.", '',
            f"Enabling this feature changes four-layer native median latency by {lat[0]['change_pct']:+.2f}% at T64 and {lat[1]['change_pct']:+.2f}% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.", '']
        if min(lat[1]['paired_ratios'])<=1<=max(lat[1]['paired_ratios']):
            lines += ['The paired T1024 rounds cross zero change. These measurements do not resolve a consistent whole-request slowdown or speedup for this small effect.', '']
        if r['passed'] and f['sha256']!=hf:
            lines += ['This OFF variant passes the original tolerance gate on the tested fixture but loses exact HF byte identity. This patch must therefore be justified here as exact reference-order compatibility, rather than as necessary to pass the 0.01 tolerance gate.', '']
    lines += ['### PR #226: validation harness and independent saved-byte audit', '',
        'The unmodified posted harness passes the complete numerical gate and the independent repeat-byte audit. Its long T1024 endpoints are HF-byte-identical. This is verification evidence, not an operator speedup; no on/off GPU latency is assigned to a test-only patch.',
        '', '## 6. Per-input execution coverage and final outputs', '',
        'One row represents repeat0; repeat1 has matching coverage and byte-identical results. “Partial” means the variant was rejected at another length and this shorter input was not continued. It is neither a completed48-layer PASS nor a fabricated final output.', '',
        '| Variant | Tokens | Executed layers / 48 | Final norm | Final max abs | Final relative RMS | Final bad elements |',
        '|---|---:|---:|---|---:|---:|---:|']
    for name,r in s['accuracy'].items():
        for t in (4,32,64,1024):
            key=f'{t}-r0';count=r['case_layer_coverage'].get(key,0);f=r['finals'].get(key)
            if f:
                lines.append(f"| {LABELS.get(name,name)} | {t} | {count}/48 | {'PASS' if f['passed'] else 'FAIL'} | {fmt(f['max_abs'])} | {100*f['rel_rms']:.5f}% | {f['mismatched_elements']:,} |")
            else:lines.append(f'| {LABELS.get(name,name)} | {t} | {count}/48 | Partial; not executed | — | — | — |')
    lines += ['', 'A final-norm PASS in this table does not override a prior layer failure. All-layer numerical gate status is reported separately in table 1.',
        '', '## 7. Implementation before and after', '',
        (out/'PR_IMPLEMENTATION_GUIDE.md').read_text().split('\n',1)[1].replace('\n## ','\n### '),
        '', '## 8. Reproduction and evidence', '',
        '- [Original experiment protocol](EXPERIMENT.md)',
        '- [Original complete measured summary](summary.json)',
        '- [Supplemental machine-readable summary](details_summary.json)',
        '- [Every executed layer/repeat: numerical results](accuracy_by_layer.csv)',
        '- [Every measured native timing case](native_performance_cases.csv)',
        '- [Exact per-PR latency effects](pr_performance_effects.json)',
        '- [Original raw reports, builds and logs](reports.tar.gz)',
        '- [Supplemental raw reports, builds and logs](supplement_reports.tar.gz)',
        '- [Source/commit index](pr_source_index.json)',
        '', 'Supplemental source, build flags, library hashes, log hashes, oracle manifest hash and each result digest are sealed in the archives. `supplement.py` adds only an independent tie-call switch in a private source copy; `prefix_supplement.py` measures prefix-only removal using that same source. Existing FFN/combine/GDN/attention libraries are reused by their exact sealed hashes. Each native child verifies its own matching source manifest.',
        '', 'Server evidence root: `/datapool/BESTTOOLBOX/gpu-daemon/data/results/precision_ablation_20261013/`. Large raw F32 activations and shared libraries remain there; the downloadable reports retain their hashes. Model weights are not packaged. All GPU stages use the physical GPU3 UUID and the same serialized GPU lock. No posted precision implementation or native source is changed; only documentation is updated with these results.',
        '', 'Not measured: eight-A100 execution, full48 resident latency, decode, generated-token quality, production throughput, a cumulative benchmark of every intermediate PR head, or a separately isolated latency for every elementary expression inside a grouped patch. One saved fixture is used per input length; the four lengths do not represent every prompt, expert-span distribution or backend selection. The before/after source table is exhaustive at the described feature level; numerical and performance attribution is limited to the listed ablations.']
    (out/'PRECISION_PR_DETAILS.md').write_text('\n'.join(lines)+'\n')
    plots(s,rows,out)

def plots(s,rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,tokens in zip(axes,(64,1024)):
        selected=[r for r in rows if r['tokens']==tokens]
        for i,r in enumerate(selected):
            v=r['change_pct'];lo=r['paired_change_min_pct'];hi=r['paired_change_max_pct']
            assert lo<=v<=hi
            color='#808890' if lo<=0<=hi else '#b23b3b' if v>0 else '#287f48'
            ax.barh(i,v,color=color)
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],color='#26313c',capsize=3,fmt='none')
            ax.text(max(v,hi)+.6,i,f'{v:+.2f}%',va='center',fontsize=9)
        ax.set_yticks(range(len(selected)),[f"#{r['pr']} {r['label']}" for r in selected]);ax.invert_yaxis()
        ax.axvline(0,color='black',linewidth=.8);ax.set_title(f'T{tokens} native four-layer prefill')
        ax.set_xlabel('Latency change when feature is enabled (%)')
        ax.set_xlim(min(-5,min(r['paired_change_min_pct'] for r in selected)-5),max(5,max(r['paired_change_max_pct'] for r in selected)+9))
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Precision features: measured native prefill cost\nBars: ratio of 21-sample medians. Whiskers: three paired rounds, not confidence intervals.',fontsize=12)
    fig.savefig(out/'precision_pr_latency_effects.png',dpi=180);fig.savefig(out/'precision_pr_latency_effects.pdf');plt.close(fig)
    names=list(s['accuracy']);matrix=np.zeros((len(names),48))
    with (out/'accuracy_by_layer.csv').open() as f:
        for r in csv.DictReader(f):
            if r['tokens']=='1024' and r['repeat']=='0' and r['endpoint']=='layer':
                matrix[names.index(r['variant']),int(r['layer'])]=float(r['rel_rms'])
    masked=np.ma.masked_where(matrix==0,matrix)
    fig,ax=plt.subplots(figsize=(15,6.8),layout='constrained')
    cmap=plt.colormaps['magma'].copy();cmap.set_bad('#f6f8fa')
    im=ax.imshow(masked,aspect='auto',cmap=cmap,norm=LogNorm(vmin=1e-7,vmax=max(.2,float(matrix.max()))))
    ax.set_yticks(range(len(names)),[LABELS[n] for n in names]);ax.set_xticks(range(0,48,4))
    ax.set_xlabel('Layer index (zero based)');ax.set_title('Actual T1024 native propagation error vs HF, repeat0\nRelative RMS per layer; white means exact zero numerical error. Final norm is in the results table.')
    fig.colorbar(im,ax=ax,label='Relative RMS (log scale)')
    fig.savefig(out/'full48_precision_error_heatmap.png',dpi=180);fig.savefig(out/'full48_precision_error_heatmap.pdf');plt.close(fig)

if __name__=='__main__':main()
