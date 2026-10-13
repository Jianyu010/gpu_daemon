#!/usr/bin/env python3
"""Locate a full-model divergence with terminal mixer/MoE prefix captures."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'python'), str(Path(__file__).parent)]
import torch
from safetensors.torch import load_file, save_file
from tapid.bench.abi import Abi, DTYPE_F32
from tapid.bench.session import Session, Deployment
from tapid.bench.pipeline import Node, Pipeline, Repeat
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi
import qwen35_122b_g2_1 as g21


def prefix(abi, layer, stop):
    def nodes(l, delta=0):
        return (Node('qwen35_122b_fa_mixer' if l % 4 == 3 else 'qwen35_122b_gdn_mixer',l,delta=delta),
                Node('qwen35_122b_router_topk',l,delta=delta,marks=loader.EP_DISPATCH_MARK),
                Node('qwen35_122b_moe_expert',l,delta=delta,marks=loader.EP_RETURN_MARK))
    body=tuple(n for l in range(4) for n in nodes(l,delta=l))
    out=[]
    if layer//4:
        out.append(Repeat(body,count=layer//4,stride=4,base=0))
    for l in range((layer//4)*4,layer):
        out.extend(nodes(l))
    out.extend(nodes(layer)[:1] if stop=='mixer' else nodes(layer))
    return Pipeline(out,abi)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference-dir',type=Path,required=True)
    p.add_argument('--lib',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    manifest=json.loads((args.reference_dir/'manifest.json').read_text())
    assert manifest['layer_count']==48
    entry=manifest['artifacts']['1024']; artifact=args.reference_dir/entry['file']
    assert multi._sha256(artifact)==entry['sha256']
    ref=load_file(str(artifact));abi=Abi(args.lib)
    print('loading weights',flush=True)
    model=loader.stream_loaded_model(args.checkpoint,[0,1,2,3],num_layers=48)
    report={'library_sha256':multi._sha256(args.lib),'cases':{}}
    with Session([0,1,2,3],synthetic_experts=False,abi=abi,work_slabs=16) as s:
        plan=Deployment(ep_group=15,mixer_group=1,inflight_quota=1)
        s.load_model(prefix(abi,0,'mixer'),lambda _:model,plan,timeout_ms=120000)
        for layer in range(48):
            for stop in ('mixer','moe'):
                s.load_program(prefix(abi,layer,stop).payload(),plan,timeout_ms=120000)
                rid=next(multi.REQUEST_IDS)
                s.submit(rid,ref['embed_out'],1024,3072,dtype=DTYPE_F32)
                out=multi._fetch_tensor(s,rid,1024,180000)
                golden=ref[f'layer.{layer}.residual_out'] if stop=='moe' else (
                    (ref['embed_out'] if layer==0 else ref[f'layer.{layer-1}.residual_out'])+
                    ref[f'layer.{layer}.mixer_out'])
                close=torch.isclose(out,golden,atol=.01,rtol=.01)
                case={**g21.error_metrics(out,golden),'mismatched_elements':int((~close).sum()),
                      'mismatched_rows':torch.where((~close).any(dim=1))[0].tolist()}
                key=f'{layer}.{stop}';report['cases'][key]=case
                print(key,case,flush=True)
                (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))
                if layer == 34 and stop == 'mixer':
                    save_file({'actual':out,'golden':golden},
                              str(args.output_dir/'34.mixer.safetensors'))
                if case['mismatched_elements']:
                    save_file({'actual':out,'golden':golden},str(args.output_dir/f'{key}.safetensors'))
                    if stop == 'moe':
                        from dataclasses import replace
                        raw_prefix = prefix(abi, layer, 'moe')
                        nodes = list(raw_prefix.nodes[:-1])
                        nodes[-1] = replace(nodes[-1], marks=0)
                        router_prefix = Pipeline(nodes, abi)
                        s.load_program(router_prefix.payload(), plan, timeout_ms=120000)
                        rid = next(multi.REQUEST_IDS)
                        s.submit(rid, ref['embed_out'], 1024, 3072, dtype=DTYPE_F32)
                        vals, rows, cols = s.fetch(rid, 1024*6174, timeout_ms=180000)
                        if (rows, cols) != (1024, 6174):
                            raise ValueError(f'router carrier shape {(rows, cols)}')
                        carrier = torch.tensor(vals).reshape(rows, cols)
                        ids = carrier[:, 6144:6174:3].contiguous().view(torch.int32)[:, :8]
                        expected_ids = ref[f'layer.{layer}.router_topk_ids'].int()
                        bad_routes = torch.where(
                            (ids.sort(-1).values != expected_ids.sort(-1).values).any(-1))[0]
                        router_w = next(w.data for w in model.dense[0]
                                        if w.layer_idx == layer and
                                        w.role == loader.ROLE_ROUTER_WEIGHT)
                        details = []
                        for row in bad_routes.tolist()[:20]:
                            logits64 = carrier[row, :3072].double() @ router_w.double().T
                            logits32 = carrier[row, :3072] @ router_w.float().T
                            golden_logits = ref[f'layer.{layer}.router_logits'][row]
                            def top(x):
                                t = x.topk(9)
                                return list(zip(t.indices.tolist(), t.values.tolist()))
                            details.append({'row': row, 'actual': ids[row].tolist(),
                                'expected': expected_ids[row].tolist(),
                                'actual_carrier_fp64': top(logits64),
                                'actual_carrier_fp32': top(logits32),
                                'golden_logits': top(golden_logits),
                                'golden_probability_top9': top(golden_logits.softmax(-1))})
                        report['router_at_first_failure'] = {
                            'layer': layer, 'mismatch_rows': bad_routes.tolist(),
                            'details': details}
                        save_file({'carrier': carrier,
                                   'expected_ids': expected_ids},
                                  str(args.output_dir/f'{layer}.router.safetensors'))
                        (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))
                        print('router_mismatch_rows',bad_routes.tolist(),flush=True)
                    print('first failing prefix captured',flush=True)
                    return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
