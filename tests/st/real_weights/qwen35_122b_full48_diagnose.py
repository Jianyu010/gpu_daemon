#!/usr/bin/env python3
"""Locate a full-model divergence with terminal mixer/MoE prefix captures."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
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
                if case['mismatched_elements']:
                    save_file({'actual':out,'golden':golden},str(args.output_dir/f'{key}.safetensors'))
                    print('first failing prefix captured',flush=True)
                    return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
