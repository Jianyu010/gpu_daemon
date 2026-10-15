#!/usr/bin/env python3
"""CPU-only: test whether one near-boundary expert swap predicts a MoE error."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'python')]
import torch
from safetensors import safe_open
from models.model_assembly.qwen3_5_122b_moe import loader


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for a in ('checkpoint','reference','actual-prefix','report-path'):p.add_argument('--'+a,type=Path,required=True)
 p.add_argument('--layer',type=int,default=34);p.add_argument('--row',type=int,default=147)
 args=p.parse_args();torch.set_num_threads(4)
 l,row=args.layer,args.row
 with safe_open(str(args.reference),framework='pt') as ref:
  base=(ref.get_tensor('embed_out' if l==0 else f'layer.{l-1}.residual_out')[row]
        +ref.get_tensor(f'layer.{l}.mixer_out')[row])
  ids=ref.get_tensor(f'layer.{l}.router_topk_ids')[row].int()
  weights=ref.get_tensor(f'layer.{l}.router_topk_weights')[row]
  logits=ref.get_tensor(f'layer.{l}.router_logits')[row]
  eighth=int(ids[7]);ninth=int(logits.softmax(-1).topk(9).indices[8])
  golden=ref.get_tensor(f'layer.{l}.residual_out')[row]
 index=json.loads((args.checkpoint/loader.INDEX_FILENAME).read_text())['weight_map']
 names=loader.tensor_names(l)
 def get(key):
  name=names[key]
  with safe_open(str(args.checkpoint/index[name]),framework='pt') as f:
   return f.get_tensor(name)
 scale=loader.qwen_rms_scale(get('post_norm'))
 x=base*torch.rsqrt(base.square().mean()+1e-6)*scale
 wgu=get('experts_gate_up');wd=get('experts_down')
 def expert(e):
  gate,up=(wgu[e].float()@x).chunk(2)
  return wd[e].float()@(torch.nn.functional.silu(gate)*up)
 predicted=weights[7]*(expert(ninth)-expert(eighth))
 with safe_open(str(args.actual_prefix),framework='pt') as f:
  delta=f.get_tensor('actual')[row]-golden
 report={'layer':l,'row':row,'eighth':eighth,'ninth':ninth,
         'logit_gap':float(logits[eighth]-logits[ninth]),
         'observed_delta_rms':float(delta.square().mean().sqrt()),
         'predicted_delta_rms':float(predicted.square().mean().sqrt()),
         'cosine':float(torch.nn.functional.cosine_similarity(delta,predicted,dim=0)),
         'residual_rms':float((delta-predicted).square().mean().sqrt())}
 args.report_path.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
 return 0

if __name__=='__main__':raise SystemExit(main())
