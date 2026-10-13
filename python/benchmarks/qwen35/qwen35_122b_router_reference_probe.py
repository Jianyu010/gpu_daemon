#!/usr/bin/env python3
"""Compare isolated GPU routers on exact HF mixer outputs, across all layers."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(Path(__file__).parent)]
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tapid.bench.abi import Abi,DTYPE_F32
from tapid.bench.session import Session,Deployment,DenseWeight,LoadedModel
from tapid.bench.pipeline import Node,Pipeline
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for arg in ('checkpoint','reference','lib','output-dir'):p.add_argument('--'+arg,type=Path,required=True)
 args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
 index=json.loads((args.checkpoint/loader.INDEX_FILENAME).read_text())['weight_map']
 dense=[];router_weights={}
 for l in range(48):
  names=loader.tensor_names(l);raw={}
  for key in ('post_norm','router','shared_gate'):
   name=names[key]
   with safe_open(str(args.checkpoint/index[name]),framework='pt') as f:raw[key]=f.get_tensor(name)
  dense.extend([DenseWeight(l,loader.ROLE_ROUTER_POST_NORM_SCALE,loader.qwen_rms_scale(raw['post_norm'])),
                DenseWeight(l,loader.ROLE_ROUTER_WEIGHT,raw['router'].contiguous()),
                DenseWeight(l,loader.ROLE_SHARED_GATE_WEIGHT,raw['shared_gate'].reshape(3072).contiguous())])
  router_weights[l]=raw['router']
 abi=Abi(args.lib);report={'library_sha256':multi._sha256(args.lib),'layers':{}}
 with safe_open(str(args.reference),framework='pt') as ref,Session([0],synthetic_experts=False,abi=abi,work_slabs=9) as s:
  plan=Deployment(inflight_quota=1)
  def pipeline(l):return Pipeline([Node('qwen35_122b_router_topk',l)],abi)
  s.load_model(pipeline(0),lambda _:LoadedModel(dense={0:dense}),plan,timeout_ms=120000)
  for l in range(48):
   s.load_program(pipeline(l).payload(),plan,timeout_ms=120000)
   x=(ref.get_tensor('embed_out' if l==0 else f'layer.{l-1}.residual_out')+ref.get_tensor(f'layer.{l}.mixer_out')).contiguous()
   rid=next(multi.REQUEST_IDS);s.submit(rid,x,1024,3072,dtype=DTYPE_F32)
   vals,rows,cols=s.fetch(rid,1024*6174,timeout_ms=120000)
   assert (rows,cols)==(1024,6174)
   out=torch.tensor(vals).reshape(rows,cols)
   ids=out[:,6144:6174:3].contiguous().view(torch.int32)[:,:8]
   want=ref.get_tensor(f'layer.{l}.router_topk_ids').int()
   bad=torch.where((ids.sort(-1).values!=want.sort(-1).values).any(-1))[0]
   details=[]
   for row in bad.tolist():
    logits64=out[row,:3072].double() @ router_weights[l].double().T
    logits32=out[row,:3072] @ router_weights[l].float().T
    golden=ref.get_tensor(f'layer.{l}.router_logits')[row]
    def top(v):
     t=v.topk(9);return list(zip(t.indices.tolist(),t.values.tolist()))
    details.append({'row':row,'actual':ids[row].tolist(),'expected':want[row].tolist(),
                    'actual_carrier_fp64':top(logits64),'actual_carrier_fp32':top(logits32),'golden_logits':top(golden)})
   report['layers'][str(l)]={'mismatch_rows':bad.tolist(),'details':details}
   print(l,'router mismatch rows',bad.tolist(),flush=True)
   if len(bad):save_file({'carrier':out,'input':x,'expected_ids':want},str(args.output_dir/f'layer-{l}.safetensors'))
   (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))
 return int(any(v['mismatch_rows'] for v in report['layers'].values()))

if __name__=='__main__':raise SystemExit(main())
