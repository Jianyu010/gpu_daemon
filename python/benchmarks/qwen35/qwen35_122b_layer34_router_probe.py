#!/usr/bin/env python3
"""Test layer-34 mixer/router in isolation on exact HF layer-33 residual."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(Path(__file__).parent)]
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tapid.bench.abi import Abi,DTYPE_F32
from tapid.bench.session import Session,Deployment,LoadedModel
from tapid.bench.pipeline import Pipeline,Node
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi
import qwen35_122b_g2_1 as g21


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for a in ('checkpoint','reference','lib','output-dir'):p.add_argument('--'+a,type=Path,required=True)
 args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
 index=json.loads((args.checkpoint/loader.INDEX_FILENAME).read_text())['weight_map']
 names=loader.tensor_names(34);raw={}
 for k,name in names.items():
  if k in ('experts_gate_up','experts_down','shared_gate_proj','shared_up_proj','shared_down_proj'):continue
  with safe_open(str(args.checkpoint/index[name]),framework='pt') as f:raw[name]=f.get_tensor(name)
 dense=loader.build_dense_weights(raw,num_layers=48,layers=[34],include_final=False)
 abi=Abi(args.lib);plan=Deployment(inflight_quota=1)
 m=Node('qwen35_122b_gdn_mixer',34);r=Node('qwen35_122b_router_topk',34)
 with safe_open(str(args.reference),framework='pt') as ref,Session([0],synthetic_experts=False,abi=abi,work_slabs=9) as s:
  s.load_model(Pipeline([m,r],abi),lambda _:LoadedModel(dense={0:dense}),plan,timeout_ms=120000)
  x=ref.get_tensor('layer.33.residual_out')
  s.load_program(Pipeline([m],abi).payload(),plan,timeout_ms=120000)
  rid=next(multi.REQUEST_IDS);s.submit(rid,x,1024,3072,dtype=DTYPE_F32)
  mixed=multi._fetch_tensor(s,rid,1024,180000)
  mixgold=x+ref.get_tensor('layer.34.mixer_out')
  print('mixer',g21.error_metrics(mixed,mixgold),flush=True)
  s.load_program(Pipeline([m,r],abi).payload(),plan,timeout_ms=120000)
  rid=next(multi.REQUEST_IDS);s.submit(rid,x,1024,3072,dtype=DTYPE_F32)
  vals,rows,cols=s.fetch(rid,1024*6174,timeout_ms=180000)
  assert (rows,cols)==(1024,6174)
  carrier=torch.tensor(vals).reshape(rows,cols)
  ids=carrier[:,6144:6174:3].contiguous().view(torch.int32)[:,:8]
  want=ref.get_tensor('layer.34.router_topk_ids').int()
  bad=torch.where((ids.sort(-1).values!=want.sort(-1).values).any(-1))[0].tolist()
  report={'library_sha256':multi._sha256(args.lib),'bad_rows':bad,
          'row147_actual':ids[147].tolist(),'row147_expected':want[147].tolist(),
          'mixer_metrics':g21.error_metrics(mixed,mixgold)}
  print(report,flush=True)
  save_file({'mixed':mixed,'mixgold':mixgold,'carrier':carrier,'expected_ids':want},
            str(args.output_dir/'capture.safetensors'))
  (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))
 return 0

if __name__=='__main__':raise SystemExit(main())
