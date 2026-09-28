#!/usr/bin/env python3
"""One-card layered replay: isolate long-prompt EP routing with bounded weights."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(Path(__file__).parent)]
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tapid.bench.abi import Abi,DTYPE_F32
from tapid.bench.session import Session,Deployment,LoadedModel
from tapid.bench.pipeline import Node,Pipeline
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi
import qwen35_122b_g2_1 as g21


def nodes(l):
 return [Node('qwen35_122b_fa_mixer' if l%4==3 else 'qwen35_122b_gdn_mixer',l),
         Node('qwen35_122b_router_topk',l,marks=loader.EP_DISPATCH_MARK),
         Node('qwen35_122b_moe_expert',l,marks=loader.EP_RETURN_MARK)]


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for arg in ('checkpoint','reference','lib','output-dir'):p.add_argument('--'+arg,type=Path,required=True)
 p.add_argument('--stop-layer',type=int,default=34)
 args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4)
 index=json.loads((args.checkpoint/loader.INDEX_FILENAME).read_text())['weight_map']
 abi=Abi(args.lib);report={'library_sha256':multi._sha256(args.lib),'layers':{}}
 with safe_open(str(args.reference),framework='pt') as ref, Session([0],synthetic_experts=False,abi=abi,work_slabs=9) as s:
  state=ref.get_tensor('embed_out').contiguous()
  for l in range(args.stop_layer+1):
   names=loader.tensor_names(l);raw={}
   for name in names.values():
    with safe_open(str(args.checkpoint/index[name]),framework='pt') as f:raw[name]=f.get_tensor(name)
   dense=loader.build_dense_weights(raw,num_layers=48,layers=[l],include_final=False)
   experts=loader.build_expert_bindings(raw,device='cuda:0',num_layers=48,layers=[l])
   model=LoadedModel(dense={0:dense},experts={0:experts})
   plan=Deployment(inflight_quota=1)
   s.load_model(Pipeline(nodes(l),abi),lambda _:model,plan,timeout_ms=120000)
   if l:
    # Every previous request was fetched before rebinding. The device table
    # now points only at this layer, so diagnostic-only old CUDA tensors may
    # be released without invalidating any in-flight work.
    current_ptrs = {int(t.data_ptr()) for b in experts
                    for t in (b.gate_up, b.down)}
    s._bound_keepalive[:] = [t for t in s._bound_keepalive
                             if int(t.data_ptr()) in current_ptrs]
    torch.cuda.empty_cache()
   if l==args.stop_layer:
    p_mix=Pipeline(nodes(l)[:1],abi)
    s.load_program(p_mix.payload(),plan,timeout_ms=120000)
    rid=next(multi.REQUEST_IDS);s.submit(rid,state,1024,3072,dtype=DTYPE_F32)
    mix=multi._fetch_tensor(s,rid,1024,180000)
    mixgold=ref.get_tensor(f'layer.{l-1}.residual_out')+ref.get_tensor(f'layer.{l}.mixer_out')
    save_file({'actual':mix,'golden':mixgold},str(args.output_dir/f'{l}.mixer.safetensors'))
    from dataclasses import replace
    p_route=Pipeline(nodes(l)[:1]+[replace(nodes(l)[1],marks=0)],abi)
    s.load_program(p_route.payload(),plan,timeout_ms=120000)
    rid=next(multi.REQUEST_IDS);s.submit(rid,state,1024,3072,dtype=DTYPE_F32)
    vals,rows,cols=s.fetch(rid,1024*6174,timeout_ms=180000)
    assert (rows,cols)==(1024,6174)
    carrier=torch.tensor(vals).reshape(rows,cols)
    ids=carrier[:,6144:6174:3].contiguous().view(torch.int32)[:,:8]
    expected=ref.get_tensor(f'layer.{l}.router_topk_ids').int()
    bad=torch.where((ids.sort(-1).values!=expected.sort(-1).values).any(-1))[0].tolist()
    save_file({'carrier':carrier,'input':state,'expected_ids':expected},str(args.output_dir/f'{l}.router.safetensors'))
    print('router mismatch rows',bad,flush=True)
    report['router']={'layer':l,'mismatch_rows':bad,'row147_actual':ids[147].tolist(),
                      'row147_expected':expected[147].tolist()}
    s.load_program(Pipeline(nodes(l),abi).payload(),plan,timeout_ms=120000)
   rid=next(multi.REQUEST_IDS);s.submit(rid,state,1024,3072,dtype=DTYPE_F32)
   out=multi._fetch_tensor(s,rid,1024,180000)
   golden=ref.get_tensor(f'layer.{l}.residual_out')
   close=torch.isclose(out,golden,atol=.01,rtol=.01)
   case={**g21.error_metrics(out,golden),'mismatched_elements':int((~close).sum()),
         'mismatched_rows':torch.where((~close).any(dim=1))[0].tolist()}
   report['layers'][str(l)]=case
   print(l,case,flush=True)
   if case['mismatched_elements']:
    save_file({'actual':out,'golden':golden},str(args.output_dir/f'{l}.moe.safetensors'))
   (args.output_dir/'report.json').write_text(json.dumps(report,indent=2))
   state=out
   del model,experts,dense,raw
   torch.cuda.empty_cache()
 return 0

if __name__=='__main__':raise SystemExit(main())
