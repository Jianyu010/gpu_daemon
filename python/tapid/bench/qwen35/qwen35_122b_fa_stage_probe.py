#!/usr/bin/env python3
"""Native FA prefix endpoints versus HF on identical actual stage operands."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]

def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as hf
    from tapid.bench.abi import Abi
    from tapid.bench.session import Session,Deployment,LoadedModel
    from tapid.bench.pipeline import Pipeline,Node
    from tapid.bench.moe_acceptance import atomic_json,sha256_file
    from qwen35_122b_native_common import loader,submit_fetch,compare
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","reference-dir","lib","output-dir"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--layer",type=int,default=3);p.add_argument("--tokens",type=int,default=1024)
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--work-slabs",type=int,default=9)
    a=p.parse_args()
    if a.layer%4!=3: p.error("full-attention layer required")
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    torch.set_num_threads(4);torch.cuda.set_device(a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    manifest=json.loads((a.reference_dir/"manifest.json").read_text())
    with safe_open(str(a.reference_dir/manifest["artifacts"][str(a.tokens)]["file"]),framework="pt",device="cpu") as f:
        incoming=f.get_tensor(f"layer.{a.layer-1}.residual_out")
    index=json.loads((a.checkpoint/loader.INDEX_FILENAME).read_text())["weight_map"]
    names=loader.tensor_names(a.layer);raw={}
    excluded={"experts_gate_up","experts_down","shared_gate_proj","shared_up_proj","shared_down_proj"}
    for key,name in names.items():
        if key not in excluded:
            with safe_open(str(a.checkpoint/index[name]),framework="pt",device="cpu") as f:raw[name]=f.get_tensor(name)
    config=AutoConfig.from_pretrained(a.checkpoint,local_files_only=True).text_config
    config._attn_implementation="eager"
    module=hf.Qwen3_5MoeAttention(config,a.layer).float().to(a.gpu).eval()
    parameters={}
    for key in module.state_dict():
        name=f"model.language_model.layers.{a.layer}.self_attn.{key}"
        with safe_open(str(a.checkpoint/index[name]),framework="pt",device="cpu") as f:parameters[key]=f.get_tensor(name).float()
    module.load_state_dict(parameters)
    norm=hf.Qwen3_5MoeRMSNorm(config.hidden_size,eps=config.rms_norm_eps).float().to(a.gpu)
    norm.weight.data.copy_(raw[names["input_norm"]].float().to(a.gpu))
    rope=hf.Qwen3_5MoeTextRotaryEmbedding(config).to(a.gpu)
    # Reference.py materializes these non-persistent buffers on CUDA after
    # to_empty; a standalone constructor initially derives them on the CPU.
    inv_freq,_=rope.compute_default_rope_parameters(config,device=torch.device(f"cuda:{a.gpu}"))
    rope.register_buffer("inv_freq",inv_freq,persistent=False)
    rope.register_buffer("original_inv_freq",inv_freq.clone(),persistent=False)
    with torch.inference_mode():
        h=incoming.to(a.gpu).unsqueeze(0);normalized=norm(h)
        cos,sin=rope(h,torch.arange(a.tokens,device=a.gpu).unsqueeze(0))
        mask=torch.full((1,1,a.tokens,a.tokens),torch.finfo(torch.float32).min,device=a.gpu).triu(1)
        mixed,_=module(normalized,(cos,sin),mask)
    propagated={1:normalized.reshape(a.tokens,-1).cpu(),5:(mixed+h).reshape(a.tokens,-1).cpu()}
    dense=[replace(w,layer_idx=0) for w in loader.build_dense_weights(raw,num_layers=48,layers=[a.layer],include_final=False)]
    abi=Abi(a.lib);native={};deployment=Deployment(inflight_quota=1)
    widths=[3072,17408,17408,8192,3072]
    with Session([a.gpu],synthetic_experts=False,abi=abi,work_slabs=a.work_slabs,recv_ring_depth=1) as session:
        first=Pipeline([Node("qwen35_122b_probe_fa_1",0)],abi)
        session.load_model(first,lambda _:LoadedModel(dense={0:dense},experts={}),deployment)
        for stage,width in enumerate(widths,1):
            name=f"qwen35_122b_probe_fa_{stage}" if stage<5 else "qwen35_122b_fa_mixer"
            session.load_program(Pipeline([Node(name,0)],abi).payload(),deployment)
            native[stage]=submit_fetch(session,incoming,width,180000)
            (a.output_dir/f"native-stage-{stage}.f32").write_bytes(native[stage].numpy().tobytes())
            print("captured",stage,flush=True)
    actual={k:v.to(a.gpu) for k,v in native.items()};local={}
    with torch.inference_mode():
        q,gate=module.q_proj(actual[1]).reshape(a.tokens,32,512).chunk(2,-1)
        local[2]=torch.cat((q.reshape(a.tokens,-1),gate.reshape(a.tokens,-1),module.k_proj(actual[1]),module.v_proj(actual[1])),dim=-1)
        v=actual[2]
        q=module.q_norm(v[:,:8192].reshape(1,a.tokens,32,256)).transpose(1,2)
        k=module.k_norm(v[:,16384:16896].reshape(1,a.tokens,2,256)).transpose(1,2)
        q,k=hf.apply_rotary_pos_emb(q,k,cos,sin)
        local[3]=torch.cat((q.transpose(1,2).reshape(a.tokens,-1),v[:,8192:16384],k.transpose(1,2).reshape(a.tokens,-1),v[:,16896:]),dim=-1)
        v=actual[3]
        q=v[:,:8192].reshape(1,a.tokens,32,256).transpose(1,2)
        k=v[:,16384:16896].reshape(1,a.tokens,2,256).transpose(1,2)
        value=v[:,16896:].reshape(1,a.tokens,2,256).transpose(1,2)
        attended,_=hf.eager_attention_forward(module,q,k,value,mask,module.scaling)
        local[4]=attended.reshape(a.tokens,-1)*v[:,8192:16384].sigmoid()
        local[5]=module.o_proj(actual[4])+incoming.to(a.gpu)
    report=dict(schema="tapid.fa.actual_operands.v1",layer=a.layer,tokens=a.tokens,library_sha256=sha256_file(a.lib),stages={})
    for stage,tensor in native.items():
        entry={}
        if stage in propagated:entry["propagated_vs_hf"]=compare(tensor,propagated[stage])
        if stage in local:
            expected=local[stage].cpu()
            entry["same_actual_operand_oracle"]=compare(tensor,expected)
            entry["bitwise_mismatched_elements"]=int((tensor.view(torch.int32)!=expected.contiguous().view(torch.int32)).sum())
            pieces={2:[("q",0,8192),("gate",8192,16384),("k",16384,16896),("v",16896,17408)],
                    3:[("q",0,8192),("k",16384,16896)]}.get(stage,[])
            entry["components"]={name:compare(tensor[:,l:r],expected[:,l:r]) for name,l,r in pieces}
            (a.output_dir/f"hf-same-operand-stage-{stage}.f32").write_bytes(expected.contiguous().numpy().tobytes())
        report["stages"][str(stage)]=entry
    atomic_json(a.output_dir/"report.json",report);print(json.dumps(report["stages"],indent=2))
if __name__=="__main__":main()
