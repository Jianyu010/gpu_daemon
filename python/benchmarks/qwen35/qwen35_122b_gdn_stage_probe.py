#!/usr/bin/env python3
"""Compare native GDN stages with HF on identical actual operands.

HF work runs before launch or after close. No reference tensor is injected
into a native stage, and this diagnostic is not full-model acceptance.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]


def main():
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoConfig
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as hf
    from models.model_assembly.qwen3_5_122b_moe import loader
    from tapid.bench.abi import Abi
    from tapid.bench.session import Session, LoadedModel, Deployment
    from tapid.bench.pipeline import Pipeline, Node
    from tapid.bench.moe_acceptance import atomic_json, source_manifest, sha256_file
    from qwen35_122b_native_common import compare, submit_fetch
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference-dir", "lib", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--observed-input", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--work-slabs", type=int, default=9)
    p.add_argument("--timeout-ms", type=int, default=180000)
    a = p.parse_args()
    if a.layer % 4 == 3: p.error("GDN layer required")
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(a.gpu)
    manifest = json.loads((a.reference_dir / "manifest.json").read_text())
    with safe_open(str(a.reference_dir / manifest["artifacts"][str(a.tokens)]["file"]), framework="pt", device="cpu") as ref:
        incoming = (ref.get_tensor("embed_out") if a.layer == 0 else ref.get_tensor(f"layer.{a.layer-1}.residual_out"))
    if a.observed_input:
        incoming = torch.frombuffer(bytearray(a.observed_input.read_bytes()), dtype=torch.float32).reshape(a.tokens, loader.HIDDEN)
    names = loader.tensor_names(a.layer)
    index = json.loads((a.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    exclude = {"experts_gate_up", "experts_down", "shared_gate_proj", "shared_up_proj", "shared_down_proj"}
    raw = {}
    for key, name in names.items():
        if key not in exclude:
            with safe_open(str(a.checkpoint / index[name]), framework="pt", device="cpu") as f:
                raw[name] = f.get_tensor(name)
    config = AutoConfig.from_pretrained(a.checkpoint, local_files_only=True).text_config
    delta = hf.Qwen3_5MoeGatedDeltaNet(config, a.layer).float().to(a.gpu).eval()
    prefix = f"model.language_model.layers.{a.layer}.linear_attn."
    parameters = {}
    for key in delta.state_dict():
        name = prefix + key
        with safe_open(str(a.checkpoint / index[name]), framework="pt", device="cpu") as f:
            parameters[key] = f.get_tensor(name).float()
    delta.load_state_dict(parameters)
    norm = hf.Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps).float().to(a.gpu)
    norm.weight.data.copy_(raw[names["input_norm"]].float().to(a.gpu))
    capture = {}
    handles = []
    def hook(name):
        def run(_module, _args, value): capture[name] = value.detach().clone()
        return run
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "norm"):
        handles.append(getattr(delta, name).register_forward_hook(hook(name)))
    def before_norm(_module, values):
        capture["scan"] = values[0].detach().clone()
        capture["scan_z"] = values[1].detach().clone()
    handles.append(delta.norm.register_forward_pre_hook(before_norm))
    with torch.inference_mode():
        h = incoming.to(a.gpu).unsqueeze(0)
        normalized = norm(h)
        mixer = delta(normalized)
    nk, nv = config.linear_num_key_heads, config.linear_num_value_heads
    dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
    qkv_width, value_width = 2*nk*dk + nv*dv, nv*dv
    widths = [loader.HIDDEN, qkv_width+value_width+2*nv+4,
              qkv_width+value_width+2*nv+4, qkv_width+value_width+2*nv+4,
              2*value_width, value_width, loader.HIDDEN]
    hf_values = {1: normalized.reshape(a.tokens,-1).cpu(),
                 5: torch.cat((capture["scan"].reshape(a.tokens,-1),capture["scan_z"].reshape(a.tokens,-1)),dim=-1).cpu(),
                 6: capture["norm"].reshape(a.tokens,-1).cpu(),
                 7: (mixer+h).reshape(a.tokens,-1).cpu()}
    for handle in handles: handle.remove()
    capture.clear()
    dense = [replace(w, layer_idx=0) for w in loader.build_dense_weights(raw,num_layers=48,layers=[a.layer],include_final=False)]
    abi = Abi(a.lib)
    plan = Deployment(inflight_quota=1)
    native = {}
    with Session([a.gpu],synthetic_experts=False,abi=abi,work_slabs=a.work_slabs,recv_ring_depth=1) as session:
        first = Pipeline([Node("qwen35_122b_probe_gdn_1",0)],abi)
        session.load_model(first,lambda _:LoadedModel(dense={0:dense},experts={}),plan,timeout_ms=a.timeout_ms)
        for stage, width in enumerate(widths,1):
            name = f"qwen35_122b_probe_gdn_{stage}" if stage<7 else "qwen35_122b_gdn_mixer"
            pipe = Pipeline([Node(name,0)],abi)
            session.load_program(pipe.payload(),plan,timeout_ms=a.timeout_ms)
            native[stage] = submit_fetch(session,incoming,width,a.timeout_ms)
            (a.output_dir/f"native-stage-{stage}.f32").write_bytes(native[stage].contiguous().numpy().tobytes())
            print("captured native stage",stage,flush=True)
    # Local oracles consume actual native intermediate bytes, after the daemon closes.
    actual = {k:v.to(a.gpu) for k,v in native.items()}
    local = {}
    with torch.inference_mode():
        n = actual[1]
        local[2] = torch.cat((delta.in_proj_qkv(n),delta.in_proj_z(n),delta.in_proj_b(n),delta.in_proj_a(n)),dim=-1)
        v = actual[2]
        conv = F.conv1d(v[:,:qkv_width].T.unsqueeze(0),delta.conv1d.weight,padding=delta.conv_kernel_size-1,groups=qkv_width)[0,:,:a.tokens].T
        local[3] = torch.cat((F.silu(conv),v[:,qkv_width:-4]),dim=-1)
        v = actual[3]
        q = hf.l2norm(v[:,:nk*dk].reshape(a.tokens,nk,dk)).reshape(a.tokens,-1)
        k = hf.l2norm(v[:,nk*dk:2*nk*dk].reshape(a.tokens,nk,dk)).reshape(a.tokens,-1)
        tail = qkv_width + value_width
        b = v[:,tail:tail+nv].sigmoid()
        g = -delta.A_log.float().exp()*F.softplus(v[:,tail+nv:tail+2*nv]+delta.dt_bias)
        local[4] = torch.cat((q,k,v[:,2*nk*dk:tail],g,b),dim=-1)
        v = actual[4]
        q = v[:,:nk*dk].reshape(1,a.tokens,nk,dk).repeat_interleave(nv//nk,dim=2)
        k = v[:,nk*dk:2*nk*dk].reshape(1,a.tokens,nk,dk).repeat_interleave(nv//nk,dim=2)
        value = v[:,2*nk*dk:qkv_width].reshape(1,a.tokens,nv,dv)
        o,_ = hf.torch_chunk_gated_delta_rule(q,k,value,v[:,tail:tail+nv].unsqueeze(0),v[:,tail+nv:tail+2*nv].unsqueeze(0),use_qk_l2norm_in_kernel=False)
        local[5] = torch.cat((o.reshape(a.tokens,-1),v[:,qkv_width:tail]),dim=-1)
        v = actual[5]
        local[6] = delta.norm(v[:,:value_width].reshape(-1,dv),v[:,value_width:].reshape(-1,dv)).reshape(a.tokens,-1)
        local[7] = delta.out_proj(actual[6]) + incoming.to(a.gpu)
    report = dict(schema="tapid.gdn.actual_operands.v1",layer=a.layer,tokens=a.tokens,
        observed_input=str(a.observed_input),library_sha256=sha256_file(a.lib),
        native_build_source=source_manifest(ROOT,build_only=True)["sha256"],stages={})
    for stage in native:
        record = {}
        if stage in hf_values: record["propagated_vs_hf"] = compare(native[stage],hf_values[stage])
        if stage in local:
            columns = local[stage].shape[-1]
            record["same_actual_operand_oracle"] = compare(native[stage][:,:columns],local[stage].cpu())
            pieces = {2: [("qkv",0,qkv_width),("z",qkv_width,qkv_width+value_width),
                          ("b",qkv_width+value_width,qkv_width+value_width+nv),
                          ("a",qkv_width+value_width+nv,qkv_width+value_width+2*nv)],
                      4: [("q",0,nk*dk),("k",nk*dk,2*nk*dk),
                          ("g",tail,tail+nv),("beta",tail+nv,tail+2*nv)]}.get(stage,[])
            record["same_operand_components"] = {name:compare(native[stage][:,left:right],local[stage][:,left:right].cpu())
                                                 for name,left,right in pieces}
            (a.output_dir/f"hf-same-operand-stage-{stage}.f32").write_bytes(local[stage].cpu().contiguous().numpy().tobytes())
        report["stages"][str(stage)] = record
    atomic_json(a.output_dir/"report.json",report)
    print(json.dumps(report["stages"],indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
