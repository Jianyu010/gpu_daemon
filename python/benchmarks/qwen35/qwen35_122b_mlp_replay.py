#!/usr/bin/env python3
"""Replay the actual HF MoE module on saved native normalized input."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
    from qwen35_122b_native_common import load_layer,compare
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","carrier","reference-dir","output-dir"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    c=torch.frombuffer(bytearray(a.carrier.read_bytes()),dtype=torch.float32).reshape(-1,6174);tokens=len(c);x=c[:,:3072].contiguous().cuda()
    config=AutoConfig.from_pretrained(a.checkpoint,local_files_only=True).text_config
    with torch.device('meta'):model=Qwen3_5MoeSparseMoeBlock(config)
    model.to_empty(device='cuda:0');raw=load_layer(a.checkpoint)
    with torch.no_grad():
        for name,param in model.state_dict(keep_vars=True).items():param.copy_(raw['model.language_model.layers.0.mlp.'+name].float().cuda())
    captured={}
    for name,key in [('gate','router'),('experts','routed'),('shared_expert','shared'),('shared_expert_gate','shared_gate')]:
        getattr(model,name).register_forward_hook(lambda m,i,o,key=key:captured.update({key:o}))
    model.eval()
    with torch.inference_mode():out=model(x.unsqueeze(0)).reshape(tokens,3072)
    b=a.reference_dir;m=json.loads((b/'manifest.json').read_text())
    report=dict(schema='tapid.moe.hf_module_replay.v1',comparisons={})
    with safe_open(str(b/m['artifacts'][str(tokens)]['file']),framework='pt',device='cpu') as f:
        for key,actual,expected in [('routed',captured['routed'],f.get_tensor('layer.0.expert_out')),
            ('moe',out,f.get_tensor('layer.0.recombine_out')),
            ('weights',captured['router'][1],f.get_tensor('layer.0.router_topk_weights'))]:
            report['comparisons'][key]=compare(actual.cpu(),expected)
            (a.output_dir/(key+'.f32')).write_bytes(actual.contiguous().cpu().numpy().tobytes())
    (a.output_dir/'shared.f32').write_bytes((captured['shared']*captured['shared_gate'].sigmoid()).contiguous().cpu().numpy().tobytes())
    atomic_json(a.output_dir/'report.json',report);print(report)
if __name__=='__main__':main()
