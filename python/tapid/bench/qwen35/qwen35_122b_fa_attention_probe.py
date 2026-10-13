#!/usr/bin/env python3
"""Standalone HF attention operand/launch capture from saved native QKV."""
import argparse,ctypes,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import torch
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import repeat_kv
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("stages","launch-lib","output-dir"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    x=torch.frombuffer(bytearray((a.stages/"native-stage-3.f32").read_bytes()),dtype=torch.float32).reshape(-1,17408).cuda()
    rows=len(x);q=x[:,:8192].reshape(1,rows,32,256).transpose(1,2)
    k=repeat_kv(x[:,16384:16896].reshape(1,rows,2,256).transpose(1,2),16)
    v=repeat_kv(x[:,16896:].reshape(1,rows,2,256).transpose(1,2),16)
    lib=ctypes.CDLL(str(a.launch_lib));lib.projection_inventory_read.restype=ctypes.c_char_p
    report=dict(schema="tapid.fa.actual_operand_attention.v1",rows=rows,cases={})
    def capture(tag,operation):
        if lib.projection_inventory_begin():raise RuntimeError("CUPTI subscribe failed")
        try:
            operation();torch.cuda.synchronize()
            if lib.projection_inventory_metadata():raise RuntimeError("metadata failed")
            y=operation();torch.cuda.synchronize()
            launches=json.loads(b"["+lib.projection_inventory_read()+b"]")
        finally:lib.projection_inventory_end()
        (a.output_dir/(tag+".f32")).write_bytes(y.contiguous().cpu().numpy().tobytes())
        report["cases"][tag]=dict(shape=list(y.shape),launches=launches)
        print(tag,[(e["name"],e["grid"]) for e in launches],flush=True)
        return y
    scores=capture("qk",lambda:torch.matmul(q,k.transpose(-1,-2)))
    scores=scores*.0625+torch.full((rows,rows),torch.finfo(torch.float32).min,device=0).triu(1)
    probabilities=capture("softmax",lambda:scores.softmax(-1))
    capture("pv",lambda:torch.matmul(probabilities,v))
    atomic_json(a.output_dir/"report.json",report)
if __name__=="__main__":main()
