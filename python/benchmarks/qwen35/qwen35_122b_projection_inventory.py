#!/usr/bin/env python3
"""Inventory standalone HF projection shapes and public launch metadata."""
import argparse,ctypes,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import torch
    import torch.nn.functional as F
    from qwen35_122b_native_common import load_layer,loader
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","carrier","launch-lib","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--rows",type=int,nargs="+",default=[15,31,129,141,157,176,446,1024])
    p.add_argument("--cases",nargs="+",choices=["routed","shared","shared_gate"],default=["routed","shared","shared_gate"])
    p.add_argument("--down",action="store_true")
    a=p.parse_args();torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    carrier=torch.frombuffer(bytearray(a.carrier.read_bytes()),dtype=torch.float32).reshape(-1,6174).cuda()
    x=carrier[:,:3072].contiguous();raw=load_layer(a.checkpoint);names=loader.tensor_names(0)
    weights={"routed":raw[names["experts_gate_up"]][0].cuda().float().contiguous(),
        "shared":raw[names["shared_gate_proj"]].cuda().float().contiguous(),
        "shared_gate":raw[names["shared_gate"]].cuda().float().contiguous()}
    if a.down:weights={"routed":raw[names["experts_down"]][0].cuda().float().contiguous()}
    lib=ctypes.CDLL(str(a.launch_lib));lib.projection_inventory_read.restype=ctypes.c_char_p
    if lib.projection_inventory_begin():raise RuntimeError("CUPTI subscribe failed")
    report=dict(schema="tapid.moe.hf_launch_inventory.v1",cases={})
    try:
        for name,w in weights.items():
            if name not in a.cases:continue
            report["cases"][name]={}
            for rows in a.rows:
                if not 1<=rows<=len(x):raise ValueError("rows outside input extent")
                xx=x[:rows,:w.shape[1]].contiguous();F.linear(xx,w);torch.cuda.synchronize()
                if lib.projection_inventory_metadata():raise RuntimeError("public CUDA metadata query failed")
                actual=F.linear(xx,w);torch.cuda.synchronize()
                launches=json.loads(b"["+lib.projection_inventory_read()+b"]")
                expected=F.linear(xx,w);torch.cuda.synchronize()
                report["cases"][name][str(rows)]=dict(columns=w.shape[0],launches=launches,
                    repeat_bitwise_mismatches=int((actual.view(torch.int32)!=expected.view(torch.int32)).sum()))
                print(name,rows,[(e["name"],e["grid"]) for e in launches],flush=True)
            atomic_json(a.output,report)
    finally:lib.projection_inventory_end()
if __name__=="__main__":main()
