#!/usr/bin/env python3
"""Screen generic projection reductions on actual saved normalized MoE input."""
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
    for name in ("checkpoint","carrier","probe-lib","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--expert",type=int,nargs="+",default=[236]);p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--variants",type=int,default=250)
    p.add_argument("--launch-dir",type=Path)
    p.add_argument("--down",action="store_true")
    a=p.parse_args();torch.set_num_threads(4);torch.cuda.set_device(a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    carrier=torch.frombuffer(bytearray(a.carrier.read_bytes()),dtype=torch.float32).reshape(-1,6174).to(a.gpu)
    x=carrier[:,:1024 if a.down else 3072].contiguous();ids=carrier[:,6144::3].contiguous().view(torch.int32)[:,:8]
    raw=load_layer(a.checkpoint);names=loader.tensor_names(0)
    inputs={}
    for expert in a.expert:
        _,tokens=torch.where(ids.T==expert)
        if len(tokens):inputs[f"routed-{expert}"]=(x[tokens].contiguous(),raw[names["experts_down" if a.down else "experts_gate_up"]][expert])
    inputs.update(shared=(x,raw[names["shared_down_proj" if a.down else "shared_gate_proj"]]))
    if not a.down:inputs["shared_gate"]=(x,raw[names["shared_gate"]])
    lib=ctypes.CDLL(str(a.probe_lib));fn=lib.router_project
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p];fn.restype=ctypes.c_int
    report=dict(schema="tapid.moe.projection_orders.v2",experts=a.expert,cases={})
    for name,(xx,w) in inputs.items():
        weight=w.to(a.gpu).float().contiguous();expected=F.linear(xx,weight)[:32].cpu()
        repeated=F.linear(xx,weight)[:32].cpu()
        repeat_mismatches=int((expected.view(torch.int32)!=repeated.view(torch.int32)).sum())
        if a.launch_dir:
            tag="gate" if name.startswith("routed-") else ("shared" if name=="shared" else "sgate")
            launch=ctypes.CDLL(str(a.launch_dir/f"lib{tag}_launch_probe.so"))
            if launch.router_launch_begin():raise RuntimeError("CUPTI subscribe failed")
            try:
                F.linear(xx,weight);torch.cuda.synchronize()
                code=launch.router_launch_metadata()
                print("launch",name,"query",code,flush=True)
                F.linear(xx,weight);torch.cuda.synchronize()
            finally:launch.router_launch_end()
        actual_x=xx[:32].contiguous();rows,n=expected.shape
        output=torch.empty((rows,n),device=a.gpu,dtype=torch.float32)
        cases=[]
        for variant in range(a.variants):
            code=fn(actual_x.data_ptr(),weight.data_ptr(),output.data_ptr(),rows,weight.shape[1],n,variant,torch.cuda.current_stream().cuda_stream)
            if code:raise RuntimeError(f"CUDA {code}")
            actual=output.cpu();error=actual-expected
            cases.append(dict(variant=variant,bitwise_mismatches=int((actual.view(torch.int32)!=expected.view(torch.int32)).sum()),
                max_abs=float(error.abs().max()),rel_rms=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(expected))))
        report["cases"][name]=dict(full_rows=len(xx),columns=n,screen_rows=rows,
            hf_repeat_bitwise_mismatches=repeat_mismatches,
            orders=sorted(cases,key=lambda c:(c["bitwise_mismatches"],c["max_abs"])))
        print(name,report["cases"][name]["orders"][:3],flush=True)
        atomic_json(a.output,report)
if __name__=="__main__":main()
