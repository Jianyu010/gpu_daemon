#!/usr/bin/env python3
"""Find split-K reduction parity using saved actual native GDN norm outputs."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]

def main():
    import torch
    from safetensors import safe_open
    from models.model_assembly.qwen3_5_122b_moe import loader
    from qwen35_122b_native_common import compare
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","stage-results","probe-lib","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--layer",type=int,default=0)
    p.add_argument("--tokens",type=int,default=1024)
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--launch-probe-lib",type=Path)
    p.add_argument("--profile-hf",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(4);torch.cuda.set_device(a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    def load(file,width): return torch.frombuffer(bytearray(file.read_bytes()),dtype=torch.float32).reshape(a.tokens,width)
    x=load(a.stage_results/"native-stage-1.f32",3072).to(a.gpu)
    reference=load(a.stage_results/"hf-same-operand-stage-2.f32",20608)[:,-128:]
    names=loader.tensor_names(a.layer)
    index=json.loads((a.checkpoint/loader.INDEX_FILENAME).read_text())["weight_map"]
    values=[]
    for key in ("in_proj_b","in_proj_a"):
        with safe_open(str(a.checkpoint/index[names[key]]),framework="pt",device="cpu") as f:
            values.append(f.get_tensor(names[key]).float())
    weight=torch.cat(values,dim=0).T.contiguous().to(a.gpu)
    metadata={}
    w=values[0].contiguous().to(a.gpu)
    hf_actual=torch.nn.functional.linear(x,w).cpu()
    metadata["hf_reproduces_saved_b_bitwise"]=torch.equal(hf_actual.view(torch.int32),reference[:,:64].contiguous().view(torch.int32))
    if not metadata["hf_reproduces_saved_b_bitwise"]: raise ValueError("saved same-operand HF projection not reproduced")
    if a.launch_probe_lib:
        launch=ctypes.CDLL(str(a.launch_probe_lib))
        if launch.router_launch_begin():raise RuntimeError("CUPTI initialization failed")
        try:
            torch.nn.functional.linear(x,w);torch.cuda.synchronize()
            metadata["launch_query_code"]=launch.router_launch_metadata()
            torch.nn.functional.linear(x,w);torch.cuda.synchronize()
        finally:launch.router_launch_end()
    if a.profile_hf:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            torch.nn.functional.linear(x,w);torch.cuda.synchronize()
        metadata["hf_cuda_kernels"]=[e.name for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA]
    result=torch.empty((a.tokens,128),device=a.gpu,dtype=torch.float32)
    library=ctypes.CDLL(str(a.probe_lib))
    fn=library.tapid_gdn_ba_arithmetic_probe
    fn.argtypes=[ctypes.c_int,*([ctypes.c_void_p]*3),*([ctypes.c_uint32]*5)];fn.restype=ctypes.c_int
    cases=[]
    for parts in range(1,41):
        for alignment in (1,16,32,64):
            code=fn(a.gpu,x.data_ptr(),weight.data_ptr(),result.data_ptr(),a.tokens,128,3072,parts,alignment)
            if code: raise RuntimeError(f"CUDA error {code}")
            actual=result.cpu()
            metric=compare(actual,reference)
            case=dict(parts=parts,alignment=alignment,slice=((3072+parts-1)//parts+alignment-1)//alignment*alignment,
                bitwise_identity=torch.equal(actual.view(torch.int32),reference.contiguous().view(torch.int32)),
                bitwise_mismatched_elements=int((actual.view(torch.int32)!=reference.contiguous().view(torch.int32)).sum()),**metric)
            cases.append(case)
    sliced=library.tapid_gdn_ba_sliced_probe
    sliced.argtypes=[ctypes.c_int,*([ctypes.c_void_p]*3),*([ctypes.c_uint32]*3)];sliced.restype=ctypes.c_int
    for stride in (1,2,4,8,16,32,64,128,256):
        for merge in range(4):
            code=sliced(a.gpu,x.data_ptr(),weight.data_ptr(),result.data_ptr(),a.tokens,stride,merge)
            if code:raise RuntimeError(f"CUDA error {code}")
            actual=result.cpu()
            metric=compare(actual,reference)
            cases.append(dict(external_parts=3,internal_parts=4,stride=stride,merge=merge,
                bitwise_identity=torch.equal(actual.view(torch.int32),reference.contiguous().view(torch.int32)),
                bitwise_mismatched_elements=int((actual.view(torch.int32)!=reference.contiguous().view(torch.int32)).sum()),**metric))
    report=dict(schema="tapid.gdn.ba.same_operand_probe.v1",layer=a.layer,tokens=a.tokens,
        cases=sorted(cases,key=lambda c:(c["bitwise_mismatched_elements"],c["max_abs"])),reference_injected_into_native=False,**metadata)
    atomic_json(a.output,report)
    print(json.dumps(report["cases"][:5],indent=2))

if __name__=="__main__":main()
