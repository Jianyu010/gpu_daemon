#!/usr/bin/env python3
"""Standalone native chunk scan on saved actual prepared operands."""
import argparse,ctypes,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import torch
    from qwen35_122b_native_common import compare
    from tapid.bench.moe_acceptance import atomic_json,sha256_file
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stage-results","probe-lib","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--tokens",type=int,default=1024);p.add_argument("--gpu",type=int,default=0)
    a=p.parse_args();torch.set_num_threads(4);torch.cuda.set_device(a.gpu)
    def load(name,width):return torch.frombuffer(bytearray((a.stage_results/name).read_bytes()),dtype=torch.float32).reshape(a.tokens,width)
    x=load("native-stage-4.f32",20612).to(a.gpu)
    expected=load("hf-same-operand-stage-5.f32",16384)
    y=torch.empty((a.tokens,16384),dtype=torch.float32,device=a.gpu)
    lib=ctypes.CDLL(str(a.probe_lib));fn=lib.tapid_gdn_chunk_probe
    fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint32];fn.restype=ctypes.c_int
    code=fn(a.gpu,x.data_ptr(),y.data_ptr(),a.tokens)
    if code:raise RuntimeError(f"CUDA error {code}")
    actual=y.cpu()
    report=dict(schema="tapid.gdn.chunk.actual_operand_probe.v1",tokens=a.tokens,probe_sha256=sha256_file(a.probe_lib),
        output=compare(actual,expected),scan_output=compare(actual[:,:8192],expected[:,:8192]),
        bitwise_mismatched_elements=int((actual.view(torch.int32)!=expected.view(torch.int32)).sum()),
        reference_injected_into_native=False)
    atomic_json(a.output,report);print(json.dumps(report,indent=2))
    a.output.with_suffix(".f32").write_bytes(actual.numpy().tobytes())
if __name__=="__main__":main()
