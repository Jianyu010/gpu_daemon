#!/usr/bin/env python3
"""Independent arithmetic check for the HF per-head gated RMSNorm."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'python')]
from tapid.bench.moe_acceptance import atomic_json,sha256_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe-lib',type=Path,required=True)
    p.add_argument('--output-report',type=Path,required=True)
    a=p.parse_args()
    if a.output_report.exists():raise FileExistsError(a.output_report)
    import torch
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNormGated
    torch.manual_seed(20261011);torch.set_num_threads(4)
    lib=ctypes.CDLL(str(a.probe_lib.resolve()))
    fn=lib.router_normalize_gated
    fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_float,ctypes.c_void_p]
    fn.restype=ctypes.c_int
    rows=32768;width=128
    norm=Qwen3_5MoeRMSNormGated(width,eps=1e-6).cuda()
    report=dict(schema='tapid.moe.gated_norm_arithmetic.v1',semantics='Standalone HF per-head arithmetic on deterministic random inputs, not full-model acceptance',
        torch=torch.__version__,probe_sha256=sha256_file(a.probe_lib),cases=[])
    with torch.no_grad():
        norm.weight.copy_(torch.randn(width,device='cuda'))
        for amplitude in (.01,1.,10.):
            x=torch.randn(rows,width,device='cuda')*amplitude
            gate=torch.randn_like(x)*amplitude
            output=torch.empty_like(x)
            code=fn(x.data_ptr(),gate.data_ptr(),norm.weight.data_ptr(),output.data_ptr(),rows,width,1e-6,torch.cuda.current_stream().cuda_stream)
            if code:raise RuntimeError(f'CUDA code {code}')
            reference=norm(x,gate)
            error=(output-reference).abs()
            report['cases'].append(dict(amplitude=amplitude,bitwise_hf=torch.equal(output,reference),
                max_abs=float(error.max()),mismatched_elements=int((output!=reference).sum())))
    report['passed']=all(v['bitwise_hf'] for v in report['cases'])
    atomic_json(a.output_report,report)
    print(json.dumps(report,indent=2))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
