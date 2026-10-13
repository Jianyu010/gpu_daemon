#!/usr/bin/env python3
"""Screen K/V reductions using saved real HF/native operands, CPU only."""
import argparse,ctypes,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import numpy as np
    from safetensors import safe_open
    from tapid.bench.moe_acceptance import atomic_json
    from qwen35_122b_native_common import loader
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","stages","probe-lib","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--layer",type=int,default=3);p.add_argument("--rows",type=int,default=16)
    a=p.parse_args();x=np.ascontiguousarray(np.memmap(a.stages/"native-stage-1.f32",dtype=np.float32,mode="r").reshape(-1,3072)[:a.rows])
    expected=np.memmap(a.stages/"hf-same-operand-stage-2.f32",dtype=np.float32,mode="r").reshape(-1,17408)[:a.rows]
    names=loader.tensor_names(a.layer);index=json.loads((a.checkpoint/loader.INDEX_FILENAME).read_text())["weight_map"]
    lib=ctypes.CDLL(str(a.probe_lib));fn=lib.sliced_projection
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5;fn.restype=None
    report=dict(schema="tapid.fa.saved_operand_cpu_reductions.v1",cases={})
    for key,start in [("attn_k",16384),("attn_v",16896)]:
        name=names[key]
        with safe_open(str(a.checkpoint/index[name]),framework="pt",device="cpu") as f:w=f.get_tensor(name).float().numpy().copy()
        ref=np.ascontiguousarray(expected[:,start:start+512]);out=np.empty_like(ref);orders=[]
        for streams4 in [0,1]:
            for slices in range(1,33):
                fn(x.ctypes.data,w.ctypes.data,out.ctypes.data,a.rows,512,3072,slices,streams4)
                orders.append(dict(slices=slices,streams4=streams4,bitwise_mismatches=int(np.count_nonzero(out.view(np.int32)!=ref.view(np.int32))),max_abs=float(np.max(np.abs(out-ref)))))
        report["cases"][key]=sorted(orders,key=lambda v:(v["bitwise_mismatches"],v["max_abs"]))
        print(key,report["cases"][key][:3],flush=True)
        atomic_json(a.output,report)
if __name__=="__main__":main()
