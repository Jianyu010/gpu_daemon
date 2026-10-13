#!/usr/bin/env python3
"""CPU order screens on saved real HF QK/PV operands and outputs."""
import argparse,ctypes,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/"python")]
def main():
    import numpy as np
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("stages","attention","probe-lib","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--rows",type=int,nargs="+",default=[0,31,63,127,255,511,767,1023])
    a=p.parse_args();v=np.memmap(a.stages/"native-stage-3.f32",dtype=np.float32,mode="r").reshape(-1,17408);tokens=len(v);rows=len(a.rows)
    qk=np.memmap(a.attention/"qk.f32",dtype=np.float32,mode="r").reshape(32,tokens,tokens)
    prob=np.memmap(a.attention/"softmax.f32",dtype=np.float32,mode="r").reshape(32,tokens,tokens)
    pv=np.memmap(a.attention/"pv.f32",dtype=np.float32,mode="r").reshape(32,tokens,256)
    cases={"qk":(v[a.rows,:256],v[:,16384:16640],qk[0,a.rows]),
           "pv":(prob[0,a.rows],v[:,16896:17152].T,pv[0,a.rows])}
    lib=ctypes.CDLL(str(a.probe_lib));fn=lib.sliced_projection;fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5;fn.restype=None
    report=dict(schema="tapid.fa.attention_cpu_reductions.v1",cases={})
    for name,(xx,ww,yy) in cases.items():
        x=np.ascontiguousarray(xx);w=np.ascontiguousarray(ww);ref=np.ascontiguousarray(yy);out=np.empty_like(ref);orders=[]
        for streams4 in [0,1]:
            for slices in range(1,17):
                fn(x.ctypes.data,w.ctypes.data,out.ctypes.data,rows,ref.shape[1],x.shape[1],slices,streams4)
                orders.append(dict(slices=slices,streams4=streams4,bitwise_mismatches=int(np.count_nonzero(out.view(np.int32)!=ref.view(np.int32))),max_abs=float(np.max(np.abs(out-ref)))))
        report["cases"][name]=sorted(orders,key=lambda v:(v["bitwise_mismatches"],v["max_abs"]))
        print(name,report["cases"][name][:4],flush=True);atomic_json(a.output,report)
if __name__=="__main__":main()
