#!/usr/bin/env python3
"""Generic lane/unroll screens for real small-row HF Down projections."""
import argparse,ctypes,itertools,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import torch
    import torch.nn.functional as F
    from qwen35_122b_native_common import loader,load_layer
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","carrier","probe-lib","output"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    carrier=torch.frombuffer(bytearray(a.carrier.read_bytes()),dtype=torch.float32).reshape(-1,6174).cuda();x=carrier[:,:1024].contiguous()
    ids=carrier[:,6144::3].contiguous().view(torch.int32)[:,:8];raw=load_layer(a.checkpoint);names=loader.tensor_names(0)
    lib=ctypes.CDLL(str(a.probe_lib));fn=lib.small_orders;fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*9+[ctypes.c_void_p];fn.restype=ctypes.c_int
    precise=lib.small_precise;precise.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p];precise.restype=ctypes.c_int
    serial=lib.small_serial_tile;serial.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p];serial.restype=ctypes.c_int
    configurations=[]
    for lanes,unroll,layout,separate,independent,merge,descending in itertools.product([4,8,16,32],[1,2,4,8],[0,1],[0,1],[0,1],[0,1,2,3],[0,1]):
        if lanes*unroll>128 or (not independent and merge):continue
        configurations.append((lanes,unroll,layout,separate,independent,merge,descending))
    report=dict(schema="tapid.moe.small_down_orders.v1",cases={})
    for eid in [26,12,117,132,78]:
        _,token_ids=torch.where(ids.T==eid);xx=x[token_ids].contiguous();rows=len(xx)
        w=raw[names["experts_down"]][eid].cuda().float().contiguous();expected=F.linear(xx,w)[:,:256].cpu();out=torch.empty((rows,256),device=0)
        best=[]
        code=precise(xx.data_ptr(),w.data_ptr(),out.data_ptr(),rows,256,torch.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError(code)
        actual=out.cpu();best.append(dict(config="fp64",mismatches=int((actual.view(torch.int32)!=expected.contiguous().view(torch.int32)).sum()),max_abs=float((actual-expected).abs().max())))
        for lanes,chunk in itertools.product([4,8,16,32],[64,128,256,512,1024]):
            code=serial(xx.data_ptr(),w.data_ptr(),out.data_ptr(),rows,256,lanes,chunk,torch.cuda.current_stream().cuda_stream)
            if code:raise RuntimeError(code)
            actual=out.cpu();best.append(dict(config=("serial_tile",lanes,chunk),mismatches=int((actual.view(torch.int32)!=expected.contiguous().view(torch.int32)).sum()),max_abs=float((actual-expected).abs().max())))
        for c in configurations:
            code=fn(xx.data_ptr(),w.data_ptr(),out.data_ptr(),rows,256,*c,torch.cuda.current_stream().cuda_stream)
            if code:raise RuntimeError(code)
            actual=out.cpu();mismatches=int((actual.view(torch.int32)!=expected.contiguous().view(torch.int32)).sum())
            best.append(dict(config=c,mismatches=mismatches,max_abs=float((actual-expected).abs().max())))
        best.sort(key=lambda v:(v["mismatches"],v["max_abs"]));report["cases"][str(eid)]=dict(rows=rows,orders=best[:20]);print(eid,rows,best[:3],flush=True);atomic_json(a.output,report)
if __name__=="__main__":main()
