#!/usr/bin/env python3
"""Benchmark public C-ABI fetch into preallocated F32, without Python lists."""
import argparse
import ctypes
import itertools
from pathlib import Path
import sys

import bench
from ablate import OUT,VARIANTS,save

ORIGINAL=OUT
FAST=OUT/'native_latency'
SELECTED={name:VARIANTS[name] for name in ('full','no_gdn','no_attention')}
REQUESTS=itertools.count(0xB5000000)
BUFFERS={}

def fast_submit_fetch(session,hidden,cols=3072,timeout_ms=180000):
    import torch
    from tapid.bench.abi import DTYPE_F32,TapidError
    key=(len(hidden),cols)
    if key not in BUFFERS:
        tensor=torch.empty(key,dtype=torch.float32,device='cpu')
        pointer=ctypes.cast(tensor.data_ptr(),ctypes.POINTER(ctypes.c_float))
        BUFFERS[key]=(tensor,pointer)
    tensor,pointer=BUFFERS[key]
    rid=next(REQUESTS)
    session.submit(rid,hidden,len(hidden),3072,dtype=DTYPE_F32)
    rows=ctypes.c_uint32();width=ctypes.c_uint32()
    got=session._lib.tapid_fetch(session._handle,rid,timeout_ms,pointer,tensor.numel(),ctypes.byref(rows),ctypes.byref(width))
    if got<0:raise TapidError(session.abi.last_error())
    if got!=tensor.numel() or (rows.value,width.value)!=key:
        raise ValueError('raw fetch shape/element count mismatch')
    return tensor

def configure():
    FAST.mkdir(parents=True,exist_ok=True)
    if not (FAST/'builds').exists():(FAST/'builds').symlink_to(ORIGINAL/'builds',target_is_directory=True)
    bench.OUT=FAST
    bench.VARIANTS=SELECTED
    sys.path[:0]=[str(bench.SRC),str(bench.SRC/'python'),str(bench.SRC/'tests/st/real_weights')]
    import qwen35_122b_native_common
    qwen35_122b_native_common.submit_fetch=fast_submit_fetch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['all','child'])
    p.add_argument('--variant',choices=list(SELECTED));p.add_argument('--round',type=int,default=0)
    a=p.parse_args();configure()
    if a.action=='child':
        bench.child(a.variant,a.round)
        import json
        report=FAST/'performance'/f'round-{a.round}'/a.variant/'report.json'
        r=json.loads(report.read_text());r.update(schema='tapid.moe.native_prefill_ablation_performance.v1',
            fetch_materialization='public tapid_fetch into preallocated contiguous CPU F32; no Python float list or tensor construction inside timing',
            semantics='native submit-to-fetch host wall with preallocated result memory; setup/initial model load/graph install/warmups excluded; includes H2D/device/DtoH/runtime scheduling')
        save(report,r)
        return
    # Use the existing randomized round runner with a separate entrypoint.
    # Its subprocess argv needs this file so each child installs the fast fetch.
    bench.__file__=__file__
    bench.run_all()

if __name__=='__main__':main()
