#!/usr/bin/env python3
"""Serialize native C-ABI timing behind the completed main GPU experiment."""
import fcntl,json,os,subprocess
from pathlib import Path
from ablate import OUT,PY,save

env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-a5cde4be-5c7b-eaf0-a2a6-3602e57d808d',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_MODULE_LOADING='EAGER',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
    PYTHONDONTWRITEBYTECODE='1',LD_PRELOAD='/usr/lib/x86_64-linux-gnu/libstdc++.so.6')
env.pop('PYTORCH_CUDA_ALLOC_CONF',None)
with (OUT.parent/'precision_ablation_gpu3.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert json.loads((OUT/'benchmark_suite.json').read_text())['passed'],'interface timing suite did not pass'
    with (OUT/'native_latency.log').open('w') as log:
        rc=subprocess.run([str(PY),'-u',str(Path(__file__).with_name('bench_native.py')),'all'],env=env,
                          stdout=log,stderr=subprocess.STDOUT).returncode
    save(OUT/'native_latency_status.json',dict(phase='prefill',status='completed' if rc==0 else 'failed',returncode=rc))
    if rc:raise RuntimeError('native latency benchmark failed')
print('NATIVE C ABI TIMING COMPLETE',flush=True)
