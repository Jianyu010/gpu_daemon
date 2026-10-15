#!/usr/bin/env python3
"""Serialize native C-ABI timing behind the completed main GPU experiment."""
import fcntl,json,os,subprocess
from pathlib import Path
from ablate import OUT,PY,save

from settings import gpu_environment, LOCK
env=gpu_environment()
with LOCK.open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert json.loads((OUT/'benchmark_suite.json').read_text())['passed'],'interface timing suite did not pass'
    with (OUT/'native_latency.log').open('w') as log:
        rc=subprocess.run([str(PY),'-u',str(Path(__file__).with_name('bench_native.py')),'all'],env=env,
                          stdout=log,stderr=subprocess.STDOUT).returncode
    save(OUT/'native_latency_status.json',dict(phase='prefill',status='completed' if rc==0 else 'failed',returncode=rc))
    if rc:raise RuntimeError('native latency benchmark failed')
print('NATIVE C ABI TIMING COMPLETE',flush=True)
