#!/usr/bin/env python3
"""Queue the native ablations after the independent full-control GPU process."""
import fcntl,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from ablate import OUT,PY,VARIANTS,save

root=Path(__file__).resolve().parent
env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-a5cde4be-5c7b-eaf0-a2a6-3602e57d808d',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_MODULE_LOADING='EAGER',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
    PYTHONDONTWRITEBYTECODE='1',LD_PRELOAD='/usr/lib/x86_64-linux-gnu/libstdc++.so.6')
env.pop('PYTORCH_CUDA_ALLOC_CONF',None)
report=dict(schema='tapid.precision_ablation.suite.v1',phase='prefill',status='waiting_for_control',completed_accuracy=[])
save(OUT/'suite.json',report)
with (OUT.parent/'precision_ablation_gpu3.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    control=json.loads((OUT/'full_control/report.json').read_text())
    assert control['status']=='completed' and control['passed'],'full PR control did not pass'
    report['control_full48_passed']=True
    for name in VARIANTS:
        while not (OUT/'builds'/name/'libtapid_profile_py.build.json').exists():
            failures=list((OUT/'builds').glob('*/failure.json'))
            if failures:raise RuntimeError('build failed: '+str(failures))
            time.sleep(5)
        report.update(status='accuracy_running',current_variant=name)
        save(OUT/'suite.json',report)
        print('RUN ACCURACY',name,flush=True)
        command=[str(PY),'-u',str(root/'ablate.py'),'accuracy',name]
        with (OUT/f'accuracy-{name}.log').open('w') as f:
            r=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:
            report.update(status='runtime_failed',failed_variant=name,returncode=r.returncode)
            save(OUT/'suite.json',report);raise RuntimeError(name+' ablation harness failed')
        report['completed_accuracy'].append(name)
        save(OUT/'suite.json',report)
    report.update(status='performance_running')
    save(OUT/'suite.json',report)
    with (OUT/'benchmark_all.log').open('w') as f:
        r=subprocess.run([str(PY),'-u',str(root/'bench.py'),'all'],env=env,stdout=f,stderr=subprocess.STDOUT)
    report.update(status='completed' if r.returncode==0 else 'performance_failed',performance_returncode=r.returncode,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    save(OUT/'suite.json',report)
    if r.returncode:raise RuntimeError('performance harness failed')
print('SUITE COMPLETE',flush=True)
