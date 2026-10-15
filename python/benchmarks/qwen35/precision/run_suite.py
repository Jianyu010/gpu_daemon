#!/usr/bin/env python3
"""Queue the native ablations after the independent full-control GPU process."""
import fcntl,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from ablate import OUT,PY,VARIANTS,save

root=Path(__file__).resolve().parent
from settings import gpu_environment, LOCK
env=gpu_environment()
report=dict(schema='tapid.precision_ablation.suite.v1',phase='prefill',status='waiting_for_control',completed_accuracy=[])
save(OUT/'suite.json',report)
with LOCK.open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    control=json.loads((OUT/'full_control/report.json').read_text())
    assert control['status']=='completed' and control['passed'],'full PR control did not pass'
    report['control_full48_passed']=True
    for name in VARIANTS:
        if not (OUT/'builds'/name/'libtapid_profile_py.build.json').exists():
            raise RuntimeError('build is not complete: '+name+'; run the build stage first')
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
