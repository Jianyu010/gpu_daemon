#!/usr/bin/env python3
"""Isolate PR #221's prefix reduction while preserving router slot order."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import supplement as shared
import ablate

MAIN_OUT=shared.OUT
OUT=shared.ORIGINAL_OUT/'supplement_prefix'
REFERENCE_NAME='full_patch_control'
NEW_NAME='no_sum_prefix'
FLAGS={REFERENCE_NAME:shared.NEW[REFERENCE_NAME],
       NEW_NAME:dict(ablate.flags(p=0),ABLATION_TOPK_TIES=1)}

def configure():
    shared.OUT=OUT;shared.NEW=FLAGS;shared.VARIANTS=FLAGS
    ablate.OUT=OUT;ablate.SRC=shared.SRC;ablate.VARIANTS=FLAGS
    # The shared runner must launch this entrypoint in its child processes.
    shared.__file__=__file__

def prepare_build():
    assert not OUT.exists(),'do not overwrite an experiment'
    OUT.mkdir();(OUT/'builds').mkdir()
    (OUT/'builds'/REFERENCE_NAME).symlink_to(MAIN_OUT/'builds'/REFERENCE_NAME,target_is_directory=True)
    ablate.save(OUT/'experiment.json',dict(phase='prefill',variants=FLAGS,
        original_control_path=str(MAIN_OUT/'builds'/REFERENCE_NAME),
        semantics='disable only EP_SUM_PREFIX=8 to 0; probability-order slots, expert FFN, shared gate, top-k tie ordering and every other math flag remain enabled; directly isolates the native change in PR221'))
    ablate.build(NEW_NAME)

def run():
    # Wait for the main performance round to finish before compiling; CPU
    # compilation must not overlap the measured resident prefill timings.
    while True:
        path=MAIN_OUT/'benchmark_suite.json'
        if path.exists() and json.loads(path.read_text()).get('passed'):break
        if (MAIN_OUT/'status.json').exists() and json.loads((MAIN_OUT/'status.json').read_text())['status']=='failed':
            raise RuntimeError('main supplement failed')
        time.sleep(10)
    prepare_build()
    os.environ.update(shared.ENV)
    with (shared.ORIGINAL_OUT.parent/'precision_ablation_gpu3.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert json.loads((MAIN_OUT/'status.json').read_text())['status']=='completed'
        ablate.save(OUT/'status.json',dict(status='running',phase='prefill',stage='native_performance'))
        shared.performance()
        ablate.save(OUT/'status.json',dict(status='running',phase='prefill',stage='full48_accuracy'))
        ablate.accuracy(NEW_NAME);ablate.continue_long(NEW_NAME)
        ablate.save(OUT/'status.json',dict(status='completed',phase='prefill'))
    print('PREFIX SUPPLEMENT COMPLETE',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','child'])
    p.add_argument('--variant',choices=list(FLAGS));p.add_argument('--round',type=int,default=0)
    a=p.parse_args();configure()
    if a.action=='child':shared.child(a.variant,a.round)
    else:run()

if __name__=='__main__':main()
