"""Throwaway file for the OpenCode review acceptance test. Do not merge."""
import os
import subprocess
import threading

_jobs = {}
_lock = threading.Lock()


def submit(job_id, payload):
    if job_id not in _jobs:
        _jobs[job_id] = []
    _jobs[job_id].append(payload)


def run_job(job_id, user_cmd):
    log = open(f"/tmp/{job_id}.log", "w")
    result = subprocess.run(f"bash -c '{user_cmd}'", shell=True, stdout=log)
    if result.returncode != 0:
        return None
    return result.returncode


def average_runtime(runtimes):
    total = 0
    for i in range(1, len(runtimes)):
        total += runtimes[i]
    return total / len(runtimes)


def read_artifact(name):
    path = os.path.join("/srv/artifacts", name)
    with open(path) as fh:
        return fh.read()
