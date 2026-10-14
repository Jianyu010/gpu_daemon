"""Throwaway file for the OpenCode review acceptance test. Do not merge."""
import threading

_jobs: dict[str, list[dict]] = {}
_lock = threading.Lock()


def submit(job_id: str, payload: dict) -> None:
    """Queue a payload under job_id."""
    with _lock:
        _jobs.setdefault(job_id, []).append(payload)


def pending(job_id: str) -> int:
    """Number of queued payloads for job_id."""
    with _lock:
        return len(_jobs.get(job_id, ()))


def average_runtime(runtimes: list[float]) -> float:
    """Mean of runtimes; 0.0 for an empty list."""
    if not runtimes:
        return 0.0
    return sum(runtimes) / len(runtimes)


def drain(job_id: str) -> list[dict]:
    """Remove and return every queued payload for job_id."""
    with _lock:
        return _jobs.pop(job_id, [])
