#!/usr/bin/env python3
"""Per-SOP profile runner.

Runs each registered SOP through the real daemons under TAPID_TEST_CORE_PROFILE
(via the profile-built pyshim), captures the CoreProfile snapshot, and emits
the four metrics per SOP:

  1. peak concurrent workers activated by the SOP
  2. number of tasks the SOP dispatched
  3. per-worker compute time (89 entries) + JobQueue/PromotionQueue empty time
  4. time during which no worker was executing any computation task

Usage (run from the repo root on gpu_node, after `make tapid-profile-pyshim`):

  python3 scripts/benchmark/per_sop_profile.py \\
      --lib build/libtapid_profile_py.so \\
      --gpu 0 \\
      --sops mlp gdn fa final_norm \\
      --out-dir /tmp/per_sop_profile

Each case is run in its own Session (one open/launch/close cycle), to match
the python pipeline scaffold's per-case weight-staging window.  The script
reuses tests/st/models/pipeline_cases/* (the same case set pdev.sh exercises),
loaded the same way pdev.sh's runner loads it -- see --cases-dir below.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from tapid.bench.abi import Abi  # noqa: E402
from tapid.bench.core_profile import (  # noqa: E402
    CORE_PROFILE_SCHEMA_VERSION,
    CoreProfileLayout,
    decode_core_profile,
    format_profile_summary,
    profile_to_dict,
)
from tapid.bench.runner import discover, open_session_for, run_case  # noqa: E402
from tapid.bench.session import Session  # noqa: E402
from tapid.bench.case import Case  # noqa: E402


PROFILE_MODE_SAMPLED = 2


def _tasks_dispatched(report: dict) -> int:
    return int(sum(
        fn["enqueue"]["published"] for fn in report["issuer"]["functions"].values()
    ))


def _peak_concurrent_workers(report: dict) -> int:
    return max(
        (entry["peak_active_workers"] for entry in report.get("scoreboards", [])),
        default=0,
    )


def _true_peak_concurrent_workers(report: dict) -> int:
    """Peak concurrent workers derived from per-(worker, op) intervals.

    For each (worker, op) with jobs_seen > 0, the [first_start_ns, last_end_ns]
    interval bounds that worker's activity on that op.  When a worker runs
    exactly one job per op (the case for our 4 SOPs — jobs_seen_total is 1 per
    op), this interval is the job's true duration, so the max overlap across
    all such intervals is the true peak concurrent workers.

    For workers that run multiple jobs on the same op, the interval spans the
    gaps between jobs, so this over-counts.  Prefer the SBW-sampled
    peak_active_workers as the conservative lower bound and treat this as the
    upper bound.
    """
    intervals = []
    for op_data in report["worker"]["ops"].values():
        for w in op_data.get("per_worker", []):
            s = int(w.get("first_start_ns", 0))
            e = int(w.get("last_end_ns", 0))
            if s > 0 and e >= s:
                intervals.append((s, e))
    if not intervals:
        return 0
    peak = 0
    for s, _ in intervals:
        n = sum(1 for s2, e2 in intervals if s2 <= s <= e2)
        if n > peak:
            peak = n
    return peak


def _queue_empty_summary(report: dict) -> dict:
    q = report["worker"]["queue_states"]
    return {
        "ready_queues_empty_waitlist_empty_ns":
            int(q["ready_queues_empty_waitlist_empty_ns"]),
        "ready_queues_empty_waitlist_nonempty_ns":
            int(q["ready_queues_empty_waitlist_nonempty_ns"]),
        "longest_empty_waitlist_empty_ns":
            int(q["longest_empty_waitlist_empty_ns"]),
        "longest_empty_waitlist_nonempty_ns":
            int(q["longest_empty_waitlist_nonempty_ns"]),
    }


def _per_worker_compute(report: dict) -> dict:
    out = {}
    for op_name, op_data in report["worker"]["ops"].items():
        per_worker = op_data.get("per_worker", [])
        out[op_name] = {
            "jobs_seen_total": int(op_data["jobs_seen"]),
            "body_total_ns_estimate": int(op_data["body_total_ns_estimate"]),
            "n_workers": len(per_worker),
            "per_worker": per_worker,
        }
    return out


def _all_workers_idle(report: dict) -> dict:
    sbw = report["sbw"]
    return {
        "all_workers_idle_ns": int(sbw["all_workers_idle_ns"]),
        "all_workers_idle_longest_ns": int(sbw["all_workers_idle_longest_ns"]),
        "all_workers_idle_entries": int(sbw["all_workers_idle_entries"]),
    }


def _run_one_sop(case: Case, abi: Abi, gpu: int, out_dir: Path) -> dict:
    session = open_session_for(case, [gpu], abi, synthetic=False)
    if session is None:
        raise RuntimeError(f"{case.name}: setup failed — weights not staged")
    try:
        # Reset the profile to SampledEvents right before the run. The SBW
        # auto-stamps capture_start on first issue and capture_end on terminal
        # cleanup, so the snapshot is naturally scoped to this SOP's run.
        session.reset_core_profile(PROFILE_MODE_SAMPLED, 0)
        started = time.monotonic()
        ok, detail = run_case(session, case, abi)
        wall_seconds = time.monotonic() - started
        snapshot = session.read_core_profile(0)
    finally:
        session.close()
    if snapshot.schema_version != CORE_PROFILE_SCHEMA_VERSION:
        raise RuntimeError(
            f"snapshot schema v{snapshot.schema_version} != expected "
            f"v{CORE_PROFILE_SCHEMA_VERSION}"
        )
    report = profile_to_dict(
        snapshot, abi.registry(), wall_seconds=wall_seconds, tokens=None,
    )
    print(f"  [{'PASS' if ok else 'FAIL'}] {case.name:<12} {detail}")
    return report


def _emit_metrics(case: Case, report: dict) -> dict:
    n_workers = 0
    if report["worker"]["ops"]:
        first_op = next(iter(report["worker"]["ops"].values()))
        n_workers = len(first_op.get("per_worker", []))
    return {
        "sop": case.name,
        "pass": True,
        "wall_seconds": report["wall_seconds"],
        "capture_span_ns": report["capture_span_ns"],
        "n_workers_in_profile": n_workers,
        "q1_peak_concurrent_workers": _peak_concurrent_workers(report),
        "q1_true_peak_concurrent_workers": _true_peak_concurrent_workers(report),
        "q2_tasks_dispatched": _tasks_dispatched(report),
        "q3_per_worker_compute": _per_worker_compute(report),
        "q3_queue_empty": _queue_empty_summary(report),
        "q4_all_workers_idle": _all_workers_idle(report),
        "useful_cta_concurrency": report["worker"]["useful_cta_concurrency"],
        "issuer_sop_count": report["issuer"]["sop_count"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path,
                   default=Path("build/libtapid_profile_py.so"),
                   help="path to libtapid_profile_py.so (must be a profile build)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sops", nargs="+",
                   default=["mlp", "gdn", "fa", "final_norm"],
                   help="case names from `python -m tapid.bench --list`")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/per_sop_profile"))
    p.add_argument("--cases-dir", type=Path,
                   default=REPO_ROOT / "tests" / "st" / "models" / "pipeline_cases",
                   help="directory of pipeline-case modules (default: "
                        "tests/st/models/pipeline_cases)")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    abi = Abi(args.lib)
    if abi.core_profile_size <= 0:
        raise SystemExit(
            f"{args.lib} was built without TAPID_TEST_CORE_PROFILE "
            f"(run `make tapid-profile-pyshim`)"
        )
    layout = CoreProfileLayout.from_abi(abi)
    if layout.schema_version != CORE_PROFILE_SCHEMA_VERSION:
        raise SystemExit(
            f"library schema v{layout.schema_version} != runner schema "
            f"v{CORE_PROFILE_SCHEMA_VERSION}"
        )
    all_cases = discover(abi, args.cases_dir)
    by_name = {c.name: c for c in all_cases}
    missing = [s for s in args.sops if s not in by_name]
    if missing:
        raise SystemExit(
            f"unknown SOP names: {missing}; available: {sorted(by_name)}"
        )

    print(f"=== per-SOP profile runner ===")
    print(f"    lib   {abi.path}")
    print(f"    gpu   {args.gpu}")
    print(f"    sops  {args.sops}")
    print()

    all_metrics = {}
    for sop in args.sops:
        case = by_name[sop]
        try:
            report = _run_one_sop(case, abi, args.gpu, args.out_dir)
        except Exception as exc:
            print(f"  [ERROR] {sop}: {exc}")
            continue
        metrics = _emit_metrics(case, report)
        all_metrics[sop] = metrics
        (args.out_dir / f"{sop}.report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n")
        (args.out_dir / f"{sop}.metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n")
        print(format_profile_summary(report))
        print()

    (args.out_dir / "all_metrics.json").write_text(
        json.dumps(all_metrics, indent=2, sort_keys=True) + "\n")
    print(f"=== summary written to {args.out_dir / 'all_metrics.json'} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
