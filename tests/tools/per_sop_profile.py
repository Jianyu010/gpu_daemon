#!/usr/bin/env python3
"""Per-SOP profile runner: run each registered SOP through the real daemons
under TAPID_TEST_CORE_PROFILE, decode the captured CoreProfile blob, and emit
the four metrics the user asked for, per SOP:

  1. peak concurrent workers activated by the SOP
  2. number of tasks the SOP dispatched
  3. per-worker compute time (89 entries) + JobQueue/PromotionQueue empty time
  4. time during which no worker was executing any computation task

Usage:
  ./tests/tools/per_sop_profile.py \\
      --binary  build/sop_gate_profile_test \\
      --lib     build/libtapid_profile_py.so \\
      --gpu     0 \\
      --sops    mlp gdn fa final_norm \\
      --out-dir /tmp/per_sop_profile
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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


# Tasks dispatched per SOP: summed across the issuer's per-func enqueue
# `published` counter. Each entry in `issuer.functions` already filters out
# zero-activity funcs, so the sum is exactly the jobs this SOP stamped.
def _tasks_dispatched(report: dict) -> int:
    return int(sum(
        fn["enqueue"]["published"] for fn in report["issuer"]["functions"].values()
    ))


def _peak_concurrent_workers(report: dict) -> int:
    return max(
        (entry["peak_active_workers"] for entry in report.get("scoreboards", [])),
        default=0,
    )


def _queue_empty_summary(report: dict) -> dict:
    q = report["worker"]["queue_states"]
    return {
        "ready_queues_empty_waitlist_empty_ns": int(q["ready_queues_empty_waitlist_empty_ns"]),
        "ready_queues_empty_waitlist_nonempty_ns":
            int(q["ready_queues_empty_waitlist_nonempty_ns"]),
        "longest_empty_waitlist_empty_ns":
            int(q["longest_empty_waitlist_empty_ns"]),
        "longest_empty_waitlist_nonempty_ns":
            int(q["longest_empty_waitlist_nonempty_ns"]),
    }


def _per_worker_compute(report: dict) -> dict:
    """Per-worker per-op body timing. Returns a dict keyed by op name; each
    value is a list of 89 entries (one per worker), each entry carrying
    jobs_seen, body_total_ns, body_min/max/mean_ns."""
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


def run_one_sop(binary: Path, lib: Path, gpu: int, sop: str, out_dir: Path) -> dict:
    bin_path = out_dir / f"{sop}.profile.bin"
    if bin_path.exists():
        bin_path.unlink()
    cmd = [str(binary), sop, str(gpu), "--profile-bin", str(bin_path)]
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    wall_seconds = time.monotonic() - started
    print(f"=== {sop} ===")
    print(proc.stdout, end="")
    if proc.returncode != 0:
        print(f"  [runner] {sop} exit={proc.returncode}", file=sys.stderr)
        print(proc.stderr, end="", file=sys.stderr)
    abi = Abi(lib)
    if abi.core_profile_size <= 0:
        raise RuntimeError(
            f"{lib} was built without TAPID_TEST_CORE_PROFILE; cannot decode profile"
        )
    layout = CoreProfileLayout.from_abi(abi)
    if layout.schema_version != CORE_PROFILE_SCHEMA_VERSION:
        raise RuntimeError(
            f"library schema v{layout.schema_version} != runner schema "
            f"v{CORE_PROFILE_SCHEMA_VERSION}"
        )
    raw = bin_path.read_bytes()
    snapshot = decode_core_profile(raw, layout, expected_size=abi.core_profile_size)
    report = profile_to_dict(
        snapshot, abi.registry(), wall_seconds=wall_seconds, tokens=None,
    )
    return report


def emit_metrics(sop: str, report: dict) -> dict:
    metrics = {
        "sop": sop,
        "wall_seconds": report["wall_seconds"],
        "capture_span_ns": report["capture_span_ns"],
        "n_workers": len(report["worker"]["ops"][list(report["worker"]["ops"])[0]]["per_worker"])
            if report["worker"]["ops"] else 0,
        "q1_peak_concurrent_workers": _peak_concurrent_workers(report),
        "q2_tasks_dispatched": _tasks_dispatched(report),
        "q3_per_worker_compute": _per_worker_compute(report),
        "q3_queue_empty": _queue_empty_summary(report),
        "q4_all_workers_idle": _all_workers_idle(report),
        "useful_cta_concurrency": report["worker"]["useful_cta_concurrency"],
        "issuer_sop_count": report["issuer"]["sop_count"],
    }
    return metrics


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True,
                   help="path to build/sop_gate_profile_test")
    p.add_argument("--lib", type=Path, required=True,
                   help="path to build/libtapid_profile_py.so (for ABI/layout)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sops", nargs="+",
                   default=["mlp", "gdn", "fa", "final_norm"],
                   help="SOP case names (from sop_gate_test --list)")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/per_sop_profile"))
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_reports = {}
    all_metrics = {}
    for sop in args.sops:
        report = run_one_sop(args.binary, args.lib, args.gpu, sop, args.out_dir)
        all_reports[sop] = report
        metrics = emit_metrics(sop, report)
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
