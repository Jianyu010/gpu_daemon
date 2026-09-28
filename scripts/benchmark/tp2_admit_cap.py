#!/usr/bin/env python3
"""Admission-cap analysis for tp2_inflight_profile.py outputs (issue #187 follow-up).

Reproduces the admit2.py-style table (per rank, per request: BudgetAdmit at pc=0
time, free_before, first/last Issue, in-flight count) and summarizes which rank
admits all requests promptly vs. one-request-per-completion. CPU-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NAN = float("nan")


def admit_table(wave):
    out = []
    for rk, tr in enumerate(wave["trace"]):
        recs = sorted(tr["records"], key=lambda r: r["clock_ns"])
        if not recs:
            out.append(None)
            continue
        t0 = recs[0]["clock_ns"]
        adm0, first_issue, last_issue = {}, {}, {}
        free = []
        for r in recs:
            b = r["batch_id"]
            if r["event"] == "BudgetAdmit":
                free.append(r["free_before"])
                if r["pc"] == 0:
                    adm0.setdefault(b, (r["clock_ns"], r["free_before"]))
            if r["event"] == "Issue":
                first_issue.setdefault(b, r["clock_ns"])
                last_issue[b] = r["clock_ns"]
        bs = sorted(first_issue, key=lambda b: first_issue[b])
        rows = []
        for b in bs:
            a = adm0.get(b)
            inflight = sum(
                1 for o in bs
                if first_issue[o] < first_issue[b] and last_issue[o] > first_issue[b]
            )
            rows.append({
                "batch": b,
                "admit0_ms": ((a[0] - t0) / 1e6) if a else NAN,
                "free_before": a[1] if a else -1,
                "first_issue_ms": (first_issue[b] - t0) / 1e6,
                "last_issue_ms": (last_issue[b] - t0) / 1e6,
                "inflight": inflight,
            })
        out.append({
            "rank": rk,
            "rows": rows,
            "free_min": min(free) if free else NAN,
            "free_max": max(free) if free else NAN,
        })
    return out


def cap_metric(table):
    """Spread of admission times across requests on this rank.

    Returns (max_admit_ms, n_admitted). A "capped" rank admits the bulk of its
    requests long after rank 0; an uncapped rank admits everything early.
    """
    if table is None:
        return NAN, 0
    times = [r["admit0_ms"] for r in table["rows"] if r["admit0_ms"] == r["admit0_ms"]]
    return (max(times) if times else NAN), len(times)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_files", nargs="+", type=Path)
    args = ap.parse_args(argv)

    for path in args.json_files:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        c = cfg["config"]
        print(f"\n### {path.name}  tokens={c['tokens']} K={c['K']} "
              f"owner={c.get('owner')} flags={c.get('flags')} "
              f"quota={c['inflight_quota']} policy={c.get('frontier_priority_policy')}")
        for wave in cfg["waves"]:
            tables = admit_table(wave)
            for t in tables:
                if t is None:
                    continue
                print(f"== rank {t['rank']}  (free_before min {t['free_min']} max {t['free_max']})")
                print("  idx  batch  admit0_ms  free_before  first_issue_ms  last_issue_ms  inflight")
                for i, r in enumerate(t["rows"]):
                    print(f"  {i:3d} {r['batch']:10d} {r['admit0_ms']:10.2f} "
                          f"{r['free_before']:11d} {r['first_issue_ms']:15.2f} "
                          f"{r['last_issue_ms']:14.2f} {r['inflight']:8d}")
            mx0, n0 = cap_metric(tables[0]) if len(tables) > 0 else (NAN, 0)
            mx1, n1 = cap_metric(tables[1]) if len(tables) > 1 else (NAN, 0)
            print(f"  -> max admit0_ms rank0={mx0:.2f} rank1={mx1:.2f}; "
                  f"admitted rank0={n0} rank1={n1}")
            break  # first wave only


if __name__ == "__main__":
    main()
