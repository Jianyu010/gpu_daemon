#!/usr/bin/env python3
"""Summarize a ceilab.sh group: library x ceiling x tokens.

Pools every measured record under <group>/round-*/<tag>/results.json and prints

  1. per (library, ceiling, tokens): n, median, min, max, spread;
  2. the ceiling effect WITHIN each library: median(low ceiling) vs median(1 ms),
     with the pooled within-cell spread it has to beat;
  3. the library effect at each ceiling;
  4. rel_rms distinct values per token count across EVERY library and ceiling —
     a sleep constant or a stop-word location cannot legally change numerics.

A delta is called a null when |delta| is smaller than the larger spread of the two
cells being compared (scripts/benchmark/README.md: never a bare median).

usage: ceilab_report.py <group-dir> [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def spread(values):
    med = statistics.median(values)
    return (max(values) - min(values)) / med if med else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    cells = defaultdict(list)
    rel = defaultdict(set)
    procs = []
    for rc_path in sorted(args.group.glob("round-*/*/rc")):
        proc = rc_path.parent
        rc = rc_path.read_text().strip()
        res = proc / "results.json"
        entry = {"proc": str(proc.relative_to(args.group)), "rc": rc}
        if res.is_file():
            report = json.loads(res.read_text())
            entry["ok"] = report.get("ok")
            entry["session_seconds"] = report.get("session_seconds")
            entry["close"] = (report.get("close_kind"), report.get("close_seconds"))
            tag = report.get("label") or proc.name
            for rec in report["records"]:
                key = (tag, rec["arm_ns"], rec["tokens"])
                cells[key].append(rec["request_seconds"])
                rel[rec["tokens"]].add(repr(rec["rel_rms"]))
        procs.append(entry)

    print(f"== processes ({len(procs)}) ==")
    for p in procs:
        print(f"  {p['proc']:<24} rc={p['rc']:<4} ok={p.get('ok')} "
              f"session={p.get('session_seconds') or 0:.1f}s "
              f"close={p.get('close', (None, None))}")

    tags = sorted({k[0] for k in cells})
    arms = sorted({k[1] for k in cells}, reverse=True)
    tokens = sorted({k[2] for k in cells})
    summary = {}

    print("\n== cells ==")
    print(f"  {'lib':<10} {'ceiling_ns':>10} {'tok':>5} {'n':>3} {'median':>9} "
          f"{'min':>9} {'max':>9} {'spread':>7}")
    for tag in tags:
        for arm in arms:
            for tok in tokens:
                v = cells.get((tag, arm, tok))
                if not v:
                    continue
                row = {"n": len(v), "median": statistics.median(v), "min": min(v),
                       "max": max(v), "spread": spread(v), "values": v}
                summary[f"{tag}|{arm}|{tok}"] = row
                print(f"  {tag:<10} {arm:>10} {tok:>5} {row['n']:>3} "
                      f"{row['median']:>9.4f} {row['min']:>9.4f} {row['max']:>9.4f} "
                      f"{100 * row['spread']:>6.2f}%")

    def compare(a, b):
        ra, rb = summary.get(a), summary.get(b)
        if ra is None or rb is None:
            return None
        d = rb["median"] - ra["median"]
        pct = 100.0 * d / ra["median"]
        noise = 100.0 * max(ra["spread"], rb["spread"])
        verdict = "null" if abs(pct) < noise else ("SLOWER" if d > 0 else "FASTER")
        return d, pct, noise, verdict

    base_arm = arms[0] if arms else None
    print("\n== ceiling effect within each library (low ceiling vs "
          f"{base_arm} ns) ==")
    for tag in tags:
        for arm in arms[1:]:
            for tok in tokens:
                c = compare(f"{tag}|{base_arm}|{tok}", f"{tag}|{arm}|{tok}")
                if c:
                    print(f"  {tag:<10} {arm:>10} ns tok={tok:>5}: {c[0]:+8.4f} s "
                          f"{c[1]:+8.2f}%  (cell spread {c[2]:.2f}%) -> {c[3]}")

    if len(tags) >= 2:
        ref = tags[0]
        print(f"\n== library effect at each ceiling (vs {ref}) ==")
        for tag in tags[1:]:
            for arm in arms:
                for tok in tokens:
                    c = compare(f"{ref}|{arm}|{tok}", f"{tag}|{arm}|{tok}")
                    if c:
                        print(f"  {tag:<10} {arm:>10} ns tok={tok:>5}: {c[0]:+8.4f} s "
                              f"{c[1]:+8.2f}%  (cell spread {c[2]:.2f}%) -> {c[3]}")

    print("\n== rel_rms distinct per token count (all libraries, all ceilings) ==")
    identical = True
    for tok in tokens:
        vals = sorted(rel[tok])
        identical &= len(vals) == 1
        print(f"  tok={tok:>5}: {vals}")
    print(f"  bit-identical across every cell: {identical}")

    if args.json:
        args.json.write_text(json.dumps(
            {"processes": procs, "cells": summary,
             "rel_rms": {str(k): sorted(v) for k, v in rel.items()},
             "rel_rms_identical": identical}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
