#!/usr/bin/env python3
"""Arm table from sb_bench.py JSON files (worker-size doc).

    python3 scripts/benchmark/sb_summary.py --dir /data/ljy/ws/w1 --ref dev255

Files are grouped by tag prefix (`<arm>-<n>.json`). Per arm and metric: the median of
the per-process medians, the per-process medians themselves, and the change of the
arm's median vs --ref. Also flags any process that is not all-bit-identical.
"""
import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", required=True, help="arm name the deltas are against")
    a = ap.parse_args()
    arms = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        m = re.match(r"(.+)-(\d+)\.json$", os.path.basename(p))
        if not m:
            continue
        d = json.load(open(p))
        arms[m.group(1)].append((int(m.group(2)), d))
    for arm in arms:
        arms[arm].sort(key=lambda x: x[0])
    metrics = []
    any_d = next(iter(arms.values()))[0][1]
    for t in sorted(any_d.get("k1", {}), key=int):
        metrics.append(("k1", t, f"K=1 T={t} ms"))
    for t in sorted(any_d.get("k4", {}), key=int):
        metrics.append(("k4", t, f"K=4 T={t} tok/s"))

    def med(arm, kind, t):
        vals = [d[kind][t]["median"] for _, d in arms[arm] if t in d.get(kind, {})]
        return (statistics.median(vals) if vals else None), vals

    print("| arm | " + " | ".join(m[2] for m in metrics) + " | bit-identical |")
    print("|---|" + "---:|" * len(metrics) + "---|")
    for arm in arms:
        cells = []
        for kind, t, _ in metrics:
            v, vals = med(arm, kind, t)
            r, _ = med(a.ref, kind, t)
            rel = "" if arm == a.ref or v is None or r is None else f" ({(v / r - 1) * 100:+.1f}%)"
            cells.append(f"{v:.2f}{rel} [" + " / ".join(f"{x:.2f}" for x in vals) + "]")
        ok = all(d.get("all_bit_identical") and d.get("max_rel_rms_relative_delta", 0) == 0.0
                 for _, d in arms[arm])
        print(f"| {arm} | " + " | ".join(cells) + f" | {'yes' if ok else 'NO'} |")


if __name__ == "__main__":
    main()
