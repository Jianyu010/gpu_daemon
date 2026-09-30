#!/usr/bin/env python3
"""ws-thrcta T4: compare IssuerMark per-checkpoint medians across two arms.

    python3 scripts/benchmark/ws_thrcta_t4.py ARM=glob1 ARM=glob2 ...
"""
import sys
import json
import glob
import statistics

sys.path.insert(0, "scripts/benchmark")
import sb_issuer_marks as sim


def collect(files):
    issuer, cleanup = [], []
    n_waves = 0
    for f in files:
        cfg = json.load(open(f))
        for wave in cfg["waves"]:
            marks, stamps, lj, fj, park, pc_kind = sim._parse_wave(cfg, wave)
            issuer += sim.issuer_deltas(marks, stamps)
            cleanup += sim.cleanup_deltas(marks, lj)
            n_waves += 1
    return issuer, cleanup, n_waves


def agg(deltas):
    by = {}
    for s, e, ns in deltas:
        by.setdefault((s, e), []).append(ns / 1e3)
    return {k: (statistics.median(v), len(v)) for k, v in by.items()}


def arm_files(spec):
    lab, pat = spec.split("=", 1)
    return lab, sorted(glob.glob(pat))


def main():
    arms = {}
    for s in sys.argv[1:]:
        lab, files = arm_files(s)
        iss, cln, nw = collect(files)
        arms[lab] = (agg(iss), agg(cln), nw)

    for title, idx in (("ISSUER serial per SOP", 0), ("CLEANUP tail per SOP", 1)):
        print(f"\n=== {title} (median us) ===")
        labs = list(arms)
        a, b = labs[0], labs[1]
        ta = arms[a][idx]
        tb = arms[b][idx]
        pairs = sorted(set(ta) | set(tb),
                       key=lambda k: -max(ta.get(k, (0,))[0], tb.get(k, (0,))[0]))
        print(f"{'pair':<36s} {a:>9s} {b:>9s} {'delta%':>7s}")
        for k in pairs:
            if k not in ta or k not in tb:
                continue
            va = ta[k][0]
            vb = tb[k][0]
            d = (vb / va - 1) * 100
            print(f"{k[0] + '->' + k[1]:<36s} {va:>9.2f} {vb:>9.2f} {d:>+6.1f}%")
        sa = sum(v[0] for v in ta.values())
        sb = sum(v[0] for v in tb.values())
        print(f"{'SUM (median/SOP)':<36s} {sa:>9.1f} {sb:>9.1f} {(sb/sa-1)*100:>+6.1f}%")


if __name__ == "__main__":
    main()