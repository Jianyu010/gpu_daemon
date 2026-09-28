#!/usr/bin/env python3
"""Attribute TP2 K=16 own-partial->sum-issue waits (issue #187 follow-up, CPU-only).

Purpose: find *what* each TP rank's JobIssuer is waiting on when many requests
are in flight, i.e. decompose the cross-rank barrier `core_tp_bcast -> core_tp_sum`
into (a) "partner has not yet issued its compute", (b) "partner compute ran but
its bcast issued late", (c) "both partials landed but the local claim/sum was
late", (d) baseline. Companion to docs/results/2026-09-28-tp2-k16-issuer-wait.md.

Only the pipeline trace is used (no core profile), so this runs with plain
python3 against the -prof.json inputs.

Trace decoding (two encodings co-exist in the repo):
  * /data/ljy/tpsb-k1/prof-tp2-T*.json  -> numeric `event` id 0..16 (full event set,
    incl. StampStart/FirstJobStart/LastJobEnd).
  * /data/ljy/tpsb-order/*-prof.json    -> string `event` names, KEEP subset
    (BudgetAdmit / Issue / BoundaryLeave / BoundaryArrive only).

Physical program layout (LowerProgramInPlace): a TP_PARTIAL node becomes
[compute(pc), core_tp_bcast(pc+1), core_tp_sum(pc+2)].  So for a sum at physical
pc s: bcast pc = s-1, compute pc = s-2.  The bcast's output (the partial) is
stamped pc=s and lands in the partner's recv ring (BoundaryLeave on sender,
BoundaryArrive on the rank that claims it as its frontier source).

Cross-device clock alignment: each GPU has its own %globaltimer and the offset
is set at process launch (it is stable within one JSON = one process, but can
differ across files).  We estimate o1-o0 (rank1 clock - rank0 clock) per file:

  Primary (only K=1 files, which carry LastJobEnd): for every remote
  BoundaryArrive on rank r (src = partner p, pc = sum pc), the partner's
  bcast LastJobEnd at (batch, pc-1) must precede it.  min over events of
      d0 = arrive(rank0) - lastjob(rank1)  = (o0-o1) + floor
      d1 = arrive(rank1) - lastjob(rank0)  = (o1-o0) + floor
  => o1-o0 = (min d1 - min d0)/2, cross-checked in both directions.

  Cross-check (every file): replace LastJobEnd by the partner bcast *Issue* at
  (batch, pc-1) -- identical (batch,pc) keys, no ring matching, unambiguous.

All events are converted to rank0's clock via `t_rank0 = t - off if rank==1 else t`.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

EV_NAMES = {
    0: "Issue", 1: "BudgetAdmit", 2: "BudgetShrink", 3: "BudgetRelease",
    4: "ReservedSetClaim", 5: "ReservedSetDrop", 6: "BoundaryLeave",
    7: "BoundaryArrive", 8: "Terminal", 9: "IssueFail", 10: "ParkPublish",
    11: "ReadyEmit", 12: "StampComplete", 13: "SbwDetect", 14: "StampStart",
    15: "FirstJobStart", 16: "LastJobEnd",
}

K_BCAST = 64          # core_tp_bcast
K_SUM = 65            # core_tp_sum
COMPUTE_KINDS = (67, 68, 69)   # qwen27b_{gdn,fa,mlp}_tp2 (TP2 compute variants)

ISSUER_PHASES = ("source_poll", "sink_claim", "scoreboard_claim", "plan_and_bind",
                 "pre_issue", "stage_issue")


def _ev(x):
    e = x["event"]
    return EV_NAMES[e] if isinstance(e, int) else e


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[int(q * (len(xs) - 1))]


def _median(xs):
    return statistics.median(xs) if xs else float("nan")


def _mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def load(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    num = "numeric" if isinstance(d["waves"][0]["trace"][0]["records"][0]["event"], int) else "named"
    d["_encoding"] = num
    return d


# --------------------------------------------------------------------------- #
# offset estimation
# --------------------------------------------------------------------------- #
def _cross_rank_maps(d, wave_idx):
    """Per-rank maps keyed by (batch_id, pc), on each rank's own clock."""
    w = d["waves"][wave_idx]
    tr = w["trace"]
    rr = [sorted(tr[r]["records"], key=lambda x: x["clock_ns"]) for r in (0, 1)]
    rank = {r: {"compute": {}, "bcast": {}, "sum": {}, "lastjob": {},
                "arrive": {}} for r in (0, 1)}
    for r in (0, 1):
        for x in rr[r]:
            e = _ev(x)
            k = x["node_kind"]
            key = (x["batch_id"], x["pc"])
            if e == "Issue":
                if k in COMPUTE_KINDS:
                    rank[r]["compute"][key] = x["clock_ns"]
                elif k == K_BCAST:
                    rank[r]["bcast"][key] = x["clock_ns"]
                elif k == K_SUM:
                    rank[r]["sum"][key] = x["clock_ns"]
            elif e == "LastJobEnd":
                rank[r]["lastjob"][key] = x["clock_ns"]
            elif e == "BoundaryArrive":
                rank[r]["arrive"][key] = (x["clock_ns"], x["src_device"])
    return rr, rank


def _offset_from_pairs(rr, rank, partner_event_key):
    """(min d1 - min d0)/2 where dr = arrive(rank r) - partner_event.

    partner_event_key in {"bcast", "lastjob"} selects the partner-side anchor
    (bcast Issue time, or bcast LastJobEnd time) at (batch, sum_pc - 1).
    """
    d0, d1 = [], []
    for r in (0, 1):
        p = 1 - r
        for x in rr[r]:
            if _ev(x) == "BoundaryArrive" and x["src_device"] == p:
                pe = rank[p][partner_event_key].get((x["batch_id"], x["pc"] - 1))
                if pe is not None:
                    (d0 if r == 0 else d1).append(x["clock_ns"] - pe)
    if not d0 or not d1:
        return None
    return (min(d1) - min(d0)) / 2.0, len(d0), len(d1), min(d0), min(d1)


def offset_report(path, wave_idx):
    """Task 1: estimate o1-o0 for one file/wave, two independent anchors."""
    d = load(path)
    rr, rank = _cross_rank_maps(d, wave_idx)
    has_lastjob = any(rank[r]["lastjob"] for r in (0, 1))
    out = {}
    if has_lastjob:
        lp = _offset_from_pairs(rr, rank, "lastjob")
        if lp:
            off, n0, n1, m0, m1 = lp
            out["lastjob"] = dict(off_ns=off, n_rank0=n0, n_rank1=n1,
                                  min_d0=m0, min_d1=m1)
    bp = _offset_from_pairs(rr, rank, "bcast")
    if bp:
        off, n0, n1, m0, m1 = bp
        out["bcast_issue"] = dict(off_ns=off, n_rank0=n0, n_rank1=n1,
                                  min_d0=m0, min_d1=m1)
    return out


# --------------------------------------------------------------------------- #
# K=16 attribution (Task 2)
# --------------------------------------------------------------------------- #
def _tor0(t, r, off):
    return t - (off if r == 1 else 0)


def attribute(d, wave_idx, top_n=50, thr_us=1e3):
    w = d["waves"][wave_idx]
    rr, rank = _cross_rank_maps(d, wave_idx)
    off = _offset_from_pairs(rr, rank, "bcast")[0]  # o1-o0 for THIS file/wave

    rows = []
    for r in (0, 1):
        p = 1 - r
        for (batch, pc), s in rank[r]["sum"].items():
            a = rank[r]["bcast"].get((batch, pc - 1))
            c = rank[r]["compute"].get((batch, pc - 2))
            pb = rank[p]["bcast"].get((batch, pc - 1))
            pc_ = rank[p]["compute"].get((batch, pc - 2))
            if a is None or pb is None:
                continue
            a0 = _tor0(a, r, off)
            s0 = _tor0(s, r, off)
            pb0 = _tor0(pb, p, off)
            cc0 = _tor0(pc_, p, off) if pc_ is not None else None
            ar = rank[r]["arrive"].get((batch, pc))
            ar0 = (_tor0(ar[0], r, off), ar[1]) if ar is not None else (None, None)
            wait = s0 - a0            # bcast-issue -> sum-issue window
            bcast_lag = pb0 - a0      # partner bcast Issue vs own bcast Issue
            comp_lag = (cc0 - a0) if cc0 is not None else None
            resid = s0 - max(a0, pb0)
            rows.append(dict(r=r, batch=batch & 0xFFFF, pc=pc, wait=wait,
                             a0=a0, s0=s0, pb0=pb0, cc0=cc0, ar0=ar0[0], ar_src=ar0[1],
                             bcast_lag=bcast_lag, comp_lag=comp_lag, resid=resid))

    def category(x):
        if x["comp_lag"] is not None and x["comp_lag"] > thr_us:
            return "a_partner_compute_not_issued"
        if x["bcast_lag"] > thr_us:
            return "b_partner_bcast_late"
        if x["resid"] > thr_us:
            return "c_local_claim_late"
        return "d_baseline"

    rows.sort(key=lambda x: -x["wait"])
    top = rows[:top_n]
    return off, rows, top, category


# --------------------------------------------------------------------------- #
# convoy / mutual-wait (Task 3) + unadmitted landed partials (Task 4)
# --------------------------------------------------------------------------- #
def convoy_stats(d, wave_idx, off, thr_us=200):
    w = d["waves"][wave_idx]
    tr = w["trace"]
    its = {}
    for r in (0, 1):
        its[r] = sorted(_tor0(x["clock_ns"], r, off)
                        for x in tr[r]["records"] if _ev(x) == "Issue")

    def idle_intervals(ts, thr):
        return [(ts[i - 1], ts[i]) for i in range(1, len(ts)) if ts[i] - ts[i - 1] > thr * 1e3]

    i0, i1 = idle_intervals(its[0], thr_us), idle_intervals(its[1], thr_us)
    lo = max(its[0][0], its[1][0])
    hi = min(its[0][-1], its[1][-1])
    span = hi - lo
    # measure the overlap of the two idle sets by sweeping boundary points
    pts = sorted({lo, hi}
                 | {a for a, _ in i0} | {b for _, b in i0}
                 | {a for a, _ in i1} | {b for _, b in i1})
    both = 0.0
    tot = {0: 0.0, 1: 0.0}
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        a, b = max(a, lo), min(b, hi)
        if b <= a:
            continue
        mid = (a + b) / 2
        in0 = any(x <= mid <= y for x, y in i0)
        in1 = any(x <= mid <= y for x, y in i1)
        if in0 and in1:
            both += b - a
        tot[0] += (b - a) if in0 else 0.0
        tot[1] += (b - a) if in1 else 0.0
    return dict(span=span, both_idle=both, idle0=tot[0], idle1=tot[1])


def claim_latency(d, wave_idx, off):
    """Task 4: time from partner bcast Issue to local BoundaryArrive (aligned).

    Proxy for "landed but not yet claimed": the partial is produced at ~bcast
    Issue + body (~170us); the BoundaryArrive is the local issuer *claiming* it.
    """
    rr, rank = _cross_rank_maps(d, wave_idx)
    lat = []
    for r in (0, 1):
        p = 1 - r
        for x in rr[r]:
            if _ev(x) == "BoundaryArrive" and x["src_device"] == p:
                bi = rank[p]["bcast"].get((x["batch_id"], x["pc"] - 1))
                if bi is not None:
                    lat.append((_tor0(x["clock_ns"], r, off) - _tor0(bi, p, off)) / 1e3)
    lat.sort()
    return lat


# --------------------------------------------------------------------------- #
def _fmt_us(ns):
    return f"{ns / 1e3:.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k1", nargs="*", type=Path, default=[],
                    help="K=1 trace files carrying LastJobEnd (Task 1 offset).")
    ap.add_argument("--k16", type=Path, default=None,
                    help="4-token K=16 policy-A trace file (Task 2/3/4).")
    ap.add_argument("--wave", type=int, default=0)
    ap.add_argument("--top", type=int, default=50)
    args = ap.parse_args(argv)

    # ---- Task 1: clock offset --------------------------------------------- #
    print("# 1. per-rank clock offset (o1-o0; rank1 clock - rank0 clock)\n"
          "#    o1-o0 = (min d1 - min d0)/2  where dr = arrive(rank r) - partner event.\n"
          "#    Uncertainty = half the direction asymmetry (min d0 + min d1)/2 = the\n"
          "#    residual transfer+claim floor that does not cancel between directions.\n")
    for path in args.k1:
        rep = offset_report(path, args.wave)
        print(f"  {path.name}:")
        for anchor, o in rep.items():
            floor_us = (o["min_d0"] + o["min_d1"]) / 2.0 / 1e3
            asym_us = abs(o["min_d0"] + o["min_d1"]) / 2.0 / 1e3
            print(f"    [{anchor:11s}] o1-o0 = {o['off_ns']/1e6:+.4f} ms +/- {asym_us:.1f} us "
                  f"(d0 min {_fmt_us(o['min_d0'])}us n={o['n_rank0']} | "
                  f"d1 min {_fmt_us(o['min_d1'])}us n={o['n_rank1']} | "
                  f"floor {floor_us:.1f}us)")

    if args.k16 is None:
        return

    d = load(args.k16)
    w = d["waves"][args.wave]
    print(f"\n# K=16 attribution: {args.k16.name} wave {args.wave}  "
          f"(wall {w['wall_seconds']:.3f}s, K={d['config'].get('inflight_quota')}, "
          f"policy {d['config'].get('frontier_priority_policy', '?')})")

    off, rows, top, category = attribute(d, args.wave, top_n=args.top)

    # offset for this specific file (bcast-issue anchor; no LastJobEnd here)
    rep = offset_report(args.k16, args.wave)
    k16off = rep["bcast_issue"]["off_ns"] if "bcast_issue" in rep else off
    print(f"\n  K=16 file offset (bcast-issue anchor) o1-o0 = {k16off/1e6:+.4f} ms")

    waits = [x["wait"] / 1e3 for x in rows]
    print("\n  wait = sum-issue - own-bcast-issue (us), n=%d:" % len(rows))
    print(f"    p50={_pct(waits,0.5):.1f} p90={_pct(waits,0.9):.1f} "
          f"p99={_pct(waits,0.99):.1f} max={max(waits):.1f} mean={_mean(waits):.1f}")

    # ---- Task 2: category table ------------------------------------------ #
    print("\n# 2. attribution of the wait (threshold = %d us)\n" % 1000)
    counts = collections.Counter(x for x in map(category, rows))
    shares = {c: sum(x["wait"] for x in rows if category(x) == c) for c in counts}
    tot = sum(x["wait"] for x in rows)
    names = {
        "a_partner_compute_not_issued": "(a) partner compute not yet issued",
        "b_partner_bcast_late":         "(b) partner compute ran, bcast late",
        "c_local_claim_late":           "(c) both landed, local claim/sum late",
        "d_baseline":                   "(d) baseline",
    }
    table = []
    for c in sorted(shares, key=lambda x: -shares[x]):
        mean = shares[c] / counts[c] if counts[c] else 0.0
        table.append((names.get(c, c), counts[c], 100.0 * counts[c] / len(rows),
                      shares[c] / 1e9, 100.0 * shares[c] / tot, mean / 1e3))
        print(f"  {table[-1][0]:40s} n={table[-1][1]:4d} ({table[-1][2]:5.1f}% of sums)  "
              f"wait={table[-1][3]:8.3f}s ({table[-1][4]:5.1f}% of total)  mean={table[-1][5]:.1f}us")

    # ---- Task 2b: top-N reconstruction ------------------------------------ #
    # timeline is shown relative to the local bcast Issue (t=0, rank0-clock).
    print(f"\n# 2b. top {len(top)} waits: per-sum timeline, us relative to own bcast Issue "
          f"(t=0; pc=s: compute=s-2, bcast=s-1, sum=s)\n")
    hdr = (f"{'r':>1} {'b':>2} {'pc':>3} {'wait':>9} {'p_bcast':>8} {'p_comp':>8} "
           f"{'arrive':>8} {'src':>3} {'sum':>8}  cat")
    print(hdr)
    for x in top:
        c = category(x)
        ar = (x["ar0"] - x["a0"]) / 1e3 if x["ar0"] is not None else float("nan")
        print(f"{x['r']:>1} {x['batch']:>2} {x['pc']:>3} {x['wait']/1e3:>9.0f} "
              f"{x['bcast_lag']/1e3:>8.0f} "
              f"{(x['comp_lag']/1e3 if x['comp_lag'] is not None else float('nan')):>8.0f} "
              f"{ar:>8.0f} {x['ar_src'] if x['ar_src'] is not None else '':>3} "
              f"{x['s0']/1e3 - x['a0']/1e3:>8.0f}  {c[0]}")
    topcats = collections.Counter(category(x) for x in top)
    print(f"\n  top-{len(top)} breakdown: " +
          ", ".join(f"{c} n={topcats[c]}" for c in sorted(topcats)))

    # ---- startup stagger (evidence for the admission convoy) --------------- #
    print(f"\n# 2c. request admission stagger (first Issue per request, rank0-clock, us)")
    print("     batch  rank0  rank1   rank1-rank0")
    first = {r: {} for r in (0, 1)}
    tr = w["trace"]
    for r in (0, 1):
        for x in sorted(tr[r]["records"], key=lambda x: x["clock_ns"]):
            if _ev(x) == "Issue":
                b = x["batch_id"] & 0xFFFF
                first[r].setdefault(b, _tor0(x["clock_ns"], r, off))
    batches = sorted(set(first[0]) & set(first[1]))
    base = min(first[0].values())
    for b in batches:
        print(f"     {b:>5}  {(first[0][b]-base)/1e3:6.0f}  {(first[1][b]-base)/1e3:6.0f}  "
              f"{(first[1][b]-first[0][b])/1e3:9.0f}")

    # ---- Task 3: convoy --------------------------------------------------- #
    cs = convoy_stats(d, args.wave, off)
    span = cs["span"]
    print(f"\n# 3. convoy / mutual-wait (span {span/1e9:.3f}s)")
    print(f"  both ranks in an issue gap (>200us) simultaneously: "
          f"{cs['both_idle']/1e9:.3f}s ({100*cs['both_idle']/span:.1f}%)")
    print(f"  rank0 idle(>200us) {100*cs['idle0']/span:.1f}%   "
          f"rank1 idle(>200us) {100*cs['idle1']/span:.1f}%")

    # ---- Task 4: unadmitted landed partials ------------------------------- #
    lat = claim_latency(d, args.wave, off)
    print(f"\n# 4. landed partial -> claimed latency (arrive-partner_bcast, us) n={len(lat)}")
    print(f"    p50={_pct(lat,0.5):.1f} p90={_pct(lat,0.9):.1f} p99={_pct(lat,0.99):.1f} "
          f"max={max(lat):.1f}  frac>1ms={100*sum(1 for x in lat if x > 1e3)/len(lat):.1f}%")


if __name__ == "__main__":
    main()