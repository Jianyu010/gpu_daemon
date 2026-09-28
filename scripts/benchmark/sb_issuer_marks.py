#!/usr/bin/env python3
"""sb-issmark: decompose the JobIssuer / CleanupTail serial per-SOP work.

Reads tp_k1_profile.py JSON (profile lib) and turns the IssuerMark checkpoints
(TraceEvent 17, checkpoint id in pc_out, step source pc in pc) plus the existing
Issue / StampStart / StampComplete / ParkPublish / FirstJobStart / LastJobEnd
events into per-checkpoint-pair deltas on ONE rank's %globaltimer clock.

CPU-only. Usage:
  python3 scripts/benchmark/sb_issuer_marks.py PROFILE.json ...
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ISSUE = 0
PARK_PUBLISH = 10
STAMP_COMPLETE = 12
STAMP_START = 14
FIRST_JOB = 15
LAST_JOB = 16
ISSUER_MARK = 17

# checkpoint id -> (short name, source line, described block)
CHECKPOINTS = {
    1:  ("got_source",         "scheduler_daemons.cu:2293", "source claimed (ClaimPipelineSource / window fire)"),
    2:  ("sop_resolved",       "scheduler_daemons.cu:2395", "SopFor + SopTilingFor lookups (program recipe resolved)"),
    3:  ("gather_bound",       "scheduler_daemons.cu:2416", "gather source count + ClaimGatherInputs (or default single)"),
    4:  ("pinned_opened",      "scheduler_daemons.cu:2443", "OpenPinnedSource held-source lease (dormant: n_pinned==0)"),
    5:  ("window_recipe",      "scheduler_daemons.cu:2537", "graph_sched/colour flags + combine-window recipe detect"),
    6:  ("sink_claimed",       "scheduler_daemons.cu:2632", "TryReserveWorkBudget admission + ClaimPipelineSink"),
    7:  ("scoreboard_claimed", "scheduler_daemons.cu:2693", "InitOutBuffer + stage list + StampOutputPc + FetchScoreBoard"),
    8:  ("tile_plan_done",     "scheduler_daemons.cu:2793", "per-stage WorkerDescFor/ComputeStageExtent/tiling/ResolveStageShape loop"),
    9:  ("reserved_bound",     "scheduler_daemons.cu:2891", "Bind*ReservedSet + BindNodeWorkSlabs + Bind/ClaimGraphFanoutOutputs"),
    10: ("issue_done",         "scheduler_daemons.cu:3016", "window bookkeeping + ReservedSetClaim/Issue emit + sched-mode L/P state"),
    11: ("preissue_done",      "scheduler_daemons.cu:3059", "final row/col stamping + __threadfence_system()"),
    12: ("init_sb_done",       "scheduler_daemons.cu:3097", "collective InitScoreboard (6144 atomic stores / CTA)"),
    13: ("graph_published",    "scheduler_daemons.cu:3180", "NodeRuntime publish + InitDynamicBatch + input/recv blocks + fences"),
    100: ("cleanup_start",     "scheduler_daemons.cu:3792", "completing worker enters CleanupTail (thread 0)"),
    101: ("recv_collected",    "scheduler_daemons.cu:3870", "recv/ready block bind + FinalizeDroppedReserved / ReleaseReservedSet"),
    102: ("input_zeroed",      "scheduler_daemons.cu:3880", "BufferCleaner zero-out of the source block (collective)"),
    103: ("local_published",   "scheduler_daemons.cu:4001", "MarkReservedRole + ScoreBoardParkBound + fence + ParkPublish flips"),
    104: ("remote_done",       "scheduler_daemons.cu:4025", "remote __threadfence_system + BoundaryLeave flips"),
}


def _median(xs):
    xs = sorted(float(x) for x in xs)
    return statistics.median(xs) if xs else float("nan")


def _pct(xs, q):
    xs = sorted(float(x) for x in xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mark_label(cid):
    if 1 <= cid <= 13:
        return CHECKPOINTS[cid][0]
    if 16 <= cid < 100:
        return f"stage{cid - 16}"
    if cid >= 100:
        return CHECKPOINTS[cid][0]
    return f"ckpt{cid}"


def _node_class(names, kind):
    name = names.get(str(int(kind)), None)
    if not name:
        return "other"
    for cls in ("mlp", "gdn", "fa", "final_norm"):
        if name.endswith("_" + cls):
            return cls
    return "other"


def _parse_wave(cfg, wave):
    records = wave["trace"][0]["records"]
    marks_by_key = {}
    stamps_by_key = {}
    lj, fj, park = [], [], []
    pc_kind = {}
    for r in records:
        e, c, b, pc = r["event"], r["clock_ns"], r["batch_id"], r["pc"]
        if e == ISSUER_MARK:
            marks_by_key.setdefault((b, pc), []).append((c, r["pc_out"]))
        elif e == STAMP_START:
            stamps_by_key.setdefault((b, pc), []).append((c, "SS"))
        elif e == STAMP_COMPLETE:
            stamps_by_key.setdefault((b, pc), []).append((c, "SC"))
        elif e == LAST_JOB:
            lj.append((c, b, pc))
        elif e == FIRST_JOB:
            fj.append((c, b, pc))
        elif e == PARK_PUBLISH:
            park.append((c, b, pc))
        elif e == ISSUE:
            pc_kind[(b, pc)] = r["node_kind"]
    for k in marks_by_key:
        marks_by_key[k].sort()
    for k in stamps_by_key:
        stamps_by_key[k].sort()
    return marks_by_key, stamps_by_key, lj, fj, park, pc_kind


def issuer_deltas(marks_by_key, stamps_by_key):
    out = []
    for key, marks in marks_by_key.items():
        issuer = [(c, _mark_label(cid)) for c, cid in marks if cid < 100]
        if not issuer:
            continue
        merged = sorted(issuer + [(c, _mark_label(s)) if isinstance(s, int) else (c, "StampStart" if s == "SS" else "StampComplete")
                                  for c, s in stamps_by_key.get(key, [])])
        for (c0, l0), (c1, l1) in zip(merged, merged[1:]):
            if c1 > c0:
                out.append((l0, l1, c1 - c0))
    return out


def cleanup_deltas(marks_by_key, lj):
    lj_by_key = {}
    for c, b, pc in lj:
        lj_by_key.setdefault((b, pc), []).append(c)
    for k in lj_by_key:
        lj_by_key[k].sort()

    out = []
    for key, marks in marks_by_key.items():
        cleanup = [(c, _mark_label(cid)) for c, cid in marks if cid >= 100]
        if not cleanup:
            continue
        cleanup.sort()
        seq = []
        for t in lj_by_key.get(key, []):
            if t <= cleanup[0][0]:
                seq = [(t, "LastJobEnd")] + cleanup
                break
        if not seq:
            seq = cleanup
        for (c0, l0), (c1, l1) in zip(seq, seq[1:]):
            if c1 > c0:
                out.append((l0, l1, c1 - c0))
    return out


def boundary_buckets(marks_by_key, stamps_by_key, lj, fj):
    """Clock-ordered LastJobEnd(n)->FirstJobStart(n+1) spans into 4 buckets."""
    anchors = []
    for mlist in marks_by_key.values():
        for c, cid in mlist:
            anchors.append((c, cid))
    for slist in stamps_by_key.values():
        for c, s in slist:
            anchors.append((c, "SS" if s == "SS" else "SC"))
    for c, b, pc in lj:
        anchors.append((c, "LJ"))
    for c, b, pc in fj:
        anchors.append((c, "FJ"))
    anchors.sort()

    buckets = []
    n = len(anchors)
    for start in range(n):
        if anchors[start][1] != "LJ":
            continue
        fj_ix = None
        for j in range(start + 1, n):
            if anchors[j][1] == "FJ":
                fj_ix = j
                break
            if anchors[j][1] == "LJ":
                break
        if fj_ix is None:
            continue
        c0, cF = anchors[start][0], anchors[fj_ix][0]
        span = cF - c0
        if span <= 0:
            continue
        cleanup_end = c0
        got_clock = None
        sc_clock = None
        for j in range(start + 1, fj_ix):
            c, k = anchors[j]
            if isinstance(k, int) and 100 <= k <= 104:
                cleanup_end = max(cleanup_end, c)
            elif isinstance(k, int) and k == 1:
                if got_clock is None:
                    got_clock = c
            elif k == "SC":
                if sc_clock is None:
                    sc_clock = c
        if got_clock is None or sc_clock is None:
            continue
        buckets.append({
            "span": span,
            "cleanup": max(0, cleanup_end - c0),
            "source_wait": got_clock - cleanup_end,
            "issuer": sc_clock - got_clock,
            "pickup": cF - sc_clock,
        })
    return buckets


def _agg(deltas):
    by_pair = {}
    for s, e, ns in deltas:
        by_pair.setdefault((s, e), []).append(ns)
    rows = [{"s": s, "e": e, "n": len(v), "median": _median(v),
             "p90": _pct(v, 0.9), "sum": sum(v)} for (s, e), v in by_pair.items()]
    rows.sort(key=lambda r: r["median"], reverse=True)
    return rows


def _print(title, rows, limit=None, do_sum=False, n_waves=1):
    print(f"\n## {title}")
    header = f"{'pair':<36s} {'n':>6s} {'median_us':>10s} {'p90_us':>9s}"
    if do_sum:
        header += f" {'sum_ms/req':>11s}"
    print(header)
    for r in rows[:limit]:
        lab = f"{r['s']}->{r['e']}"
        line = f"{lab:<36s} {r['n']:>6d} {r['median']/1e3:>10.2f} {r['p90']/1e3:>9.2f}"
        if do_sum:
            per_req = r["median"] * (r["n"] / n_waves) / 1e6
            line += f" {per_req:>11.3f}"
        print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_files", nargs="+", type=Path)
    ap.add_argument("--table-tokens", nargs="*", type=int, default=[1, 4])
    args = ap.parse_args(argv)

    for p in args.json_files:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        if not cfg.get("waves"):
            continue
        tokens = cfg["config"]["tokens"]
        if tokens not in args.table_tokens:
            continue
        kind_names = cfg.get("node_kind_names", {})

        issuer_all, cleanup_all = [], []
        class_deltas = {}
        buckets = []
        for wave in cfg["waves"]:
            marks, stamps, lj, fj, park, pc_kind = _parse_wave(cfg, wave)
            issuer_all += issuer_deltas(marks, stamps)
            cleanup_all += cleanup_deltas(marks, lj)
            buckets += boundary_buckets(marks, stamps, lj, fj)
            for key, mx in marks.items():
                issuer = [(c, _mark_label(cid)) for c, cid in mx if cid < 100]
                if not issuer:
                    continue
                merged = sorted(issuer + [(c, "StampStart" if s == "SS" else "StampComplete")
                                          for c, s in stamps.get(key, [])])
                cls = _node_class(kind_names, pc_kind.get(key, -1))
                for (c0, l0), (c1, l1) in zip(merged, merged[1:]):
                    if c1 > c0:
                        class_deltas.setdefault(cls, []).append((l0, l1, c1 - c0))

        n_waves = len(cfg["waves"])
        print(f"\n{'='*82}\n# {Path(p).name}  (T={tokens}, {n_waves} repeats)\n{'='*82}")
        _print(f"issuer serial per SOP (T={tokens})", _agg(issuer_all), do_sum=True, n_waves=n_waves)
        _print(f"cleanup tail per SOP (T={tokens})", _agg(cleanup_all))

        print(f"\n## by node class (issuer pairs, T={tokens}; median>0.3us shown)")
        for cls in ("mlp", "gdn", "fa", "final_norm", "other"):
            if cls not in class_deltas:
                continue
            rows = _agg(class_deltas[cls])
            tot = sum(r["median"] for r in rows)
            print(f"\n  [{cls}] {len(class_deltas[cls])} deltas, ~{tot/1e3:.1f} us/SOP:")
            for r in [x for x in rows if x["median"] > 300][:8]:
                print(f"    {r['s']+'->'+r['e']:<34s} n={r['n']:>5d} "
                      f"median={r['median']/1e3:>7.2f}us p90={r['p90']/1e3:>7.2f}us")

        print(f"\n## boundary accounting LastJobEnd(n) -> FirstJobStart(n+1) (T={tokens})")
        if buckets:
            for key in ("span", "cleanup", "source_wait", "issuer", "pickup"):
                xs = [b[key] for b in buckets]
                print(f"  {key:<12s} median {_median(xs)/1e3:>8.2f} us   (n={len(xs)})")
            span = _median([b["span"] for b in buckets])
            acc = _median([b["cleanup"] + b["source_wait"] + b["issuer"] + b["pickup"]
                           for b in buckets])
            print(f"  accounted : {acc/1e3:.2f} us of span {span/1e3:.2f} us "
                  f"({acc/span*100:.1f}%)")


if __name__ == "__main__":
    main()