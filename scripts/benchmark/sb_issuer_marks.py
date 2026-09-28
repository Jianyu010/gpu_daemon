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
    1:  ("got_source",         "scheduler_daemons.cu:2283", "ClaimPipelineSource / window fire -> source claimed"),
    2:  ("sop_resolved",       "scheduler_daemons.cu:2385", "SopFor + SopTilingFor lookups (program recipe resolved)"),
    3:  ("gather_bound",       "scheduler_daemons.cu:2406", "gather source count + ClaimGatherInputs (or default single)"),
    4:  ("pinned_opened",      "scheduler_daemons.cu:2433", "OpenPinnedSource held-source lease (dormant, n_pinned==0)"),
    5:  ("window_recipe",      "scheduler_daemons.cu:2527", "graph_sched/colour flags + combine-window recipe detect"),
    6:  ("sink_claimed",       "scheduler_daemons.cu:2622", "TryReserveWorkBudget admission + ClaimPipelineSink"),
    7:  ("scoreboard_claimed", "scheduler_daemons.cu:2683", "InitOutBuffer + stage list + StampOutputPc + FetchScoreBoard"),
    8:  ("tile_plan_done",     "scheduler_daemons.cu:2783", "per-stage WorkerDescFor/ComputeStageExtent/tiling/ResolveStageShape loop"),
    9:  ("reserved_bound",     "scheduler_daemons.cu:2881", "Bind*ReservedSet + BindNodeWorkSlabs + Bind/ClaimGraphFanoutOutputs"),
    10: ("issue_done",         "scheduler_daemons.cu:3006", "window bookkeeping + ReservedSetClaim/Issue emit + sched-mode L/P state"),
    11: ("preissue_done",      "scheduler_daemons.cu:3049", "final row/col stamping + __threadfence_system()"),
    12: ("init_sb_done",       "scheduler_daemons.cu:3087", "collective InitScoreboard (6144 atomic stores / CTA)"),
    13: ("graph_published",    "scheduler_daemons.cu:3170", "NodeRuntime publish + InitDynamicBatch + input/recv blocks + fences"),
    100: ("cleanup_start",     "scheduler_daemons.cu:3771", "completing worker enters CleanupTail (thread 0)"),
    101: ("recv_collected",    "scheduler_daemons.cu:3849", "recv/ready block bind + FinalizeDroppedReserved / ReleaseReservedSet"),
    102: ("input_zeroed",      "scheduler_daemons.cu:3859", "BufferCleaner zero-out of the source block (collective)"),
    103: ("local_published",   "scheduler_daemons.cu:3980", "MarkReservedRole + ScoreBoardParkBound + fence + ParkPublish flips"),
    104: ("remote_done",       "scheduler_daemons.cu:4004", "remote __threadfence_system + BoundaryLeave flips"),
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


def _node_class(names, kind):
    name = names.get(str(int(kind)), None)
    if not name:
        return "other"
    for cls in ("mlp", "gdn", "fa", "final_norm"):
        if name.endswith("_" + cls):
            return cls
    return "other"


def _kind_name(names, kind):
    return names.get(str(int(kind)), f"kind_{kind}")


def _label(cid):
    if cid == STAMP_START:
        return "StampStart"
    if cid == STAMP_COMPLETE:
        return "StampComplete"
    if cid == LAST_JOB:
        return "LastJobEnd"
    if cid >= 100:
        return CHECKPOINTS.get(cid, (f"stage{cid}", "", ""))[0]
    if cid >= 16:
        return f"stage{cid - 16}"
    return CHECKPOINTS.get(cid, (f"ckpt{cid}", "", ""))[0]


def _parse_wave(cfg, wave):
    """Return anchors/scalars for one repeat on rank 0.

    marks_by_key: (batch_id, pc) -> list[(clock_ns, cid)]
    stamps_by_key: (batch_id, pc) -> list[(clock_ns, SS|SC)]
    lj/fj/park: list[(clock_ns, batch_id, pc)]
    pc_kind: (batch_id, pc) -> node_kind (from Issue)
    """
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
            stamps_by_key.setdefault((b, pc), []).append((c, STAMP_START))
        elif e == STAMP_COMPLETE:
            stamps_by_key.setdefault((b, pc), []).append((c, STAMP_COMPLETE))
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
    """Consecutive deltas within one issuer iteration (marks 1..13 + 16+stage + SS + SC)."""
    out = []
    for key, marks in marks_by_key.items():
        issuer = [(c, cid) for c, cid in marks if cid < 100]
        if not issuer:
            continue
        merged = sorted(issuer + stamps_by_key.get(key, []))
        for (c0, i0), (c1, i1) in zip(merged, merged[1:]):
            if c1 > c0:
                out.append((i0, i1, c1 - c0))
    return out


def cleanup_deltas(marks_by_key, lj):
    """Consecutive deltas in CleanupTail: LastJobEnd -> 100 -> 101 -> 102 -> 103 -> 104."""
    lj_by_key = {}
    for c, b, pc in lj:
        lj_by_key.setdefault((b, pc), []).append(c)
    for k in lj_by_key:
        lj_by_key[k].sort()

    out = []
    for key, marks in marks_by_key.items():
        cleanup = [(c, cid) for c, cid in marks if cid >= 100]
        if not cleanup:
            continue
        cleanup.sort()
        seq = []
        for t in lj_by_key.get(key, []):
            if t <= cleanup[0][0]:
                seq.insert(0, (t, LAST_JOB))
        if seq:
            seq += cleanup
        else:
            seq = cleanup
        for (c0, i0), (c1, i1) in zip(seq, seq[1:]):
            if c1 > c0:
                out.append((i0, i1, c1 - c0))
    return out


def boundary_buckets(marks_by_key, stamps_by_key, lj, fj):
    """Reconstruct LastJobEnd(n) -> FirstJobStart(n+1) spans; bucket into
    cleanup / source-wait / issuer / pickup. Returns list of dicts."""
    lj_s = sorted(lj)
    fj_s = sorted(fj)
    buckets = []
    fpos = 0
    for c0, b0, pc0 in lj_s:
        # first FirstJobStart after this LastJobEnd
        while fpos < len(fj_s) and fj_s[fpos][0] <= c0:
            fpos += 1
        if fpos >= len(fj_s):
            break
        cF, _, _ = fj_s[fpos]
        span = cF - c0
        if span <= 0:
            continue
        # cleanup marks 100..104 of the completed step (b0, pc0) in this window
        cleanup_end = c0
        for (b, pc), marks in marks_by_key.items():
            for c, cid in marks:
                if cid >= 100 and c0 < c < cF:
                    cleanup_end = max(cleanup_end, c)
        # next got_source (cid==1) and StampComplete in window
        got_clock = None
        sc_clock = None
        for (b, pc), marks in marks_by_key.items():
            for c, cid in marks:
                if cid == 1 and c0 < c < cF:
                    if got_clock is None or c < got_clock:
                        got_clock = c
        for (b, pc), stamps in stamps_by_key.items():
            for c, e in stamps:
                if e == STAMP_COMPLETE and c0 < c < cF:
                    if sc_clock is None or c < sc_clock:
                        sc_clock = c
        if got_clock is None or sc_clock is None:
            continue
        cleanup_tail = cleanup_end - c0 if cleanup_end > c0 else 0.0
        source_wait = max(0.0, got_clock - cleanup_end) if cleanup_end > c0 else got_clock - c0
        issuer = sc_clock - got_clock
        pickup = cF - sc_clock
        buckets.append({
            "span": span, "cleanup": cleanup_tail, "source_wait": source_wait,
            "issuer": issuer, "pickup": pickup,
        })
    return buckets


def _agg(deltas):
    by_pair = {}
    for s, e, ns in deltas:
        by_pair.setdefault((s, e), []).append(ns)
    rows = []
    for (s, e), nss in by_pair.items():
        rows.append({"s": s, "e": e, "n": len(nss), "median": _median(nss),
                     "p90": _pct(nss, 0.9), "sum": sum(nss)})
    rows.sort(key=lambda r: r["median"], reverse=True)
    return rows


def _print_pairs(title, rows, limit=None):
    print(f"\n## {title}")
    print(f"{'pair':<38s} {'n':>5s} {'median_us':>10s} {'p90_us':>9s} {'sum_ms':>9s}")
    for r in rows[:limit]:
        lab = f"{_label(r['s'])}->{_label(r['e'])}"
        print(f"{lab:<38s} {r['n']:>5d} {r['median']/1e3:>10.2f} {r['p90']/1e3:>9.2f} "
              f"{r['sum']/1e6:>9.3f}")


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
            # class split of issuer deltas
            for key, mx in marks.items():
                issuer = [(c, cid) for c, cid in mx if cid < 100]
                if not issuer:
                    continue
                merged = sorted(issuer + stamps.get(key, []))
                cls = _node_class(kind_names, pc_kind.get(key, -1))
                for (c0, i0), (c1, i1) in zip(merged, merged[1:]):
                    if c1 > c0:
                        class_deltas.setdefault(cls, []).append((i0, i1, c1 - c0))

        n_waves = len(cfg["waves"])
        print(f"\n{'='*82}\n# {Path(p).name}  (T={tokens}, {n_waves} repeats)\n{'='*82}")

        _print_pairs(f"issuer serial per SOP (T={tokens}; median/p90 over all SOPs & repeats)",
                     _agg(issuer_all))
        _print_pairs(f"cleanup tail per SOP (T={tokens})", _agg(cleanup_all))

        print(f"\n## by node class (issuer pairs, T={tokens}; median>0.3us shown)")
        for cls in ("mlp", "gdn", "fa", "final_norm", "other"):
            if cls not in class_deltas:
                continue
            rows = _agg(class_deltas[cls])
            tot = sum(r["median"] for r in rows)
            print(f"\n  [{cls}] {len(class_deltas[cls])} deltas, ~{tot/1e3:.1f} us/SOP:")
            for r in [x for x in rows if x["median"] > 300][:8]:
                print(f"    {_label(r['s'])+'->'+_label(r['e']):<36s} n={r['n']:>5d} "
                      f"median={r['median']/1e3:>7.2f}us p90={r['p90']/1e3:>7.2f}us")

        print(f"\n## boundary accounting LastJobEnd(n) -> FirstJobStart(n+1) (T={tokens})")
        if buckets:
            for key in ("span", "cleanup", "source_wait", "issuer", "pickup"):
                xs = [b[key] for b in buckets]
                print(f"  {key:<12s} median {_median(xs)/1e3:>8.2f} us   "
                      f"(n={len(xs)})")
            span = _median([b["span"] for b in buckets])
            acc = _median([b["cleanup"] + b["source_wait"] + b["issuer"] + b["pickup"]
                           for b in buckets])
            print(f"  accounted : {acc/1e3:.2f} us of span {span/1e3:.2f} us "
                  f"({acc/span*100:.1f}%)")


if __name__ == "__main__":
    main()