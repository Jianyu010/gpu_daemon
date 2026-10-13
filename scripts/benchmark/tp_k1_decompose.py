#!/usr/bin/env python3
"""Critical-path decomposition + o/h fit for tp_k1_profile.py outputs (issue #187 follow-up).

Reads the per-(tokens, tp_degree) JSON files written by tp_k1_profile.py and
reconstructs, on ONE rank's %globaltimer clock, the per-step critical path of a
single K=1 request:

  body span      = LastJobEnd - FirstJobStart   (WorkerOP body on this rank)
  pickup         = FirstJobStart - Issue        (issuer dispatch latency)
  boundary gap   = Issue(step) - LastJobEnd(prev step of the same request)
  for core_tp_sum:
    partner_wait = BoundaryArrive(partner partial) - LastJobEnd(own bcast)   (>=0)
    issuer_lag   = Issue(sum) - max(own bcast LastJobEnd, partner BoundaryArrive)

Then it aggregates each span by class (each compute op kind, bcast, sum, final
norm), reports the critical-path accounting vs wall, the achieved weight
bandwidth per compute op kind, and fits

    wall ~= sum(compute body) + N_boundaries * o + N_tp_sync * h

(o = fixed cost per SOP boundary; h = extra cost per TP sync = bcast+sum+their
gaps). Finally it computes the (o, h) TP2/TP4 would need to beat one card 1.5x
at T=1 and T=4 and compares them with the measured values. CPU-only.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

EVENT = {
    0: "Issue", 1: "BudgetAdmit", 2: "BudgetShrink", 3: "BudgetRelease",
    4: "ReservedSetClaim", 5: "ReservedSetDrop", 6: "BoundaryLeave",
    7: "BoundaryArrive", 8: "Terminal", 9: "IssueFail", 10: "ParkPublish",
    11: "ReadyEmit", 12: "StampComplete", 13: "SbwDetect", 14: "StampStart",
    15: "FirstJobStart", 16: "LastJobEnd",
}
ISSUE, BOUNDARY_LEAVE, BOUNDARY_ARRIVE, STAMP_START, STAMP_COMPLETE = 0, 6, 7, 14, 12
FIRST_JOB, LAST_JOB = 15, 16
CORE_TP_BCAST, CORE_TP_SUM = 64, 65
FINAL_NORM_NAME = "qwen27b_final_norm"


def _median(xs):
    xs = [float(x) for x in xs]
    return statistics.median(xs) if xs else float("nan")


def _pct(xs, q):
    xs = sorted(float(x) for x in xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mean(xs):
    xs = [float(x) for x in xs]
    return statistics.fmean(xs) if xs else float("nan")


def _sum(xs):
    return float(sum(xs))


def _node_name(config, kind):
    return config.get("node_kind_names", {}).get(str(kind), f"kind_{kind}")


def _decompose_rank(records, node_names, rank):
    """Return (steps, completeness) for one rank/repeat's trace."""
    issues = [r for r in records if r["event"] == ISSUE]
    arrives = [r for r in records if r["event"] == BOUNDARY_ARRIVE]

    # Group worker epoch markers by pc; each pc may have more than one epoch
    # (combine-window consume/emit re-fire the same SOP pc).
    fj_by_pc = {}
    lj_by_pc = {}
    for r in records:
        if r["event"] == FIRST_JOB:
            fj_by_pc.setdefault(r["pc"], []).append(r["clock_ns"])
        elif r["event"] == LAST_JOB:
            lj_by_pc.setdefault(r["pc"], []).append(r["clock_ns"])
    for d in (fj_by_pc, lj_by_pc):
        for pc in d:
            d[pc].sort()

    consumed_fj = {}
    consumed_lj = {}
    steps = []
    for issue in issues:
        pc = issue["pc"]
        fj = None
        entries = fj_by_pc.get(pc, [])
        pos = consumed_fj.get(pc, 0)
        while pos < len(entries) and entries[pos] < issue["clock_ns"]:
            pos += 1
        if pos < len(entries):
            fj = entries[pos]
            consumed_fj[pc] = pos + 1
        else:
            consumed_fj[pc] = pos

        lj = None
        entries_l = lj_by_pc.get(pc, [])
        pos_l = consumed_lj.get(pc, 0)
        floor = fj if fj is not None else issue["clock_ns"]
        while pos_l < len(entries_l) and entries_l[pos_l] < floor:
            pos_l += 1
        if pos_l < len(entries_l):
            lj = entries_l[pos_l]
            consumed_lj[pc] = pos_l + 1
        else:
            consumed_lj[pc] = pos_l

        node_kind = issue["node_kind"]
        step = {
            "pc": pc,
            "pc_out": issue["pc_out"],
            "node_kind": node_kind,
            "node_name": node_names.get(str(node_kind), f"kind_{node_kind}"),
            "issue_ns": issue["clock_ns"],
            "first_job_ns": fj,
            "last_job_ns": lj,
            "body_span_ns": (lj - fj) if (fj is not None and lj is not None) else None,
            "pickup_ns": (fj - issue["clock_ns"]) if fj is not None else None,
        }
        steps.append(step)

    # boundary gaps: issue(step) - last_job_end(prev step)
    for i in range(1, len(steps)):
        prev_lj = steps[i - 1]["last_job_ns"]
        steps[i]["boundary_gap_ns"] = (
            steps[i]["issue_ns"] - prev_lj if prev_lj is not None else None)

    # core_tp_sum partner_wait / issuer_lag.
    for i, step in enumerate(steps):
        if step["node_kind"] != CORE_TP_SUM:
            continue
        # own bcast = the immediately preceding step (which is core_tp_bcast).
        own_bcast_lj = None
        if i > 0 and steps[i - 1]["node_kind"] == CORE_TP_BCAST:
            own_bcast_lj = steps[i - 1]["last_job_ns"]
        partner_arrives = [
            a["clock_ns"] for a in arrives
            if a["pc"] == step["pc"] and a["src_device"] != rank
        ]
        step["partner_arrives"] = sorted(partner_arrives)
        step["own_bcast_last_job_ns"] = own_bcast_lj
        if own_bcast_lj is not None and partner_arrives:
            last_arrive = max(partner_arrives)
            step["partner_wait_ns"] = max(0, last_arrive - own_bcast_lj)
            step["issuer_lag_ns"] = step["issue_ns"] - max(own_bcast_lj, last_arrive)

    complete = sum(
        1 for s in steps if s["body_span_ns"] is not None and s["pickup_ns"] is not None
    )
    return steps, {"issues": len(steps), "complete_body": complete}


def _class_summary(steps):
    """Aggregate spans by node class."""
    classes = {}
    for s in steps:
        cls = classes.setdefault(s["node_name"], {"count": 0, "body": [], "pickup": [],
                                                  "gap": [], "partner_wait": [],
                                                  "issuer_lag": []})
        cls["count"] += 1
        if s.get("body_span_ns") is not None:
            cls["body"].append(s["body_span_ns"])
        if s.get("pickup_ns") is not None:
            cls["pickup"].append(s["pickup_ns"])
        if s.get("boundary_gap_ns") is not None:
            cls["gap"].append(s["boundary_gap_ns"])
        if s.get("partner_wait_ns") is not None:
            cls["partner_wait"].append(s["partner_wait_ns"])
        if s.get("issuer_lag_ns") is not None:
            cls["issuer_lag"].append(s["issuer_lag_ns"])
    out = {}
    for name, c in classes.items():
        out[name] = {
            "count": c["count"],
            "body_sum_ns": _sum(c["body"]),
            "body_mean_ns": _mean(c["body"]), "body_p50_ns": _pct(c["body"], 0.5),
            "body_p95_ns": _pct(c["body"], 0.95),
            "pickup_mean_ns": _mean(c["pickup"]),
            "boundary_gap_sum_ns": _sum(c["gap"]),
            "boundary_gap_mean_ns": _mean(c["gap"]),
            "partner_wait_mean_ns": _mean(c["partner_wait"]),
            "partner_wait_p95_ns": _pct(c["partner_wait"], 0.95),
            "issuer_lag_mean_ns": _mean(c["issuer_lag"]),
        }
    return out


def _per_wave(config, wave):
    tp_degree = config["config"]["tp_degree"]
    traces = wave["trace"]
    ranks = []
    for rank in range(tp_degree):
        steps, completeness = _decompose_rank(
            traces[rank]["records"], config.get("node_kind_names", {}), rank)
        summary = _class_summary(steps)
        compute_steps = [s for s in steps if s["node_kind"] not in (CORE_TP_BCAST, CORE_TP_SUM)]
        body_all = [s["body_span_ns"] for s in steps if s.get("body_span_ns") is not None]
        pickup_all = [s["pickup_ns"] for s in steps if s.get("pickup_ns") is not None]
        gap_all = [s["boundary_gap_ns"] for s in steps if s.get("boundary_gap_ns") is not None]
        # device critical path: first issue -> last last_job_end
        if steps:
            first_issue = steps[0]["issue_ns"]
            last_end = max((s["last_job_ns"] for s in steps if s["last_job_ns"] is not None),
                           default=None)
            device_critical_ns = (last_end - first_issue) if last_end is not None else None
        else:
            device_critical_ns = None
        n_boundaries = len(steps)
        n_sync = sum(1 for s in steps if s["node_kind"] == CORE_TP_BCAST)
        ranks.append({
            "rank": rank, "n_boundaries": n_boundaries, "n_tp_sync": n_sync,
            "completeness": completeness, "class_summary": summary,
            "body_all_sum_ns": _sum(body_all),
            "pickup_all_sum_ns": _sum(pickup_all),
            "gap_all_sum_ns": _sum(gap_all),
            "device_critical_ns": device_critical_ns,
            "compute_body_sum_ns": _sum(s["body_span_ns"] for s in compute_steps
                                        if s.get("body_span_ns") is not None),
        })
    return ranks


def fit(config):
    tokens = config["config"]["tokens"]
    tp_degree = config["config"]["tp_degree"]
    waves = config["waves"]
    per_wave_ranks = [_per_wave(config, w) for w in waves]
    walls = [w["latency_seconds"] for w in waves]
    wall = _median(walls)

    def median_of(fn):
        return _median(fn(r) for wr in per_wave_ranks for r in wr)

    n_boundaries = int(median_of(lambda r: r["n_boundaries"]))
    n_sync = int(median_of(lambda r: r["n_tp_sync"]))
    compute_body = median_of(lambda r: r["compute_body_sum_ns"]) / 1e9
    body_all = median_of(lambda r: r["body_all_sum_ns"]) / 1e9
    pickup = median_of(lambda r: r["pickup_all_sum_ns"]) / 1e9
    gap = median_of(lambda r: r["gap_all_sum_ns"]) / 1e9
    device_critical = median_of(lambda r: r["device_critical_ns"]) / 1e9

    # o (fixed per-boundary): solve from the single-card deployments (n_sync == 0).
    return {
        "tokens": tokens, "tp_degree": tp_degree,
        "wall_s": wall, "n_boundaries": n_boundaries, "n_tp_sync": n_sync,
        "compute_body_s": compute_body, "body_all_s": body_all,
        "pickup_s": pickup, "gap_s": gap,
        "device_critical_s": device_critical,
        "accounted_share": device_critical / wall if wall else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_files", nargs="+", type=Path)
    ap.add_argument("--table", nargs="*", type=int, default=[1, 4],
                    help="token counts to print the full decomposition table for")
    args = ap.parse_args(argv)

    configs = [json.loads(p.read_text(encoding="utf-8")) for p in args.json_files]

    print("# latency + critical-path accounting (median over repeats, per rank)\n")
    print("file tokens tp wall_s body_all_s compute_s pickup_s gap_s crit_s "
          "acct% n_bound n_sync")
    for cfg in configs:
        f = fit(cfg)
        print(f"{Path(cfg['config']['lib']).name[:8]} "
              f"T={f['tokens']} tp{f['tp_degree']} {f['wall_s']:.6f} "
              f"{f['body_all_s']:.6f} {f['compute_body_s']:.6f} {f['pickup_s']:.6f} "
              f"{f['gap_s']:.6f} {f['device_critical_s']:.6f} "
              f"{f['accounted_share']*100:.1f}% {f['n_boundaries']} {f['n_tp_sync']}")

    print("\n# per-class decomposition (median over repeats/ranks; mean/p50/p95 in us)\n")
    for cfg in configs:
        tokens = cfg["config"]["tokens"]
        tp = cfg["config"]["tp_degree"]
        if tokens not in args.table:
            continue
        waves = cfg["waves"]
        aggs = []
        for w in waves:
            for rank in range(tp):
                steps, _ = _decompose_rank(
                    w["trace"][rank]["records"], cfg.get("node_kind_names", {}), rank)
                aggs.append(_class_summary(steps))
        names = sorted({k for a in aggs for k in a})
        print(f"\n## T={tokens} tp{tp} ({Path(cfg['config']['lib']).name})")
        print("class count body_sum_s body_mean_us body_p50_us body_p95_us "
              "pickup_mean_us gap_mean_us partner_wait_mean_us issuer_lag_mean_us")
        for name in names:
            rows = [a.get(name) for a in aggs if a.get(name)]
            if not rows:
                continue
            g = lambda k: _median([r[k] for r in rows])
            body_sum = _median([r["body_sum_ns"] for r in rows]) / 1e9
            print(f"{name} {g('count'):.0f} {body_sum:.6f} "
                  f"{g('body_mean_ns')/1e3:.3f} {g('body_p50_ns')/1e3:.3f} "
                  f"{g('body_p95_ns')/1e3:.3f} {g('pickup_mean_ns')/1e3:.3f} "
                  f"{g('boundary_gap_mean_ns')/1e3:.3f} "
                  f"{g('partner_wait_mean_ns')/1e3:.3f} "
                  f"{g('issuer_lag_mean_ns')/1e3:.3f}")

    print("\n# weight bandwidth per compute op kind (achieved, per rank shard)\n")
    for cfg in configs:
        tokens = cfg["config"]["tokens"]
        tp = cfg["config"]["tp_degree"]
        wb = cfg.get("weight_bytes_by_node_kind", {})
        rank0 = wb.get("0", {}) if tp == 1 else None
        # per-node bytes are identical across ranks of the same deployment for
        # the sharded compute ops; use rank 0.
        per_node = (rank0 or wb.get("0") or {})["per_node"] if wb else {}
        aggs = []
        for w in cfg["waves"]:
            for rank in range(tp):
                steps, _ = _decompose_rank(
                    w["trace"][rank]["records"], cfg.get("node_kind_names", {}), rank)
                aggs.append(_class_summary(steps))
        print(f"\n## T={tokens} tp{tp}")
        for name in sorted(per_node):
            if name not in ("qwen27b_mlp", "qwen27b_fa", "qwen27b_gdn", "qwen27b_final_norm"):
                continue
            body_sum = _median([
                a.get(name, {}).get("body_sum_ns", 0) for a in aggs
            ])
            if not body_sum:
                continue
            bps = per_node[name] / (body_sum / 1e9) / 1e12
            print(f"  {name}: {per_node[name]/1e9:.3f} GiB, "
                  f"body {body_sum/1e6:.3f} ms, {bps:.2f} TB/s")

    # o / h fit.
    print("\n# o/h fit\n")
    by_key = {}
    for cfg in configs:
        f = fit(cfg)
        by_key[(f["tokens"], f["tp_degree"])] = f

    # o from single-card (n_sync=0): wall = compute_body + N * o
    o_by_t = {}
    for (t, tp), f in sorted(by_key.items()):
        if tp == 1:
            o_by_t[t] = (f["wall_s"] - f["compute_body_s"]) / f["n_boundaries"]
    for (t, tp), f in sorted(by_key.items()):
        n = f["n_boundaries"]
        s = f["n_tp_sync"]
        if tp == 1:
            o = o_by_t[t]
            print(f"T={t} tp1: o = (wall - compute_body)/N "
                  f"= ({f['wall_s']:.4f} - {f['compute_body_s']:.4f})/{n} = {o*1e6:.2f} us/boundary")
        else:
            o = o_by_t.get(t)
            if o is None:
                print(f"T={t} tp{tp}: missing single-card baseline, skip h")
                continue
            h = (f["wall_s"] - f["compute_body_s"] - n * o) / s
            print(f"T={t} tp{tp}: h = (wall - compute_body - N*o)/S "
                  f"= ({f['wall_s']:.4f} - {f['compute_body_s']:.4f} - {n}*{o*1e6:.2f}us)/{s} "
                  f"= {h*1e6:.2f} us/sync")

    # measured o/h (same as the per-deployment fit above, re-derived for print).
    o_meas_by_t = dict(o_by_t)
    h_meas = {}
    for (t, tp), f in sorted(by_key.items()):
        if tp == 1 or t not in o_meas_by_t:
            continue
        o = o_meas_by_t[t]
        h_meas[(t, tp)] = (f["wall_s"] - f["compute_body_s"] - f["n_boundaries"] * o) / f["n_tp_sync"]

    # required o/h to beat one card 1.5x.
    print("\n# required o/h to beat one card by 1.5x\n")
    for t in (1, 4):
        s1 = by_key.get((t, 1))
        if s1 is None:
            continue
        target = s1["wall_s"] / 1.5
        for tp in (2, 4):
            f = by_key.get((t, tp))
            if f is None:
                continue
            budget = target - f["compute_body_s"]
            o_req_h0 = budget / f["n_boundaries"] if f["n_boundaries"] else float("nan")
            h_req_o0 = budget / f["n_tp_sync"] if f["n_tp_sync"] else float("nan")
            print(f"T={t} tp{tp}: budget = wall1/1.5 - compute_body = "
                  f"{budget*1e6:.1f} us over {f['n_boundaries']} boundaries + "
                  f"{f['n_tp_sync']} syncs")
            print(f"    required o (h=0): {o_req_h0*1e6:.2f} us/boundary   "
                  f"[measured o {o_meas_by_t.get(t, float('nan'))*1e6:.2f}]")
            print(f"    required h (o=0): {h_req_o0*1e6:.2f} us/sync       "
                  f"[measured h {h_meas.get((t, tp), float('nan'))*1e6:.2f}]")
            print(f"    o/h tradeoff line: {f['n_boundaries']}*o + {f['n_tp_sync']}*h "
                  f"<= {budget*1e6:.1f} us")


if __name__ == "__main__":
    main()