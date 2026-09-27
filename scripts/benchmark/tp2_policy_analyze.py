#!/usr/bin/env python3
"""Attribute A/B/C frontier-priority runs (issue #187 follow-up).

Reads tp2_inflight_profile.py JSON outputs and prints, per (config, policy):
tok/s (median of repeats), rank order-match %, own-partial->sum-issue
p50/mean/p95, UCC and issuer issue rate (profile builds only), and correctness.

CPU-only. Reuses the order-match and own-partial->sum-issue metrics from the
skew.py analysis of the prior run (/data/ljy/tp2-inflight-profile/skew.py):
  - order-match: fraction of issue-stream positions where the two ranks are on
    the SAME request, comparing their issue sequences position-by-position.
  - own-partial->sum-issue: for each rank, time from its own partial leaving
    (BoundaryLeave with src_device == dst_device) to the matching core_tp_sum
    Issue, in microseconds.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

CORE_TP_SUM = 65          # core_tp_sum SOP node kind (the TP gather)
ISSUER_PHASES = ("source_poll", "sink_claim", "scoreboard_claim", "plan_and_bind",
                 "pre_issue", "stage_issue")


def _median(xs):
    xs = [float(x) for x in xs]
    return statistics.median(xs) if xs else float("nan")


def _mean(xs):
    xs = [float(x) for x in xs]
    return statistics.fmean(xs) if xs else float("nan")


def _pct(xs, q):
    xs = sorted(float(x) for x in xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _body_total(profile):
    return sum(o["body_total_ns_estimate"] for o in profile["worker"]["ops"].values())


def _order_match_and_skew(wave):
    """Per-rank skew + cross-rank order-match for one tp2 wave's traces."""
    tr = wave["trace"]
    if len(tr) != 2:
        return None
    seqs = []
    per_rank = []
    for r, rt in enumerate(tr):
        recs = sorted(rt["records"], key=lambda x: x["clock_ns"])
        issues = [x for x in recs if x["event"] == "Issue"]
        # sum-kind = kind of the Issue that follows a BoundaryArrive of the same batch.
        kinds = collections.Counter()
        last_arrive = {}
        for x in recs:
            if x["event"] == "BoundaryArrive":
                last_arrive[x["batch_id"]] = True
            elif x["event"] == "Issue" and last_arrive.pop(x["batch_id"], False):
                kinds[x["node_kind"]] += 1
        sum_kind = kinds.most_common(1)[0][0] if kinds else None
        self_leave = collections.defaultdict(list)
        for x in recs:
            if x["event"] == "BoundaryLeave" and x["src_device"] == r and x["dst_device"] == r:
                self_leave[x["batch_id"]].append(x["clock_ns"])
        sum_issue = collections.defaultdict(list)
        for x in issues:
            if x["node_kind"] == sum_kind:
                sum_issue[x["batch_id"]].append(x["clock_ns"])
        waits_us = []
        for b, ls in self_leave.items():
            ss = sum_issue.get(b, [])
            for a, s in zip(ls, ss):
                waits_us.append((s - a) / 1e3)
        per_rank.append({
            "dev": r,
            "n_leave_to_sum": len(waits_us),
            "leave_to_sum_us": {
                "p50": _pct(waits_us, 0.5), "mean": _mean(waits_us),
                "p95": _pct(waits_us, 0.95), "max": max(waits_us) if waits_us else None,
            },
        })
        seqs.append([(x["batch_id"], x["pc"]) for x in issues])
    n = min(len(seqs[0]), len(seqs[1]))
    same = sum(1 for i in range(n) if seqs[0][i][0] == seqs[1][i][0])
    return {
        "order_match_pct": 100.0 * same / max(n, 1),
        "n_issue_positions": n,
        "per_rank": per_rank,
    }


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_files", nargs="+", type=Path)
    args = ap.parse_args(argv)

    rows = []
    for path in args.json_files:
        cfg = load(path)
        c = cfg["config"]
        tok_s = _median([w["prefill_input_tokens_per_second"] for w in cfg["waves"]])
        lat_median = _median([w["latency"]["median"] for w in cfg["waves"]])
        correct = all(w["correctness"] and all(ch["ok"] for ch in w["correctness"])
                      for w in cfg["waves"])
        has_profile = any(w.get("core_profile") for w in cfg["waves"])
        ucc = issue_rate = source_poll = body_total = float("nan")
        fail_sum = 0
        if has_profile:
            p0 = cfg["waves"][0]["core_profile"][0]
            span = max(0, p0["capture_end_ns"] - p0["capture_start_ns"])
            ucc = _median([w["core_profile"][0]["worker"]["useful_cta_concurrency"]
                           for w in cfg["waves"]])
            body_total = _median([_body_total(w["core_profile"][0]) for w in cfg["waves"]])
            sop_count = p0["issuer"]["sop_count"]
            fail_sum = sum(p0["issuer"]["issue_fail"].get(k, 0)
                           for k in ("gather", "budget_starve", "sink_claim", "scoreboard",
                                     "bind_reserved", "work_slab", "fanout", "tile_plan"))
            issue_rate = _median([
                w["core_profile"][0]["issuer"]["sop_count"] /
                max(1e-9, (w["core_profile"][0]["capture_end_ns"] -
                           w["core_profile"][0]["capture_start_ns"]) / 1e9)
                for w in cfg["waves"]]) / 1e6  # SOP/ms
            source_poll = _median([
                w["core_profile"][0]["issuer"]["phases"]["source_poll"]["total_ns"] / 1e9
                for w in cfg["waves"]])
        om = _order_match_and_skew(cfg["waves"][0]) if (c.get("tp2") and has_profile) else None
        rows.append({
            "file": path.name, "tokens": c["tokens"], "K": c["K"], "policy": c.get(
                "frontier_priority_policy", "?"), "tp2": c.get("tp2"),
            "tok_s": tok_s, "lat_median_s": lat_median, "correct": correct,
            "ucc": ucc, "issue_rate_sop_ms": issue_rate, "source_poll_s": source_poll,
            "fail_sum": fail_sum,
            "order_match_pct": om["order_match_pct"] if om else None,
            "per_rank": om["per_rank"] if om else None,
        })

    policy_sym = {0: "A", 1: "B", 2: "C"}
    print("# A/B/C frontier-priority (issue #187 follow-up)\n")
    hdr = ("file tokens K pol tok/s correct UCC issue_rate source_poll order_match% "
           "leave->sum p50/mean/p95(us)")
    print(hdr)
    for r in rows:
        sym = policy_sym.get(r["policy"], "?")
        if r["per_rank"]:
            # report the rank whose mean wait is larger (the one the issuer pays first)
            pr = max(r["per_rank"], key=lambda x: x["leave_to_sum_us"]["mean"])
            w = pr["leave_to_sum_us"]
            skew = f"{w['p50']:.0f}/{w['mean']:.0f}/{w['p95']:.0f}"
        else:
            skew = "-"
        om = f"{r['order_match_pct']:.0f}" if r["order_match_pct"] is not None else "-"
        print(f"{r['file']} {r['tokens']} {r['K']} {sym} {r['tok_s']:.2f} {r['correct']} "
              f"{r['ucc']:.2f} {r['issue_rate_sop_ms']:.2f} {r['source_poll_s']:.4f} "
              f"{om} {skew}")

    print("\n# raw repeats (spread)\n")
    for path in args.json_files:
        cfg = load(path)
        c = cfg["config"]
        sym = policy_sym.get(c.get("frontier_priority_policy", -1), "?")
        for w in cfg["waves"]:
            print(f"{path.name} pol={sym} rep={w['repeat']} "
                  f"tok/s={w['prefill_input_tokens_per_second']:.2f} ")


if __name__ == "__main__":
    main()