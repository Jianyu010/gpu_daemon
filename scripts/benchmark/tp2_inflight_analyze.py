#!/usr/bin/env python3
"""Analyze tp2_inflight_profile.py outputs into attribution tables.

Reads the per-config JSON files written by tp2_inflight_profile.py and prints
(1) a per-config time-attribution summary and (2) the hypothesis-specific
numbers (H1 fail-storm share, H2 pool-size scan, H3 body scaling, H4 boundary
skew, H5 admission-order latency). CPU-only; run anywhere the JSONs are.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


ISSUER_PHASES = ("source_poll", "sink_claim", "scoreboard_claim", "plan_and_bind",
                 "pre_issue", "stage_issue")
FAIL_KEYS = ("gather", "budget_starve", "sink_claim", "scoreboard", "bind_reserved",
             "work_slab", "fanout", "tile_plan")
CORE_TP_SUM = 65          # core_tp_sum SOP node kind (the TP gather)


def _median(xs):
    xs = [float(x) for x in xs]
    return statistics.median(xs) if xs else float("nan")


def _p95(xs):
    xs = sorted(float(x) for x in xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _phase_ns(profile, name):
    return profile["issuer"]["phases"].get(name, {}).get("total_ns", 0)


def _body_total(profile):
    return sum(o["body_total_ns_estimate"] for o in profile["worker"]["ops"].values())


def load(config_path: Path):
    return json.loads(config_path.read_text(encoding="utf-8"))


def per_wave_summary(config):
    """One dict per (config, wave) with the numbers the attribution table needs."""
    waves = config["waves"]
    c = config["config"]
    rows = []
    for w in waves:
        profiles = w["core_profile"]
        p0 = profiles[0]
        span = max(0, p0["capture_end_ns"] - p0["capture_start_ns"])
        fail0 = p0["issuer"]["issue_fail"]
        fail_sum = sum(fail0.get(k, 0) for k in FAIL_KEYS)
        sop_count = p0["issuer"]["sop_count"]
        attempts = sop_count + fail_sum
        body0 = _body_total(p0)
        ucc0 = p0["worker"]["useful_cta_concurrency"]
        rows.append({
            "K": c["K"], "tokens": c["tokens"], "tp2": c["tp2"],
            "quota": c["inflight_quota"], "work_slabs": c["work_slabs"],
            "recv_depth": c["recv_ring_depth"], "repeat": w["repeat"],
            "wall_s": w["wall_seconds"], "tok_s": w["prefill_input_tokens_per_second"],
            "loadavg": w["loadavg"],
            "lat": w["latency"]["raw_seconds"],
            "span_s": span / 1e9,
            "phases": {p: _phase_ns(p0, p) / 1e9 for p in ISSUER_PHASES},
            "sop_count": sop_count,
            "source_poll_misses": p0["issuer"]["source_poll_misses"],
            "fail": fail0,
            "fail_sum": fail_sum,
            "wasted_share": fail_sum / attempts if attempts else 0.0,
            "body_total_s": body0 / 1e9,
            "ucc": ucc0,
            "body_per_req_s": body0 / 1e9 / c["K"],
            "correct": all(x["ok"] for x in w["correctness"]),
        })
    return rows


def boundary_skew(config):
    """Per-rank land-to-consume lag (gather Issue vs preceding BoundaryArrive)."""
    out = []
    for w in config["waves"]:
        for dev, trace in enumerate(w["trace"]):
            recs = trace["records"]
            # per batch: interleave arrive + gather-issue, sorted by clock
            by_batch = {}
            for r in recs:
                by_batch.setdefault(r["batch_id"], []).append(r)
            lags = []
            for batch, evs in by_batch.items():
                evs.sort(key=lambda e: e["clock_ns"])
                last_arrive = None
                for e in evs:
                    if e["event"] == "BoundaryArrive":
                        last_arrive = e["clock_ns"]
                    elif e["event"] == "Issue" and e["node_kind"] == CORE_TP_SUM:
                        if last_arrive is not None:
                            lags.append(e["clock_ns"] - last_arrive)
            out.append({
                "dev": dev, "repeat": w["repeat"],
                "n_gathers": sum(
                    1 for r in recs if r["event"] == "Issue" and r["node_kind"] == CORE_TP_SUM),
                "lag_mean_ns": statistics.fmean(lags) if lags else None,
                "lag_p95_ns": _p95(lags) if lags else None,
                "lag_max_ns": max(lags) if lags else None,
            })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_files", nargs="+", type=Path)
    ap.add_argument("--skew", action="store_true", help="print boundary-skew table")
    args = ap.parse_args(argv)

    all_rows = []
    for path in args.json_files:
        config = load(path)
        for row in per_wave_summary(config):
            row["file"] = path.name
            all_rows.append(row)

    # collapse repeats -> median per config
    by_key = {}
    for r in all_rows:
        key = (r["file"], r["tokens"], r["K"])
        by_key.setdefault(key, []).append(r)

    print("# per-config median (of repeats)\n")
    print("file tokens K quota ws depth tok/s wall_s span_s body_s UCC wasted% "
          "source_poll_s plan_bind_s pre_issue_s stage_issue_s fail(gather/budget/sink/score/bind/slab/fanout/tile)")
    for key in sorted(by_key):
        rows = by_key[key]
        m = lambda f: _median([r[f] for r in rows])
        mp = lambda p: _median([r["phases"][p] for r in rows])
        f0 = rows[0]
        fail = f0["fail"]
        fs = "/".join(str(fail.get(k, 0)) for k in FAIL_KEYS)
        print(f"{f0['file']} {f0['tokens']} {f0['K']} {f0['quota']} {f0['work_slabs']} "
              f"{f0['recv_depth']} {m('tok_s'):.2f} {m('wall_s'):.4f} {m('span_s'):.4f} "
              f"{m('body_total_s'):.4f} {m('ucc'):.2f} {m('wasted_share')*100:.2f} "
              f"{mp('source_poll'):.4f} {mp('plan_and_bind'):.4f} "
              f"{mp('pre_issue'):.4f} {mp('stage_issue'):.4f} {fs}")

    print("\n# raw waves (all repeats) for spread\n")
    for r in all_rows:
        print(f"{r['file']} K={r['K']} rep={r['repeat']} tok/s={r['tok_s']:.2f} "
              f"wall={r['wall_s']:.4f} lat_p50={_median(r['lat']):.4f} "
              f"lat_max={max(r['lat']):.4f} correct={r['correct']} loadavg={r['loadavg']}")

    if args.skew:
        print("\n# boundary skew (per rank, per wave)\n")
        for path in args.json_files:
            config = load(path)
            if not config["config"]["tp2"]:
                continue
            print(f"## {path.name} tokens={config['config']['tokens']} K={config['config']['K']}")
            for s in boundary_skew(config):
                print(f"  dev={s['dev']} rep={s['repeat']} gathers={s['n_gathers']} "
                      f"lag_mean={s['lag_mean_ns']} lag_p95={s['lag_p95_ns']} "
                      f"lag_max={s['lag_max_ns']}")


if __name__ == "__main__":
    main()