#!/usr/bin/env python3
"""ws-t1prof STEP-1 analysis: per-op table + 120-vs-240 difference + intra-SOP handoff.

Reads tp_k1_profile.py JSONs (profile builds) for two arms at the same token count
and reports, per arm: the critical-path accounting (via tp_k1_decompose.fit), the
per-op job count / mean job us / peak CTAs (core-profile sidecar), the difference
table sorted by body ms contributed, and an intra-SOP handoff estimate
(SOP body span from the trace minus the sum of that SOP's stage bodies).

Usage:
  python3 scripts/benchmark/ws_t1prof_analyze.py \
      --p120 prof-p120-T1-r1.json prof-p120-T1-r2.json \
      --p240 prof-p240-T1-r1.json prof-p240-T1-r2.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from tp_k1_decompose import _class_summary, _decompose_rank, fit

# WorkerOp (core-profile) name -> model SOP node_kind name (Qwen3.6-27B dense).
OP_TO_SOP = {
    "gate_up_swiglu": "qwen27b_mlp",
    "qwen27b_down_accum": "qwen27b_mlp",
    "qwen27b_rmsnorm": "qwen27b_mlp",
    "qwen27b_qkv_proj": "qwen27b_fa",
    "qwen27b_fa_out_proj_accum": "qwen27b_fa",
    "qwen27b_full_attn_prefill": "qwen27b_fa",
    "qwen27b_qk_norm_rope": "qwen27b_fa",
    "qwen27b_attn_out_gate": "qwen27b_fa",
    "qwen27b_gdn_input_proj": "qwen27b_gdn",
    "qwen27b_gdn_conv_silu": "qwen27b_gdn",
    "qwen27b_gdn_gate_norm": "qwen27b_gdn",
    "qwen27b_gdn_scan": "qwen27b_gdn",
    "qwen27b_gdn_scan_prep": "qwen27b_gdn",
    "qwen27b_out_proj_accum": "qwen27b_gdn",
}


def _median(xs):
    xs = [float(x) for x in xs if x == x]
    return statistics.median(xs) if xs else float("nan")


def _per_op_table(configs):
    """median (over configs and waves) per-op table from the core-profile sidecar."""
    rows = []
    for cfg in configs:
        for w in cfg["waves"]:
            cps = w.get("core_profile") or []
            if not cps:
                continue
            for name, o in cps[0]["worker"]["ops"].items():
                rows.append({
                    "name": name,
                    "jobs": int(o.get("jobs_seen", 0)),
                    "body_total_ns": float(o.get("body_total_ns_estimate", 0.0)),
                    "mean_job_ns": float(o.get("body", {}).get("mean_ns", 0.0)),
                    "peak_ctas": int(o.get("peak_concurrent_ctas", 0)),
                })
    merged = {}
    for r in rows:
        m = merged.setdefault(r["name"], {k: [] for k in
                                          ("jobs", "body_total_ns", "mean_job_ns", "peak_ctas")})
        for k in m:
            m[k].append(r[k])
    out = []
    for name, m in merged.items():
        out.append({
            "name": name,
            "jobs": int(_median(m["jobs"])),
            "body_total_ns": _median(m["body_total_ns"]),
            "mean_job_ns": _median(m["mean_job_ns"]),
            "peak_ctas": int(_median(m["peak_ctas"])),
        })
    out.sort(key=lambda r: -r["body_total_ns"])
    return out


def _intra_sop_handoff(configs):
    """Median SOP body span (trace) and per-op stage mean, per SOP.

    At T=1 every GEMM stage is one wave (jobs <= workers), so a stage's
    critical-path time is its mean job time; the intra-SOP handoff is the SOP
    body span minus the sum of its stages' mean job times. We return per-SOP
    critical-path body (trace) and the summed stage mean (core profile), leaving
    the handoff (and the per-request ms) to the caller.
    """
    sop_body = {}    # sop_name -> list of critical-path body-span sums (ns)
    sop_count = {}   # sop_name -> list of instance counts
    stage_mean = {}  # sop_name -> list of summed per-op mean_job_ns (ns)
    for cfg in configs:
        node_names = cfg.get("node_kind_names", {})
        tp = cfg["config"]["tp_degree"]
        for w in cfg["waves"]:
            cps = w.get("core_profile") or []
            if cps:
                stage_totals = {}
                for name, o in cps[0]["worker"]["ops"].items():
                    sop = OP_TO_SOP.get(name)
                    if sop is None:
                        continue
                    stage_totals[sop] = stage_totals.get(sop, 0.0) + float(
                        o.get("body", {}).get("mean_ns", 0.0))
                for sop, total in stage_totals.items():
                    stage_mean.setdefault(sop, []).append(total)
            for rank in range(tp):
                steps, _ = _decompose_rank(
                    w["trace"][rank]["records"], node_names, rank)
                for sop_name, c in _class_summary(steps).items():
                    if c.get("body_sum_ns"):
                        sop_body.setdefault(sop_name, []).append(c["body_sum_ns"])
                        sop_count.setdefault(sop_name, []).append(c["count"])
    out = {}
    for sop in sorted(set(sop_body) | set(stage_mean)):
        sb = _median(sop_body.get(sop, []))
        st = _median(stage_mean.get(sop, []))
        cnt = _median(sop_count.get(sop, []))
        out[sop] = {
            "sop_body_ns": sb,
            "stage_mean_sum_ns": st,
            "instances": cnt,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p120", nargs="+", type=Path, required=True)
    ap.add_argument("--p240", nargs="+", type=Path, required=True)
    args = ap.parse_args(argv)

    cfgs = {"p120": [json.loads(p.read_text()) for p in args.p120],
            "p240": [json.loads(p.read_text()) for p in args.p240]}
    fits = {k: [fit(c) for c in vs] for k, vs in cfgs.items()}
    ops = {k: _per_op_table(vs) for k, vs in cfgs.items()}
    handoff = {k: _intra_sop_handoff(vs) for k, vs in cfgs.items()}

    def med(label, key):
        return _median([f[key] for f in fits[label]])

    print("# critical-path accounting (median of per-process medians)\n")
    print("arm   wall_s      body_all_s  compute_s   pickup_s    gap_s       crit_s      acct%   n_bound")
    for label in ("p120", "p240"):
        print(f"{label}  {med(label,'wall_s'):.6f}   {med(label,'body_all_s'):.6f}  "
              f"{med(label,'compute_body_s'):.6f}  {med(label,'pickup_s'):.6f}  "
              f"{med(label,'gap_s'):.6f}  {med(label,'device_critical_s'):.6f}  "
              f"{med(label,'accounted_share')*100:5.1f}%  {med(label,'n_boundaries'):.0f}")

    print("\n# per-op table + difference (body ms / mean us / peak CTAs)\n")
    o120 = {r["name"]: r for r in ops["p120"]}
    o240 = {r["name"]: r for r in ops["p240"]}
    names = sorted(set(o120) | set(o240),
                   key=lambda n: -(o240.get(n, {}).get("body_total_ns", 0.0) -
                                   o120.get(n, {}).get("body_total_ns", 0.0)))
    print(f"{'op':30s} {'p120 jobs':>9s} {'p240 jobs':>9s} "
          f"{'p120 mean us':>12s} {'p240 mean us':>12s} "
          f"{'p120 peak':>9s} {'p240 peak':>9s} "
          f"{'p120 body ms':>12s} {'p240 body ms':>12s} {'delta ms':>9s}")
    for n in names:
        a = o120.get(n, {}); b = o240.get(n, {})
        da = a.get("body_total_ns", 0.0); db = b.get("body_total_ns", 0.0)
        print(f"{n:30s} {a.get('jobs',0):>9d} {b.get('jobs',0):>9d} "
              f"{a.get('mean_job_ns',0.0)/1e3:>12.2f} {b.get('mean_job_ns',0.0)/1e3:>12.2f} "
              f"{a.get('peak_ctas',0):>9d} {b.get('peak_ctas',0):>9d} "
              f"{da/1e6:>12.3f} {db/1e6:>12.3f} {(db-da)/1e6:>9.3f}")

    print("\n# intra-SOP handoff per request (SOP body - instances*stage-mean, ms)\n")
    h120 = handoff["p120"]; h240 = handoff["p240"]
    print(f"{'SOP':18s} {'p120 SOP body':>13s} {'p120 stages':>12s} {'p120 handoff':>12s} "
          f"{'p240 SOP body':>13s} {'p240 stages':>12s} {'p240 handoff':>12s}")
    for sop in sorted(set(h120) | set(h240)):
        a = h120.get(sop, {}); b = h240.get(sop, {})
        ah = (a.get("sop_body_ns", 0) - a.get("instances", 0) * a.get("stage_mean_sum_ns", 0)) / 1e6
        bh = (b.get("sop_body_ns", 0) - b.get("instances", 0) * b.get("stage_mean_sum_ns", 0)) / 1e6
        print(f"{sop:18s} {a.get('sop_body_ns',0)/1e6:>13.3f} "
              f"{a.get('instances',0)*a.get('stage_mean_sum_ns',0)/1e6:>12.3f} "
              f"{ah:>12.3f} "
              f"{b.get('sop_body_ns',0)/1e6:>13.3f} "
              f"{b.get('instances',0)*b.get('stage_mean_sum_ns',0)/1e6:>12.3f} "
              f"{bh:>12.3f}")


if __name__ == "__main__":
    main()