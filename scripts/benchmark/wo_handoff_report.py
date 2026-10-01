#!/usr/bin/env python3
"""W1 handoff report: turn wo_handoff_capture.py dumps into decomposition tables.

Input: one or more capture prefixes (<prefix>.npz + <prefix>.json).
Output: markdown on stdout (and --json summary).

Definitions (all %globaltimer ns, converted to us):
  per job      acq = after the successful next_job fetch_add; start/end = body start/end;
               retire = after RetireDynamicJob + fence + active_workers + heartbeat;
               pub = list-completing job, after its successor-publish loop.
  SOP instance = (ScoreBoard, issuer record with the latest t_inuse <= job acquire).
  list L of stage g >= 1 has exactly one publisher job P (list Lp of stage g-1):
    straggler  = last END(Lp) - median END(Lp)
    publish    = b(L) - last END(Lp)          b(L) = P's publish time
    discovery  = first acquire(L) - b(L)
    dispatch   = first START(L) - first acquire(L)
    ramp       = last START(L) - first START(L)
    gap        = first START(L) - last END(Lp)  (= publish + discovery + dispatch)
    handoff    = last START(L) - median END(Lp) (= sum of all five)
  stage-0 lists: b = issuer in_use store (SOP publish).
  per SOP: src -> graph -> in_use (issuer), in_use -> first stage-0 acquire (pickup),
    last body END -> completing retire -> CleanupTail end -> next SOP's src / in_use /
    first body START (the SOP boundary).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

NONE32 = 0xFFFFFFFF
STAGE_NAMES = {
    3: ("mlp", ["rmsnorm", "gate_up", "down"]),
    7: ("gdn", ["rmsnorm", "input_proj", "conv_silu", "scan_prep", "scan", "gate_norm",
                "out_proj"]),
    5: ("fa", ["rmsnorm", "qkv", "qk_norm_rope", "attn", "out_proj"]),
    1: ("final_norm", ["rmsnorm"]),
}


def q(a, p):
    a = np.asarray(a, dtype=np.float64)
    return float(np.percentile(a, p)) if a.size else float("nan")


def med(a):
    return q(a, 50)


def fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


class Capture:
    def __init__(self, prefix: Path):
        self.prefix = prefix
        self.meta = json.loads(Path(str(prefix) + ".json").read_text())
        d = np.load(str(prefix) + ".npz")
        J, I = d["jobs"], d["issues"]
        self.worker = d["worker"].astype(np.int64)
        self.k = int(self.meta["k"])
        self.tokens = int(self.meta["tokens"])
        acq = J["t_acq"].astype(np.int64)

        def ab(field):
            v = J[field].astype(np.int64)
            return np.where(v == NONE32, -1, acq + v)

        self.acq = acq
        self.start, self.end, self.ret = ab("d_start"), ab("d_end"), ab("d_retire")
        self.pub, self.cle = ab("d_pub"), ab("d_cleanup_end")
        self.marked, self.listdone = ab("d_marked"), ab("d_listdone")
        self.clear, self.total = ab("d_clear"), ab("d_total")
        self.idle = J["d_idle"].astype(np.int64)
        self.cyc_as = J["cyc_acq_start"].astype(np.int64)
        self.cyc_er = J["cyc_end_retire"].astype(np.int64)
        self.sb = J["sb"].astype(np.int64)
        self.group = J["group"].astype(np.int64)
        self.list = J["list"].astype(np.int64)
        self.jobidx = J["job"].astype(np.int64)
        self.pub_lo = J["pub_lo"].astype(np.int64)
        self.pub_n = J["pub_n"].astype(np.int64)
        self.n_empty = J["n_empty"].astype(np.int64)
        self.n_over = J["n_overshoot"].astype(np.int64)
        names = J.dtype.names
        self.names = names
        self.raw = J
        self.cyc_sweep = J["cyc_sweep"].astype(np.int64) if "cyc_sweep" in names else None
        self.cyc_sweep_fail = (J["cyc_sweep_fail"].astype(np.int64)
                               if "cyc_sweep_fail" in names else None)

        order = np.argsort(I["t_inuse"], kind="stable")
        self.I = I[order]
        n_iss = len(self.I)
        # instance of each job: latest issue on the same sb with t_inuse <= acq
        self.inst = np.full(len(acq), -1, dtype=np.int64)
        for sbv in np.unique(self.sb):
            idx = np.nonzero(self.I["sb"] == sbv)[0]
            tin = self.I["t_inuse"][idx].astype(np.int64)
            m = self.sb == sbv
            pos = np.searchsorted(tin, acq[m], side="right") - 1
            self.inst[m] = np.where(pos >= 0, idx[np.clip(pos, 0, None)], -1)
        self.dropped = int((self.inst < 0).sum())
        self.n_iss = n_iss
        # SOP kind per issue from its stage count
        self.kind = [STAGE_NAMES.get(int(n), (f"n{int(n)}", []))[0] for n in self.I["n_stages"]]
        self.build()

    # ------------------------------------------------------------------
    def build(self):
        keep = self.inst >= 0
        key = self.inst * 65536 + self.list
        key = np.where(keep, key, -1)
        order = np.lexsort((self.acq, key))
        order = order[key[order] >= 0]
        ks = key[order]
        cuts = np.nonzero(np.diff(ks))[0] + 1
        groups = np.split(order, cuts)
        self.lists = {}
        for g in groups:
            inst = int(self.inst[g[0]])
            L = int(self.list[g[0]])
            comp = g[self.pub[g] >= 0]
            rec = {
                "inst": inst, "list": L, "stage": int(self.group[g[0]]), "n": len(g),
                "first_acq": int(self.acq[g].min()), "last_acq": int(self.acq[g].max()),
                "first_start": int(self.start[g].min()), "last_start": int(self.start[g].max()),
                "first_end": int(self.end[g].min()), "last_end": int(self.end[g].max()),
                "med_end": float(np.median(self.end[g])),
                "mean_body": float((self.end[g] - self.start[g]).mean()),
                "last_ret": int(self.ret[g].max()),
                "complete_job": int(comp[0]) if len(comp) else -1,
                "jobs": g,
            }
            self.lists[(inst, L)] = rec
        # publisher map: successor list -> publishing job
        self.publisher = {}
        dup = 0
        for (inst, L), rec in self.lists.items():
            j = rec["complete_job"]
            if j < 0 or self.pub_n[j] == 0:
                continue
            for s in range(int(self.pub_lo[j]), int(self.pub_lo[j] + self.pub_n[j])):
                if (inst, s) in self.publisher:
                    dup += 1
                self.publisher[(inst, s)] = j
        self.dup_publishers = dup
        # instances
        self.inst_lists = defaultdict(list)
        for (inst, L), rec in self.lists.items():
            self.inst_lists[inst].append(rec)

    # ------------------------------------------------------------------
    def handoffs(self):
        rows = []
        missing = 0
        for (inst, L), rec in self.lists.items():
            if rec["stage"] == 0:
                continue
            j = self.publisher.get((inst, L))
            if j is None:
                missing += 1
                continue
            p = self.lists[(inst, int(self.list[j]))]
            b = int(self.pub[j])
            row = {
                "inst": inst, "kind": self.kind[inst], "stage": rec["stage"],
                "n_lists_stage": sum(1 for r in self.inst_lists[inst] if r["stage"] == rec["stage"]),
                "n_jobs": rec["n"], "n_jobs_prev": p["n"],
                "straggler": (p["last_end"] - p["med_end"]) / 1e3,
                "publish": (b - p["last_end"]) / 1e3,
                "pub_job_end_to_pub": (b - int(self.end[j])) / 1e3,
                "discovery": (rec["first_acq"] - b) / 1e3,
                "dispatch": (rec["first_start"] - rec["first_acq"]) / 1e3,
                "ramp": (rec["last_start"] - rec["first_start"]) / 1e3,
                "acq_spread": (rec["last_acq"] - rec["first_acq"]) / 1e3,
                "lastend_to_pubjob_end": (int(self.end[j]) - p["last_end"]) / 1e3,
                "gap": (rec["first_start"] - p["last_end"]) / 1e3,
            }
            row["handoff"] = (rec["last_start"] - p["med_end"]) / 1e3
            rows.append(row)
        self.missing_publisher = missing
        return rows

    def sops(self):
        """Per SOP instance + boundary to the next SOP of the same request."""
        rows = []
        by_req = defaultdict(list)
        for i in range(self.n_iss):
            by_req[int(self.I["request_id"][i])].append(i)
        nxt = {}
        for r, lst in by_req.items():
            lst.sort(key=lambda i: int(self.I["t_inuse"][i]))
            for a, b in zip(lst, lst[1:]):
                nxt[a] = b
        for i in range(self.n_iss):
            recs = self.inst_lists.get(i)
            if not recs:
                continue
            I = self.I[i]
            st0 = [r for r in recs if r["stage"] == 0]
            last_stage = max(r["stage"] for r in recs)
            stl = [r for r in recs if r["stage"] == last_stage]
            jobs = np.concatenate([r["jobs"] for r in recs])
            cj = jobs[self.cle[jobs] >= 0]
            row = {
                "inst": i, "kind": self.kind[i], "request": int(I["request_id"]),
                "n_jobs": int(len(jobs)), "n_jobs_issued": int(I["n_jobs"]),
                "issuer_src_to_graph": (int(I["t_graph"]) - int(I["t_src"])) / 1e3,
                "issuer_graph_to_inuse": (int(I["t_inuse"]) - int(I["t_graph"])) / 1e3,
                "pickup_acq": (min(r["first_acq"] for r in st0) - int(I["t_inuse"])) / 1e3,
                "pickup_start": (min(r["first_start"] for r in st0) - int(I["t_inuse"])) / 1e3,
                "first_start": min(r["first_start"] for r in st0),
                "last_end": max(r["last_end"] for r in stl),
                "last_ret": int(self.ret[jobs].max()),
                "span": (max(r["last_end"] for r in stl) - min(r["first_start"] for r in st0)) / 1e3,
            }
            row["tail_end_to_ret"] = (row["last_ret"] - row["last_end"]) / 1e3
            if len(cj):
                row["cleanup"] = (int(self.cle[cj[0]]) - int(self.ret[cj[0]])) / 1e3
                row["cleanup_end"] = int(self.cle[cj[0]])
            else:
                row["cleanup"] = float("nan")
                row["cleanup_end"] = None
            # stage bodies (mean job body per stage) for the cross-check
            row["sum_stage_mean_body"] = sum(
                np.mean([r["mean_body"] for r in recs if r["stage"] == s])
                for s in range(last_stage + 1)) / 1e3
            if i in nxt and row["cleanup_end"] is not None:
                n = self.I[nxt[i]]
                nrecs = self.inst_lists.get(nxt[i])
                row["cleanup_to_next_src"] = (int(n["t_src"]) - row["cleanup_end"]) / 1e3
                row["next_src_to_inuse"] = (int(n["t_inuse"]) - int(n["t_src"])) / 1e3
                if nrecs:
                    nfs = min(r["first_start"] for r in nrecs if r["stage"] == 0)
                    row["boundary"] = (nfs - row["last_end"]) / 1e3
                    row["next_pickup_start"] = (nfs - int(n["t_inuse"])) / 1e3
            rows.append(row)
        return rows

    def job_costs(self):
        keep = self.inst >= 0
        a2s = (self.start - self.acq)[keep] / 1e3
        e2r = (self.ret - self.end)[keep] / 1e3
        body = (self.end - self.start)[keep] / 1e3
        comp = keep & (self.pub >= 0)
        e2p = (self.pub - self.end)[comp] / 1e3
        p2r = (self.ret - self.pub)[comp] / 1e3
        noncomp = keep & (self.pub < 0)
        e2r_nc = (self.ret - self.end)[noncomp] / 1e3
        # SM clock from the same interval measured both ways (sums: unbiased by timer step)
        ns = (self.start - self.acq)[keep].sum()
        ghz = self.cyc_as[keep].sum() / ns if ns else float("nan")
        def seg(a, b, m):
            return (b - a)[m] / 1e3
        split = {
            "end→MarkJobFinished done (status store + n_jobs_finished.fetch_add)":
                seg(self.end, self.marked, keep),
            "→ list jobs_finished.fetch_add done": seg(self.marked, self.listdone, keep),
            "  [completing] → DynamicFrontierClearList done": seg(self.listdone, self.clear, comp),
            "  [completing] → successor deps.fetch_sub + publish done": seg(self.clear, self.pub, comp),
            "  [completing] → jobs_finished_total.fetch_add done": seg(self.pub, self.total, comp),
            "  [non-completing] → jobs_finished_total.fetch_add done":
                seg(self.listdone, self.total, noncomp),
            "→ retire end (__threadfence, active_workers, heartbeat.fetch_add)":
                seg(self.total, self.ret, keep),
        }
        return {
            "split": split,
            "acq_to_start": a2s, "end_to_retire": e2r, "body": body,
            "end_to_pub_completing": e2p, "pub_to_retire_completing": p2r,
            "end_to_retire_noncompleting": e2r_nc,
            "acq_to_start_cyc_us": self.cyc_as[keep] / ghz / 1e3,
            "end_to_retire_cyc_us": self.cyc_er[keep] / ghz / 1e3,
            "sm_ghz": ghz,
            "idle": self.idle[keep] / 1e3, "n_empty": self.n_empty[keep],
            "n_over": self.n_over[keep],
        }

    def timer_resolution(self):
        t = np.sort(np.unique(self.acq))
        d = np.diff(t)
        d = d[d > 0]
        return {"min_step_ns": int(d.min()) if d.size else None,
                "frac_mod32": float(np.mean(self.acq % 32 == 0)),
                "frac_mod1000": float(np.mean(self.acq % 1000 == 0)),
                "frac_mod1024": float(np.mean(self.acq % 1024 == 0))}

    def idle_vs_available(self):
        """Classify each worker idle window [acq - d_idle, acq] by whether some list had
        an unacquired job at the time (available = [b(L), last acquire(L)])."""
        avail = []  # (t0, t1, inst)
        for (inst, L), rec in self.lists.items():
            if rec["stage"] == 0:
                b = int(self.I["t_inuse"][inst])
            else:
                j = self.publisher.get((inst, L))
                if j is None:
                    continue
                b = int(self.pub[j])
            if rec["last_acq"] > b:
                avail.append((b, rec["last_acq"], inst))
        avail.sort()
        A = np.array([a[0] for a in avail], dtype=np.int64)
        B = np.array([a[1] for a in avail], dtype=np.int64)
        INST = np.array([a[2] for a in avail], dtype=np.int64)
        keep = np.nonzero(self.inst >= 0)[0]
        tot = same = other = anyw = 0.0
        # idle window of each job record (its own worker), excluding the first record
        # per worker (its d_idle runs back to the previous window)
        first = {}
        for j in keep[np.argsort(self.acq[keep])]:
            w = int(self.worker[j])
            if w not in first:
                first[w] = j
                continue
            t1 = int(self.acq[j])
            t0 = t1 - int(self.idle[j])
            if t1 <= t0:
                continue
            tot += t1 - t0
            # overlap of [t0,t1] with available windows, split by instance == next job's
            m = (A < t1) & (B > t0)
            if not m.any():
                continue
            lo = np.maximum(A[m], t0)
            hi = np.minimum(B[m], t1)
            ins = INST[m]
            own = int(self.inst[j])
            anyw += union_len(lo, hi)
            if (ins == own).any():
                same += union_len(lo[ins == own], hi[ins == own])
            if (ins != own).any():
                other += union_len(lo[ins != own], hi[ins != own])
        return {"idle_worker_ms": tot / 1e6, "any_avail_ms": anyw / 1e6,
                "same_inst_avail_ms": same / 1e6, "other_inst_avail_ms": other / 1e6}


def account(c, n_req):
    """Worker-time accounting inside the device-busy window (union over requests of
    [first SOP source claim, last CleanupTail end]), summed over workers, ms·worker/request."""
    by_req = defaultdict(list)
    for i in range(c.n_iss):
        by_req[int(c.I["request_id"][i])].append(i)
    iv = []
    for r, lst in by_req.items():
        t0 = min(int(c.I["t_src"][i]) for i in lst)
        ends = [int(c.cle[j]) for i in lst for rec in c.inst_lists.get(i, [])
                for j in rec["jobs"] if c.cle[j] >= 0]
        if ends:
            iv.append((t0, max(ends)))
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    W0 = np.array([m[0] for m in merged], dtype=np.int64)
    W1 = np.array([m[1] for m in merged], dtype=np.int64)
    window_ms = float((W1 - W0).sum()) / 1e6

    def clip_len(t0, t1):
        lo = np.maximum(t0[:, None], W0[None, :])
        hi = np.minimum(t1[:, None], W1[None, :])
        return np.clip(hi - lo, 0, None).sum(axis=1)

    keep = np.nonzero(c.inst >= 0)[0]
    body = clip_len(c.start[keep], c.end[keep]).sum()
    a2s = clip_len(c.acq[keep], c.start[keep]).sum()
    e2r = clip_len(c.end[keep], c.ret[keep]).sum()
    # post-retire (record write, CleanupTail on the completing CTA) and idle: per worker,
    # iteration end k = acq(k+1) - idle(k+1)
    post = idle = 0.0
    idle_t0, idle_t1 = [], []
    for w in np.unique(c.worker[keep]):
        js = keep[c.worker[keep] == w]
        js = js[np.argsort(c.acq[js])]
        it_end = c.acq[js[1:]] - c.idle[js[1:]]
        post += clip_len(c.ret[js[:-1]], it_end).sum()
        idle_t0.append(it_end)
        idle_t1.append(c.acq[js[1:]])
    t0 = np.concatenate(idle_t0); t1 = np.concatenate(idle_t1)
    idle = clip_len(t0, t1).sum()
    total = window_ms * c.meta["marks_layout"][1] * 1e6 / 1e6  # ms·worker
    n_w = c.meta["marks_layout"][1]
    rows = {"window_ms_per_req": window_ms / n_req,
            "worker_time_ms_per_req": window_ms * n_w / n_req,
            "body": body / 1e6 / n_req, "acq_to_start": a2s / 1e6 / n_req,
            "end_to_retire": e2r / 1e6 / n_req, "post_retire_cleanup": post / 1e6 / n_req,
            "idle": idle / 1e6 / n_req}
    rows["accounted"] = sum(rows[k] for k in ("body", "acq_to_start", "end_to_retire",
                                               "post_retire_cleanup", "idle"))
    return rows


def union_len(lo, hi):
    o = np.argsort(lo)
    lo, hi = lo[o], hi[o]
    tot = 0
    cur_lo, cur_hi = lo[0], hi[0]
    for a, b in zip(lo[1:], hi[1:]):
        if a > cur_hi:
            tot += cur_hi - cur_lo
            cur_lo, cur_hi = a, b
        else:
            cur_hi = max(cur_hi, b)
    tot += cur_hi - cur_lo
    return float(tot)


def handoff_table(rows, title, n_req):
    comps = ["straggler", "publish", "discovery", "dispatch", "ramp"]
    out = [f"#### {title}", "",
           "| SOP | stage (s→s+1) | lists | n | jobs s / s+1 | straggler | publish | discovery | "
           "dispatch | ramp | **gap** | **handoff** | Σ med / med handoff | ramp: acquire spread | "
           "publish: publisher end→pub |",
           "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["stage"])].append(r)
    order = {"gdn": 0, "mlp": 1, "fa": 2, "final_norm": 3}
    for (kind, st) in sorted(groups, key=lambda k: (order.get(k[0], 9), k[1])):
        g = groups[(kind, st)]
        names = dict((v[0], v[1]) for v in STAGE_NAMES.values()).get(kind, [])
        lab = (f"{names[st-1]}→{names[st]}" if st < len(names) else str(st))
        meds = {c: med([r[c] for r in g]) for c in comps}
        mh = med([r["handoff"] for r in g])
        out.append(
            f"| {kind} | {st-1}→{st} {lab} | {med([r['n_lists_stage'] for r in g]):.0f} | {len(g)} | "
            f"{med([r['n_jobs_prev'] for r in g]):.0f} / {med([r['n_jobs'] for r in g]):.0f} | "
            + " | ".join(f"{fmt(meds[c])} ({fmt(q([r[c] for r in g], 90))})" for c in comps)
            + f" | {fmt(med([r['gap'] for r in g]))} | {fmt(mh)} | "
            f"{fmt(100*sum(meds.values())/mh if mh else float('nan'),0)}% | "
            f"{fmt(med([r['acq_spread'] for r in g]))} | {fmt(med([r['pub_job_end_to_pub'] for r in g]))} |")
    # totals per request
    tot = {c: sum(r[c] for r in rows) / n_req / 1e3 for c in comps + ["gap", "handoff"]}
    nh = len(rows) / n_req
    out += ["", f"Per request ({nh:.0f} list handoffs/request; means of sums, ms): "
            + ", ".join(f"{c} {tot[c]:.2f}" for c in comps)
            + f"; Σ = {sum(tot[c] for c in comps):.2f} = handoff {tot['handoff']:.2f}; "
            f"gap (publish+discovery+dispatch) {tot['gap']:.2f}.",
            f"Per handoff mean (µs): " + ", ".join(
                f"{c} {np.mean([r[c] for r in rows]):.2f}" for c in comps + ["gap", "handoff"]),
            ""]
    return out, tot, nh


def report(prefixes, out_json=None):
    lines = []
    summary = {}
    for prefix in prefixes:
        c = Capture(Path(prefix))
        meta = c.meta
        n_req = meta["requests"] * c.k
        tag = Path(prefix).name
        lines += [f"### {tag}: K={c.k} T={c.tokens}, {n_req} captured requests "
                  f"({meta['n_jobs']} job records, {meta['n_issues']} SOPs)", ""]
        tr = c.timer_resolution()
        lines.append(f"- capture: commit `{meta['commit'][:7]}`, CUDA_VISIBLE_DEVICES="
                     f"{meta.get('cuda_visible_devices')}, loadavg {meta['loadavg']}, "
                     f"host wall ms {[round(h['wall_s']*1e3,2) for h in meta['host'] if h['phase']=='capture']}, "
                     f"all_bit_identical={meta['all_bit_identical']}")
        lines.append(f"- integrity: jobs outside any SOP window {c.dropped}; lists without a "
                     f"recorded publisher {getattr(c, 'missing_publisher', '?')}; duplicate "
                     f"publishers {c.dup_publishers}; %globaltimer min step {tr['min_step_ns']} ns, "
                     f"frac(t%32==0) {tr['frac_mod32']:.3f}, frac(t%1000==0) {tr['frac_mod1000']:.3f}")
        hrows = c.handoffs()
        lines[-1] = lines[-1].replace("recorded publisher ?", f"recorded publisher {c.missing_publisher}")
        jc = c.job_costs()
        lines += ["",
                  "#### Per-job fixed cost (production build + marks)", "",
                  "| per job (µs) | median | p90 | mean | per request (ms) |", "|---|---:|---:|---:|---:|"]
        jobs_per_req = len(jc["acq_to_start"]) / n_req
        for name, key in [("acquire → body start (globaltimer)", "acq_to_start"),
                          ("acquire → body start (clock64)", "acq_to_start_cyc_us"),
                          ("body end → retire end (globaltimer)", "end_to_retire"),
                          ("body end → retire end (clock64)", "end_to_retire_cyc_us"),
                          ("  non-completing job end → retire", "end_to_retire_noncompleting"),
                          ("  list-completing job end → successor publish", "end_to_pub_completing"),
                          ("  list-completing job publish → retire end", "pub_to_retire_completing"),
                          ("body (start → end)", "body"),
                          ("worker idle before acquire (prev iteration end → acquire)", "idle")]:
            a = jc[key]
            per_req = a.sum() / n_req / 1e3 if key in ("acq_to_start", "end_to_retire", "body",
                                                       "idle") else float("nan")
            lines.append(f"| {name} | {fmt(med(a))} | {fmt(q(a,90))} | {fmt(float(np.mean(a)))} | "
                         f"{fmt(per_req)} |")
        lines += ["", "Retire path split (µs, median (p90) / mean):", "",
                  "| segment | median | p90 | mean | n |", "|---|---:|---:|---:|---:|"]
        for name, a in jc["split"].items():
            lines.append(f"| {name} | {fmt(med(a))} | {fmt(q(a,90))} | {fmt(float(np.mean(a)) if a.size else float('nan'))} | {a.size} |")
        nsw = jc["n_empty"] + jc["n_over"] + 1
        longw = jc["n_empty"] >= 8
        per_rec = jc["idle"][longw] / nsw[longw]
        sweep = {"median_us": med(per_rec), "p90_us": q(per_rec, 90),
                 "pooled_us": float(jc["idle"][longw].sum() / nsw[longw].sum()) if longw.any() else float("nan"),
                 "n_records": int(longw.sum())}
        lines += ["", f"Idle-loop sweep period (records with ≥ 8 empty sweeps: idle / (sweeps+1)): "
                  f"median {sweep['median_us']:.2f} µs, p90 {sweep['p90_us']:.2f} µs, pooled "
                  f"{sweep['pooled_us']:.2f} µs over {sweep['n_records']} records."]
        lines += ["", f"jobs/request {jobs_per_req:.0f}; SM clock from clock64/globaltimer "
                  f"{jc['sm_ghz']:.3f} GHz; empty sweeps before a job: median "
                  f"{med(jc['n_empty']):.0f}, p90 {q(jc['n_empty'],90):.0f}; stale-bit "
                  f"(overshoot) sweeps per job mean {np.mean(jc['n_over']):.3f}", ""]
        hl, htot, nh = handoff_table(hrows, "Intra-SOP list handoffs: median (p90) µs", n_req)
        lines += hl
        srows = c.sops()
        lines += ["#### Per SOP (median (p90) µs)", "",
                  "| SOP | n | issuer src→graph | graph→in_use | in_use→first acquire | "
                  "in_use→first start | last END→last retire | CleanupTail | cleanup end→next src | "
                  "next src→in_use | next in_use→first start | **boundary** (last END→next first START) | "
                  "span | span − Σ stage mean body |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        by = defaultdict(list)
        for r in srows:
            by[r["kind"]].append(r)

        def mp(g, k):
            v = [r[k] for r in g if k in r and r[k] is not None and not np.isnan(r[k])]
            return f"{fmt(med(v))} ({fmt(q(v,90))})" if v else "—"
        for kind in ["gdn", "mlp", "fa", "final_norm"]:
            g = by.get(kind, [])
            if not g:
                continue
            lines.append(
                f"| {kind} | {len(g)} | {mp(g,'issuer_src_to_graph')} | {mp(g,'issuer_graph_to_inuse')} | "
                f"{mp(g,'pickup_acq')} | {mp(g,'pickup_start')} | {mp(g,'tail_end_to_ret')} | "
                f"{mp(g,'cleanup')} | {mp(g,'cleanup_to_next_src')} | {mp(g,'next_src_to_inuse')} | "
                f"{mp(g,'next_pickup_start')} | {mp(g,'boundary')} | {mp(g,'span')} | "
                f"{fmt(med([r['span']-r['sum_stage_mean_body'] for r in g]))} |")
        bsum = sum(r.get("boundary", 0.0) for r in srows) / n_req / 1e3
        spans = sum(r["span"] for r in srows) / n_req / 1e3
        nonbody = sum(r["span"] - r["sum_stage_mean_body"] for r in srows) / n_req / 1e3
        lines += ["", f"Per request: Σ SOP spans {spans:.2f} ms, Σ boundaries {bsum:.2f} ms; "
                  f"Σ (span − Σ stage mean body) = {nonbody:.2f} ms vs Σ list handoffs "
                  f"{htot['handoff']:.2f} ms (cross-check)", ""]
        acc = account(c, n_req)
        tw = acc["worker_time_ms_per_req"]
        lines += ["#### Worker-time accounting inside the device-busy window (ms·worker per request)", "",
                  f"Busy window {acc['window_ms_per_req']:.2f} ms/request × {c.meta['marks_layout'][1]} workers "
                  f"= {tw:.1f} ms·worker/request.", "",
                  "| bucket | ms·worker / request | share |", "|---|---:|---:|"]
        for k, lab in [("body", "body (start → end)"), ("acq_to_start", "acquire → body start"),
                       ("end_to_retire", "body end → retire end"),
                       ("post_retire_cleanup", "retire end → next sweep (record write; CleanupTail on the completing CTA)"),
                       ("idle", "idle (sweeping, no job taken)"), ("accounted", "**accounted**")]:
            lines.append(f"| {lab} | {acc[k]:.1f} | {100*acc[k]/tw:.1f}% |")
        lines.append("")
        # one successful sweep (no empty / stale sweep before the job)
        one = (jc["n_empty"] == 0) & (jc["n_over"] == 0)
        lines += [f"Idle before a job found on the FIRST sweep (no empty/stale sweep): n {int(one.sum())}, "
                  f"median {med(jc['idle'][one]):.2f} µs, p90 {q(jc['idle'][one],90):.2f} µs.", ""]
        if c.cyc_sweep is not None:
            keep = c.inst >= 0
            sw = c.cyc_sweep[keep] / jc["sm_ghz"] / 1e3
            sf = c.cyc_sweep_fail[keep] / jc["sm_ghz"] / 1e3
            ok = sw - sf
            lines += ["Successful sweep (clock64, µs): | total | in probes of boards that gave no job | "
                      "in the probe that gave the job (+loop) |", "|---|---:|---:|---:|",
                      f"| median | {med(sw):.2f} | {med(sf):.2f} | {med(ok):.2f} |",
                      f"| p90 | {q(sw,90):.2f} | {q(sf,90):.2f} | {q(ok,90):.2f} |",
                      f"| mean | {np.mean(sw):.2f} | {np.mean(sf):.2f} | {np.mean(ok):.2f} |",
                      f"| share of jobs with a failed board probe in the successful sweep | "
                      f"{100*np.mean(sf > 0.05):.1f}% | | |", ""]
        if "cyc_top_inuse" in c.names:
            keep = c.inst >= 0
            g = jc["sm_ghz"] * 1e3
            parts = []
            if "cyc_top_ptr0" in c.names:
                parts.append(("loop top → first board pointer loaded (waits on the W_FETCHING_JOB "
                              "release-store fence)", "cyc_top_ptr0"))
            parts += [("loop top → in_use == 1 seen (status release store, sb ptr, in_use acquire load)",
                      "cyc_top_inuse"),
                     ("→ DynamicFrontierPop returned", "cyc_inuse_pop"),
                     ("→ next_job.fetch_add returned", "cyc_pop_fadd"),
                     ("→ DeriveDynamicJob done (acquire stamp)", "cyc_fadd_acq")]
            lines += ["Successful sweep, probe that gave the job (clock64, µs):", "",
                      "| segment | median | p90 | mean |", "|---|---:|---:|---:|"]
            for lab, f in parts:
                a = c.raw[f][keep].astype(np.int64) / g
                lines.append(f"| {lab} | {med(a):.2f} | {q(a,90):.2f} | {np.mean(a):.2f} |")
            lines.append("")
        iv = c.idle_vs_available()
        lines += ["#### Worker idle vs available work", "",
                  f"Idle worker time (sum over workers of prev-iteration-end → acquire) "
                  f"{iv['idle_worker_ms']/n_req:.2f} ms·worker per request; of it, a list with "
                  f"unacquired jobs existed for {iv['any_avail_ms']/n_req:.2f} ms·worker "
                  f"(same SOP as the worker's next job {iv['same_inst_avail_ms']/n_req:.2f}, "
                  f"another SOP instance {iv['other_inst_avail_ms']/n_req:.2f}).", ""]
        if c.k > 1:
            lines += k_overlap(c, hrows)
        summary[tag] = {"handoff_per_req_ms": htot, "handoffs_per_req": nh,
                        "boundary_per_req_ms": bsum, "span_per_req_ms": spans,
                        "nonbody_per_req_ms": nonbody, "idle": iv,
                        "job_median_us": {k: med(jc[k]) for k in
                                          ("acq_to_start", "end_to_retire", "body",
                                           "acq_to_start_cyc_us", "end_to_retire_cyc_us")},
                        "jobs_per_req": jobs_per_req, "timer": tr, "sweep": sweep,
                        "account": acc,
                        "retire_split_median_us": {k: med(v) for k, v in jc["split"].items()}}
    print("\n".join(lines))
    if out_json:
        Path(out_json).write_text(json.dumps(summary, indent=2, default=float) + "\n")


def k_overlap(c, hrows):
    """K>1: per intra-SOP handoff, did another SOP instance have unacquired jobs during the
    gap [last END(Lp), first START(L)]?"""
    avail = []
    for (inst, L), rec in c.lists.items():
        if rec["stage"] == 0:
            b = int(c.I["t_inuse"][inst])
        else:
            j = c.publisher.get((inst, L))
            if j is None:
                continue
            b = int(c.pub[j])
        if rec["last_acq"] > b:
            avail.append((b, rec["last_acq"], inst))
    A = np.array([a[0] for a in avail]); B = np.array([a[1] for a in avail])
    INST = np.array([a[2] for a in avail])
    n = hit = 0
    cover = []
    for (inst, L), rec in c.lists.items():
        if rec["stage"] == 0:
            continue
        j = c.publisher.get((inst, L))
        if j is None:
            continue
        p = c.lists[(inst, int(c.list[j]))]
        t0, t1 = p["last_end"], rec["first_start"]
        if t1 <= t0:
            continue
        n += 1
        m = (A < t1) & (B > t0) & (INST != inst)
        if m.any():
            hit += 1
            cover.append(union_len(np.maximum(A[m], t0), np.minimum(B[m], t1)) / (t1 - t0))
        else:
            cover.append(0.0)
    return ["#### K>1: other requests' work during a handoff gap", "",
            f"{hit} of {n} intra-SOP handoff gaps ({100*hit/max(n,1):.1f}%) had another SOP "
            f"instance with unacquired jobs at some point inside the gap; median fraction of the gap "
            f"covered {med(cover):.2f}, mean {np.mean(cover) if cover else float('nan'):.2f}.", ""]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefixes", nargs="+")
    p.add_argument("--json")
    a = p.parse_args()
    report(a.prefixes, a.json)


if __name__ == "__main__":
    main()
