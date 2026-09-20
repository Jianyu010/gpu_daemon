#!/usr/bin/env python3
"""Report an interleaved profile capture (scripts/benchmark/profint.sh).

The point of this report is the WALL-NORMALISED per-op column. `body_ns` in the core
profile is wall time spent inside the body on a shared machine, so when a run happens to
be 14% faster overall, EVERY op reports ~14% less body time -- including ops the change
never touched. Reading that as a per-op win is what made issue #139 item 1 look like a
-14% improvement when its true effect was 0%.

So for each op this prints:

    ratio      = arm body ms/job  /  base body ms/job
    vs wall    = ratio / (arm wall / base wall)

`vs wall` is the causal number. An op that the change actually made cheaper sits well
below 1.00 there. An op that merely rode a faster run sits at ~1.00 no matter how good
its raw `ratio` looks. Untouched ops are the built-in control group -- if they move too,
the run moved, not the kernel.

usage: profint_report.py <profint-root> <tokens-label> [base-tag]
"""
import glob
import json
import os
import statistics
import sys


def median(xs):
    return statistics.median(xs) if xs else float("nan")


def load(root, tag, tok):
    out = []
    for f in sorted(glob.glob(f"{root}/{tag}/tokens-{tok}/round-*/*.json")):
        try:
            out.append(json.load(open(f)))
        except (ValueError, OSError):
            pass
    return out


def body_total(rec):
    return sum(o["body"]["total_ns"] for o in rec["worker"]["ops"].values()) / 1e9


def main():
    root, tok = sys.argv[1], sys.argv[2]
    base_tag = sys.argv[3] if len(sys.argv) > 3 else "base"
    tags = sorted(t for t in os.listdir(root) if os.path.isdir(os.path.join(root, t)))
    runs = {t: load(root, t, tok) for t in tags}
    runs = {t: r for t, r in runs.items() if r}
    if base_tag not in runs:
        print(f"no runs for base tag {base_tag!r}; have {sorted(runs)}")
        return 1

    print(f"tokens={tok}  arms={list(runs)}\n")
    print(f"{'arm':10s} {'n':>2s} {'wall med':>9s} {'spread':>7s} "
          f"{'bodyCTA-s':>10s} {'usefulCTA':>9s} {'idle CTA-s':>10s}  correct")
    walls = {}
    for t, r in runs.items():
        w = [x["wall_seconds"] for x in r]
        walls[t] = median(w)
        idle = median([sum(x["worker"]["states"][s]["total_ns"]
                           for s in ("ready_queues_empty_waitlist_empty",
                                     "ready_queues_empty_waitlist_nonempty"))
                       for x in r]) / 1e9
        ok = all(x["correctness"]["ok"] for x in r)
        rr = sorted({round(x["correctness"]["rel_rms"], 9) for x in r})
        print(f"{t:10s} {len(r):2d} {walls[t]:9.4f} "
              f"{100*(max(w)-min(w))/median(w):6.1f}% "
              f"{median([body_total(x) for x in r]):10.2f} "
              f"{median([x['worker']['useful_cta_concurrency'] for x in r]):9.3f} "
              f"{idle:10.2f}  {ok} {rr}")

    # Promoter wake latency: the term the doorbell targets. Reported next to the
    # contention counters, because a doorbell that bought latency by creating
    # contention would be a bad trade and these are the numbers that show it.
    print(f"\n{'arm':10s} {'ready->promo mean':>18s} {'max':>10s} {'events':>8s} "
          f"{'idle%':>6s} {'cas_fail':>9s} {'q_fail':>7s}")
    for t, r in runs.items():
        rp = [x["sbw"]["readiness_to_promotion"] for x in r]
        span = median([x["capture_span_ns"] for x in r])
        idle = median([x["sbw"]["all_workers_idle_ns"] for x in r])
        print(f"{t:10s} {median([v['mean_ns'] for v in rp])/1e6:15.3f} ms "
              f"{median([v['max_ns'] for v in rp])/1e6:7.3f} ms "
              f"{int(median([v['count'] for v in rp])):8d} "
              f"{100*idle/span:5.1f}% "
              f"{int(median([x['sbw']['promotion_cas_failures'] for x in r])):9d} "
              f"{int(median([x['sbw']['promotion_queue_failures'] for x in r])):7d}")

    base = runs[base_tag]
    ops = sorted(base[0]["worker"]["ops"])
    for t, r in runs.items():
        if t == base_tag:
            continue
        wr = walls[t] / walls[base_tag]
        print(f"\n== {t} vs {base_tag}   wall ratio = {wr:.3f} "
              f"(an op below 1.00 in 'vs wall' actually got cheaper)")
        print(f"   {'op':28s} {'base ms/job':>11s} {'arm ms/job':>11s} "
              f"{'ratio':>7s} {'vs wall':>8s} {'base CTA-s':>10s}")
        rows = []
        for op in ops:
            try:
                mb = median([x["worker"]["ops"][op]["body"]["mean_ns"] for x in base]) / 1e6
                ma = median([x["worker"]["ops"][op]["body"]["mean_ns"] for x in r]) / 1e6
                cb = median([x["worker"]["ops"][op]["body"]["total_ns"] for x in base]) / 1e9
            except KeyError:
                continue
            if mb < 0.05:      # sub-50us ops: timer noise dominates, not a signal
                continue
            rows.append((op, mb, ma, ma / mb, (ma / mb) / wr, cb))
        for op, mb, ma, ratio, vw, cb in sorted(rows, key=lambda z: -z[5]):
            mark = "  <-- moved" if vw < 0.93 else ("  <-- WORSE" if vw > 1.07 else "")
            print(f"   {op:28s} {mb:11.4f} {ma:11.4f} {ratio:7.3f} {vw:8.3f} {cb:10.2f}{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
