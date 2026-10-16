#!/usr/bin/env python3
"""nsys sqlite reduction for the HF baselines - numbers only, no images.

The TAPID harnesses read per-worker busy% straight off the device trace ring.
A framework baseline has no such instrumentation - its finest native grain is
the kernel timeline, which nsys records. This script turns
`nsys export --type sqlite` output into the comparable metrics:

  * union busy%   - fraction of the span with ANY kernel resident (the
                    analog of the TAPID busy%);
  * kernel time   - summed kernel duration (and sum/span; the gap to
                    union busy% is concurrency, the gap to 100% is
                    launch-bound idle);
  * per-op table  - printed to stdout for diagnosis (never the headline).

Usage (one cell, whole timed region):

  nsys profile -o hf_in4_c1 --trace=cuda,nvtx python3 hf_baseline_bench.py ...
  nsys export --type sqlite --force-overwrite=true hf_in4_c1.nsys-rep
  python3 scripts/benchmark/nsys_busy.py hf_in4_c1.sqlite \
      --nvtx hf_cell --nvtx-all --out-prefix hf_in4_c1.nsys

`hf_baseline_bench.py` writes the wall-time means (prefill / decode /
total); `hf_sweep_summary.py` merges that JSON with this one into the
per-method table. No PNG is produced: the Gantt was dropped - the
numbers are the deliverable.

Window selection: whole trace by default; --nvtx TEXT restricts to the
NVTX range with that text, --nvtx-all widens to ALL matching ranges
(first start .. last end), and --start-ns/--end-ns clip to absolute nsys
nanoseconds.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
import sys
from pathlib import Path


def _open(db_path):
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _kernel_table(conn):
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    for name in ("CUPTI_ACTIVITY_KIND_KERNEL",
                 "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL"):
        if name in tables:
            return name
    raise SystemExit("no kernel table in the sqlite export - did you profile "
                     "with --trace=cuda? tables: " + ", ".join(sorted(tables)))


def _load_kernels(conn, table, window):
    """[(start_ns, end_ns, device, stream, name)] within the window."""
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    name_col = "demangledName" if "demangledName" in cols else "shortName"
    id_map = {}
    if "StringIds" in {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}:
        id_map = {i: v for i, v in conn.execute("SELECT id, value FROM StringIds")}
    where, params = "", []
    if window:
        where = "WHERE start >= ? AND end <= ?"
        params = [window[0], window[1]]
    query = (f"SELECT start, end, deviceId, streamId, {name_col} "
             f"FROM {table} {where} ORDER BY start")
    rows = []
    for start, end, dev, stream, name_id in conn.execute(query, params):
        name = id_map.get(name_id) or f"id:{name_id}"
        rows.append((int(start), int(end), int(dev), int(stream), str(name)))
    if not rows:
        raise SystemExit("no kernels in the selected window")
    return rows


def _nvtx_events(conn, text):
    """Sorted [(start, end)] of every finished NVTX range matching text."""
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "NVTX_EVENTS" not in tables:
        raise SystemExit("--nvtx given but the export has no NVTX_EVENTS "
                         "(profile with --trace=nvtx)")
    # nsys version-dependent layout: older exports map NVTX text through
    # StringIds (e.text is an integer id), newer ones inline the string.
    # COALESCE covers both; skip the join entirely when the table is absent.
    join = ("LEFT JOIN StringIds s ON e.text = s.id"
            if "StringIds" in tables else "")
    text_expr = "COALESCE(s.value, e.text)" if join else "e.text"
    named = conn.execute(
        f"SELECT e.start, e.end, {text_expr} "
        f"FROM NVTX_EVENTS e {join} "
        f"WHERE e.end IS NOT NULL AND e.end > e.start")
    hits = sorted((int(s), int(e)) for s, e, t in named if text in (t or ""))
    if not hits:
        raise SystemExit(f"no NVTX range matching {text!r}")
    return hits


def _nvtx_window(conn, text, want_all=False):
    hits = _nvtx_events(conn, text)
    if want_all:
        merged = _merge_intervals(hits)
        if len(merged) > 1:
            print(f"NOTE: {len(hits)} NVTX ranges match {text!r} in "
                  f"{len(merged)} clusters; windowing first..last "
                  f"(inter-range gaps included)")
        return merged[0][0], merged[-1][1]
    if len(hits) > 1:
        print(f"NOTE: {len(hits)} NVTX ranges match {text!r}; "
              f"using the longest")
    return max(hits, key=lambda h: h[1] - h[0])


def _union_busy(intervals, span):
    """Merged-union length of (start, end) pairs over the span, ns."""
    total = 0
    last_end = None
    for start, end in sorted(intervals):
        start = max(start, last_end) if last_end is not None else start
        if end <= start:
            continue
        total += end - start
        last_end = end
    return total / span if span else float("nan")


def _shorten(name, limit=48):
    name = name.split("<", 1)[0].rsplit(" ", 1)[-1]
    return name if len(name) <= limit else "..." + name[-(limit - 3):]


def _merge_intervals(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def analyze_phases(db_path, out_prefix, args):
    """Per-window numbers for one cell: whole / prefill / decode.

    Every number is a MEAN over the timed reps. whole = prefill +
    decode combined (sequential phases: spans, kernel sums and busy
    unions add, so the summary reconciles by construction); the raw
    --cell-nvtx window (which also covers inter-rep gaps) is printed
    as a sanity line only.
    prefill / decode = the timed reps' ranges only (with --warmup N,
             the first N ranges are treated as warmup and skipped;
             under --capture-range=cudaProfilerApi they never reach
             the report at all, so the default is 0), each rep
             reduced separately, then averaged.
    """
    conn = _open(db_path)
    table = _kernel_table(conn)

    def stats(window):
        rows = _load_kernels(conn, table, window)
        span = max(r[1] for r in rows) - min(r[0] for r in rows)
        return {"kernel_ms": sum(r[1] - r[0] for r in rows) / 1e6,
                "busy_pct": _union_busy([(r[0], r[1]) for r in rows],
                                        span) * 100,
                "n_kernels": len(rows), "span_ms": span / 1e6}

    def mean_over(reps):
        # span_ms is the busy% denominator, meaned alongside so the
        # summary can show phase times and busy% from the same run
        return {k: statistics.fmean(r[k] for r in reps)
                for k in ("kernel_ms", "busy_pct", "span_ms")}

    pre = _nvtx_events(conn, args.nvtx)
    dec = _nvtx_events(conn, args.nvtx2)
    k1 = args.warmup + args.repeats
    if len(pre) < k1 or len(dec) < k1:
        raise SystemExit(
            f"need {k1} {args.nvtx!r} and {args.nvtx2!r} ranges "
            f"(warmup {args.warmup} + repeats {args.repeats}); found "
            f"{len(pre)} / {len(dec)}")
    per_pre = [stats(pre[k]) for k in range(args.warmup, k1)]
    per_dec = [stats(dec[k]) for k in range(args.warmup, k1)]
    m_pre, m_dec = mean_over(per_pre), mean_over(per_dec)
    # whole = the two phases combined. They run sequentially and never
    # overlap, so spans, kernel sums and busy unions all simply add -
    # total == prefill + decode and kernel == pre + dec hold BY
    # CONSTRUCTION, and every column is a mean over the same timed
    # reps. (The raw hf_cell window would also include inter-rep gaps,
    # which is a different metric; printed below as a sanity line.)
    whole = {"span_ms": m_pre["span_ms"] + m_dec["span_ms"],
             "kernel_ms": m_pre["kernel_ms"] + m_dec["kernel_ms"],
             "reps": args.repeats}
    # union busy, same metric as the phases: merge across the boundary by
    # summing the per-phase unions (kernels never straddle phases), NOT
    # kernel_ms/span — summed durations double-count overlapping kernels
    whole["busy_pct"] = (
        (m_pre["busy_pct"] / 100.0 * m_pre["span_ms"]
         + m_dec["busy_pct"] / 100.0 * m_dec["span_ms"])
        / whole["span_ms"] * 100.0)
    try:
        raw = stats(_nvtx_window(conn, args.cell_nvtx, want_all=True))
        print(f"(sanity: raw {args.cell_nvtx!r} window incl. rep gaps: "
              f"span {raw['span_ms']:.3f} ms, kernel {raw['kernel_ms']:.3f} "
              f"ms, busy {raw['busy_pct']:.1f}%)")
    except SystemExit:
        print(f"(no {args.cell_nvtx!r} range; whole = prefill + decode)")
    conn.close()

    result = {
        "schema": "tapid.nsys.phase_stats.v1",
        "source": str(db_path),
        "reps": args.repeats, "warmup_skipped": args.warmup,
        "whole": whole,
        "prefill": {"reps": args.repeats, **m_pre},
        "decode": {"reps": args.repeats, **m_dec},
    }
    print(f"# nsys phase stats: {db_path}\n")
    print(f"whole  = prefill + decode (mean of {args.repeats} reps):\n"
          f"  span {whole['span_ms']:.3f} ms, kernel "
          f"{whole['kernel_ms']:.3f} ms, union busy "
          f"{whole['busy_pct']:.1f}%")
    for name, per in (("prefill", per_pre), ("decode", per_dec)):
        m = mean_over(per)
        print(f"{name} (mean of {args.repeats} timed reps):")
        for r in per:
            print(f"  rep: span {r['span_ms']:.3f} ms, kernel "
                  f"{r['kernel_ms']:.3f} ms, union busy "
                  f"{r['busy_pct']:.1f}%")
        print(f"  MEAN: span {m['span_ms']:.3f} ms, kernel "
              f"{m['kernel_ms']:.3f} ms, union busy "
              f"{m['busy_pct']:.1f}%")
    if out_prefix:
        out = Path(out_prefix)
        # append, don't replace: `foo.nsys` -> `foo.nsys.json` (the .nsys
        # suffix is how hf_sweep_summary tells this file from the bench
        # wall-time JSON); a plain `foo` still lands on `foo.json`
        out_json = out if out.suffix == ".json" else Path(str(out) + ".json")
        out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"\nRESULT: whole span {whole['span_ms']:.3f} ms / "
              f"kernel {whole['kernel_ms']:.3f} ms / "
              f"busy {whole['busy_pct']:.1f}%; prefill span "
              f"{result['prefill']['span_ms']:.3f} ms / kernel "
              f"{result['prefill']['kernel_ms']:.3f} ms / busy "
              f"{result['prefill']['busy_pct']:.1f}%; decode span "
              f"{result['decode']['span_ms']:.3f} ms / kernel "
              f"{result['decode']['kernel_ms']:.3f} ms / busy "
              f"{result['decode']['busy_pct']:.1f}% -> {out_json}")
    return result


def analyze(db_path, out_prefix, window, top):
    conn = _open(db_path)
    table = _kernel_table(conn)
    rows = _load_kernels(conn, table, window)
    devices = sorted({r[2] for r in rows})

    print(f"# nsys kernel analysis: {db_path} (table {table})\n")
    dev_stats = {}
    for dev in devices:
        dev_rows = [r for r in rows if r[2] == dev]
        span = max(r[1] for r in dev_rows) - min(r[0] for r in dev_rows)
        busy = _union_busy([(r[0], r[1]) for r in dev_rows], span)
        total = sum(r[1] - r[0] for r in dev_rows)
        dev_stats[dev] = {"n_kernels": len(dev_rows), "span_ns": span,
                          "union_busy_pct": busy * 100,
                          "sum_kernel_time_ns": total,
                          "sum_kernel_time_pct": total / span * 100}
        print(f"## device {dev}: {len(dev_rows)} kernels, "
              f"span {span/1e6:.3f} ms, union busy {busy*100:.1f}%, "
              f"kernel time total {total/1e6:.3f} ms "
              f"(sum/span {total/span*100:.1f}%)")

    span = max(r[1] for r in rows) - min(r[0] for r in rows)
    busy = _union_busy([(r[0], r[1]) for r in rows], span)
    total = sum(r[1] - r[0] for r in rows)
    print(f"\n## all devices: {len(rows)} kernels, span {span/1e6:.3f} ms, "
          f"union busy {busy*100:.1f}%, kernel time total {total/1e6:.3f} ms "
          f"(sum/span = {total/span*100:.1f}% - the difference between "
          f"union and sum is concurrency)")

    agg = {}
    for start, end, dev, stream, name in rows:
        cell = agg.setdefault(_shorten(name), [0, 0])
        cell[0] += end - start
        cell[1] += 1
    print(f"\n## per-op (top {top} by total kernel time; short names)\n")
    print("name                                        count   total_ms   "
          "mean_us   %span")
    summary = []
    for name, (optotal, count) in sorted(agg.items(),
                                         key=lambda kv: -kv[1][0])[:top]:
        print(f"{name:<44}{count:6d}{optotal/1e6:10.3f}"
              f"{optotal/count/1e3:9.2f}{optotal/span*100:8.2f}")
        summary.append({"name": name, "count": count, "total_ns": optotal,
                        "mean_ns": optotal / count,
                        "pct_span": optotal / span * 100})

    result = {
        "schema": "tapid.nsys.busy.v2",
        "source": str(db_path), "window_ns": list(window) if window else None,
        "n_kernels": len(rows), "span_ns": span,
        "union_busy_pct": busy * 100,
        "sum_kernel_time_ns": total,
        "sum_kernel_time_pct": total / span * 100,
        "devices": dev_stats,
        "per_op": summary,
    }
    if out_prefix:
        out = Path(out_prefix)
        # append, don't replace: `foo.nsys` -> `foo.nsys.json` (the .nsys
        # suffix is how hf_sweep_summary tells this file from the bench
        # wall-time JSON); a plain `foo` still lands on `foo.json`
        out_json = out if out.suffix == ".json" else Path(str(out) + ".json")
        out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"\nRESULT: union busy {busy*100:.1f}%, kernel time total "
              f"{total/1e6:.3f} ms -> {out_json}")
    return result


def parse_args(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path, help="nsys export --type sqlite file")
    p.add_argument("--out-prefix", type=Path, default=None,
                   help="write <prefix>.json next to this stem")
    p.add_argument("--phase-stats", action="store_true",
                   help="whole/prefill/decode windows in one pass: whole = "
                        "--cell-nvtx over all timed reps; prefill/decode = "
                        "the timed reps' --nvtx/--nvtx2 ranges (first "
                        "--warmup skipped), reduced per rep then averaged")
    p.add_argument("--cell-nvtx", default="hf_cell",
                   help="--phase-stats: the whole-cell range text")
    p.add_argument("--nvtx", default=None,
                   help="restrict to the NVTX range whose text contains this")
    p.add_argument("--nvtx-all", action="store_true",
                   help="with --nvtx: window ALL matching ranges (first "
                        "start .. last end) instead of the longest one")
    p.add_argument("--nvtx2", default=None,
                   help="--phase-stats: the decode-phase range text "
                        "(default hf_decode)")
    p.add_argument("--warmup", type=int, default=0,
                   help="--phase-stats: leading ranges to skip as warmup "
                        "(default 0: under --capture-range=cudaProfilerApi "
                        "the warmup pass's ranges are pushed BEFORE "
                        "profiler.start() and never reach the report; only "
                        "pass 1 when profiling the whole run)")
    p.add_argument("--repeats", type=int, default=3,
                   help="--phase-stats: timed reps to average over")
    p.add_argument("--start-ns", type=int, default=None)
    p.add_argument("--end-ns", type=int, default=None)
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args(argv)
    if (args.start_ns is None) != (args.end_ns is None):
        p.error("--start-ns and --end-ns must be given together")
    if args.nvtx_all and not args.nvtx:
        p.error("--nvtx-all needs --nvtx")
    if args.phase_stats:
        args.nvtx = args.nvtx or "hf_prefill"
        args.nvtx2 = args.nvtx2 or "hf_decode"
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.phase_stats:
        analyze_phases(args.sqlite, args.out_prefix, args)
        return 0
    window = None
    if args.start_ns is not None:
        window = (args.start_ns, args.end_ns)
    elif args.nvtx:
        conn = _open(args.sqlite)
        window = _nvtx_window(conn, args.nvtx, want_all=args.nvtx_all)
        conn.close()
    analyze(args.sqlite, args.out_prefix, window, args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
