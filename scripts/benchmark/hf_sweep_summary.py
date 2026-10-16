#!/usr/bin/env python3
"""Merge the HF-baseline cell JSONs into one per-method table.

Scans result directories for the cell files:

  in{T}_c{C}_{method}.nsys.json   - nsys_busy.py --phase-stats: ALL nine
                                    numbers come from here, all means
                                    over the 3 timed reps —
                                      prefill_ms / decode_ms / total_ms
                                      = the busy% denominators (mean
                                      spans; total = prefill + decode
                                      by construction),
                                      kernel_ms / busy% (whole =
                                      prefill + decode),
                                      pre_k_ms / pre_busy%,
                                      dec_k_ms / dec_busy%.
  in{T}_c{C}_{method}.json        - hf_baseline_bench.py --out wall
                                    times, used ONLY as a fallback when
                                    the nsys half is missing.

One row per (tokens, concurrency, method); `batch` and `per-request`
rows sit side by side per cell. Missing halves render as `--` instead
of failing.

  python3 scripts/benchmark/hf_sweep_summary.py bench_results/hf_matrix \
      --out bench_results/hf_matrix/summary.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# cell file names: in4_c1_batch.json / in4_c1_per-request.nsys.json
NAME_RE = re.compile(r"^in(\d+)_c(\d+)_(batch|per-request)(\.nsys)?\.json$")

COLUMNS = [
    ("tokens", "tokens"), ("concurrency", "c"), ("method", "method"),
    ("prefill_ms", "prefill_ms"), ("decode_ms", "decode_ms"),
    ("total_ms", "total_ms"),
    ("kernel_ms", "kernel_ms"), ("busy_pct", "busy%"),
    ("pre_kernel_ms", "pre_k_ms"), ("pre_busy", "pre_busy%"),
    ("dec_kernel_ms", "dec_k_ms"), ("dec_busy", "dec_busy%"),
]


def _fmt(value):
    if value is None:
        return "--"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def collect(roots):
    cells = {}  # (tokens, concurrency, method) -> {"bench":…, "nsys":…}
    for root in roots:
        for path in sorted(Path(root).glob("*.json")):
            m = NAME_RE.match(path.name)
            if not m:
                continue
            key = (int(m[1]), int(m[2]), m[3])
            half = "nsys" if m[4] else "bench"
            cells.setdefault(key, {})[half] = json.loads(path.read_text())
    return cells


def rows(cells):
    out = []
    for (tokens, conc, method), cell in sorted(cells.items()):
        bench = cell.get("bench") or {}
        nsys = cell.get("nsys") or {}
        # phase-stats schema first; fall back to the plain-window schema
        whole = nsys.get("whole") or {}
        if not whole and nsys:
            whole = {"kernel_ms": (nsys.get("sum_kernel_time_ns") or 0) / 1e6,
                     "busy_pct": nsys.get("union_busy_pct")}
        pre = nsys.get("prefill") or {}
        dec = nsys.get("decode") or {}
        out.append({
            "tokens": tokens, "concurrency": conc, "method": method,
            # time columns = the nsys busy% DENOMINATORS (mean spans),
            # so every row reconciles: total = prefill + decode and
            # kernel_ms = pre_k_ms + dec_k_ms by construction. The
            # bare-run wall times are only a fallback when a cell has
            # no nsys half.
            "prefill_ms": pre.get("span_ms")
            if pre.get("span_ms") is not None else bench.get("prefill_ms"),
            "decode_ms": dec.get("span_ms")
            if dec.get("span_ms") is not None else bench.get("decode_ms"),
            "total_ms": whole.get("span_ms")
            if whole.get("span_ms") is not None else bench.get("total_ms"),
            "kernel_ms": whole.get("kernel_ms"),
            "busy_pct": whole.get("busy_pct"),
            "pre_kernel_ms": pre.get("kernel_ms"),
            "pre_busy": pre.get("busy_pct"),
            "dec_kernel_ms": dec.get("kernel_ms"),
            "dec_busy": dec.get("busy_pct"),
        })
    return out


def render(table):
    widths = {c: max(len(h), *(len(_fmt(r[c])) for r in table)) if table
              else len(h) for c, h in COLUMNS}
    head = "| " + " | ".join(h.ljust(widths[c]) for c, h in COLUMNS) + " |"
    rule = "|" + "|".join("-" * (widths[c] + 2) for c, _ in COLUMNS) + "|"
    body = ["| " + " | ".join(_fmt(r[c]).ljust(widths[c])
                              for c, _ in COLUMNS) + " |" for r in table]
    return "\n".join([head, rule] + body)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path,
                   help="directories holding the cell JSONs")
    p.add_argument("--out", type=Path, default=None,
                   help="also write the markdown table here")
    args = p.parse_args(argv)

    table = rows(collect(args.roots))
    if not table:
        raise SystemExit("no in{T}_c{C}_{method}.json cells found in: "
                         + ", ".join(map(str, args.roots)))
    text = render(table)
    print(text)
    n_bench = sum(1 for r in table if r["prefill_ms"] is not None)
    n_nsys = sum(1 for r in table if r["busy_pct"] is not None)
    print(f"\n({len(table)} cells: {n_bench} with wall times, "
          f"{n_nsys} with nsys stats)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"RESULT: wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
