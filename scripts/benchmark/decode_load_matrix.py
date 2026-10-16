"""Batch matrix for the decode_smoke worker-load profile.

Sweeps (input tokens x concurrency) cells — input 4/16/64/1024 synthetic
tokens, 5 output tokens, 1/2/4/8 concurrent sequences — against ONE armed
session: the persistent kernel and the weight arena are armed exactly once
(bind is the minutes-long step; TAPID's kernel is persistent and stays
resident), then every cell just resets the trace ring, submits, drains, and
reads its own worker intervals. Each cell's JSON/PNG lands in
out/in{T}_c{C}/, and summary.md + summary.csv collect overall/mean/max
worker busy %, span, TTFT, decode rate.

A cell whose JSON already exists is skipped (the JSON is written only on
success), so an interrupted sweep resumes where it stopped. All console
output is live: this runs in-process, nothing is buffered.

GPU selection is NOT touched here — prefix the command with your own
CUDA_VISIBLE_DEVICES, exactly like decode_smoke.

Build note: the device side of the load instrumentation lives in the pyshim
flag set — rebuild before measuring, and before the 8-parallel leg raise the
work-pool depth (8 concurrent frontiers starve on 16):

    make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100                  # 1/2/4-parallel
    make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100 PYSHIM_SLABS=32  # 8-parallel
    (re-running this script after the rebuild picks up at the 8-parallel leg)

Run (per-cell dirs + summaries land in <repo>/bench_results/ by default):
    CUDA_VISIBLE_DEVICES=7 python3 scripts/benchmark/decode_load_matrix.py \
        --checkpoint /data/models/Qwen3.6-27B
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Importing decode_smoke bootstraps TAPID_PY_LIB (its module-level default)
# and gives us arm_session / run_sequences / worker_load_report.
from models.model_assembly.qwen3_6_27b_dense import decode_smoke as ds  # noqa: E402


def summarize_cell(row: dict, payload: dict) -> dict:
    busy = [w["busy_pct"] for w in payload["workers"]]
    row.update({
        "span_ms": payload["span_ms"],
        "overall_busy_pct": payload["overall_busy_pct"],
        "mean_worker_busy_pct": statistics.fmean(busy) if busy else 0.0,
        "max_worker_busy_pct": max(busy, default=0.0),
        "top_op": (max(payload["per_op_ms"].items(), key=lambda kv: kv[1])[0]
                   if payload["per_op_ms"] else ""),
    })
    return row


def main() -> int:
    p = argparse.ArgumentParser(
        description="worker-load matrix: input tokens x concurrency, "
                    "one armed session for the whole sweep")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--output-tokens", type=int, default=5,
                   help="decode budget per sequence (5 keeps the sweep cheap)")
    p.add_argument("--input-tokens", default="4,16,64,1024")
    p.add_argument("--concurrency", default="1,2,4,8")
    p.add_argument("--out",
                   default=str(_REPO / "bench_results" / "worker_load_matrix"),
                   help="output root for per-cell dirs + summaries "
                        "(default: <repo>/bench_results/worker_load_matrix)")
    p.add_argument("--timeout-s", type=float, default=120.0,
                   help="per-cell stall guard (no token for this long -> "
                        "dump + mark the cell failed)")
    args = p.parse_args()

    input_lens = [int(x) for x in args.input_tokens.split(",") if x]
    concs = [int(x) for x in args.concurrency.split(",") if x]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"matrix: input={input_lens} x concurrency={concs} "
          f"-> {out}", flush=True)
    if max(concs) >= 8:
        print("reminder: the 8-parallel leg needs the deeper work pool —\n"
              "  make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100 "
              "PYSHIM_SLABS=32\n"
              "(cells run with whatever library is currently built; the "
              "sweep resumes at unfinished cells)", flush=True)

    print("arming once for the whole sweep (bind + launch + program)...",
          flush=True)
    session, eos, max_slots = ds.arm_session(args.checkpoint,
                                             max_len=args.max_len)

    rows: list[dict] = []
    for n_in in input_lens:
        for c in concs:
            cell_dir = out / f"in{n_in}_c{c}"
            stem = (f"worker_load_seq{c}_in{n_in}"
                    f"_maxtok{args.output_tokens}")
            if (cell_dir / f"{stem}.json").exists():
                print(f"[in{n_in} x{c}] already done, skip", flush=True)
                payload = json.loads(
                    (cell_dir / f"{stem}.json").read_text(encoding="utf-8"))
                rows.append(summarize_cell(
                    {"input_tokens": n_in, "concurrency": c,
                     "status": "cached"}, payload))
                continue
            if c > max_slots:
                print(f"[in{n_in} x{c}] SKIP: {c} sequences but only "
                      f"{max_slots} decode slots", flush=True)
                rows.append({"input_tokens": n_in, "concurrency": c,
                             "status": "skip-no-slots"})
                continue

            cell_dir.mkdir(parents=True, exist_ok=True)
            print(f"[in{n_in} x{c}] running "
                  f"({c} x synthetic {n_in}-token prompt, "
                  f"{args.output_tokens} out)...", flush=True)
            t0 = time.perf_counter()
            session.reset_trace(0)
            seqs = [("syn", n_in)] * c
            try:
                slot_state = ds.run_sequences(
                    session, seqs, None,
                    max_tokens=args.output_tokens, max_len=args.max_len,
                    eos=eos, timeout_s=args.timeout_s,
                )
            except ds.StallError as exc:
                print(f"  FAILED: {exc}", flush=True)
                (cell_dir / "run.log").write_text(
                    f"stall: {exc}\n", encoding="utf-8")
                # StallError only fires during the drain, after run_sequences
                # has kv_alloc'ed ALL c slots — release them or the leak
                # poisons every later cell of the sweep
                for slot in range(c):
                    session.kv_release(slot)
                rows.append({"input_tokens": n_in, "concurrency": c,
                             "status": "stall",
                             "wall_s": time.perf_counter() - t0})
                continue
            wall_s = time.perf_counter() - t0

            # per-slot TTFT / decode rate out of the just-finished cell
            ttfts = [st["t_first"] - st["t_submit"]
                     for st in slot_state.values() if st["t_first"]]
            rates = []
            for st in slot_state.values():
                if st["t_first"] and st["t_last"] and len(st["generated"]) > 1:
                    dt = st["t_last"] - st["t_first"]
                    if dt > 0:
                        rates.append((len(st["generated"]) - 1) / dt)

            payload = ds.worker_load_report(
                session, cell_dir, stem,
                title=(f"worker load — in{n_in} x{c}, "
                       f"{args.output_tokens} out tokens"),
            )
            for slot in slot_state:
                session.kv_release(slot)

            row = {"input_tokens": n_in, "concurrency": c, "status": "ok",
                   "wall_s": wall_s}
            if payload:
                row = summarize_cell(row, payload)
            if ttfts:
                row["ttft_ms_mean"] = statistics.fmean(ttfts) * 1e3
                row["ttft_ms_max"] = max(ttfts) * 1e3
            if rates:
                row["decode_tok_s_per_seq"] = statistics.fmean(rates)
            if not payload:
                row["status"] = "no-json"
            rows.append(row)

    # ---- summary: markdown + CSV ----
    cols = ["input_tokens", "concurrency", "status", "wall_s", "span_ms",
            "overall_busy_pct", "mean_worker_busy_pct", "max_worker_busy_pct",
            "ttft_ms_mean", "ttft_ms_max", "decode_tok_s_per_seq", "top_op"]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    md = ["| " + " | ".join(cols) + " |",
          "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for col in cols:
            v = r.get(col)
            cells.append(f"{v:.2f}" if isinstance(v, float) else str(v))
        md.append("| " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\n{len(rows)} cells -> {out / 'summary.md'} "
          f"+ {out / 'summary.csv'}", flush=True)
    bad = [r for r in rows if r["status"] not in ("ok", "cached")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
