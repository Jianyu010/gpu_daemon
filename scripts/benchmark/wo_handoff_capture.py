#!/usr/bin/env python3
"""W1 handoff capture: run K=1 or K=K requests on a TAPID_WO_MARKS pyshim and dump
the raw worker / issuer mark records of a capture window.

One process = one library = one live Session (same session setup as sb_bench.py).
Flow: warm-up requests (outputs checked) -> snapshot per-worker record counts ->
--requests requests (K=1: serial submit/fetch; K>1: --requests rounds of K
in flight) -> snapshot counts -> read only the window's records -> write
<out>.npz (jobs, issues) + <out>.json (meta, checks, host timings).

Every output is checked bit-identical against --ref-dir (sb_bench references).
The library must be built with -DTAPID_WO_MARKS (exports tapid_wo_marks_*).
Analysis: scripts/benchmark/wo_handoff_report.py.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts/benchmark"))
import sb_bench  # noqa: E402  (also sets up sys.path for the model / runner imports)
from sb_bench import common, tapid_runner, bench, RefBook, _loadavg, _git_commit  # noqa: E402

JOB_DTYPE = np.dtype({
    "names": ["t_acq", "d_start", "d_end", "d_retire", "d_pub", "d_cleanup_end", "d_idle",
              "cyc_acq_start", "cyc_end_retire", "sb", "group", "list", "job", "pub_lo",
              "pub_n", "n_empty", "n_overshoot", "d_marked", "d_listdone", "d_clear",
              "d_total", "cyc_sweep", "cyc_sweep_fail", "cyc_top_inuse", "cyc_inuse_pop",
              "cyc_pop_fadd", "cyc_fadd_acq", "cyc_top_ptr0"],
    "formats": ["<u8"] + ["<u4"] * 8 + ["<u2"] * 8 + ["<u4"] * 11,
    "offsets": [0, 8, 12, 16, 20, 24, 28, 32, 36, 40, 42, 44, 46, 48, 50, 52, 54,
                56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96],
    "itemsize": 112,
})
ISSUE_DTYPE = np.dtype({
    "names": ["t_src", "t_graph", "t_inuse", "request_id", "pc", "n_jobs", "sb", "node_kind",
              "layer_idx", "n_stages", "n_lists"],
    "formats": ["<u8", "<u8", "<u8", "<u8", "<u4", "<u4", "<u2", "<u2", "<u2", "<u2", "<u2"],
    "offsets": [0, 8, 16, 24, 32, 36, 40, 42, 44, 46, 48],
    "itemsize": 64,
})


class Marks:
    def __init__(self, lib, device: int):
        if not hasattr(lib, "tapid_wo_marks_layout"):
            raise RuntimeError("library was not built with -DTAPID_WO_MARKS")
        lib.tapid_wo_marks_layout.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        lib.tapid_wo_marks_layout.restype = ctypes.c_int
        lib.tapid_wo_marks_read.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
                                            ctypes.c_uint64]
        lib.tapid_wo_marks_read.restype = ctypes.c_int
        n = lib.tapid_wo_marks_layout(None, 0)
        buf = (ctypes.c_uint64 * n)()
        lib.tapid_wo_marks_layout(buf, n)
        v = list(buf)
        (self.version, self.n_workers, self.job_cap, self.issuer_cap, job_sz, iss_sz,
         self.total, self.off_job_count, self.off_issuer_count, self.off_issue,
         self.off_job) = v[:11]
        assert job_sz == JOB_DTYPE.itemsize and iss_sz == ISSUE_DTYPE.itemsize, v
        self.lib = lib
        self.device = device
        self.layout = v

    def _read(self, offset, nbytes):
        out = np.empty(nbytes, dtype=np.uint8)
        rc = self.lib.tapid_wo_marks_read(self.device, offset, out.ctypes.data, nbytes)
        if rc != 0:
            raise RuntimeError(f"tapid_wo_marks_read rc={rc}")
        return out

    def counts(self):
        jc = self._read(self.off_job_count, 4 * self.n_workers).view(np.uint32).copy()
        ic = int(self._read(self.off_issuer_count, 4).view(np.uint32)[0])
        return jc, ic

    def _ring(self, base, cap, rec, lo, hi):
        if hi - lo > cap:
            raise RuntimeError(f"ring overflow: {hi - lo} records > cap {cap}")
        parts = []
        i = lo
        while i < hi:
            slot = i % cap
            n = min(hi - i, cap - slot)
            parts.append(self._read(base + slot * rec, n * rec))
            i += n
        return np.concatenate(parts) if parts else np.empty(0, np.uint8)

    def window(self, before, after):
        (jc0, ic0), (jc1, ic1) = before, after
        jobs = []
        for w in range(self.n_workers):
            lo, hi = int(jc0[w]), int(jc1[w])
            if hi == lo:
                continue
            raw = self._ring(self.off_job + w * self.job_cap * JOB_DTYPE.itemsize,
                             self.job_cap, JOB_DTYPE.itemsize, lo, hi)
            recs = raw.view(JOB_DTYPE)
            wcol = np.full(len(recs), w, dtype=np.uint16)
            jobs.append((recs, wcol))
        if jobs:
            recs = np.concatenate([j[0] for j in jobs])
            wcol = np.concatenate([j[1] for j in jobs])
        else:
            recs, wcol = np.empty(0, JOB_DTYPE), np.empty(0, np.uint16)
        issues = self._ring(self.off_issue, self.issuer_cap, ISSUE_DTYPE.itemsize,
                            ic0, ic1).view(ISSUE_DTYPE)
        return recs, wcol, issues


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Session

    abi = Abi(args.lib)
    marks = Marks(abi.lib, args.gpu)

    sb_args = sb_bench.parse_args(["--ref-dir", str(args.ref_dir), "--output", "/dev/null",
                                   "--lib", str(args.lib)])
    loaded = {c["tokens"]: c for c in bench.load_cases(sb_args)}
    t = args.tokens
    if t in loaded:
        emb = loaded[t]["embedding"]
    else:
        emb = loaded[32]["embedding"][:t].contiguous()
    del loaded
    refs = RefBook(args.ref_dir, False)

    checkpoint = args.checkpoint.resolve()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    shards = tapid_runner.required_shards(index["weight_map"])
    raw = tapid_runner._load_raw(checkpoint, shards)
    weights = tapid_runner.build_dense_weights(raw, abi)
    del raw

    meta = {"schema": "tapid.wo_handoff.capture.v1", "tag": args.tag, "commit": _git_commit(),
            "lib": str(args.lib), "tokens": t, "k": args.k, "requests": args.requests,
            "warmups": args.warmups, "work_slabs": args.work_slabs,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "?",
            "marks_layout": marks.layout, "checks": [], "host": [], "loadavg": []}
    next_id = [0x5C00_0000]

    def rid():
        next_id[0] += 1
        return next_id[0]

    def check(values, rows, cols):
        if (rows, cols) != (t, common.HIDDEN):
            raise RuntimeError(f"T={t}: returned {rows}x{cols}")
        out = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
        return refs.check(t, out)

    with Session([args.gpu], synthetic_experts=False, abi=abi,
                 work_slabs=args.work_slabs) as session:
        session.bind_weights_from_host(0, weights, timeout_ms=args.timeout_ms)
        del weights
        session.launch()
        time.sleep(0.3)
        session.set_program(common.production_pipeline(abi, include_final_norm=True).payload(),
                            timeout_ms=args.timeout_ms)
        kinds = {}
        for name in ("qwen27b_gdn", "qwen27b_mlp", "qwen27b_fa", "qwen27b_final_norm"):
            try:
                kinds[name] = int(session.node_kind(name))
            except Exception as exc:  # noqa: BLE001 - mapping is advisory
                kinds[name] = f"error: {exc}"
        meta["node_kinds"] = kinds

        def round_(k, phase, rep):
            ids = [rid() for _ in range(k)]
            t0 = time.monotonic()
            for r in ids:
                session.submit(r, emb, t, common.HIDDEN, dtype=DTYPE_F32)
            outs = [session.fetch(r, t * common.HIDDEN, timeout_ms=args.timeout_ms) for r in ids]
            dt = time.monotonic() - t0
            for slot, (r, (values, rows, cols)) in enumerate(zip(ids, outs)):
                c = check(values, rows, cols)
                meta["checks"].append({"phase": phase, "rep": rep, "slot": slot,
                                       "request_id": r, **c})
            meta["host"].append({"phase": phase, "rep": rep, "ids": ids, "wall_s": dt})
            meta["loadavg"].append(_loadavg())
            print(f"[{args.tag}] {phase} rep={rep} K={k} T={t} {dt*1e3:.2f} ms "
                  f"bit={all(c['bit_identical'] for c in meta['checks'][-k:])} "
                  f"load={_loadavg()}", flush=True)

        for w in range(args.warmups):
            round_(args.k, "warmup", w)
        before = marks.counts()
        for rep in range(args.requests):
            round_(args.k, "capture", rep)
        time.sleep(0.05)
        after = marks.counts()
        jobs, workers, issues = marks.window(before, after)

    meta["n_jobs"] = int(len(jobs))
    meta["n_issues"] = int(len(issues))
    meta["max_jobs_per_worker"] = int((after[0] - before[0]).max())
    meta["all_bit_identical"] = all(c["bit_identical"] for c in meta["checks"])
    meta["completed"] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(args.out) + ".npz", jobs=jobs, worker=workers, issues=issues)
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[{args.tag}] jobs={len(jobs)} issues={len(issues)} "
          f"max_per_worker={meta['max_jobs_per_worker']} "
          f"all_bit_identical={meta['all_bit_identical']}", flush=True)
    print(f"RESULT: wrote {args.out}.npz", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="output prefix (.npz/.json added)")
    p.add_argument("--tag", default="cap")
    p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--requests", type=int, default=6, help="captured rounds (K requests each)")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--work-slabs", type=int, default=16)
    p.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    p.add_argument("--timeout-ms", type=int, default=3_600_000)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
