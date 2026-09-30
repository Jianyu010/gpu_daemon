#!/usr/bin/env python3
"""Small-batch single-card acceptance benchmark (Qwen3.6-27B, one GPU, one Session).

One process = one library = one live Session. It measures, in this order:

  1. K=1 serial latency at T in --k1-tokens (default 1 4 16 64 1024): submit one
     request, fetch it, repeat. Repeats are interleaved across T (round-robin) so
     a slow patch on the shared box hits every T.
  2. K=4 streamed throughput at T in --k4-tokens (default 4 32 64 1024): submit K
     requests, fetch all K, tokens/s = K*T / (last fetch - first submit). Repeated
     --k4-repeats times, interleaved across T.

Correctness, per output:
  * T in {4, 32, 64, 1024}: rel_rms vs the HF golden (prefill_core_profile
    EXPECTED_REL_RMS), relative delta reported; strict acceptance = 0.0.
  * every T: bit-identity vs a saved reference output (--ref-dir). With
    --save-ref the first output of each T is saved as the reference (run this
    on the dev base); without it, max|out - ref| must be 0 for acceptance.

Production numbers only: pass the production pyshim (build/libtapid_py.so).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights",
           REPO_ROOT / "scripts/benchmark"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_tapid as tapid_runner  # noqa: E402
import qwen36_tp2_benchmark as bench  # noqa: E402
from prefill_core_profile import EXPECTED_REL_RMS  # noqa: E402


def _loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().split()[0]
    except OSError:
        return "?"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True,
                              capture_output=True, cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _summ(values):
    values = sorted(values)
    med = statistics.median(values)
    return {"n": len(values), "median": med, "min": values[0], "max": values[-1],
            "spread_pct": (values[-1] - values[0]) / med * 100.0 if med else 0.0,
            "raw": values}


class RefBook:
    """Per-T reference outputs for bit-identity checks."""

    def __init__(self, ref_dir: Path, save: bool):
        self.dir = ref_dir
        self.save = save
        self.cache = {}

    def _path(self, tokens):
        return self.dir / f"sb-ref-tokens-{tokens}.safetensors"

    def check(self, tokens, output):
        from safetensors.torch import load_file, save_file
        path = self._path(tokens)
        if tokens not in self.cache:
            if path.is_file():
                self.cache[tokens] = load_file(str(path))["output"]
            elif self.save:
                self.dir.mkdir(parents=True, exist_ok=True)
                save_file({"output": output.contiguous()}, str(path))
                self.cache[tokens] = output.clone()
            else:
                raise FileNotFoundError(f"reference {path} missing (run dev with --save-ref)")
        ref = self.cache[tokens]
        if tuple(ref.shape) != tuple(output.shape):
            return {"bit_identical": False, "max_abs_diff": float("inf")}
        diff = float((output - ref).abs().max())
        return {"bit_identical": diff == 0.0, "max_abs_diff": diff}


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Session

    abi = Abi(args.lib)
    if abi.core_profile_size:
        print("WARNING: profile-build library; numbers are NOT production costs", flush=True)

    loaded = {c["tokens"]: c for c in bench.load_cases(args)}
    cases = {}
    for t in sorted(set(args.k1_tokens) | set(args.k4_tokens)):
        if t in loaded:
            cases[t] = {"embedding": loaded[t]["embedding"], "expected": loaded[t]["expected"]}
        elif t < 32:
            cases[t] = {"embedding": loaded[32]["embedding"][:t].contiguous(), "expected": None}
        else:
            raise ValueError(f"no case for T={t}")
    del loaded

    refs = RefBook(args.ref_dir, args.save_ref)

    def check(tokens, values, rows, cols):
        if (rows, cols) != (tokens, common.HIDDEN):
            raise RuntimeError(f"T={tokens}: returned {rows}x{cols}")
        out = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
        rep = {"finite": bool(torch.isfinite(out).all())}
        rep.update(refs.check(tokens, out))
        exp = cases[tokens]["expected"]
        if exp is not None:
            m = common.matrix_metrics(out, exp)
            base = EXPECTED_REL_RMS[tokens]
            rep["rel_rms"] = float(m["rel_rms"])
            rep["rel_rms_relative_delta"] = abs(float(m["rel_rms"]) - base) / base
        return rep

    checkpoint = args.checkpoint.resolve()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    shards = tapid_runner.required_shards(index["weight_map"])
    raw = tapid_runner._load_raw(checkpoint, shards)
    weights = tapid_runner.build_dense_weights(raw, abi)
    del raw

    result = {
        "schema": "tapid.qwen36.sb_bench.v1",
        "tag": args.tag,
        "commit": _git_commit(),
        "lib": str(args.lib),
        "work_slabs": args.work_slabs,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "?",
        "k1": {}, "k4": {}, "checks": [], "completed": False,
    }
    next_id = [0x5B00_0000]

    def rid():
        next_id[0] += 1
        return next_id[0]

    with Session([args.gpu], synthetic_experts=False, abi=abi,
                 work_slabs=args.work_slabs) as session:
        session.bind_weights_from_host(0, weights, timeout_ms=args.timeout_ms)
        del weights
        session.launch()
        time.sleep(0.3)
        session.set_program(
            common.production_pipeline(abi, include_final_norm=True, merged=args.merged).payload(),
            timeout_ms=args.timeout_ms)

        def one(tokens):
            r = rid()
            t0 = time.monotonic()
            session.submit(r, cases[tokens]["embedding"], tokens, common.HIDDEN, dtype=DTYPE_F32)
            values, rows, cols = session.fetch(r, tokens * common.HIDDEN, timeout_ms=args.timeout_ms)
            dt = time.monotonic() - t0
            return dt, values, rows, cols

        for t in args.k1_tokens:
            for _ in range(args.warmups):
                _, values, rows, cols = one(t)
                result["checks"].append({"phase": "warmup", "tokens": t, **check(t, values, rows, cols)})

        k1 = {t: [] for t in args.k1_tokens}
        k1_load = {t: [] for t in args.k1_tokens}
        for rep in range(args.k1_repeats):
            order = args.k1_tokens[rep % len(args.k1_tokens):] + args.k1_tokens[:rep % len(args.k1_tokens)]
            for t in order:
                dt, values, rows, cols = one(t)
                c = check(t, values, rows, cols)
                result["checks"].append({"phase": "k1", "tokens": t, "rep": rep, **c})
                k1[t].append(dt)
                k1_load[t].append(_loadavg())
                print(f"[{args.tag}] K1 T={t} rep={rep} {dt*1e3:.2f} ms bit={c['bit_identical']} "
                      f"rel_delta={c.get('rel_rms_relative_delta', '-')}", flush=True)
        for t in args.k1_tokens:
            result["k1"][str(t)] = {**_summ([v * 1e3 for v in k1[t]]), "unit": "ms",
                                    "loadavg": k1_load[t]}

        k4 = {t: [] for t in args.k4_tokens}
        for rep in range(args.k4_repeats):
            order = args.k4_tokens[rep % len(args.k4_tokens):] + args.k4_tokens[:rep % len(args.k4_tokens)]
            for t in order:
                ids = [rid() for _ in range(args.k)]
                t0 = time.monotonic()
                for r in ids:
                    session.submit(r, cases[t]["embedding"], t, common.HIDDEN, dtype=DTYPE_F32)
                outs = []
                for r in ids:
                    outs.append(session.fetch(r, t * common.HIDDEN, timeout_ms=args.timeout_ms))
                elapsed = time.monotonic() - t0
                for i, (values, rows, cols) in enumerate(outs):
                    c = check(t, values, rows, cols)
                    result["checks"].append({"phase": "k4", "tokens": t, "rep": rep, "slot": i, **c})
                del outs
                tps = args.k * t / elapsed
                k4[t].append(tps)
                print(f"[{args.tag}] K{args.k} T={t} rep={rep} {tps:.2f} tok/s "
                      f"({elapsed:.3f}s) load={_loadavg()}", flush=True)
        for t in args.k4_tokens:
            result["k4"][str(t)] = {**_summ(k4[t]), "unit": "tok/s", "k": args.k}

    checks = result["checks"]
    result["all_finite"] = all(c["finite"] for c in checks)
    result["all_bit_identical"] = all(c["bit_identical"] for c in checks)
    deltas = [c["rel_rms_relative_delta"] for c in checks if "rel_rms_relative_delta" in c]
    result["max_rel_rms_relative_delta"] = max(deltas) if deltas else None
    result["completed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[{args.tag}] all_bit_identical={result['all_bit_identical']} "
          f"max_rel_delta={result['max_rel_rms_relative_delta']}", flush=True)
    for t, s in result["k1"].items():
        print(f"[{args.tag}] SUMMARY K1 T={t}: median {s['median']:.2f} ms spread {s['spread_pct']:.2f}%")
    for t, s in result["k4"].items():
        print(f"[{args.tag}] SUMMARY K{args.k} T={t}: median {s['median']:.2f} tok/s "
              f"spread {s['spread_pct']:.2f}%")
    print(f"RESULT: wrote {args.output}", flush=True)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    p.add_argument("--prompts-dir", type=Path, default=Path("/data/ljy/issue136-waitlist-scan-bench"))
    p.add_argument("--reference-10000-dir", type=Path,
                   default=Path("/data/ljy/baseline-benchmarks/2026-09-20-0f5f1d5-production/reference-10000"))
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--save-ref", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tag", default="arm")
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--work-slabs", type=int, default=16)
    p.add_argument("--k1-tokens", type=int, nargs="+", default=[1, 4, 16, 64, 1024])
    p.add_argument("--k1-repeats", type=int, default=5)
    p.add_argument("--k4-tokens", type=int, nargs="+", default=[4, 32, 64, 1024])
    p.add_argument("--k4-repeats", type=int, default=3)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--timeout-ms", type=int, default=3_600_000)
    p.add_argument("--merged", action="store_true",
                   help="use the merged GDN+MLP / FA+MLP SOP program (needs a "
                        "TAPID_MAX_STAGES_PER_NODE>=10 build)")
    # qwen36_tp2_benchmark.load_cases reads these.
    p.add_argument("--rel-rms-relative-tolerance", type=float, default=0.0)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
