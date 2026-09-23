"""TAPID-only prefill bench: serial and N-in-flight, no vLLM in the loop.

Times the door (tapid_submit_v2 -> tapid_fetch) for synthetic activations:
no vLLM, no embed, no final norm, no lm_head, no sampling — the persistent
kernel is launched and the program set exactly ONCE, and every measurement
reuses it. Concurrency is real kernel-level pipelining: --width batches are
submitted back-to-back into the terminal/input pools before any fetch, so up
to --width pipelines are resident in the device simultaneously.

Requires build/libtapid_py.so in the checkout (TAPID_PY_LIB defaults to it
in-process). No PYTHONPATH setup needed — the script locates the repo from
its own path.

Run (from anywhere, with the vLLM venv or any python that has numpy):
    python models/model_assembly/qwen3_6_27b_dense/prefill_bench.py \
        --model /path/to/Qwen3.6-27B --lengths 4,64,1024 \
        --reps 3 --width 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Self-locating: this file lives at $TAPID_REPO/models/model_assembly/
# qwen3_6_27b_dense/, so the repo root and its python/ dir are derivable —
# no PYTHONPATH needed (run_e2e.sh-style env setup, done in-process).
_TAPID_REPO = Path(__file__).resolve().parents[3]
for _p in (str(_TAPID_REPO), str(_TAPID_REPO / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault(
    "TAPID_PY_LIB", str(_TAPID_REPO / "build" / "libtapid_py.so")
)

import numpy as np

from tapid.bench.abi import DTYPE_F32
from tapid_vllm import TapidVllmSession
from models.model_assembly.qwen3_6_27b_dense import vllm_adapter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Local HF checkpoint dir of Qwen3.6-27B")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--lengths", default="4,64,1024",
                        help="Comma list of prompt row counts")
    parser.add_argument("--reps", type=int, default=3,
                        help="Repetitions per length, serial and parallel")
    parser.add_argument("--width", type=int, default=4,
                        help="Concurrent batches per parallel repetition")
    args = parser.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    session = TapidVllmSession([args.device])
    t0 = time.perf_counter()
    weights = vllm_adapter.load_decoder_weights(args.model)
    session.bind_weights_from_host(0, weights, timeout_ms=1_800_000)
    print(
        f"bind: {len(weights)} weights, "
        f"{vllm_adapter.arena_nbytes(weights) / (1 << 30):.1f} GiB, "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    session.launch()
    time.sleep(0.3)
    session.set_program(
        vllm_adapter.decoder_program_payload(session.abi),
        timeout_ms=600_000,
    )
    print("armed: persistent kernel resident, program set", flush=True)

    hidden = vllm_adapter.HIDDEN
    rng = np.random.default_rng(0)
    # One input rectangle per concurrent slot, reused across reps: the values
    # are irrelevant to timing (dense model), only the shapes matter.
    inputs: dict[int, np.ndarray] = {}
    req_id = 0
    for n in lengths:
        inputs[n] = rng.standard_normal((n, hidden), dtype=np.float32)

        for rep in range(args.reps):
            req_id += 1
            t0 = time.perf_counter()
            session.submit(req_id, inputs[n], n, hidden, dtype=DTYPE_F32)
            session.fetch_array(req_id, n * hidden, timeout_ms=300_000)
            door = time.perf_counter() - t0
            print(
                f"SERIAL   rows={n:5d} rep={rep}: door={door:.4f}s "
                f"({n / door:.0f} tok/s)",
                flush=True,
            )

        for rep in range(args.reps):
            ids = list(range(req_id + 1, req_id + 1 + args.width))
            req_id += args.width
            t0 = time.perf_counter()
            for rid in ids:
                session.submit(rid, inputs[n], n, hidden, dtype=DTYPE_F32)
            submit = time.perf_counter() - t0
            t0 = time.perf_counter()
            arrivals = []
            for rid in ids:
                t_i = time.perf_counter()
                session.fetch_array(rid, n * hidden, timeout_ms=300_000)
                arrivals.append(time.perf_counter() - t_i)
            wait = time.perf_counter() - t0
            wall = submit + wait
            print(
                f"PARALLEL w={args.width} rows={n:5d} rep={rep}: "
                f"submit={submit:.4f}s wait={wait:.4f}s "
                f"wall={wall:.4f}s ({args.width * n / wall:.0f} tok/s) "
                f"per-batch=[{' '.join(f'{x:.3f}' for x in arrivals)}]",
                flush=True,
            )

    session.close()
    return 0


if __name__ == "__main__":
    sys_exit = main()
    raise SystemExit(sys_exit)
