#!/usr/bin/env python3
"""Computed memory preflight for the issue #187 TP2 K-scan (CPU-only).

Estimates the per-GPU HBM TAPID reserves at each K in the scan, so a quota-16 run
is not assumed feasible before it is measured. It does NOT allocate GPU memory;
the "measured" half of the preflight is the launch itself (a Session with the
sized work_slabs/recv_ring_depth either allocates the arenas or fails with an
OOM, and the benchmark records nvidia-smi / torch.cuda.mem_get_info at session
open).

Constants below mirror include/core/shared/config.cuh (N_ROWS_BUFFER = kMaxTokens,
TOKEN_COL_CAP, sizeof(float)); the weight bytes come from the checkpoint on disk
so the per-rank shard estimate tracks the actual model revision.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

N_ROWS_BUFFER = 10240          # tapid::capacity::kMaxTokens
TOKEN_COL_CAP = 17408          # config.cuh
ELEMENT_BYTES = 4              # float32
BUFFER_SIZE = ELEMENT_BYTES * N_ROWS_BUFFER * TOKEN_COL_CAP

# Per-GPU fixed allocations (DeviceAgent::DeviceMemAlloc), independent of K.
# MATRIX_BYTES * N_MAX_SWAP_EXPERT = 4 * 8192 * 8192 * 8.
SWAP_BUF_BYTES = 4 * 8192 * 8192 * 8
# Scoreboards, graph templates, sidecar arenas, coord queues, etc. -- small,
# bounded by a few hundred MiB; budgeted generously here.
MISC_BYTES = 1 << 30

L20X_TOTAL_MIB = 143771
MIB = 1 << 20
GIB = 1 << 30

TP2_RESERVE_PEAK = 4
TP2_COMBINE_WINDOWS = 2


def quota_work_slabs(quota: int) -> int:
    return quota * TP2_RESERVE_PEAK + TP2_COMBINE_WINDOWS


def quota_recv_ring_depth(quota: int) -> int:
    return 2 * quota


def checkpoint_bf16_bytes(checkpoint: Path) -> int:
    total = 0
    for shard in sorted(checkpoint.glob("*.safetensors")):
        total += shard.stat().st_size
    return total


def estimate(k_values, *, n_token_buffer, checkpoint):
    weight_total = checkpoint_bf16_bytes(checkpoint)
    weight_per_rank = weight_total // 2  # TP2 column/row shard; norms replicated (rounding tiny)
    rows = []
    for k in k_values:
        ws = quota_work_slabs(k)
        depth = quota_recv_ring_depth(k)
        active_recv_slabs = 2 * depth          # TP2: one ring per active sender (incl. self lane)
        work_slabs_total = ws + active_recv_slabs
        work_arena = work_slabs_total * BUFFER_SIZE
        terminal = 2 * n_token_buffer * BUFFER_SIZE  # term_in + term_out
        total = weight_per_rank + work_arena + terminal + SWAP_BUF_BYTES + MISC_BYTES
        rows.append({
            "K": k,
            "inflight_quota": k,
            "work_slabs": ws,
            "recv_ring_depth": depth,
            "work_pool_slabs": work_slabs_total,
            "work_arena_gib": work_arena / GIB,
            "terminal_gib": terminal / GIB,
            "weight_per_rank_gib": weight_per_rank / GIB,
            "total_per_gpu_gib": total / GIB,
            "total_per_gpu_mib": total / MIB,
            "headroom_mib": L20X_TOTAL_MIB - total / MIB,
        })
    return {
        "buffer_size_bytes": BUFFER_SIZE,
        "buffer_size_mib": BUFFER_SIZE / MIB,
        "n_token_buffer": n_token_buffer,
        "weight_total_gib": weight_total / GIB,
        "weight_per_rank_gib": weight_per_rank / GIB,
        "l20x_total_mib": L20X_TOTAL_MIB,
        "note": (
            "estimates before runtime fragmentation, CUDA context, and the "
            "contiguous-cudaMalloc requirement on the work arena"
        ),
        "rows": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/models/Qwen3.6-27B"))
    parser.add_argument("--k-values", type=int, nargs="+", default=[8, 10, 12, 14, 16])
    parser.add_argument("--n-token-buffer", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    result = estimate(args.k_values, n_token_buffer=args.n_token_buffer,
                      checkpoint=args.checkpoint)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"RESULT: wrote {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
