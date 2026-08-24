# Kill 128-Row Tile Padding

**Date:** 2026-08-23
**Scope:** Issue #139, item 1 only

## Goal

Stop the three measured GEMM micro-tile implementations from doing arithmetic for
rows outside the active `tile_height`, while keeping outputs bit-identical and
leaving the scheduler, ABI, tile shape, and the separate production Down micro-tile
out of scope.

## Design

The following implementations use the same change:

- `include/kernels/expert_ffn.cuh`: `GateUpSwiGLUMicroTileStridedT`
- `tests/qwen27b_ops/down_accum_workerop.cu`: `DownAccumBody`
- `src/kernels/gemm.cu`: `GemmMicroTile`

For each implementation, the shared A-tile staging loop will load only
`tile_height * BK` elements. Rows past the active tile therefore no longer need to
be zero-filled. The B staging loop remains unchanged because its width and K-edge
guards are independent of the row clamp.

The accumulation keeps the original fully unrolled row loop for a full-height tile.
For a partial tile, it uses a variable row bound clamped by the thread's tile-local
row index; the row loop is deliberately not unrolled. This keeps the 1024-token
control on the original inner loop while allowing short tiles to exit before dead
rows. The existing masked write-out remains unchanged. Since skipped rows are
already zero and never written, active-row arithmetic order and output values remain
unchanged.

## Validation

- Run the existing focused GPU correctness tests for expert FFN and Qwen worker
  operations, including their partial-row cases.
- Run `scripts/run_gates.sh`; record the two expected pre-existing failures only:
  movement T3.2d/T3.2e and coord `granter-urgency-serving`. Investigate any third
  failure against `/proc/loadavg` and use `scripts/bench/coordrep.sh` if needed.
- Build baseline `83830ab` and the candidate using `scripts/bench/buildlib.sh`.
- Run `scripts/bench/runint.sh` with interleaved, rotated arms for 4, 32, 64, and
  1024 tokens in one reservation, reporting median and spread for every arm.
- Treat 1024 tokens as the control: its correctness result and performance should
  remain unchanged apart from measurement noise. Do not delete or regenerate the
  captured reference artifacts under `/data/ljy/issue136-waitlist-scan-bench/`.

No new source-contract gate is added; the existing correctness and benchmark
protocols are the acceptance tests for this performance-only change.
