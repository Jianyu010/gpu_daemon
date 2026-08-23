# Post-#136 per-component profile: where the bottleneck actually is now

**Date:** 2026-08-23
**Library:** `libtapid_profile_py.so` @ `37ca4d7` (`fix/issue136-scan-rework`)
**Node:** gpu_node, 1× L20X `sm_89`, CUDA 13.0, all runs through `gpu run`
**Mode:** `--profile-mode aggregate`, 1 warmup + 3 repeats (2 at 1024), medians below
**Model:** Qwen3.6-27B, revision `6a9e13bd…`, 64 layers, 129 pipeline steps

**This is the first 1024-token core profile that has ever run** — the profile build wedged at
1024 until `37ca4d7`.

> **Read ratios, not absolutes.** These are profile-build numbers. Per-job millisecond figures
> include probe overhead. Job *counts* are exact and structural, and the cross-size comparisons
> are what carry the argument.

---

## 1. What the previous issues fixed — all confirmed retired

| bottleneck | issue | evidence it is gone |
|---|---|---|
| `PreIssue` / `InitScoreboard` serial reset | #122 → #129 | `pre_issue` is **1.29% / 0.89% / 1.21% / 0.14%** of capture at 4/32/64/1024 |
| Worker idle-spin on empty queues (#130 C3) | #130 → #134/#135 | all-workers-idle down to 23–27% at small batch, **2.3%** at 1024 |
| WaitList producer-side linear scan (#130 P2) | #136 P4 | `promotion_cas_failures = 0` at **every** size |
| WaitList consumer scan + readiness reads (#130 C5/C6) | #136 P1/P3 | `promotion_queue_failures = 0`; `promotion_scan` is 3–20% of *one CTA's* time, not a machine cost |

**There is no contention left anywhere on the WaitList / PromotionQueue path.** Zero CAS
failures and zero queue failures across 4/32/64/1024. That line of work is finished.

---

## 2. The finding: 4, 32 and 64 tokens execute a **literally identical** job graph

Every one of the 13 WorkerOPs reports the **same `jobs_seen`** at 4, 32 and 64 tokens, and the
weight-path ops report the same per-job cost:

| op | 4 tok | 32 tok | 64 tok | 1024 tok |
|---|---:|---:|---:|---:|
| `gate_up_swiglu` | 4.289 ms | 4.035 | 4.247 | 3.996 |
| `qwen27b_down_accum` | 9.825 | 9.803 | 10.715 | 10.293 |
| `qwen27b_out_proj_accum` | 3.527 | 3.445 | 3.771 | 3.551 |
| `qwen27b_gdn_input_proj` | 2.731 | 2.501 | 2.759 | 2.799 |
| `qwen27b_qkv_proj` | 2.679 | 2.511 | 2.724 | 2.704 |
| `qwen27b_full_attn_prefill` | 0.367 | 2.490 | 8.683 | **412.661** |

At 1024 every op's job count is **exactly 8×** the 4-token count (1024 / 128 = 8 tiles), except
`gdn_scan` at 1.00× (chunk count is fixed).

So below 128 tokens the system does **the same work for 4 tokens as for 64**. The wall-clock
differences (6.51 / 5.39 / 5.74 s) are scheduling noise, not workload.

### Where the work goes

| tokens | wall | total body | tile-bound | row-scaling | attention | useful CTAs |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 6.509 s | 99.31 CTA-s | **96.64 (97.3%)** | 2.39 (2.4%) | 0.28 (0.3%) | 15.24 / 89 |
| 32 | 5.395 | 98.54 | 91.36 (92.7%) | 5.27 (5.3%) | 1.91 (1.9%) | 18.31 / 89 |
| 64 | 5.743 | 113.78 | 99.25 (87.2%) | 7.87 (6.9%) | 6.67 (5.9%) | 19.85 / 89 |
| 1024 | 60.779 | 3361.08 | 771.88 (23.0%) | 53.81 (1.6%) | **2535.39 (75.4%)** | 55.52 / 89 |

---

## 3. Root cause of the tile-bound flatness: `GemmMicroTile` computes the full 128×128 tile

`src/kernels/gemm.cu`. `Gemm()` *does* clamp the row loop
(`re = min(rb + ROW_DIM_PER_BLOCK, output_row_end)`), so the waste is not there. It is inside
the micro-tile, in two places:

```c
// 1. sA staging loads a FIXED 128 x BK elements regardless of tile_height.
for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
    ...
    sA[k][m] = (global_row < tile_row + tile_height && global_k < K) ? ... : 0.f;
}

// 2. The accumulate loop is fully unrolled with NO row clamp: every thread
//    computes its whole 8x8 accumulator over all 128 rows of the tile.
#pragma unroll
for (uint32_t k = 0; k < BK; k++)
  for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++)      // <- always 8
    for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++)
        acc[r][c] += a * sB[k][t.x * COL_DIM_PER_THREAD + c];
```

Only the **write-out** loop is masked (`if (global_row >= tile_row + tile_height) continue`).
So a 4-token prefill multiplies and accumulates 124 rows of zeroes per tile, per K-step, for
all 64 layers.

| tokens | tile occupancy | CTA-s on the tile-bound path | of which **padding** |
|---:|---:|---:|---:|
| 4 | 4/128 = 3.1% | 96.64 | **93.62 (32× waste)** |
| 32 | 32/128 = 25% | 91.36 | 68.52 (4×) |
| 64 | 64/128 = 50% | 99.25 | 49.62 (2×) |
| 1024 | 128/128 = 100% | 771.88 | 0 |

### A second, independent inefficiency in the same kernel

Even with a full tile the kernel is far off its own scalar roofline. GateUp has K = 5120, so
320 K-steps × 1024 FMA/thread ≈ 328 k FMA-cycles/thread ≈ **~220 µs** at 1.5 GHz — against
**3.996 ms measured at 1024 tokens, where there is no padding at all**. That is ~20× off
scalar SIMT peak, before tensor cores enter the conversation.

Two likely contributors, both in the staging loop:

- the global read `JobInF32(job)[global_row * input_stride + global_k]` has `global_row = i/BK`
  varying per thread, so consecutive lanes read addresses `input_stride` apart — **uncoalesced**;
- the shared store `sA[i%BK][i/BK]` is stride-`ROW_DIM_PER_BLOCK` across lanes, so it takes
  **bank conflicts**, and `sA[BK][128]` has no padding column to break them.

This one applies at **every** token count, including 1024.

---

## 4. The other new cost: wake latency, the bill for #135's backoff

| tokens | `readiness_to_promotion` mean | max | events | all-workers-idle |
|---:|---:|---:|---:|---:|
| 4 | **1.092 ms** | 3.325 ms | 41 888 | 27.1% of capture |
| 32 | **1.082 ms** | 2.046 ms | 41 888 | 26.7% |
| 64 | **1.027 ms** | 2.110 ms | 41 888 | 23.1% |
| 1024 | **2.033 ms** | 54.110 ms | 302 848 | 2.3% |

The mean sits **exactly on #134/#135's 1 ms saturating ceiling**. This is the predicted cost of
the backoff, now measured: a dependency becomes satisfied, and the promoter is asleep for up to
a full ceiling-length before it notices. At 1024 the mean doubles and the tail reaches 54 ms,
because a lagging per-thread backoff compounds with deeper queues.

`JobIssuer` `source_poll` is 96.9 / 97.3 / 97.3 / 90.7% of capture — the issuer is waiting, not
working. That is a *mirror* of the above, not an independent problem: 49 ms/step at 4 tokens,
429 ms/step at 1024.

---

## 5. At 1024 the bottleneck is somewhere else entirely

`qwen27b_full_attn_prefill` is **412.661 ms per job × 6144 jobs = 2535 CTA-s = 75.4%** of all
worker body time. Tile-bound GEMM work is only 23%. Nothing in #122/#129/#130/#134/#136 touched
this path, and it was invisible before `37ca4d7` because the profile build could not reach 1024.

`stage_issue` also appears for the first time as a real cost at 1024: **8.42% (5.10 s)**, versus
0.26–0.34% at 4/32/64. It scales with tile count, so it is the same shape of problem #129 fixed
for `PreIssue`.

---

## 6. Ranked plan

**Small batch (≤128 tokens) — the two items are multiplicative, do them in this order:**

1. **Row-clamp `GemmMicroTile`.** Bound the `r` loop and the `sA` staging by `tile_height`
   instead of `ROW_DIM_PER_BLOCK`. Recovers up to **32×** of **97%** of the work at 4 tokens,
   4× at 32, 2× at 64. Single file, no scheduler involvement, no ABI change. This is #130's
   roofline conclusion ("killing 128-row padding strictly dominates adding TC"), now measured
   directly rather than inferred.
2. **Doorbell for the promoter.** Reset `JobPromoter`'s backoff from `MarkJobFinished` — the
   D5.11 grant-baton shape — so a satisfied dependency wakes the promoter instead of waiting out
   the ceiling. The recoverable envelope is the 23–27% all-workers-idle plus the ~1 ms per
   promotion. **After item 1 this becomes the dominant term**, since removing 32× of the compute
   leaves a machine that is almost purely latency-bound.

**All sizes:**

3. **Fix the `sA` staging loop** — coalesce the global read and pad `sA` to break bank
   conflicts. The kernel is ~20× off its own scalar-SIMT roofline *with a full tile*, so this is
   worth more than tensor cores (#130: Ada TC/SIMT is only 2×).

**Large batch:**

4. **`qwen27b_full_attn_prefill`** at 412 ms/job is 75% of 1024-token work and needs its own
   investigation (flash-style tiling / online softmax). Nothing else at 1024 matters until it
   moves.
5. `stage_issue` at 1024 (8.42%) — CTA-parallel stamping, mirroring #129.

**Not worth further work:** the WaitList / PromotionQueue path. Zero CAS failures and zero queue
failures at every size. #136's remaining acceptance item ("show the per-round HBM traffic drop")
should be closed as not-worth-demonstrating rather than left open.

## Reproduction

```bash
/data/ljy/issue136-rework-bench/profall.sh v1 3
```

Reports in `/data/ljy/issue136-rework-bench/profile-v1/tokens-{0004,0032,0064,1024}/`.
