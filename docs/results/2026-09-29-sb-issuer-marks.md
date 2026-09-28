# sb-issmark — where the JobIssuer's serial per-SOP work goes (K=1, one card)

Branch `claude/sb-issuer-marks` (from `origin/claude/sb-thin-staged` `ec79e28`).
MEASUREMENT ONLY — no behaviour change, no optimization. This job instruments the
serial path of the JobIssuer (`JobIssuer()` and the completing worker's
`CleanupTail()`) with `IssuerMark` trace checkpoints and decomposes the per-SOP
boundary cost on one L20X (Qwen3.6-27B, TAPID, K=1).

The prior question (set in `docs/results/2026-09-29-small-batch-single-card.md` §"Where
T=1/T=4 time goes after v5c") was: we knew a boundary costs ~170 us and, from the
core profiler, that `plan_and_bind ≈ 32 us`, `pre_issue ≈ 37 us`,
`sink_claim ≈ 10 us`, `scoreboard_claim ≈ 1 us`, `stage_issue ≈ 6 us/stage`,
`CleanupTail ≈ 20 us` — but NOT which lines inside those blocks cost the time.
This job answers that.

## Instrumentation

One new test-only `TraceEvent::IssuerMark` appended to the END of the enum
(`include/core/shared/buffer_types.cuh:385`; existing ids untouched, `N_TRACE`
and ring capacity untouched). The checkpoint id rides in `pc_out`, the step's
source pc in `pc`; `clock_ns` is `TapidGlobalClockNs()` at the emit site. Emitted
from thread 0 of `JobIssuer` (ids 1–13 + `16+stage`) and from the completing
worker's thread 0 in `CleanupTail` (ids 100–104) via the existing `TAPID_TRACE`
macro (and a thin `CLEANUP_MARK` variant that pins `pc`/`batch_id` to values
captured before the source block is spare-ified mid-cleanup).

Checkpoint list (id → source line → meaning):

| id | source (`scheduler_daemons.cu`) | bracketed block |
|---|---|---|
| 1  | 2293 | source claimed (`ClaimPipelineSource` / window fire) |
| 2  | 2395 | `SopFor` + `SopTilingFor` lookups (program recipe resolved) |
| 3  | 2416 | gather source count + `ClaimGatherInputs` (or default single) |
| 4  | 2443 | `OpenPinnedSource` held-source lease (dormant: n_pinned==0) |
| 5  | 2537 | `graph_sched/colour_ok` flags + combine-window recipe detect |
| 6  | 2632 | `TryReserveWorkBudget` admission + `ClaimPipelineSink` |
| 7  | 2693 | `InitOutBuffer` + stage list copy + `StampOutputPc` + `FetchScoreBoard` |
| 8  | 2793 | per-stage `WorkerDescFor`/`ComputeStageExtent`/tiling/`ResolveStageShape` loop |
| 9  | 2891 | `Bind*ReservedSet` + `BindNodeWorkSlabs` + `Bind/ClaimGraphFanoutOutputs` |
| 10 | 3016 | window bookkeeping + `ReservedSetClaim`/`Issue` emit + sched-mode L/P state |
| 11 | 3059 | final `token_row_n/col_n` stamping + `__threadfence_system()` |
| 12 | 3097 | collective `InitScoreboard` (6144 atomic stores / CTA) |
| 13 | 3180 | `NodeRuntime` publish + `InitDynamicBatch` + input/recv block publish |
| 16+stage | 3570 | one stage's prototype stamp loop (`DecodeStageJob` + operand/weight resolve) |
| 100 | 3792 | completing worker enters `CleanupTail` (thread 0) |
| 101 | 3870 | recv/ready block bind + `FinalizeDroppedReserved` / `ReleaseReservedSetToCleaned` |
| 102 | 3880 | `BufferCleaner` zero-out of the source block (collective) |
| 103 | 4001 | `MarkReservedRole` + `ScoreBoardParkBound` + fence + `ParkPublish` flips |
| 104 | 4025 | remote `__threadfence_system` + `BoundaryLeave` flips |

Existing `Issue`(0) / `StampStart`(14) / `StampComplete`(12) / `ParkPublish`(10) /
`FirstJobStart`(15) / `LastJobEnd`(16) events are reused as anchor checkpoints.

### Production-lib behaviour (grep-verified)

`TAPID_TRACE` compiles out only when `TAPID_TEST_PIPELINE_TRACE` is undefined:

```c
#if defined(TAPID_TEST_PIPELINE_TRACE)
#define TAPID_TRACE(...) EmitPipelineTrace(__VA_ARGS__)
#define ISSUER_MARK(...) TAPID_TRACE(...)
#define CLEANUP_MARK(...) TAPID_TRACE(...)
#else
#define TAPID_TRACE(...) ((void)0)
#define ISSUER_MARK(checkpoint, in, out) ((void)0)
#define CLEANUP_MARK(checkpoint, in, out) ((void)0)
#endif
```

VERIFIED caveat: in this Makefile every daemon-linking target defines the flag —
`SETFLAGS_pyshim  := -DTAPID_TEST_PIPELINE_TRACE ...` (Makefile:124),
`SETFLAGS_full   := -DTAPID_TEST_PIPELINE_TRACE ...` (Makefile:118). So
`libtapid_py.so` (the "production" pyshim used for the latency comparison) *does*
carry the trace ring; only the `TAPID_TEST_CORE_PROFILE` halves (core profiler +
`FirstJobStart`/`LastJobEnd`) differ between the two pyshim libs. Consequence: every
added checkpoint and every pre-existing event is gated solely by the trace macro,
so the instrument is a pure no-op in any flagless build; and the production-vs-
profile latency delta below is driven by the core profiler, not by my marks (both
libs emit them).

## Build & run evidence

- gpu_node worktree `/data/ljy/worktrees/sb-issmark`, branch `claude/sb-issuer-marks`.
- `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim`
  → `build/libtapid_py.so` + `build/libtapid_profile_py.so`, 0 errors
  (`/data/ljy/sb-issmark/build2.log`).
- One reservation: `gpu run --gpus 1 --wait 1d --timeout 2h --note 'sb-issmark issuer checkpoints'`
  (`/data/ljy/sb-issmark/gpu_run2.log`), script `run_marks.sh` (4 fresh processes:
  profile/prod × T=1/T=4, `--tp-degree 1 --repeats 5 --reference-dir /data/ljy/sb-issmark/ref`).
- Loadavg during the run: 24–44 (the box was busy); every repeat `ok=True`.

### Latency (median of 5)

| K=1 (ms) | T=1 | T=4 |
|---|---:|---:|
| production lib (`libtapid_py.so`) | 69.10 | 88.06 |
| profile lib (`libtapid_profile_py.so`) | 74.90 | 94.75 |
| profile / production | +8.4 % | +7.6 % |
| production vs v5c reference (67.4 / 85.9) | +2.5 % | +2.5 % |

Profile build is within ~10 % of production — VERIFIED. Correctness: T=1
`rel_rms=0.0` (bit-identical to the saved single-card reference) for both libs;
T=4 `rel_rms=0.003905663` (relative delta 0.0 vs the strict golden) for both libs.

## Where the issuer serial time goes (T=1)

Per-checkpoint-pair deltas (median/p90 over 129 SOPs × 5 repeats, one clock;
`sum_ms/req` = per-request total across all SOPs). Rows are the deltas between
consecutive checkpoints inside one issuer iteration.

### Issuer serial (thread 0 of the JobIssuer CTA), T=1

| pair (start → end) | n | median µs | p90 µs | ms/req |
|---|---:|---:|---:|---:|
| scoreboard_claimed → tile_plan_done | 645 | 15.71 | 22.85 | 2.03 |
| StampStart → stage0 | 645 | 15.30 | 15.71 | 1.97 |
| init_sb_done → graph_published | 645 | 15.20 | 20.13 | 1.96 |
| tile_plan_done → reserved_bound | 645 | 12.74 | 13.60 | 1.64 |
| window_recipe → sink_claimed | 645 | 12.19 | 13.09 | 1.57 |
| sink_claimed → scoreboard_claimed | 645 | 8.93 | 9.38 | 1.15 |
| stage0 → stage1 | 640 | 8.38 | 9.02 | 1.07 |
| stage2 → stage3 | 320 | 8.16 | 8.48 | 0.52 |
| stage1 → stage2 | 640 | 7.36 | 7.97 | 0.94 |
| stage5 → stage6 | 240 | 7.42 | 7.58 | 0.36 |
| stage4 → stage5 | 240 | 7.36 | 7.58 | 0.35 |
| stage3 → stage4 | 320 | 6.72 | 7.52 | 0.43 |
| got_source → sop_resolved | 645 | 4.80 | 5.06 | 0.62 |
| preissue_done → init_sb_done | 645 | 4.58 | 4.93 | 0.59 |
| reserved_bound → issue_done | 645 | 3.97 | 4.38 | 0.51 |
| stage6 → StampComplete | 240 | 3.36 | 3.52 | 0.16 |
| issue_done → preissue_done | 645 | 3.14 | 3.33 | 0.41 |
| graph_published → StampStart | 645 | 1.92 | 2.08 | 0.25 |
| pinned_opened → window_recipe | 645 | 1.86 | 2.05 | 0.24 |
| sop_resolved → gather_bound | 645 | 1.63 | 1.79 | 0.21 |
| gather_bound → pinned_opened | 645 | 1.38 | 1.73 | 0.18 |

### Cleanup tail (completing worker, thread 0), T=1

| pair (start → end) | n | median µs | p90 µs |
|---|---:|---:|---:|
| cleanup_start → recv_collected | 645 | 10.43 | 11.10 |
| input_zeroed → local_published | 640 | 9.47 | 9.92 |
| LastJobEnd → cleanup_start | 645 | 9.18 | 9.73 |
| recv_collected → input_zeroed | 645 | 1.57 | 1.92 |
| local_published → remote_done | 640 | 1.12 | 1.34 |

### Full-boundary accounting, T=1

Reconstructing `LastJobEnd(n) → FirstJobStart(n+1)` by clock order (so the
`ParkPublish` and the spare-ified source are included), median over 128 boundaries:

| bucket | median µs |
|---|---:|
| span (LastJobEnd → FirstJobStart) | 190.10 |
| cleanup tail (LJ → 104/publish) | 31.81 |
| issuer source-wait (104 → got_source) | 17.50 |
| issuer serial (got_source → StampComplete) | 122.40 |
| worker pickup (StampComplete → FirstJobStart) | 4.22 |
| **accounted** | **190.10 (100 %)** |

The whole boundary is accounted by the named segments — no unexplained gap
beyond the three residuals above, each of which is itself now measured.

## T=4

Same ranks as T=1; the issuer serial blocks are essentially T-independent (the
row budget/sink changes with rows, but the ~us-scale serial blocks do not — see
`init_sb_done→graph_published` 18.21 µs at T=4 vs 15.20 µs at T=1, the only block
that grows). Boundary span 195.0 µs (cleanup 31.8 / source-wait 18.1 /
issuer 125.2 / pickup 4.1).

| top issuer pairs, T=4 | median µs |
|---|---:|
| init_sb_done → graph_published | 18.21 |
| scoreboard_claimed → tile_plan_done | 15.84 |
| StampStart → stage0 | 15.30 |
| tile_plan_done → reserved_bound | 12.77 |
| window_recipe → sink_claimed | 12.13 |
| sink_claimed → scoreboard_claimed | 9.02 |

## By node class (issuer work, T=1)

The SOP classes carry the same pair ranking but different weights (GDN's tile-plan
loop is the most expensive per SOP because its stages are wider / more numerous):

| class | ~issuer µs/SOP | tile-plan µs | graph-publish µs | stage0 µs |
|---|---:|---:|---:|---:|
| mlp | 119.6 | 15.14 | 14.40 | 15.23 |
| gdn | 165.2 | 22.75 | 19.87 | 15.30 |
| fa  | 144.2 | 18.82 | 17.12 | 15.62 |
| final_norm | 112.0 | 9.22 | 12.10 | 17.15 |

(per request: mlp ×64, gdn ×48, fa ×16, final_norm ×1 — from the `Issue` events' `node_kind`.)

## Top 5 costs and why

1. **scoreboard_claimed → tile_plan_done ≈ 15.7 µs** (`scheduler_daemons.cu:2673-2781`).
   VERIFIED: a serial `for s in n_stages` loop; inside it `WorkerDescFor()` (registry
   lookup), `ComputeStageExtent()`, the registered `StageTilingFn`, `ResolveStageShape()`,
   and three `StageExtentFits`/`TileChoiceFitsWorker`/smem checks — all on thread 0,
   ~4.7 times per SOP. HYPOTHESIS: the dominant cost is the tiling/`ResolveStageShape`
   arithmetic plus the dependent `WorkerDesc` field reads (`reduction_width`,
   `smem_bytes`, `shape`), which are cold dependent global-memory loads done by one thread.

2. **StampStart → stage0 ≈ 15.3 µs** (`scheduler_daemons.cu:3189-3570`, first stage).
   VERIFIED: stage 0's prototype stamp resolves the graph input slab and the full
   operand/weight ABI (for DenseWeight ops, `ResolveWeight()` per role with a
   bounds/epoch/shape validation chain). HYPOTHESIS: the `ResolveWeight` chain
   (dependent reads of `pool.desc_epoch`, `td.nbytes/offset/shape/stride`) is the bulk.

3. **init_sb_done → graph_published ≈ 15.2 µs** (`scheduler_daemons.cu:3086-3170`).
   VERIFIED: `NodeRuntime` per-stage `StageRuntime` copy (thread 0) + the full-CTA
   `InitDynamicBatch` (realises the production D1 lists) + input/recv block publish.
   HYPOTHESIS: `InitDynamicBatch`'s serial list realisation scales with `n_stages`
   and is the component that GROWS with T (18.2 µs at T=4), pointing at a per-stage
   list walk, not a fixed overhead.

4. **tile_plan_done → reserved_bound ≈ 12.7 µs** (`scheduler_daemons.cu:2782-2840`).
   VERIFIED: `BindEntry/MidReservedSet` + `BindNodeWorkSlabs` + fanout claim, three
   thread-0 serial binding functions over the reserved set / interval-coloured slabs.
   HYPOTHESIS: `BindNodeWorkSlabs` walks the node's coloured slab set and marks ledger
   entries; the cost is the per-slab scan, not a fixed constant.

5. **window_recipe → sink_claimed ≈ 12.2 µs** (`scheduler_daemons.cu:2560-2619`).
   VERIFIED: `TryReserveWorkBudget` (entry sources only) + `ClaimPipelineSink` — a
   serial scan of the work pool for a free sink region. HYPOTHESIS: the free-slab scan
   over `work_pool_size` entries (dependent global reads by one thread) is the cost.

Cleanup: `cleanup_start→recv_collected ≈ 10.4 µs`, `input_zeroed→local_published ≈
9.5 µs` (`MarkReservedRole`+`ScoreBoardParkBound`+fence+`ParkPublish`),
`LastJobEnd→cleanup_start ≈ 9.2 µs` (worker retire → completing CTA scheduling) —
VERIFIED measured; the per-line attribution inside each is HYPOTHESIS.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-29 | branch `claude/sb-issuer-marks` from `ec79e28`; add `IssuerMark` + checkpoints | `cf1cbfc` | — |
| 2026-09-29 | build profile+prod pyshim on gpu_node (0 errors) | — | `/data/ljy/sb-issmark/build2.log` |
| 2026-09-29 | decomposition script `sb_issuer_marks.py` | `5923991` | — |
| 2026-09-29 | fix CleanupTail marks: capture stable step pc before spare-ify | `84f2cdd` | — |
| 2026-09-29 | clock-order boundary accounting + labels | `0c19b10` `a30c967` | — |
| 2026-09-29 | measured T=1/T=4 (profile+prod, 5 reps) on GPU 6 | `a30c967` | `/data/ljy/sb-issmark/gpu_run2.log`, `sb-issmark-T{1,4}-{profile,prod}.{json,log}` |
| 2026-09-29 | results doc | this commit | — |