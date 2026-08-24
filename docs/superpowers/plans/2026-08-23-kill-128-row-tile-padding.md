# Kill 128-Row Tile Padding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove dead rows from the A-tile staging and accumulation work in the three issue #139 item 1 micro-tile implementations without changing active-row output values.

**Architecture:** Keep the existing 128-row shared-memory allocation, tile traversal, B staging, synchronization, and masked stores. Bound A staging by `tile_height`; keep the original fixed, unrolled accumulation loop for full-height tiles, and use a non-unrolled variable row bound for partial tiles.

**Tech Stack:** CUDA C++, nvcc `sm_89`, Make, shell gate harness, `scripts/bench/buildlib.sh`, and interleaved `scripts/bench/runint.sh`.

---

### Task 1: Establish the implementation baseline

**Files:**
- Read: `include/kernels/expert_ffn.cuh`
- Read: `tests/qwen27b_ops/down_accum_workerop.cu`
- Read: `src/kernels/gemm.cu`

- [ ] **Step 1: Confirm the branch and clean state**

Run:

```bash
git status --short --branch
git rev-parse --short HEAD
```

Expected: branch `codex/issue139-kill-128-row-padding` and clean status after the plan commit.

- [ ] **Step 2: Confirm all three fixed staging bounds and unrolled row loops are present**

Run:

```bash
rg -n 'ROW_DIM_PER_BLOCK \\* (BK|kBK)|ROW_DIM_PER_THREAD|#pragma unroll' \
  include/kernels/expert_ffn.cuh \
  tests/qwen27b_ops/down_accum_workerop.cu \
  src/kernels/gemm.cu
```

Expected: the three named implementations show fixed `ROW_DIM_PER_BLOCK * BK`/`kBK` A staging and fixed `ROW_DIM_PER_THREAD` accumulation before the edit.

### Task 2: Clamp the production GateUp micro-tile

**Files:**
- Modify: `include/kernels/expert_ffn.cuh:124-208`

- [ ] **Step 1: Bound GateUp A staging by the active row count**

In `GateUpSwiGLUMicroTileStridedT`, change only the A staging loop and its load guard to:

```cpp
        for (uint32_t i = t.linear_id; i < tile_height * BK; i += t.stride) {
            uint32_t m = i / BK;   // row within tile
            uint32_t k = i % BK;   // k within this BK block
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            ElemStore(sA, k * ROW_DIM_PER_BLOCK + m,
                      global_k < K
                          ? ElemLoad(X, (uint64_t)global_row * input_stride + global_k) : 0.f);
        }
```

Keep the existing B staging loop and both `__syncthreads()` calls unchanged.

- [ ] **Step 2: Clamp both GateUp accumulators by tile height**

Immediately before the `k_base` loop, add the thread-local row start:

```cpp
    const uint32_t thread_row_beg = t.y * ROW_DIM_PER_THREAD;
```

For a full-height tile, retain the existing unrolled `r` loop. For a partial tile,
use a variable row bound and do not attach `#pragma unroll` to that loop:

```cpp
            for (uint32_t r = 0;
                 r < ROW_DIM_PER_THREAD && thread_row_beg + r < tile_height;
                 r++) {
                const float a = ElemLoad(sA, k * ROW_DIM_PER_BLOCK + thread_row_beg + r);
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    accg[r][c] += a * ElemLoad(sBg, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
                    accu[r][c] += a * ElemLoad(sBu, k * COL_DIM_PER_BLOCK + t.x * COL_DIM_PER_THREAD + c);
                }
            }
```

Leave the write-out guard unchanged.

### Task 3: Apply the same clamp to the two Qwen GEMM implementations

**Files:**
- Modify: `tests/qwen27b_ops/down_accum_workerop.cu:68-132`
- Modify: `src/kernels/gemm.cu:7-80`

- [ ] **Step 1: Clamp `DownAccumBody` A staging and row accumulation**

Use the same structure as GateUp, with `kBK` and `sA`/`sB` indexing:

```cpp
    const uint32_t thread_row_beg = t.y * ROW_DIM_PER_THREAD;

    for (uint32_t k_base = 0; k_base < K; k_base += kBK) {
        for (uint32_t i = t.linear_id; i < tile_height * kBK; i += t.stride) {
            uint32_t m = i / kBK;
            uint32_t k = i % kBK;
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k * ROW_DIM_PER_BLOCK + m] =
                global_k < K ? H[(uint64_t)global_row * ctx.in_stride + global_k] : 0.f;
        }

        // Keep B staging, synchronization, and the rest of the body unchanged.
```

Use the same full-tile/partial-tile accumulation split, with the partial row loop
bounded by `tile_height` and not unrolled. Keep the residual epilogue unchanged.

- [ ] **Step 2: Clamp `GemmMicroTile` A staging and row accumulation**

Add `const uint32_t thread_row_beg = t.y * ROW_DIM_PER_THREAD;` before the K loop. Change its A staging loop to:

```cpp
        for (uint32_t i = t.linear_id; i < tile_height * BK; i += t.stride) {
            uint32_t m = i / BK;
            uint32_t k = i % BK;
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k][m] = global_k < K
                       ? JobInF32(job)[(uint64_t)global_row * job->input_stride + global_k]
                       : 0.f;
        }
```

Use the same full-tile/partial-tile row loop split; leave B staging, barriers, and
masked writes unchanged.

- [ ] **Step 3: Review the three implementations for consistency**

Run:

```bash
git diff --check
git diff -- include/kernels/expert_ffn.cuh tests/qwen27b_ops/down_accum_workerop.cu src/kernels/gemm.cu
```

Expected: only the three named implementations change; no `#pragma unroll` is attached to a variable-bound partial row loop; no dynamic shared-memory offsets or output guards change.

### Task 4: Build and run correctness validation

**Files:**
- Read: `scripts/run_gates.sh` logs under `build/gate_logs/`

- [ ] **Step 1: Build the focused CUDA correctness targets**

Run with CUDA on the reserved GPU path and CUDA on `PATH`:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j24 ARCH=sm_89 expert-ffn-test qwen27b-kernel-test
```

Expected: both targets compile successfully.

- [ ] **Step 2: Run the focused correctness binaries**

Run:

```bash
gpu run --gpus 1 --wait 60m --timeout 20m --note "issue139 focused correctness" -- \
  bash -lc 'cd /data/ljy/software/gpu_daemon && ./build/expert_ffn_test && ./build/qwen27b_kernel_test'
```

Expected: `expert_ffn_test: PASS` and every selected Qwen golden case passes, including partial-row cases.

- [ ] **Step 3: Run the full gate sweep**

Run:

```bash
gpu run --gpus 4 --wait 60m --timeout 60m --note "issue139 gate sweep" -- \
  bash -lc 'cd /data/ljy/software/gpu_daemon && PATH=/usr/local/cuda/bin:$PATH scripts/run_gates.sh --arch sm_89'
```

Expected: exactly the known pre-existing failures: movement T3.2d/T3.2e and coord `granter-urgency-serving`. If a third failure appears, record `/proc/loadavg` before deciding whether to rerun; use `scripts/bench/coordrep.sh` for coord attribution.

### Task 5: Build baseline/candidate libraries and run the required A/B measurements

**Files:**
- Read: `scripts/bench/README.md`
- Read: `/data/ljy/issue136-rework-bench/` outputs; do not modify `/data/ljy/issue136-waitlist-scan-bench/`

- [ ] **Step 1: Build both arms from the required commits**

After committing the implementation, run unreserved:

```bash
scripts/bench/buildlib.sh base 83830ab
scripts/bench/buildlib.sh cand HEAD
```

Expected: both libraries are copied to `/data/ljy/issue136-rework-bench/libs/` and each build prints its commit and library prefix hash.

- [ ] **Step 2: Run interleaved 4-token A/B**

```bash
L=/data/ljy/issue136-rework-bench/libs
ARMTMO=420 scripts/bench/runint.sh issue139-0004 0 3 \
  base=$L/base.so cand=$L/cand.so
```

- [ ] **Step 3: Run interleaved 32-token A/B**

```bash
ARMTMO=420 scripts/bench/runint.sh issue139-0032 1 3 \
  base=$L/base.so cand=$L/cand.so
```

- [ ] **Step 4: Run interleaved 64-token A/B**

```bash
ARMTMO=420 scripts/bench/runint.sh issue139-0064 2 3 \
  base=$L/base.so cand=$L/cand.so
```

- [ ] **Step 5: Run the 1024-token control**

```bash
PROMPTS=/data/ljy/issue136-waitlist-scan-bench/prompts-1024.json \
REFDIR=/data/ljy/issue136-waitlist-scan-bench/reference-1024 \
ARMTMO=900 scripts/bench/runint.sh issue139-1024 0 3 \
  base=$L/base.so cand=$L/cand.so
```

For every invocation, report each arm's median, min, max, spread, `correct`, and `rel_rms`. Do not compare wall-clock values across these four reservations; compare only base vs candidate within each invocation. Expected exact correctness values are `0.003905655` at 4, `0.003859081` at 32, `0.004228615` at 64, and `0.01922715` at 1024.

### Task 6: Final review and handoff

**Files:**
- Review: `include/kernels/expert_ffn.cuh`
- Review: `tests/qwen27b_ops/down_accum_workerop.cu`
- Review: `src/kernels/gemm.cu`

- [ ] **Step 1: Verify the final diff and commit**

Run:

```bash
git diff --check
git status --short
git diff 83830ab..HEAD --stat
git diff 83830ab..HEAD -- include/kernels/expert_ffn.cuh tests/qwen27b_ops/down_accum_workerop.cu src/kernels/gemm.cu
```

Expected: the only implementation changes are the three named micro-tiles, plus the design/plan documentation commits.

- [ ] **Step 2: Report evidence and stop at issue #139 item 1**

Summarize focused correctness, gate counts/failures, A/B medians and spreads, exact `rel_rms` values, the 1024 control result, and any load-related caveat. Do not implement issue #139 items 2 or 3.
