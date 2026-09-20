# Issue 172 PR2 Non-GEMM Tiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use the PR1 body measurements to reduce fixed per-job overhead in GDN pointwise stages and permit legal per-head reduction tiles without changing the `StageDirective` ABI.

**Architecture:** Add a trailing, registry-only `reduction_width` contract to `KernelDescriptor`. Generic shape validation accepts partial RowReduce column tiles only when the descriptor declares a reduction unit and the SOP tiling choice is unit-aligned. Qwen SOP tiling selects four-to-eight-row pointwise jobs and retains full-width output for reductions until the body has a legal aligned reduction tile. Worker bodies remain unaware of scheduler policy.

**Tech Stack:** CUDA C++17, host/device-copyable descriptors, Qwen SOP tiling functions, CUDA unit tests, Python source contracts, and `sm_89` GPU gates.

---

### Task 1: Add the reduction-width descriptor contract

**Files:**
- Modify: `include/tapid/worker_op.cuh`
- Modify: `include/tapid/stage_tiling.cuh`
- Modify: `include/core/host_side/graph_builder.cuh`
- Modify: `include/core/device_side/daemon/graph_orchestration.cuh`
- Modify: `src/core/device_side/daemon/graph_orchestration.cu`
- Modify: `src/core/device_side/daemon/scheduler_daemons.cu`
- Test: `tests/ut/core/runtime_shape_test.cu`

- [ ] **Step 1: Add failing contract assertions**

  Extend `runtime_shape_test.cu` with a RowReduce descriptor whose `reduction_width` is 128. Assert that `{tile_rows=4,tile_cols=256}` is accepted for a 6144-column stage, `{4,192}` is rejected, and a descriptor with `reduction_width=0` still rejects `{4,256}` for RowReduce.

- [ ] **Step 2: Run the focused CUDA test and confirm the new assertions fail**

  Run on `gpu_node`:

  ```text
  PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 runtime-shape-test
  ```

  Expected: the new reduction-width checks fail until the descriptor and shape validators are implemented.

- [ ] **Step 3: Extend `KernelDescriptor` without changing `StageDirective`**

  Add this trailing field after `expert_matrix_base` so all existing aggregate initializers retain zero as the default:

  ```cpp
  // RowReduce may be split only on an integer number of these units.
  // Zero preserves the legacy full-width reduction contract.
  uint32_t reduction_width;
  ```

  Update `TileChoiceFitsWorker` so RowReduce choices obey:

  ```cpp
  if (desc.shape == StageShape::RowReduce) {
      if (desc.reduction_width == 0u) return choice.tile_cols == cols;
      if (choice.tile_cols == 0u || choice.tile_cols % desc.reduction_width != 0u)
          return false;
  }
  ```

  Also reject a nonzero reduction width larger than `cols` and reject `cols == 0` before taking the modulus.

- [ ] **Step 4: Let runtime shape validation use the descriptor contract**

  Add an optional `reduction_width` argument to `ResolveStageShape`. Keep the default `0u` so existing SDK callers retain full-width RowReduce behavior. Replace the unconditional RowReduce `tile_cols == cols` check with:

  ```cpp
  if (shape == StageShape::RowReduce) {
      if (reduction_width == 0u && choice.tile_cols != cols) return out;
      if (reduction_width != 0u &&
          (reduction_width > cols || choice.tile_cols % reduction_width != 0u))
          return out;
  }
  ```

  Pass `desc->reduction_width` from host graph construction, the device scheduler's `WorkerDescLookup`, and `StageRuntime`. Add `uint32_t reduction_width` to `StageRuntime`; populate it alongside `choice` in `JobIssuer` and use it in `InitDynamicBatch` and `InitGraphInstance`.

- [ ] **Step 5: Run focused host tests and source checks**

  Run:

  ```text
  python3 -m pytest -q -p no:cacheprovider tests/ut/python/test_gdn_sop_source.py
  bash tests/ut/source_contracts/core_model_boundary.sh
  ```

  Then rebuild and run `runtime-shape-test` on `gpu_node`; expected result is zero failures.

- [ ] **Step 6: Commit the descriptor contract**

  ```text
  git add include/tapid/worker_op.cuh include/tapid/stage_tiling.cuh include/core/host_side/graph_builder.cuh include/core/device_side/daemon/graph_orchestration.cuh src/core/device_side/daemon/graph_orchestration.cu src/core/device_side/daemon/scheduler_daemons.cu tests/ut/core/runtime_shape_test.cu
  git commit -m "feat(tiling): declare reduction-width worker contracts"
  ```

### Task 2: Add measured Qwen non-GEMM tiling policies

**Files:**
- Modify: `models/sop/qwen3_6_27b_dense/qwen_tiling.cuh`
- Modify: `models/sop/qwen3_6_27b_dense/gdn_sop.cu`
- Modify: `models/sop/qwen3_6_27b_dense/fa_sop.cu`
- Modify: `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`
- Test: `tests/ut/core/runtime_shape_test.cu`
- Test: `tests/ut/python/test_gdn_sop_source.py`

- [ ] **Step 1: Add host/device policy tests**

  Include `qwen_tiling.cuh` in `runtime_shape_test.cu` and assert:

  - `GdnConvTiling` and `GdnScanPrepTiling` choose `tile_cols == 256` and no more than eight rows for 4/32/64-row inputs.
  - `GdnGateNormTiling` and `QkNormTiling` preserve the full logical width and batch rows in groups of at most eight.
  - Every chosen row-reduction column width is divisible by its descriptor's reduction unit.

- [ ] **Step 2: Implement the pointwise policy**

  Add a shared helper in `qwen_tiling.cuh`:

  ```cpp
  __host__ __device__ inline uint32_t PointwiseRows(uint32_t rows)
  {
      return rows == 0u ? 1u : (rows < 8u ? rows : 8u);
  }
  
  __host__ __device__ inline bool PointwiseTiling(
      const tapid::TileQuery& q, tapid::TileChoice* out)
  {
      if (out == nullptr || q.cols == 0u || q.shape != StageShape::Uniform)
          return false;
      *out = tapid::TileChoice{PointwiseRows(q.rows), 256u};
      return true;
  }
  ```

  Use it for GDN `GdnConvSiLU` and `GdnScanPrep`. The 256-column tile matches the body benchmark's legal comparison tile and stays under the existing descriptor element limits.

- [ ] **Step 3: Implement reduction-aware policies**

  Add `ReductionTiling(q, reduction_unit, out)` that returns `tile_rows=min(rows,8)` and `tile_cols=cols`; the full-width choice is intentionally conservative while making the descriptor contract available for later narrower candidates. Use it for `GdnGateNorm` with unit 128 and `QkNormRope` with unit 256. The unit is checked by `TileChoiceFitsWorker`, not encoded in `StageDirective`.

- [ ] **Step 4: Register policies at the exact SOP stages**

  Change `REGISTER_GDN_TILING` stage slots to:

  ```text
  D1Tiling, GdnInputTiling, PointwiseTiling, PointwiseTiling,
  D1Tiling, ReductionTiling<128>, OutProjTiling
  ```

  Change `REGISTER_FA_TILING` stage slot 2 from `D1Tiling` to `ReductionTiling<256>`. Keep `gdn_scan` unchanged because it remains sequence-wide and explicitly excluded by the design.

- [ ] **Step 5: Declare descriptor units**

  Set `qwen27b::desc::GdnGateNorm.reduction_width = 128u` and `qwen27b::desc::QkNormRope.reduction_width = 256u`; leave all other descriptors zero. Add source-contract assertions that the two declarations exist and `GdnScan` remains `StageShape::Sequence`.

- [ ] **Step 6: Build the body and graph tests**

  Run on `gpu_node`:

  ```text
  PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 runtime-shape-test graph-builder-test graph-runtime-test qwen27b-kernel-test
  ```

  Expected: all four binaries exit zero.

- [ ] **Step 7: Commit PR2 implementation**

  ```text
  git add models/sop/qwen3_6_27b_dense/qwen_tiling.cuh models/sop/qwen3_6_27b_dense/gdn_sop.cu models/sop/qwen3_6_27b_dense/fa_sop.cu models/model_assembly/qwen3_6_27b_dense/model_spec.cuh tests/ut/core/runtime_shape_test.cu tests/ut/python/test_gdn_sop_source.py
  git commit -m "perf(qwen): batch non-gemm stage tiles"
  ```

### Task 3: Validate PR2 performance and correctness

**Files:**
- Create: `docs/results/2026-09-21-issue172-pr2-non-gemm-tiling.md`
- Create: `docs/results/2026-09-21-issue172-pr2-non-gemm-tiling-summary.json`

- [ ] **Step 1: Run the body shape matrix on the PR2 branch**

  Rebuild `op-body-bench` and rerun the PR1 seven-operation matrix at 4/32/64 rows with three rounds. Preserve raw CSV and parse it with `op_body_report.py`.

- [ ] **Step 2: Run interleaved E2E A/B captures**

  Run profile-off and aggregate mode at 4/32/64 tokens with one warmup and at least four measured repetitions when GPU availability permits. Record correctness, trace count, dropped/wrapped state, and critical-path medians. Add 1024 and 10000 only if the current reference artifacts and runtime timeout permit; do not claim long-prefill improvement from PR2's non-GEMM change.

- [ ] **Step 3: Run the complete PR2 verification set**

  Run the full Python suite, source contracts, selected single-GPU gates, and `scripts/run_gates.sh --arch sm_89`. Compare against PR1 for correctness and report any wall-time change as an interleaved measurement, not a causal claim.

- [ ] **Step 4: Write and commit PR2 evidence**

  Include branch/commit, library hash, GPU/CUDA, exact commands, raw paths, chosen tile shapes, and measured before/after job counts. Commit:

  ```text
  git commit -m "docs(issue172): record non-gemm tiling evidence"
  ```

### Task 4: Push PR2 and create the PR3 starting point

- [ ] **Step 1: Run `git diff --check`, local tests, and `git status --short`**
- [ ] **Step 2: Push `codex/issue-172-non-gemm-tiling`**
- [ ] **Step 3: Create ready PR2 targeting `codex/issue-172-profile-non-gemm`**
- [ ] **Step 4: Attach PR2 and update issue #172 with tile counts and evidence**
- [ ] **Step 5: Create local branch `codex/issue-172-issuer-handoff` from PR2 HEAD**
