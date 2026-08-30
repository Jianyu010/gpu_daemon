# Issue 151 Row-group Weight Reuse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep row-group jobs for the same weight-column region concurrent so L2 can serve repeated weight reads, without changing graph topology or the job ABI.

**Architecture:** Extend the existing worker-rotated frontier scan to select a
rotated rank among the bits that are actually ready. A focused CUDA contract
proves that 80 first claims are balanced across eight long-lived root lists;
the implementation changes only the private frontier selection helper.

**Tech Stack:** CUDA C++17, `cuda::atomic`, Make, pytest, `gpu run` on `gpu_node`, and the repository's interleaved real-model benchmark harness.

---

### Task 1: Prove row-list convergence with a failing runtime contract

**Files:**
- Modify: `tests/graph_runtime_test.cu`

- [x] **Step 1: Add a one-claim-per-worker kernel**

```cpp
__global__ void AcquireOneByRotationKernel(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t* list_hits)
{
    if (threadIdx.x != 0u) return;
    WorkerCtx w{};
    uint32_t list = UINT32_MAX, tile = UINT32_MAX;
    if (tapid::graph::AcquireJob(
            sb, graph, blockIdx.x, w, &list, &tile)) {
        atomicAdd(&list_hits[list], 1u);
    }
}
```

- [x] **Step 2: Add the distribution assertion**

After full-row `InitBatch`, set each root's `n_jobs_expected` above
`kWorkerCtas`, launch `AcquireOneByRotationKernel<<<kWorkerCtas, 32>>>`, and
assert that all claims are accounted for and the eight stage-zero row-list hit
counts differ by at most one.

- [x] **Step 3: Run the focused gate on `gpu_node` and verify RED**

Run:

```bash
gpu run --gpus 1 --wait 60m --timeout 20m -- bash -lc \
  'cd /data/ljy/worktrees/codex-issue151-candidate && \
   ./scripts/run_gates.sh --arch sm_89 --gpus "0" --only graph_runtime'
```

Expected: the new distribution assertion fails because all claims select the
lowest ready row list.

### Task 2: Rotate ready-bit selection within a frontier word

**Files:**
- Modify: `src/graph_orchestration.cu`
- Test: `tests/graph_runtime_test.cu`

- [x] **Step 1: Implement the minimal selection change**

Inside `FrontierPop`, preserve word rotation and select
`(rotation / kFrontierWords) % popcount(bits)` from the currently ready set.
Do not change `AcquireJob`, cached-list handling, retirement, or memory ordering.

- [x] **Step 2: Run the focused gate and verify GREEN**

Run the Task 1 command. Expected: `graph_runtime` passes, including exactly-once,
work-first, cross-scoreboard, and the new eight-list distribution contract.

- [x] **Step 3: Run local source/Python contracts**

```bash
bash tests/graph_completion_order_contract.sh
PYTHONPATH=python python3 -m pytest -q python/tests/test_core_profile.py \
  python/tests/test_bench_pipeline_layers.py
```

Expected: all selected contracts pass.

- [x] **Step 4: Commit implementation**

```bash
git add src/graph_orchestration.cu tests/graph_runtime_test.cu \
  docs/superpowers/specs/2026-08-30-issue151-row-group-weight-reuse-design.md \
  docs/superpowers/plans/2026-08-30-issue151-row-group-weight-reuse.md
git commit -m "perf(graph): distribute row lists across worker rotations"
```

### Task 3: Measure correctness and wall time

**Files:**
- Create: `docs/superpowers/specs/2026-08-30-issue151-row-group-weight-reuse-results.md`

- [x] **Step 1: Build baseline and candidate libraries identically on `gpu_node`**

Use detached worktrees at the base SHA and candidate SHA, then run
`make -j$(nproc) ARCH=sm_89 tapid-pyshim` in each with
`/usr/local/cuda-13.0/bin` on `PATH`.

- [x] **Step 2: Run interleaved 1024-token A/B**

```bash
PROMPTS=/data/ljy/issue136-waitlist-scan-bench/prompts-1024.json \
REFDIR=/data/ljy/issue136-waitlist-scan-bench/reference-1024 \
ARMTMO=900 scripts/bench/runint.sh issue151-1024-balanced 0 3 \
  base=/data/ljy/issue151-rowgroup-bench/libs/issue151base.so \
  candidate=/data/ljy/issue151-rowgroup-bench/libs/issue151cand-balanced.so
```

Result: six successful arms, correctness true, identical `rel_rms`, and a
candidate median 2.53% above baseline with spread reported.

- [x] **Step 3: Run interleaved 64- and 4-token control A/Bs**

```bash
ARMTMO=420 scripts/bench/runint.sh issue151-64-balanced 2 3 \
  base=/data/ljy/issue151-rowgroup-bench/libs/issue151base.so \
  candidate=/data/ljy/issue151-rowgroup-bench/libs/issue151cand-balanced.so
ARMTMO=420 scripts/bench/runint.sh issue151-4-balanced 0 3 \
  base=/data/ljy/issue151-rowgroup-bench/libs/issue151base.so \
  candidate=/data/ljy/issue151-rowgroup-bench/libs/issue151cand-balanced.so
```

Expected: correctness true and no measurable candidate regression.

- [x] **Step 4: Record raw artifact paths and statistics**

Write the exact SHAs, node/GPU/compiler details, command lines, median/min/max/
spread, correctness values, and the hardware-counter permission limitation to
the results document.

### Task 4: Verify, review, and integrate conditionally

**Files:**
- Modify: `docs/superpowers/specs/2026-08-30-issue151-row-group-weight-reuse-results.md`

- [ ] **Step 1: Run the relevant gate sweep on `gpu_node`**

```bash
gpu run --gpus 4 --wait 60m --timeout 60m -- bash -lc \
  'cd /data/ljy/worktrees/codex-issue151-candidate && \
   ./scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3"'
```

Expected: no new failures relative to PR #150's documented baseline.

- [x] **Step 2: Request code review of the base-to-head diff**

Review requirements: issue #151, this plan, correctness, frontier fairness,
memory ordering, and A/B validity. Fix all Critical and Important findings.

- [ ] **Step 3: Push and create a PR targeting `substrate_refactor`**

The PR body must link issue #151, list exact SHAs, include A/B tables and raw
artifact locations, document gate results, and explicitly state the merge
decision.

- [ ] **Step 4: Merge only on demonstrated improvement**

If the 1024-token improvement is repeatable, correctness is unchanged, and the
4-token arm does not regress, merge the PR into `substrate_refactor`. Otherwise
leave the PR open and unmerged with the negative result documented.
