# Issue 172 PR1: Non-GEMM and Critical-Path Profiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the production-body benchmark and test-only end-to-end profiler so issue #172's non-GEMM tiling and issuer-handoff decisions are backed by reproducible per-shape and per-SOP measurements.

**Architecture:** Keep all new instrumentation outside production behavior. The CUDA body benchmark invokes registered WorkerOP bodies with production descriptors, encoded parameters, and operation-specific fixtures. Test-only trace events bracket first/last worker execution, while a pure-Python analyzer correlates those events with existing issuer and publication events. Stable baseline artifacts produced concurrently are imported only during PR closeout.

**Tech Stack:** CUDA C++17, TAPID WorkerOP registry, CUDA managed memory, `%globaltimer`, Python 3, pytest, Make, GitHub CLI, and L20X validation on `gpu_node`.

---

## Task 1: Specify and validate the body-benchmark result contract

**Files:**
- Create: `tests/ut/python/test_op_body_bench.py`
- Create: `scripts/benchmark/op_body_report.py`
- Modify: `scripts/benchmark/op_body_bench.cu`

- [ ] **Step 1: Write failing parser and schema tests**

  Cover a valid CSV row, metadata records, nonzero failure rejection, missing columns, and median aggregation. Require these fields: label, operation, round, rows/job, columns/job, jobs/stage, active CTAs, median microseconds/job, stage milliseconds, wall milliseconds, aggregate CTA-seconds, and failures.

- [ ] **Step 2: Run the focused test and confirm the expected failure**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/test_op_body_bench.py`

  Expected: FAIL because `op_body_report.py` and the expanded schema do not exist.

- [ ] **Step 3: Implement the smallest pure-Python parser/report model**

  Parse only `csv,` and `meta,` lines, reject malformed or failed samples, aggregate medians by operation and shape, and emit JSON-native dictionaries. Do not invoke CUDA from the parser.

- [ ] **Step 4: Expand the CUDA CSV header and rows**

  Add active CTA count and aggregate CTA-seconds while preserving the existing timing definitions. Emit explicit metadata for benchmark version, registered shared-memory reservation, worker CTA geometry, requested CTA count, warmup, window, rounds, and RNG seed.

- [ ] **Step 5: Run focused tests and diff checks**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/test_op_body_bench.py`

  Run: `git diff --check`

- [ ] **Step 6: Commit the result-contract slice**

  Commit: `test(bench): define op body result contract`

## Task 2: Add explicit operation catalog and shape validation

**Files:**
- Create: `scripts/benchmark/op_body_catalog.cuh`
- Create: `tests/ut/models/op_body_catalog_test.cu`
- Modify: `scripts/benchmark/op_body_bench.cu`
- Modify: `Makefile`

- [ ] **Step 1: Write a failing host-side catalog test**

  Require the catalog to expose the six existing GEMM operations plus these seven production non-GEMM operations: `rmsnorm`, `gdn_conv_silu`, `gdn_scan_prep`, `gdn_scan`, `gdn_gate_norm`, `qk_norm_rope`, and `full_attn_prefill`. Verify unique names, nonzero extents, supported input/weight counts, whole-row and whole-head alignment constraints, maximum row constraints, and explicit rejection messages.

- [ ] **Step 2: Add a Make target and confirm the test fails**

  Run on the GPU node: `make op-body-catalog-test ARCH=sm_89`

  Expected: FAIL because the catalog and target do not exist.

- [ ] **Step 3: Move operation metadata into a host/device-neutral catalog**

  Define fixture kind, dimensions, weight shapes/dtypes, parameter encoding, row limit, column alignment, and whether the operation requires a full-width tile. Keep benchmark-only metadata out of `StageDirective`, `KernelDescriptor`, and every production registry ABI.

- [ ] **Step 4: Implement strict shape parsing and validation**

  Reject zero values, malformed `ROWSxCOLS`, columns beyond logical output width, partial reductions, non-head-aligned attention tiles, and row counts that exceed an operation's shared-memory or body contract. Add `--list-ops` that works before CUDA device initialization and reports legal shape rules.

- [ ] **Step 5: Run the catalog test and CLI smoke test**

  Run on the GPU node: `make op-body-catalog-test ARCH=sm_89 && build/op_body_bench --list-ops`

- [ ] **Step 6: Commit the catalog slice**

  Commit: `feat(bench): describe non-gemm body shapes`

## Task 3: Add production-faithful non-GEMM fixtures

**Files:**
- Modify: `scripts/benchmark/op_body_bench.cu`
- Modify: `scripts/benchmark/op_body_catalog.cuh`
- Modify: `tests/ut/models/op_body_catalog_test.cu`
- Modify: `tests/ut/python/test_op_body_bench.py`

- [ ] **Step 1: Add failing fixture-contract cases**

  Require each non-GEMM operation to declare activation initialization, packed `KernelParams`, weight dtype and shape, and output extent. Specifically assert GDN scan tail metadata, GDN/attention encoded dimensions, Q/K head alignment, RMSNorm full-row reduction, and full-attention row/head limits.

- [ ] **Step 2: Run the focused tests and confirm the new assertions fail**

  Run locally: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/test_op_body_bench.py`

  Run on the GPU node: `make op-body-catalog-test ARCH=sm_89`

- [ ] **Step 3: Implement fixture allocation and initialization**

  Allocate the maximum required activation inputs and outputs, initialize deterministic finite values, patch packed dimension tails for `gdn_scan`, initialize scale/bias/log weights with operation-safe ranges, set each weight dtype, and copy the catalog's packed parameters into `TileCtx.params`.

- [ ] **Step 4: Execute every non-GEMM body with one legal smoke shape**

  Run on the GPU node with short windows and one round. Require exit code zero, `failed == 0`, finite nonzero timing, and one parsed sample for all seven operations.

- [ ] **Step 5: Exercise one invalid shape per constraint class**

  Require exit code 2 and a specific reason for full-row, head alignment, row-limit, and logical-width violations. No invalid request may launch a CUDA body kernel or print a zero-time CSV row.

- [ ] **Step 6: Commit the fixture slice**

  Commit: `feat(bench): measure registered non-gemm bodies`

## Task 4: Trace first and last worker execution in test builds

**Files:**
- Modify: `include/core/shared/buffer_types.cuh`
- Modify: `include/core/shared/core_profile.cuh`
- Modify: `include/core/device_side/daemon/scheduler_daemons.cuh`
- Modify: `src/core/device_side/daemon/scheduler_daemons.cu`
- Modify: `src/core/device_side/worker/workers.cu`
- Modify: `python/tapid/bench/abi.py`
- Modify: `python/tapid/bench/core_profile.py`
- Modify: `tests/ut/core/core_profile_test.cu`
- Modify: `tests/ut/python/test_core_profile.py`
- Modify: `tests/ut/python/test_core_profile_source.py`

- [ ] **Step 1: Write failing ABI, decode, and source-contract tests**

  Add test-only trace names `FirstJobStart` and `LastJobEnd`. Require one first-start timestamp and a monotonic last-end timestamp per active scoreboard epoch, reset when `InitScoreboard` claims a new epoch. Assert the production build remains free of these fields and writes.

- [ ] **Step 2: Run focused tests and confirm failure**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/test_core_profile.py tests/ut/python/test_core_profile_source.py`

- [ ] **Step 3: Implement profile-side epoch timestamps**

  Extend only `CoreScoreboardProfile` and increment the test schema version. Reset first/last timestamps at scoreboard initialization. At worker dispatch, use a zero-to-timestamp CAS to identify the first body start. At body completion, atomic-max the last body end. The CTA that observes SOP completion emits the exact stored last-end timestamp.

- [ ] **Step 4: Export a test-only timestamped trace emitter**

  Reuse the existing pipeline trace record and clock domain. Keep the helper and calls under `TAPID_TEST_PIPELINE_TRACE`/`TAPID_TEST_CORE_PROFILE`; do not add fields to production `ScoreBoard`, `Job`, or wire ABI.

- [ ] **Step 5: Run focused Python and CUDA unit tests**

  Run locally: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/test_core_profile.py tests/ut/python/test_core_profile_source.py`

  Run on the GPU node: `make core-profile-test ARCH=sm_89`

- [ ] **Step 6: Commit the trace slice**

  Commit: `feat(profile): trace first and last worker jobs`

## Task 5: Correlate per-SOP critical-path intervals

**Files:**
- Modify: `scripts/benchmark/prefill_core_profile.py`
- Modify: `tests/ut/python/real_weights/test_qwen36_prefill_core_profile.py`
- Modify: `python/tapid/bench/core_profile.py`
- Modify: `tests/ut/python/test_core_profile.py`

- [ ] **Step 1: Write failing synthetic correlation tests**

  Build interleaved records for two batches and multiple PCs. Require correlation by batch and block/PC lineage rather than adjacency. Report `issue_to_stamp_start_ns`, `stamp_ns`, `stamp_complete_to_first_job_ns`, `worker_span_ns`, `last_job_to_park_publish_ns`, `ready_to_next_issue_ns`, and `last_job_to_next_issue_ns`. Missing events remain explicit nulls with completeness counters; negative or cross-batch intervals are rejected.

- [ ] **Step 2: Run the focused test and confirm failure**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/real_weights/test_qwen36_prefill_core_profile.py tests/ut/python/test_core_profile.py`

- [ ] **Step 3: Implement deterministic correlation and summaries**

  Sort by `clock_ns` for timing while retaining trace round for diagnostics. Match issuer/worker/publication events using `batch_id`, source/sink dblock, `pc`, and `pc_out`. Emit raw per-SOP rows plus count/min/median/p95/max summaries grouped by node kind and token count.

- [ ] **Step 4: Include critical-path data in each E2E profile artifact**

  Add the summary under a versioned `critical_path` key. Keep raw trace records for auditability and include dropped/wrapped trace status so incomplete captures cannot be mistaken for complete evidence.

- [ ] **Step 5: Run focused and full Python unit tests**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/ut/python/real_weights/test_qwen36_prefill_core_profile.py tests/ut/python/test_core_profile.py`

  Run: `make test-python-unit`

- [ ] **Step 6: Commit the analyzer slice**

  Commit: `feat(profile): report per-sop handoff gaps`

## Task 6: Produce PR1 measurements and import stable concurrent artifacts

**Files:**
- Create: `docs/results/2026-09-20-issue172-non-gemm-profile.md`
- Create: `docs/results/2026-09-20-issue172-non-gemm-profile-summary.json`
- Optionally add: completed throughput Markdown/Python artifacts from the original checkout

- [ ] **Step 1: Inspect the original checkout without modifying it**

  Review every new baseline/throughput Markdown and Python file from the concurrent agent. Confirm files are stable, syntactically complete, and attributable to a finished run before copying them into this worktree.

- [ ] **Step 2: Validate imported Python artifacts before staging**

  Run their focused tests or `--help`/compile checks as appropriate. Review copied diffs for paths, commit metadata, GPU identity, and raw-output references.

- [ ] **Step 3: Run the non-GEMM shape matrix on one L20X**

  Cover production shapes and candidate row batches for all seven operations. Use at least three rounds, fail on any body failure, and preserve raw stdout. Generate the JSON summary through `op_body_report.py`.

- [ ] **Step 4: Run paired E2E profiling at 4, 32, and 64 tokens**

  Capture aggregate-mode overhead control and sampled traces. Verify correctness metrics are finite and trace completeness is reported. Do not claim a speedup from this measurement-only PR.

- [ ] **Step 5: Write the evidence report**

  Record commit, binary/library hashes, GPU/CUDA, build flags, command lines, raw paths, body crossover observations, and the dominant small-token handoff intervals. Separate measured facts from hypotheses for PR2 and PR3.

- [ ] **Step 6: Commit stable result artifacts**

  Commit: `docs(issue172): record non-gemm profiling baseline`

## Task 7: Verify, review, push, and open PR1

**Files:**
- Modify as needed from review findings
- Modify: issue #172 description/comment with the PR link and measured conclusions

- [ ] **Step 1: Run local verification**

  Run focused Python tests, `make test-python-unit`, source contracts, `git diff --check`, and inspect `git status --short`.

- [ ] **Step 2: Run GPU verification**

  In an isolated checkout on `gpu_node`, build `op-body-bench`, `op-body-catalog-test`, `core-profile-test`, and `tapid-profile-pyshim`; run the non-GEMM smoke matrix and `scripts/run_gates.sh --arch sm_89`. Record any pre-existing failures separately and prove they also occur on the base commit.

- [ ] **Step 3: Request code review and address findings**

  Review correctness, instrumentation isolation, fixture fidelity, trace correlation, and benchmark reproducibility. Re-run affected tests after every fix.

- [ ] **Step 4: Push the branch and create a ready-for-review PR**

  Push `codex/issue-172-profile-non-gemm` and target `vllm_qwen3-6-27B_dev`. The PR description must state that it is measurement-only, does not change numeric order, skips #171, and imports only stable concurrent baseline artifacts.

- [ ] **Step 5: Attach the PR and update issue #172**

  Add the PR link, commands, evidence paths, and the concrete entry criteria for PR2 and PR3. Do not merge.

- [ ] **Step 6: Create the next stacked branch**

  Branch `codex/issue-172-non-gemm-tiling` from PR1 HEAD only after PR1 is pushed and its verification evidence is complete.
