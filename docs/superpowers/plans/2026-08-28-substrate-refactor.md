# Graph-Orchestrated Substrate Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace TAPID's JobQueue/WaitList/JobPromoter/PromotionQueue orchestration with the load-built dependency graph specified by `docs/architecture/graph_orchestration_design.html`, while preserving the legacy scheduler through S4 and validating the final scheduler with the one-card and two-card real-weight MLP acceptance fixtures.

**Architecture:** Build immutable per-program graph templates at `set_program` time from the registered SOP and tile strategy tables, and instantiate only counters, pointers, dependency counts, and frontier bits per ScoreBoard. S0–S4 run beside the legacy queue path; S5 flips workers to `AcquireJob`; S6 moves the ordered completion tail to the winning worker CTA and removes ScoreBoardWatcher. The implementation follows the existing design verbatim; this document only maps it onto files, tests, commands, and commits.

**Tech Stack:** CUDA C++17, CUDA device-scope/system-scope atomics, TAPID persistent kernels, Python/ctypes real-weight harness, NVIDIA L20 (`sm_89`).

---

## File map

- Create `include/graph_orchestration.cuh`: internal graph ABI, fixed model-capacity instance storage, frontier primitives, and hot-path declarations.
- Create `include/graph_builder.cuh`: pure host/device graph construction, CSR edge generation, zero-width-safe topology validation, and slab interval coloring.
- Create `src/graph_orchestration.cu`: `InitBatch`, `AcquireJob`, `RetireJob`, `SampleHealth`, `CleanupTail`, and device-side job derivation.
- Create `tests/graph_builder_test.cu`: GPU-free S0 topology, edge, capacity, frontier, and interval-coloring contracts.
- Create `tests/graph_runtime_test.cu`: device tests for init, zero-length propagation, claim/retire exactly-once transitions, and shadow comparisons.
- Create `tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py`: legacy/new scheduler one-card real-weight oracle and repeat-determinism gate.
- Create `tests/tools/qwen36_real_weights/qwen36_mlp_pp_gate.py`: one-layer-per-card bridge comparison against the one-card output.
- Modify `include/buffer_types.cuh`: embed graph instance state in ScoreBoard; remove legacy queue/completion arrays only at S5/S6.
- Modify `include/device_config.cuh`: publish graph templates/health state; remove queue/SBW pointers only at S5/S6.
- Modify `include/device_agent.cuh` and `src/device_agent.cu`: own, allocate, upload, expose, and free graph templates/health state; update daemon layout.
- Modify `include/tapid/sop.cuh`, `include/tapid/registry.cuh`, `include/sop_registry.cuh`, and `src/registries.cu`: provide host-visible SOP/tile-strategy mirrors used by T2.
- Modify `include/models/qwen27b_contract.cuh`: Qwen graph capacities and compile-time SOP envelope assertions.
- Modify `include/pipeline_validate.cuh`, `src/host_scheduler.cu`, and `src/tapid/pyshim.cu`: build and upload the graph transactionally with `SetProgram`.
- Modify `include/scheduler_daemons.cuh`, `src/scheduler_daemons.cu`, `include/workers.cuh`, and `src/workers.cu`: S1 init, S2 binding, S3 watchdog, S4 shadow retirement, S5 acquisition flip, S6 cleanup ownership.
- Modify `Makefile` and focused source-contract tests for each stage's build/run gates.

## Task 0: Branch and immutable legacy oracle

**Files:**
- Import: `docs/architecture/graph_orchestration_design.html`
- Import: `docs/superpowers/specs/2026-08-28-qwen27b-mlp-baseline-results.md`
- Import: `tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py`
- Import: `docs/superpowers/plans/2026-08-28-substrate-refactor.md`

- [ ] Create `substrate_refactor` at the exact current `origin/vllm_qwen3-6-27B_dev` commit; do not include `2cb13ff` or its `M_MAX`/scratch/barrier changes.
- [ ] Copy only the four files above into the new worktree and run `git diff --check`.
- [ ] Build the legacy pyshim on `gpu_l20`:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 tapid-pyshim
```

- [ ] Run `qwen36_mlp_stack_gate.py` with `--layers 0,1 --rows 4 --repeats 2`, preserve the JSON as `/home/jylong/substrate_refactor/acceptance/legacy-one-card.json`, and assert `passed`, bitwise repeat stability, and zero mismatched elements.
- [ ] Commit exactly the imported specification, plan, fixture, and result note:

```bash
git commit -m "test(graph): establish two-layer MLP legacy oracle"
```

## Task 1 / S0-A: Graph ABI and Qwen capacity contracts

**Files:**
- Create: `include/graph_orchestration.cuh`
- Modify: `include/models/qwen27b_contract.cuh`
- Test: `tests/graph_builder_test.cu`
- Modify: `Makefile`

- [ ] Write compile-failing contracts first for `ListTemplate`, `DependencyList`, `GraphFrontier`, `GraphNodeTemplate`, `GraphProgram`, `WorkerCtx`, and Qwen capacities.
- [ ] Define the instance/template split without queue compatibility fields:

```cpp
struct ListTemplate {
    uint16_t tmpl_id;
    uint16_t stage_idx;
    uint16_t row_group;
    uint16_t col_group;
    uint16_t n_deps;
    uint16_t n_succ;
    uint32_t succ_off;
    uint16_t input_slot;
    uint16_t output_slot;
    uint16_t residual_slot;
    uint16_t flags;
    tapid::StageTilePlan plan;
};

struct DependencyList {
    cuda::atomic<uint32_t, cuda::thread_scope_device> deps;
    cuda::atomic<uint32_t, cuda::thread_scope_device> next_tile;
    cuda::atomic<uint32_t, cuda::thread_scope_device> n_jobs_finished;
    uint32_t n_jobs_expected;
    uint16_t tmpl_id;
    uint16_t _pad;
    DataBlock* in[MAX_JOB_INPUTS];
    DataBlock* out;
};

struct GraphFrontier {
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        ready[(qwen27b::kMaxListsPerNode + 31u) / 32u];
    cuda::atomic<uint32_t, cuda::thread_scope_device>
        summary[(((qwen27b::kMaxListsPerNode + 31u) / 32u) + 31u) / 32u];
};

struct WorkerCtx { DependencyList* current_list; };
enum class Retire : uint8_t { Continue, SopComplete };
```

- [ ] Add `qwen27b::kMaxRowGroups`, `kMaxStagesPerNode`, `kMaxListsPerNode`, and `kMaxEdgesPerNode` exactly as derived in architecture §5; add compile-time checks to each Qwen SOP descriptor after making its POD builder `constexpr`.
- [ ] Add `graph-builder-test` to `Makefile`; run it to verify the ABI assertions turn green.

## Task 2 / S0-B: Host-visible tile strategy registry

**Files:**
- Modify: `include/tapid/sop.cuh`
- Modify: `include/tapid/registry.cuh`
- Modify: `include/sop_registry.cuh`
- Modify: `src/registries.cu`
- Modify: `tests/qwen27b_sops/mlp_sop.cu`
- Modify: `tests/qwen27b_sops/fa_sop.cu`
- Modify: `tests/qwen27b_sops/gdn_sop.cu`
- Test: `tests/graph_builder_test.cu`

- [ ] Write a failing host test that resolves `Standard2D` and the MLP full-row strategy without a CUDA launch and produces the same `StageTilePlan` as the device registration.
- [ ] Change registered plan/decode functions used by production SOPs to `__host__ __device__`; have `REGISTER_TILE_STRATEGY` register `{plan_fn, decode_fn}` as its host payload while continuing to fetch/upload the device function pointers.
- [ ] Add `tapid::HostTileStrategyFor(DirectiveType)` beside `HostSopFor`, with duplicate/id validation shared with `InitRegistries`.
- [ ] Run `graph-builder-test`, `sop-test`, `sdk-test`, and `sdk-boundary-lint` builds to prove public registration remains source compatible.

## Task 3 / S0-C: T2 topology and CSR edge builder

**Files:**
- Create: `include/graph_builder.cuh`
- Test: `tests/graph_builder_test.cu`
- Modify: `include/pipeline_validate.cuh`

- [ ] Write failing host cases for one-stage roots, MLP's three RowStripe stages, TileLocal, CrossStripe, FullBarrier, zero-row groups, fan-out, invalid sparse/overlapping tiles, and all three Qwen capacity overflows.
- [ ] Implement `BuildNodeGraph` as a pure function over one `Step`, its host SOP, runtime rows/cols, and registered host tile strategies. It must enumerate one list per `(stage,row_group,col_group)`, append CSR successors, set `n_deps`, and reject a graph before writing the destination if any list/edge/tile bound is exceeded.
- [ ] Implement dependency edges exactly from `StageDependency`: TileLocal/CrossStripe by decoded tile key, RowStripe by row-group containment, FullBarrier from every prior list to every current list.
- [ ] Implement `BuildGraphProgram` over the already validated `ProgramUnroll`; each node owns a contiguous template and edge range and records the exact used counts.
- [ ] Run the host test under ASan/UBSan with an `sm_89` build-independent C++ invocation and require all cases pass.

## Task 4 / S0-D: Static slab interval coloring

**Files:**
- Modify: `include/graph_builder.cuh`
- Test: `tests/graph_builder_test.cu`

- [ ] Write failing live-range cases for a linear three-stage MLP, residual source held through DownAccum, fan-out, and a malformed read-before-write graph.
- [ ] Compute each logical buffer's definition point and last consumer from the list DAG, color overlapping closed intervals using the lowest available slab id, and store `input_slot`, `output_slot`, `residual_slot`, and node `n_slabs`.
- [ ] Assert the real MLP node colors to four slabs and never aliases the source/residual before DownAccum finishes.
- [ ] Run all CPU/source contracts and commit S0 only after every S0-A through S0-D gate passes:

```bash
git commit -m "feat(graph): build dependency templates and static slab plans"
```

## Task 5 / S1: Upload graph templates and initialize shadow instances

**Files:**
- Modify: `include/graph_orchestration.cuh`
- Create: `src/graph_orchestration.cu`
- Modify: `include/buffer_types.cuh`
- Modify: `include/device_config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `src/host_scheduler.cu`
- Modify: `src/scheduler_daemons.cu`
- Test: `tests/graph_runtime_test.cu`
- Modify: `Makefile`

- [ ] Write failing tests for transactional graph upload, per-ScoreBoard scalar reset, roots published only after headers, and recursive zero-job propagation.
- [ ] Allocate `GraphProgram` in device memory with daemon lifetime, build a host staging copy during `HostScheduler::set_program`, upload it before publishing the new program version, and leave the prior graph active on any validation/upload failure.
- [ ] Add per-ScoreBoard `DependencyList[]`, `GraphFrontier`, graph step id, and exact graph progress counters while retaining every legacy field.
- [ ] Implement `InitBatch`: set expected counts before dependency release; reset cursors/finished counters; copy template dependency counts; bind list headers to the admitted ReservedSet; recursively retire zero-job lists; publish roots with release ordering.
- [ ] From legacy JobIssuer, call `InitBatch` in write-only shadow mode and assert `sum(list.n_jobs_expected) == legacy n_jobs_expected` for every issued SOP.
- [ ] Run `graph-runtime-test`, `pipeline-test`, `sop-test`, `wheel-e2e-test`, `movement-e2e-test`, and the legacy two-layer MLP gate.
- [ ] Commit:

```bash
git commit -m "feat(graph): initialize shadow graph instances per batch"
```

## Task 6 / S2: Static slab binding on the legacy acquisition path

**Files:**
- Modify: `include/graph_orchestration.cuh`
- Modify: `src/graph_orchestration.cu`
- Modify: `src/scheduler_daemons.cu`
- Modify: `src/registries.cu`
- Test: `tests/graph_runtime_test.cu`
- Test: `tests/sop_test.cu`

- [ ] Capture the legacy two-layer output as a raw F32 artifact keyed by commit, seed, rows, and checkpoint index hash before changing the binding path.
- [ ] Write failing graph-runtime tests proving every derived job's `in[]`, `output`, and residual pointer equals its template's statically colored ReservedSet slot.
- [ ] Replace issue-time calls to `ClaimReservedSink` and `ClaimScratchFromReserved` with lookups from the initialized list header; keep legacy JobQueue/WaitList/PromotionQueue acquisition unchanged.
- [ ] Stop using `n_pingpong` for runtime selection; retain the field only as accepted legacy descriptor data until S5 cleanup.
- [ ] Run the focused graph tests, all existing substrate/SOP/movement gates, and the real two-layer MLP gate; require its raw output to be byte-identical to the captured legacy artifact.
- [ ] Commit:

```bash
git commit -m "feat(graph): bind work slabs from load-time coloring"
```

## Task 7 / S3: Device-local watchdog beside ScoreBoardWatcher

**Files:**
- Modify: `include/graph_orchestration.cuh`
- Modify: `include/device_config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `src/graph_orchestration.cu`
- Modify: `src/scheduler_daemons.cu`
- Test: `tests/graph_runtime_test.cu`

- [ ] Write failing tests for a progressing ScoreBoard, a stalled list, a leaked slab, heartbeat advancement, and a bounded read-only sweep.
- [ ] Define the 64-byte `DeviceHealth` record from architecture §9 and allocate one device record per GPU.
- [ ] Call `SampleHealth` from JobIssuer's idle polling loop at a 10 ms device-clock interval; it may perform only bounded loads and stores and must never repair state.
- [ ] While SBW remains active, compare watchdog and SBW completion/stall classifications and fail the test build on disagreement.
- [ ] Expose a host readback used by health/debug tests; run graph/runtime, shutdown, pipeline, and MLP gates.
- [ ] Commit:

```bash
git commit -m "feat(graph): add device-local orchestration watchdog"
```

## Task 8 / S4: Shadow RetireJob semantics

**Files:**
- Modify: `src/graph_orchestration.cu`
- Modify: `src/workers.cu`
- Modify: `include/core_profile.cuh`
- Test: `tests/graph_runtime_test.cu`
- Test: `tests/wheel_e2e_test.cu`

- [ ] Write failing exactly-once tests for final tile completion, dependency decrement, successor frontier publication, exhausted-list retirement, and zero/one/many successors.
- [ ] Implement `RetireJob` with release completion accounting, acq_rel dependency resolution, all-successor publication, and `succ[0]` work-first assignment to `WorkerCtx::current_list`.
- [ ] After each legacy worker completion, invoke `RetireJob` only in shadow mode. Assert graph completion transition time equals SBW's transition and graph unlocked-set is a superset of the promoter's actual promoted set.
- [ ] Add trace records containing ScoreBoard epoch, template id, old/new dependency count, and legacy promotion witness so any mismatch is diagnosable without printf timing changes.
- [ ] Run graph-runtime, wheel, movement, pipeline, SOP, and real two-layer MLP gates.
- [ ] Commit:

```bash
git commit -m "feat(graph): validate completion-driven scheduling in shadow mode"
```

## Task 9 / S5: Flip workers to AcquireJob and delete queues

**Files:**
- Modify: `src/graph_orchestration.cu`
- Modify: `include/workers.cuh`
- Modify: `src/workers.cu`
- Modify: `include/scheduler_daemons.cuh`
- Modify: `src/scheduler_daemons.cu`
- Modify: `include/buffer_types.cuh`
- Modify: `include/device_config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `include/config.cuh`
- Modify: `include/core_profile.cuh`
- Remove/update: queue/WaitList source-contract tests and queue-only profiling vocabulary

- [ ] Write device tests where 88 worker CTAs drain the same list and prove every tile id is claimed exactly once, the exhausted frontier bit is cleared once, and work-first continuation cannot duplicate work.
- [ ] Implement `AcquireJob`: continue `current_list` while its ordinary `next_tile` load is below expected; otherwise scan the two-level ready bitmap from a worker-rotated word, `fetch_add` one tile, retire an exhausted bit once, and call `DeriveJob` from the immutable template plus list header.
- [ ] Replace worker `PromotionQueue`/`JobQueue` dequeue with `AcquireJob`; keep `WorkerDispatch` unchanged.
- [ ] Delete JobPromoter, WaitList, PromotionQueue, JobQueue, queue alloc/free/debug paths, `WorkerQueueTarget`, and queue-only counters. Reduce `N_DAEMON_BLOCKS` from 8 to 7 while SBW still owns cleanup.
- [ ] Run every repository source contract and GPU gate plus the real two-layer MLP byte oracle; inspect `cuobjdump`/resource output to ensure the persistent launch still fits 89 worker CTAs plus 7 daemons.
- [ ] Commit:

```bash
git commit -m "refactor(graph): replace queue acquisition with ready frontier"
```

## Task 10 / S6: Move CleanupTail and remove ScoreBoardWatcher

**Files:**
- Modify: `src/graph_orchestration.cu`
- Modify: `src/workers.cu`
- Modify: `src/scheduler_daemons.cu`
- Modify: `include/scheduler_daemons.cuh`
- Modify: `include/auxiliary.cuh`
- Modify: `src/auxiliary.cu`
- Modify: `include/device_config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `include/config.cuh`
- Test: `tests/graph_runtime_test.cu`
- Test: `tests/movement_e2e_test.cu`

- [ ] Write a block-uniform test for the seven cleanup steps: local release/reset, output park/bind, `__threadfence`, local `B_READY`, `__threadfence_system`, remote `B_READY`, then window in-flight clear.
- [ ] Have thread 0 detect `Retire::SopComplete`, broadcast through shared memory, synchronize the CTA, and run `CleanupTail` with all 256 threads so 68 MiB cleaning remains parallel.
- [ ] First leave SBW alive as watchdog-only and assert it never performs duplicate cleanup; then remove ScoreBoardWatcher, its status, allocation/readback, daemon role, and stale tests.
- [ ] Reduce `N_DAEMON_BLOCKS` from 7 to 6 and run shutdown/hang tests repeatedly before the full gate set.
- [ ] Run the real one-card two-layer MLP byte oracle and commit:

```bash
git commit -m "refactor(graph): move ordered cleanup to worker completion"
```

## Task 11: Acceptance level 1 — one-card two-layer MLP

**Files:**
- Modify: `tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py`
- Create: `docs/superpowers/specs/2026-08-28-substrate-refactor-results.md`

- [ ] Add an explicit `--raw-output` option that writes the contiguous F32 tensor plus shape/dtype/hash metadata without changing the numerical gate.
- [ ] Run legacy and graph schedulers at the pinned commits with the same checkpoint index hash, seed, rows, and weights; require SHA-256 equality of raw output files, repeat bitwise stability, zero non-finite values, and successful resource restoration.
- [ ] Capture UCC/profile counters as an acceptance observation, not a wall-clock pass criterion.

## Task 12: Acceptance level 2 — two cards with bridge

**Files:**
- Create: `tests/tools/qwen36_real_weights/qwen36_mlp_pp_gate.py`
- Modify: `docs/superpowers/specs/2026-08-28-substrate-refactor-results.md`

- [ ] Build one-card `MLP(0) -> MLP(1)` and two-card `MLP(0) -> route_to_dev1 -> MLP(1)` programs from the same input and eight weights.
- [ ] Bind layer 0 weights on logical GPU0 and layer 1 weights on logical GPU1; use the existing route body and recv-ring/doorbell path rather than a host copy.
- [ ] Require the two-card raw F32 output to be byte-identical to the accepted one-card graph output and verify both devices restore graph instances, ReservedSets, recv credits, and health heartbeats.
- [ ] Run the focused gate twice to exclude one-shot initialization success, write the final environment/commit/report hashes, and run `git diff --check`.
- [ ] Commit the fixtures and acceptance record:

```bash
git commit -m "test(graph): accept one-card and bridged two-card MLP graphs"
```

## Task 13: Final verification boundary

- [ ] Run all CPU/source contracts.
- [ ] Build `tapid-pyshim`, `tapid-profile-pyshim`, `pipeline-test`, `sop-test`, `wheel-e2e-test`, `movement-e2e-test`, `runtime-shape-test`, `sdk-test`, and graph-specific tests at `ARCH=sm_89`.
- [ ] Run each GPU binary through the node's safe execution mechanism; `gpu_l20` has no `gpu` scheduler, so check `nvidia-smi` for zero foreign compute processes immediately before launch and never terminate a foreign process.
- [ ] Verify the branch contains the baseline commit plus exactly one green commit for S0, S1, S2, S3, S4, S5, S6, and final acceptance.
- [ ] Stop after acceptance levels 1 and 2. Do not run or claim the full GDN/FA/MoE graph acceptance in this implementation cycle.
