# Issue #172 — legacy tiling cleanup (评审 F2)

Date: 2026-09-23
Base: `9c04f1a` (branch `stack/issue172-final`), worktree `work/yd`
PR #183 (`cdb28f1`) deleted the legacy tile-strategy *registry* plane but only
renamed (not removed) the per-tile geometry plane it claimed to close. This
change deletes the rest: the legacy tiling types in the SDK public header, the
per-tile CSR graph runtime, and every test/contract that only existed to pin
them.

## 0. Base verification (mandatory)

```
$ git log --oneline -1
9c04f1a revert(gemm): keep the 2026-09-18 GEMM cost table, measured worse at 120 workers
$ git merge-base --is-ancestor 1ede72f HEAD && echo "dev 1ede72f: IN"
dev 1ede72f: IN
$ git merge-base --is-ancestor a349311 HEAD && echo "PR178 a349311: IN"
PR178 a349311: IN
```

## 1. Transfer to gpu_node (checksum proof)

```
$ git rev-parse HEAD > .scratch/HEAD_SHA
$ git ls-files -z | xargs -0 sha256sum > .scratch/tree.sha256   # 610 files
$ rsync -a --delete --exclude=.git --exclude=build --exclude='._*' ./ gpu_node:/data/ljy/issue172-legacy-1790136063/src/
$ ssh gpu_node "cd $R && sha256sum -c --quiet .scratch/tree.sha256 && echo TREE_MATCH && cat .scratch/HEAD_SHA && grep -c cp.async models/workerop/qwen3_6_27b_dense/qkv_proj.cu"
TREE_MATCH
9c04f1a49ba9232f2ed2133bb2d033a5ebac8fab
cp.async count:
4
```

`TREE_MATCH` and `cp.async` count = 4 (> 0, PR #178 marker) confirm the remote
tree is byte-identical to this worktree on the correct base.

## 2. Inventory — legacy tiling surface, who uses it, and disposition

| Item | Location | Users (non-test) | Users (test) | Deletable? |
|---|---|---|---|---|
| `StageTilePlan`, `DecodedTile`, `LegacyStageTileInput`, `LegacyStagePlanFn`, `LegacyStageDecodeFn`, `LegacyStageGeometry`, `RectTopologyValidator` | `include/tapid/sop.cuh` (SDK public) | none | graph_builder_test, graph_runtime_test, runtime_shape_test | **yes** |
| `PlanRect2D`, `DecodeRect2D`, `ResolveRectDependencies`, `DependencyKeysInPlan`, `Begin/Add/FinishRectTopologyValidation` | `include/tapid/sop.cuh` | none | runtime_shape_test, graph_builder_test | **yes** |
| `ValidateStageTopology`, `DefaultLegacyPlan`, `DefaultLegacyDecode`, `LegacyGeometryFor` | `include/core/host_side/graph_builder.cuh` | none | graph_builder_test, graph_runtime_test | **yes** |
| `BuildNodeGraph`, `NodeGraphStorage`, `BuildGraphProgram` (compat builder) | `include/core/host_side/graph_builder.cuh` | none (production uses `BuildDynamicGraphProgram`) | graph_builder_test, graph_runtime_test | **yes** |
| `ListTemplate`, `GraphNodeTemplate`, `ActiveRowGroups`, `ActiveColGroups`, `ListJobsExpected`, `ListIndexFor` | `include/core/device_side/daemon/graph_orchestration.cuh` | none | graph_builder_test, graph_runtime_test | **yes** |
| `GraphProgram::{nodes,lists,succ_pool,n_nodes,n_lists,n_edges}` | `include/core/device_side/daemon/graph_orchestration.cuh` | none (device reads `group_nodes`/`groups` only) | graph_runtime_test | **yes** |
| `WorkerCtx`, `Retire`, `InitBatch`, `AcquireJob`, `RetireJob` | `graph_orchestration.cuh` + `.cu` | none (`PersistentCore` uses `AcquireDynamicJob`/`RetireDynamicJob`) | graph_runtime_test | **yes** |
| `DependencyList`, `GraphFrontier`, `GraphInstance`, frontier primitives, `kInvalidTmplId`, `kFrontierWords` | `include/core/shared/graph_instance.cuh` | none | graph_builder_test, graph_runtime_test | **yes** |
| `ScoreBoard::graph` (embedded `GraphInstance`) | `include/core/shared/buffer_types.cuh` | `device_agent.cu` DebugDump only | phase3_contracts, graph_runtime_test | **yes** (DebugDump moved to `dynamic_graph`) |
| `capacity::kMaxListsPerNode`, `kMaxEdgesPerNode` | `include/core/shared/capacity.cuh` | none (sized the retired CSR) | graph_builder_test | **yes** |
| `kListColsFromInput` | `graph_orchestration.cuh` | none (inherited-width marking was per-tile only) | graph_runtime_test | **yes** |
| Legacy graph staging `d_graph_nodes_/lists_/succ_` + `Stage/CommitGraphProgram` node/list/edge copies | `device_agent.cuh/.cu` | production, but only the retired CSR half | — | **yes** (kept group half) |
| `GraphNodeTemplate`/`ListTemplate` in `BuildPipelineGraph` | `host_scheduler.cu` | production (compat header) | — | **yes** (kept group header) |

**Not deleted — still production and/or used by the surviving dynamic path:**

| Item | Reason it stays |
|---|---|
| `TileQuery` / `TileChoice` / `SopTiling` / `DefaultStageTiling` (`tapid/tiling.cuh`) | the *current* SOP tiling surface |
| `RuntimeStageShape` / `StageJobRect` / `ResolveStageShape` / `DecodeStageJob` / `StageListRows` / `JobsInStageList` (`tapid/stage_tiling.cuh`) | the *current* dynamic shape/decode surface |
| `GroupNodeTemplate` / `ListGroupTemplate` / `GraphProgram::{entry_pc,group_nodes,groups,n_group_nodes,n_groups}` | production device ABI |
| `DynamicGraphInstance` / `DynamicListState` / `DynamicFrontier` / `DynamicJob` / `AcquireDynamicJob` / `RetireDynamicJob` / `DeriveDynamicJob` / `InitDynamicBatch` | production runtime |
| `NodeSlabSlots` / `ReadNodeSlabSlots` / `NodeRuntime` / `StageRuntime` | production slab binding |
| `SampleHealth` / `DeviceHealth` / `HealthTracker` / `FirstStuckDynamicList` | production watchdog |
| `kListRootFlag` / `kListTerminalFlag` (`kListRoot`/`kListTerminal` aliases) | still used by `BuildNodeGroupsWithTiling` group flags |
| `AssignStaticSlabs` / `ColorSlabIntervals` / `SopLocalSinkSlabs` | production slab colouring (re-signed, see §3) |
| `ResolveStageExtent` / `StageDeclaresItsOwnWidth` | shared by dynamic group builder |
| `MAX_COMPLETION_ROW_GROUPS` / `MAX_COMPLETION_COL_GROUPS` (`config.cuh`) | still used by `core_profile.cuh`, `pyshim.cu`, `workers.cu` |
| `SopChainScratchSlabs` | still used by `registries.cu` |

## 3. What changed (summary)

- **SDK public header** `include/tapid/sop.cuh`: removed the entire legacy
  geometry plane (9 types + 7 `__host__ __device__` helpers, ~240 lines). The
  header now carries only `REGISTER_SOP` / `REGISTER_SOP_TILING`.
- **Runtime**: removed the per-tile CSR runtime end to end — `InitBatch` /
  `AcquireJob` / `RetireJob` / `WorkerCtx` / `Retire` / `ListIndexFor`, the
  `GraphInstance`/`DependencyList`/`GraphFrontier` mutable arena and its
  frontier primitives, `ListTemplate`/`GraphNodeTemplate`/`StageTilePlan`, and
  the `nodes/lists/succ_pool` halves of `GraphProgram` and `DeviceAgent`
  staging.
- **Builder**: removed `BuildNodeGraph`/`BuildGraphProgram`/`NodeGraphStorage`
  and the `LegacyStageGeometry` helpers; `AssignStaticSlabs` now returns the
  per-stage slot arrays directly (no `ListTemplate` to write into).
- **Tests**: `graph_builder_test.cu` (legacy topology/CSR/dimension-rule tests
  deleted, slab-colouring tests rewritten onto the new `AssignStaticSlabs`
  signature, `TestProgramBuildGroupsAndSlabSlots` added),
  `graph_runtime_test.cu` (rewritten to dynamic-only: clean-refusal + watchdog
  + a dynamic-frontier self-consistency test), `runtime_shape_test.cu` (legacy
  `PlanRect2D`/`DecodeRect2D`/`RectTopologyValidator` block removed; FA body
  invariants kept), `phase3_contracts.cu` (ScoreBoard asserts `dynamic_graph`).
- **Source contracts**: `graph_completion_order_contract.sh` and
  `phase4b_shutdown_contracts.sh` re-pointed from the retired `AcquireJob`/
  `WorkerCtx` to the stateless `AcquireDynamicJob`; `phase1c5_rowreduce_contract.sh`
  re-pointed from the deleted `TestLegacyGeometryUsesStageShape` to the surviving
  `runtime_shape_test.cu` RowReduce checks; `phase5a_step3_source_contracts.sh`
  dropped the now-globally-forbidden `RectTopologyValidator` token from its
  `absent` grep (the symbol is pinned absent repo-wide by the python contract).
- **Python contract** `test_no_legacy_tile_strategy_source.py`: added the 17
  deleted symbols to the forbidden set so they can never reappear.

## 4. Per-test deletion justification (the task's "don't delete meaningful
assertions" rule)

| Deleted test | What it verified | Still covered? |
|---|---|---|
| `TestLegacyGeometryUsesStageShape` | RowReduce/Sequence/Uniform → full-row / full-width / block-tiled *legacy plans* | **yes** — `DefaultStageTiling` + `ResolveStageShape` in `runtime_shape_test.cu` ("SDK default strategy makes RowReduce full width", "RowReduce owns one full-width job per chosen row tile"), pinned by `phase1c5_rowreduce_contract.sh` |
| `TestMlpTopologyAndCsr` / `TestBarrierAndZeroRows` / `TestLocalDependenciesAndInvalidTopologies` | static CSR edge wiring (n_succ/n_deps/succ_pool) | **no** — per-tile CSR is gone; dependency edges are now derived at issue time from row overlap (`InitializeDynamicGraph`, `RetireDynamicJob`), exercised by `group_runtime_test.cu` (FullBarrier mid-node unlock, drain to completion) |
| `TestBuilderUsesRegisteredDimensionRule` | `BuildNodeGraph` resolves width from descriptor dim_rule | **yes** — the same `ResolveStageExtent`/`StageDeclaresItsOwnWidth` walk is exercised by the dynamic group builder in `TestGroupBuilderContracts`/`TestProgramBuildGroupsAndSlabSlots` |
| `TestCapacityFailuresAreTransactional` (legacy) | node/edge/row capacity refusals | **partially** — group-side transactional rejection still covered by `TestGroupBuilderRejectsInvalidContractsTransactionally`; the legacy list/edge caps themselves no longer exist |
| `TestTransactionalBuildAndEnvelope` (graph_runtime) | failed build leaves previous graph intact + inherited-width marking | **envelope** covered by `GraphFitsDeviceEnvelope` via `TestProgramBuildGroupsAndSlabSlots`; `kListColsFromInput` inherited-width marking is a retired per-tile concept |
| `TestInitBatchAcrossBatchShapes` / `TestRetireJobExactlyOnce` / `TestAcquireJobExactlyOnceAndCtxSafety` | per-tile reset/roots/zero-job cascade; RetireJob exactly-once; AcquireJob 88-CTA exactly-once + `WorkerCtx` cross-board | **no (as written)** — all `GraphInstance`-specific; the dynamic equivalents (exactly-once acquire/retire, mid-barrier unlock, drain) are covered by `group_runtime_test.cu` and `graph_builder_test.cu` `DrainDynamicInstance` |
| `TestFrontierPublishRacingLastRetireStaysVisible` | two-level frontier summary/ready consistency under a publish-racing-retire interleaving | **yes (reformed)** — replaced by `TestDynamicFrontierPublishClearRepublish`; the surviving `DynamicFrontierClearList` carries the same clear-then-re-check fix (the 1024-token prefill hang) |
| `TestNoGraphAndBadPc` / `TestPublishedGraphIsSelfConsistent` | unpublished/out-of-range pc refusals; header self-consistency | **yes** — `TestInitDynamicBatchRefusesCleanly`; group header self-consistency via `TestProgramBuildGroupsAndSlabSlots` |
| runtime_shape legacy geometry block (`PlanRect2D`/`DecodeRect2D`/`ResolveRectDependencies`/`DependencyKeysInPlan`/`RectTopologyValidator`) | legacy 2-D plan math + FA fixed per-tile geometry | **yes (mechanism)** — `ResolveStageShape`/`DecodeStageJob` cover the same plan/decode/dependency-key arithmetic; the FA *body* invariants (16-row chunk, smem, causal skip) are kept; FA scheduling geometry is now expressed through `REGISTER_SOP_TILING` (`FaOutTiling` etc.), not a fixed `PlanRect2D` |

## 5. Verification (raw output)

### 5.1 Full compile

```
$ ssh gpu_node 'cd .../src && export PATH=/usr/local/cuda/bin:$PATH && make -j24 ARCH=sm_89 tapid-pyshim'
PYSHIM_EXIT=0
$ make -j24 ARCH=sm_89 build/graph_builder_test build/graph_runtime_test build/group_runtime_test build/runtime_shape_test build/sop_test
TESTS_EXIT=0
```

### 5.2 GPU tests (`gpu run --gpus 1`, L20X)

```
=== RUN build/graph_builder_test ===
graph ABI and qwen capacity contracts: PASS          (EXIT 0)
=== RUN build/graph_runtime_test ===
  [ok] dynamic frontier: publish / clear / republish stays consistent
  [ok] InitDynamicBatch: unpublished graph and out-of-range pc refused cleanly
  [ok] watchdog: progress / stall / leak / heartbeat / bounded sweep
graph_runtime_test: 3 passed, 0 failed               (EXIT 0)
=== RUN build/group_runtime_test ===
dynamic group runtime: 3 passed, 0 failed            (EXIT 0)
=== RUN build/runtime_shape_test ===
runtime_shape_test: 0 failure(s)                     (EXIT 0)
=== RUN build/sop_test 0 ===
=== sop gate: 12 passed, 0 failed                    (EXIT 0; Gates B/C/D skipped — need 4 devices, 1 given)
```

> Note on the 4-card sweep: the full `bash scripts/run_gates.sh --arch sm_89`
> needs 4 GPUs (sop B/C/D and the `maxdev` coord runner). This run used a single
> `gpu run --gpus 1`; all five required binaries pass there. `sop_test` device
> gates B/C/D self-skip at 1 device (they are 4-device cases) — an environment
> fact, not a code failure. If 4 cards become available the whole sweep should be
> re-run as `gpu run --gpus 4 --wait 60m --timeout 90m --idle-timeout 0 -- bash
> scripts/run_gates.sh --arch sm_89`.

### 5.3 Source contracts

```
sdk-boundary-lint           OK
test-core-model-boundary    OK
test-graph-completion-order OK
test-dynamic-production-cutover OK
test-tile-strategy-host-contract 1 passed
test-phase4b-shutdown-contracts   OK
test-phase3c-source-contracts     OK
test-phase5a-step2-source-contracts OK
test-phase5a-step3-source-contracts OK
test-phase5a-step4-source-contracts OK
test-phase5a-step4p5-source-contracts ALL PASS
test-phase5a-step5-source-contracts OK
test-phase5a-step6p5-source-contracts ALL PASS
test-rectangle-worker-contract OK
test-daemon-layout / test-jobissuer-pipeline-source / test-command-exercise-source OK
test-phase1c5-rowreduce-contract OK
test-phase1c6-node-ids-contract  OK
test-python-unit             194 passed
```

## 6. API/ABI change note (paste into the PR description)

This deletes the last of the legacy per-tile tiling plane that PR #183 renamed
but left behind, so it is a breaking change to the drop-in SDK surface:

- **Removed from `include/tapid/sop.cuh`** (the public SOP header): the types
  `StageTilePlan`, `DecodedTile`, `LegacyStageTileInput`, `LegacyStageGeometry`,
  `RectTopologyValidator`; the function-pointer aliases `LegacyStagePlanFn` /
  `LegacyStageDecodeFn`; and the `__host__ __device__` helpers
  `PlanRect2D`, `DecodeRect2D`, `ResolveRectDependencies`,
  `DependencyKeysInPlan`, `BeginRectTopologyValidation`,
  `AddRectTopologyTile`, `FinishRectTopologyValidation`.
- **Removed from the private graph ABI** (drop-in users never touch these, but
  internal builders/readers do): `BuildNodeGraph` / `BuildGraphProgram` /
  `NodeGraphStorage` and the compat `DefaultLegacyPlan` / `DefaultLegacyDecode`
  / `LegacyGeometryFor` / `ValidateStageTopology`; the per-tile runtime
  `InitBatch` / `AcquireJob` / `RetireJob` / `WorkerCtx` / `Retire`, the
  `ListTemplate` / `GraphNodeTemplate` / `GraphInstance` / `DependencyList` /
  `GraphFrontier` structures, and the `GraphProgram::{nodes,lists,succ_pool,
  n_nodes,n_lists,n_edges}` fields.
- **`AssignStaticSlabs` signature changed** from `(const SOP&, NodeGraphStorage*,
  uint32_t)` to `(const SOP&, uint16_t* in_slot, uint16_t* out_slot, uint16_t*
  res_slot, uint16_t* n_slabs_out, uint16_t* n_fanout_out, uint32_t n_devices)`.

Drop-in SDK authors who only use `REGISTER_SOP` / `REGISTER_SOP_TILING` and the
`TileQuery`/`TileChoice`/`SopTiling` surface are unaffected. Anything that
reached for the deleted `StageTilePlan`/`PlanRect2D`/`RectTopologyValidator`
surface must migrate to `TileChoice` + `ResolveStageShape`/`DecodeStageJob`
(`tapid/stage_tiling.cuh`), which is the replacement that has been driving the
production graph since PR #179.
