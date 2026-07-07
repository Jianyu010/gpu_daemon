# Phase 5a · Step 3 — SOP implementation notes

**Design:** [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
**Progress:** [PROGRESS_step3_sop.md](PROGRESS_step3_sop.md).

This file is the mutable implementation guide for Step 3. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, implementation-only failure behavior, and test
commands here. Short architectural correspondence is included so an implementer can verify each code
change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-07-03 coding + scrutiny pass): Step-3 source slice is landed and GPU-verified on L20X-4
> (`/home/jylong/GPU_Daemon_step3_scrut`, GPUs `0 1 2`, `ARCH=sm_89`; earlier baseline:
> `/home/jylong/GPU_Daemon_step3_verify_20260703_165644`).** The old
> `TODO(STEP3_WORKEROP_STUB)` program wheel is gone
> from JobIssuer. Loaded `PipelineProgram` nodes now resolve `SopFor(node_kind)`, use registered SOP stage
> lists, claim ping-pong scratch from the bound `ReservedSet`, and report missing or unsupported SOPs through
> explicit daemon return codes. This pass also pulled forward only the Step-4 ABI skeleton
> (`TileCtx`/`KernelDescriptor`/Tier-2 `REGISTER_WORKER_OP`) and the Step-6 registrar/header slice needed for
> public `REGISTER_SOP` dogfood. Full WorkerOP migration, coordination registration, host-loadable model
> manifests, and layer-shape SDK remain later steps. The bounded Phase-4 cases print PASS, but the
> scrutiny run exposed a pre-existing Shutdown/MoveOut teardown hang (timeout exit 124), so Step 3 must not
> claim Phase-4 process-exit cleanliness from those PASS lines alone.

## 0. Current code audit (2026-07-03)

Use this audit as the starting map for the refactor. It is source-backed against the current checkout, not
an inferred status from older progress docs.

### Already landed and reusable

- `include/buffer_types.cuh` already has the Step-2 flat program ABI: `BlockClass`, `Step`,
  `PipelineProgram`, `SetProgramPayload`, and `PipelineProgram::reserve_peak[]`.
- `DataBlock` already carries the Step-1/2 substrate fields Step 3 must reuse: `pool_id`, `BlockRef`
  metadata, `slot_epoch`, `block_class`, `layer_idx`, `pc`, `bound_sb`, travelling sidecars, `valid`, and
  legacy compatibility fields `func_type`/`directive_type`.
- `ReservedSet` exists on `ScoreBoard` and is wired by Step 2. Entry sources bind it with
  `BindEntryReservedSet`; mid-pipeline sources reuse it with `BindMidReservedSet`; suffix drop uses
  `DropSurplusReserved`. Step 3 must index this bound ledger instead of adding a fresh mid-pipeline global
  claim.
- `ScoreBoard` is already stage-indexed: `stage_jobs_expected[]`, `stage_jobs_finished[]`,
  `stage_row_finished[][]`, `stage_col_finished[][]`, `stage_tile_done[][]`, and `stage_snapshot[]` exist.
  `IsWaitingJobReady` and `PromoteReadyWaitingJobs` already implement the M4/M5 shape for `TileLocal`,
  `RowStripe`, `CrossStripe`, and `FullBarrier`.
- `FetchBuffer`, `ClaimPipelineSource`, `ClaimPipelineSink`, `StampOutputPc`, budget admit/release trace,
  `SetProgram`, and `PipelineBuilder` are the Step-2 host/device substrate Step 3 should reuse.

### Landed by the 2026-07-03 coding pass

- `include/buffer_types.cuh` now defines the Step-3 SOP descriptor types (`SOP`, `FetchRule`, `FanoutRule`,
  `WeightSource`, `JobHandlerMode`, `OutputPcPolicy`, `CombineRule`) and extends `Job` with the Step-4
  operand ABI skeleton (`in[]`, `wt[]`, arity, locality/out-mode, `transpose_b`).
- `include/sop_registry.cuh` keeps SOP lookup separate from WorkerDispatch. `SopFor(BlockClass)` returns an
  explicit `{sop, available}` result; missing entries are not `Legacy`.
- `include/tapid/registry.cuh`, `include/tapid/sop.cuh`, and `include/tapid/worker_op.cuh` provide the
  pulled-forward public registration slice: `REGISTER_SOP`, `REGISTER_WORKER_OP`, host registrar list,
  `InitRegistries()`, `TileCtx`, and `KernelDescriptor`.
- `src/registries.cu` owns the device SOP/WorkerOP tables, host SOP mirror, descriptor validation, and
  `SopWorkDemand()` / `SopRegistered()` host-device helpers. `HostScheduler::Initialize()` uploads the tables
  once per device before daemon launch.
- `src/sops_builtin.cu` dogfoods public headers only and registers the in-tree `Legacy`, `TestA`, and `TestB`
  one-stage SOPs plus descriptor-only legacy WorkerOP entries.
- `src/scheduler_daemons.cu` resolves `SopFor(frontier.step.node_kind)` before budget/sink claim, copies the
  SOP stage list into the scoreboard snapshot, uses `SelectTileHook` + `SopComputeTotalTile` /
  `SopJobDecoder`, claims `n_pingpong` scratch from the bound `ReservedSet`, releases scratch back to Spare
  on scoreboard completion, and emits `D_SOP_NOT_AVAILABLE` / `D_SOP_UNSUPPORTED`.
- `include/pipeline_validate.cuh` now derives `reserve_peak[]` from declared SOP block-set demand through
  `SopWorkDemand()`, while leaving SOP-absent bring-up kinds loadable so runtime availability remains the
  authority.
- `tests/sop_test.cu`, `tests/sop_test_sops.cu`, `tests/phase5a_step3_source_contracts.sh`, and Makefile
  targets `sop-test` / `test-phase5a-step3-source-contracts` exist. Source gates pass locally; native CUDA
  compile is blocked on this Mac by missing `nvcc`, but the checked-in CUDA Docker image compiles
  `sop-test`, `all`, `datablock-test`, and `pipeline-test`.

### Still open after this slice

- Full Step-4 WorkerOP migration: legacy Tier-1 kernels still use `WorkerDispatch` and expert lookup in the
  worker; the descriptor guard only skips lookup for `n_weights == 0` drop-in Tier-2 bodies.
- Full Step-6 SDK/API suite: model manifest load, layer-shape templates, public runtime facade, and
  `sdk-test` are not part of this slice.
- CUDA device/runtime verification on L20X-4 is complete for the Step-3 slice after the scrutiny patch:
  `datablock_test` 12/12, `pipeline_test 0 1 2` 32/32, `sop_test 0 1 2` 24/24,
  `sop_test 0 1 2 --unsupported` 24/24, and source gates PASS. The bounded Phase-4 runner prints all four
  case PASS lines but hangs in Shutdown teardown until watchdog timeout; the same hang reproduces in the
  pre-scrutiny binary, so it is tracked outside Step 3.
- `n_pinned` held-source lifetime is descriptor-reserved in 5a (`InitRegistries()` rejects `n_pinned > 0`);
  the residual client and release test remain future work.
- The closed hook table has grown since the original Step-3 slice: `Single`/`SingleSink`,
  `Single`/`BulkByDevice`, `GatherByKeyWindow`/`SingleSink`, and `Single`/`LocalScatter` now select
  concrete 2D hooks. The mixed `GatherByKeyWindow` + `LocalScatter` path and `HOST` handler mechanics
  remain explicit unavailable/deferred capabilities.

## Architectural Correspondence

Step 3 turns the selected `node_kind` into a scheduling recipe:
- `program[pc].node_kind` (Step 2) keys `SopFor(node_kind)`;
- the `SOP` descriptor supplies the stage DAG, block-set size, fetch/fanout strategy, and weight role;
- JobIssuer becomes a generic driver over the selected descriptor and its closed 5a strategy hooks;
- each `SOP.stage[].func` still names a `FuncType`; Step 4 attaches `KernelDescriptor` and WorkerOp body
  behavior to that same op id.
- `CombineRule` is a SOP-level descriptor type, not a 5b-only side table. Step 3 reserves the type
  and hook names; 5b registers the first MoE/TP clients and wires the mechanics.

Step dependencies to respect before coding:
- Step 2 must provide `DataBlock.pc`, `PipelineProgram`, and `program[pc].node_kind`; Step 3 should not
  infer SOP selection from legacy `func_type`.
- Recombine needs **no** Step-1 retained substrate (D1.15 dropped): the accumulator is an ordinary
  `B_FILLING` sink published `B_READY` on scoreboard completion (`finished == expected`, M3). Step 3 owns
  `CombineRule` + the `ReadyEmitSelector` hook; the per-sequence ready rule is deferred (D3.6).

Failure boundary:
- A claimed source whose `node_kind` has no available SOP is an implementation error, not a fallback to
  `Legacy`. JobIssuer must report "SOP not available" through the daemon/status error surface, mark the
  affected output/source state consistently with existing error handling, and avoid publishing a sink.

## Existing Code Facts To Preserve

- Step 1 substrate residuals are coded and GPU-verified: `DataBlock`, CAS claim, `slot_epoch` release
  bump, `DestRoute`/`TokenId`/`ContribCount`, `valid`, and `SubstrateMoveRow` exist. Treat block-set claim
  and scratch/pinned lifetime as Step-3 scheduling work over this substrate, not new storage work.
- Step 2 has `PipelineProgram`, `DataBlock.pc`, `ReadProgramStep`, `ClaimPipelineSource`,
  `ClaimPipelineSink`, `StampOutputPc`, feeder `entry_pc`, and bounded work-pool budget wiring. The Step-2
  source contract was updated in this pass to check the replacement program implementation
  (`SopFor(frontier.step.node_kind)`) instead of the removed `STEP3_WORKEROP_STUB` token.
- `PipelineDescriptor` and `StageDirective` still exist in
  [buffer_types.cuh](../../../../include/buffer_types.cuh); Step 3 should migrate the Legacy stage-list
  behavior into the `Legacy` SOP without breaking the existing descriptor/Legacy regression path.
- `StageDirective.func` stays a `FuncType` in Step 3. Do not move kernel shape/count/offset metadata into
  SOP; Step 4 adds the descriptor table for `FuncType` and WorkerOp bodies.
- `BlockClass` is currently `Legacy`, `TestA`, and `TestB`; `MAX_BLOCK_CLASS` is already 64. Step 3 may use
  `TestA/TestB` as bootstrap SOP keys, but real model-specific names remain SDK/client registrations later.
- `func_registry.cuh` remains the WorkerDispatch boundary; SOP lookup now lives separately in
  `include/sop_registry.cuh` and must not be collapsed back into WorkerDispatch.
- Step 6 defines `include/tapid/sop.cuh` + `REGISTER_SOP` as the public SOP SDK surface. Step 3 now pulls
  forward the minimal subset needed to dogfood SOP registration; Step 6 later unifies the shared registrar
  and completes the broader SDK/API suite.
- `Job` now carries the Step-3/4 pre-stamped operand ABI (`in[]`, `wt[]`, arity, out-mode/locality,
  `out_target_idx`, `transpose_b`) while retaining legacy `input`/`output` aliases for the current Tier-1
  WorkerDispatch path. Full WorkerOP body migration remains Step 4.
- `FetchBuffer` is the status-CAS claim surface in
  [scheduler_daemons.cu](../../../../src/scheduler_daemons.cu). The all-or-nothing block-set claim should
  compose from the Step-1 pool primitives rather than reintroducing a separate scratch ring.
- `ScoreBoard` already carries per-stage arrays. Step 3 owns the issue/unblock policy decisions noted in
  DESIGN §8, while Step 4 supplies the runtime stage extents from `dim_rule`.
- The WorkerOp bodies and descriptors are Step 4. Step 3 may use the first identity WorkerOp skeleton only
  to prove the registry path.
- `IsWaitingJobReady` and `PromoteReadyWaitingJobs` already implement the Step-3 M4/M5 shape for
  `TileLocal`, `RowStripe`, `CrossStripe`, and `FullBarrier`. Step 3 should test that SOP-driven
  `StageDependency` values reach this path, not reimplement a dependency daemon.

## Historical refactor sequence

This was the implementation order for the 2026-07-03 coding pass. It is kept as correspondence for future
reviews; the live status is the checklist below. Items not landed in this slice are explicitly deferred in
the implementation tasks.

### 1. Carve public SOP descriptor types first

- Add `FetchRule`, `FanoutRule`, `WeightSource`, `JobHandlerMode`, `CombineKeyRule`, `CombineOp`,
  `EmitRule`, `OutputPcPolicy`, `CombineRule`, and `SOP` in a private-compatible location first
  (`include/buffer_types.cuh` is acceptable for the bring-up because `StageDirective` and `BlockClass`
  already live there).
- Add `include/tapid/sop.cuh` as the public authoring header. Initially it may re-export the descriptor
  types and define a minimal compile-time `REGISTER_SOP` macro that feeds a static table; it must not
  expose scheduler, scoreboard, queue, or pool internals.
- Include the DESIGN naming clarification in code comments: `n_pinned` means held work-pool block lifetime,
  not terminal pool and not pinned host memory. If the coding pass renames it to `n_held`, update DESIGN /
  IMPLEMENT / PROGRESS together.

### 2. Add lookup without touching JobIssuer behavior yet

- Add `include/sop_registry.cuh` or a SOP-specific section in `include/func_registry.cuh` with:
  `struct SopLookup { const SOP* sop; bool available; };` and `__device__ SopLookup SopFor(BlockClass)`.
- Populate `Legacy`, `TestA`, and `TestB` through public `REGISTER_SOP` entries in test/developer TUs.
  `Legacy` should mirror today's `PipelineDescriptor` behavior so old no-program paths can coexist during
  the transition.
- Missing entries must return an unavailable sentinel, never `Legacy`.
- Keep Worker dispatch separate. `WorkerDispatch` remains Step-4/Tier-1 compute dispatch until WorkerOP
  registry conversion.

### 3. Extend `Job` only enough to carry pre-stamped operands

- Replace the single `input`/`output` assumption with fixed-cap POD arrays sized for the Step-4 ABI bring-up,
  for example `in[MAX_JOB_INPUTS]`, `wt[MAX_JOB_WEIGHTS]`, and `out_targets[MAX_JOB_OUTPUT_TARGETS]`.
  Keep legacy aliases or wrappers temporarily if needed to preserve existing kernels during the slice.
- Add `out_mode`, locality/transport tag, optional `BlockRef` output refs, sidecar refs, and
  `transpose_b`. These are implementation fields required by DESIGN §5 and Step-4 `TileCtx`; they should
  stay POD so JobQueue layout remains simple.
- Do not resolve weights in workers. Move `FindExpertById`-style semantic lookup to the Step-3 decoder path
  and let Step 4 delete the worker-side call once `TileCtx` lands.

### 4. Lift legacy tiling into SOP hooks

- Rename the current fixed helpers to Legacy-specific implementations, e.g.
  `LegacyComputeTotalTile(BatchContext, SOP, source, sink)` and
  `LegacyJobDecoder(tile_idx, BatchContext, claimed_blocks, Job*)`.
- Add hook ids or a closed switch selected by `FetchRule`/`FanoutRule` for 5a. Do not add model-specific
  branches for MoE, attention, or TP inside JobIssuer.
- First implemented hook pair: `Single` + `SingleSink` for `Legacy`/`TestA`/`TestB`; later 5a pulls added
  `Single` + `BulkByDevice`, `GatherByKeyWindow` + `SingleSink`, and `Single` + `LocalScatter` to the same
  closed 2D hook table.
- Unsupported hook pairs must return explicit unavailable/deferred results. The remaining reserved mixed
  pair is `GatherByKeyWindow` + `LocalScatter`; `HOST` handler remains reserved until its gate lands.

### 5. Replace the program-path stub in JobIssuer

For `frontier.program_path`, replace the `TODO(STEP3_WORKEROP_STUB)` block with:

1. Read `node_kind = frontier.step.node_kind`.
2. `lookup = SopFor(node_kind)`.
3. If unavailable: set daemon/status error with a message equivalent to "SOP not available"; release any
   claimed budget/sink through the existing failure path; do not enqueue jobs; do not publish a sink.
4. Claim/index the SOP block-set:
   - entry source: bind the pre-reserved `ReservedSet` and mark roles for source, sink, scratch/spares;
   - mid-pipeline source: recover `this_buffer_in->bound_sb`, index the existing `ReservedSet`, and never
     decrement a new global budget;
   - `n_pinned` means held source/intermediate role in the work pool only.
5. Initialize the scoreboard from the SOP stage list and runtime `BatchContext` counts.
6. Issue jobs by calling SOP-selected `ComputeTotalTile` / `JobDecoder`; enqueue stage 0 to `JobQueue` and
   later stages to `waiting_list`, preserving M1 eager + tile-gated behavior.
7. Stamp output `pc` through Step-2 `StampOutputPc` only for produced carriers. SOP-level
   `OutputPcPolicy::RecirculateCurrent` is reserved until a running Recombine/regroup client exists.

### 6. Remove global scratch-ring indexing from the program path

- Replace `d_config.work_pool[stage % work_pool_size]` use with claimed scratch refs derived from the bound
  `ReservedSet`.
- `n_pingpong == 0` is legal for a one-stage `SingleSink` SOP.
- Stage `s` intermediate output uses `claimed_scratch[s % n_pingpong]`; final stage uses the claimed sink.
- Add a source contract that fails on program-path references to `TODO(STEP3_WORKEROP_STUB)` and
  `d_config.work_pool[stage % d_config.work_pool_size]`.

### 7. Keep Step-4 and Step-6 seams explicit

- Step 3 may use a minimal deterministic WorkerOP stub only to prove the SOP scheduling path. It must not
  claim the full WorkerOP ABI is implemented.
- Test SOPs must include `tapid/sop.cuh` and use `REGISTER_SOP`. Private table mutation is not an
  acceptable gate shortcut.
- Layer-shape templates (Step 6) are not required to run Step 3, but any split decomposition introduced here
  must carry its own template id and budget derivation later; do not reuse a fused template's budget for a
  split `Router -> Dispatch` ordering.

## File-Level Code Map

| File | Current Step-3 role |
|------|---------------------|
| `include/buffer_types.cuh` | Defines the SOP descriptor/enums, `SopLookup`, `TileHookId`, trace `node_kind`/`layer_idx` fields, and the pre-stamped `Job` operand ABI. `sizeof(Job) <= 128` is asserted for queue-slot compactness. |
| `include/tapid/sop.cuh` | Public authoring header for `REGISTER_SOP`. Developer/test SOP TUs should include this surface, not private scheduler/pool headers. |
| `include/tapid/registry.cuh`, `src/registries.cu` | Shared registrar slice pulled forward from Step 6: host registrar list, SOP/WorkerOP host mirrors, descriptor validation, and per-device table upload through `InitRegistries()`. |
| `include/tapid/worker_op.cuh`, `include/func_registry.cuh` | Step-4 ABI skeleton pulled forward only far enough to run the Step-3 vertical slice: `TileCtx`, `KernelDescriptor`, Tier-2 body fallback, and descriptor-guarded weight lookup. |
| `include/sop_registry.cuh` | Private core SOP lookup/strategy helpers: `SopFor`, `SopWorkDemand`, `SopRegistered`, and closed 5a tile hook selection. Kept separate from `WorkerDispatch`. |
| `include/pipeline_validate.cuh` | Program load now derives `reserve_peak[]` from `SopWorkDemand()` while allowing SOP-absent but vocabulary-valid kinds to load; runtime `SopFor` remains the availability authority. |
| `src/sops_builtin.cu` | Production dogfood registrations for in-tree `Legacy`, `TestA`, `TestB` SOPs and descriptor-only legacy WorkerOP entries. |
| `src/scheduler_daemons.cu` | JobIssuer resolves `SopFor(node_kind)`, rejects unavailable/unsupported SOPs explicitly, initializes stage snapshots from SOP descriptors, claims scratch from the bound `ReservedSet`, and releases scratch on scoreboard completion. |
| `tests/sop_test_sops.cu` | Test/developer registrations for Gate B/C/D, including `SOP_RESERVED`, `SOP_FULLBAR`, fat-demand, and `StageTag` WorkerOP. |
| `tests/sop_test.cu` | Host/device/runtime Step-3 gate: registry probes, reserve-peak derivation, envelope validation, scratch claim/rollback, vertical slice, and failure boundaries. |
| `tests/phase5a_step3_source_contracts.sh` | Local source contract for removed stub, `SopFor(node_kind)` path, explicit daemon errors, registry separation, public SDK dogfood, scratch discipline, and envelope validation. |
| `Makefile` | `sop-test` and `test-phase5a-step3-source-contracts` targets. |

## Deferred / Not In The Step-3 Source Slice

These are intentionally outside the 2026-07-03 Step-3 source slice. They are not mixed into the landed
checklist below.

| Deferred item | Why deferred |
|---|---|
| `ReadyEmitSelector` runtime execution | Descriptor fields and hook names exist, but there is no Recombine/regroup client in 5a. Executing this honestly waits for the first 5b client with per-sequence ready semantics. |
| `PINNED` held-source lifetime | `n_pinned > 0` is rejected by `ValidateSopEnvelope` in this slice. The lifetime/release test belongs with the residual client that actually uses pinned work-pool blocks. |
| Mixed gather+scatter and full destination-claim protocol | `Single`+`LocalScatter` is live for local per-key scatter, and closed 2D hooks exist for `Single`+`BulkByDevice` and `GatherByKeyWindow`+`SingleSink`. The mixed `GatherByKeyWindow`+`LocalScatter` receiver path, null destination refs, and full cross-device destination-claim protocol still need Step 4/5/5b clients. |
| M2 multi-frontier pressure and Mode-T highest-`pc` order | The current 3-slab budget serializes the needed concurrently-ready frontiers. The order/collision test needs a later multi-frontier pressure harness. |
| M3 data-dependent `stage_jobs_expected` | The landed SOPs have static expected counts. Dynamic counts wait for gather/regroup/Recombine clients that derive counts from `BatchContext` or routing metadata. |
| Host-loadable SOP/model descriptors | Step 3 uses compiled `REGISTER_SOP` registrations. Runtime host-loadable manifests/descriptors remain Step 6. |
| TokenId sidecar landing | Requires real `MoveRow`/sidecar propagation in the worker data path, so this was carried out of the Step-3 scheduling slice; successor status: landed in Step 4.5 via #29/#38. |
| Split `Router -> Dispatch` budget templates | Budget-honest split templates require the later layer-shape SDK/template system. The Step-3 slice does not introduce model decomposition templates. |
| Recombine no-Join runtime proof | The no-Join rule is the live design contract, but there is no Recombine client to execute yet. Runtime proof lands with the first Recombine implementation. |
| Phase-4 clean process exit | Phase-4 bounded cases print PASS, but Shutdown/MoveOut teardown exits 124 under watchdog. This is pre-existing and tracked outside Step 3; Step 3 only records it as a regression-gate caveat. |

## Implementation Tasks

### A0. ABI pin-downs

- [x] **Final `Job` shape.** `MAX_JOB_INPUTS` / `MAX_JOB_WEIGHTS`, `in[]`, `wt[]`, arity, `out_mode`,
  `locality`, `out_target_idx`, and `transpose_b` are present in `include/buffer_types.cuh`. Per-device
  `BulkByDevice` refs remain batch/scoreboard-resident; `Job` carries only compact indices/tags.
- [x] **Queue-size bound.** `Job` is device-queue payload, not a host-command payload; code asserts
  `sizeof(Job) <= 128`.
- [x] **Hook-selection representation.** Closed 5a hook selection is explicit through `TileHookId` and
  `SelectTileHook(fetch, fanout)`. Unsupported fetch/fanout combinations return `Unavailable`.
- [x] **Hook-facing context.** The live 5a hook path passes `BatchContext` plus output row/col shape into
  `SopComputeTotalTile` / `SopJobDecoder`; reserved `BatchContext` fields remain for 5b gather/regroup.

### A. Types + registry

- [x] `SOP`, `FetchRule`, `FanoutRule`, `WeightSource`, `JobHandlerMode`, `OutputPcPolicy`,
  `CombineRule`, `CombineKeyRule`, `CombineOp`, and `EmitRule` are defined in `include/buffer_types.cuh`.
- [x] `WeightBindKind` has been removed from the Step-3 plan. The split is `WeightSource` at SOP level and
  Step-4 `KernelDescriptor.n_weights` for op arity/offsets.
- [x] Public SOP dogfood exists: `include/tapid/sop.cuh` + `REGISTER_SOP`; in-tree test SOPs and built-ins
  are registered through public headers.
- [x] `SopFor(BlockClass)` lives in `include/sop_registry.cuh`; unavailable lookup is explicit and does not
  fall back to `Legacy`.
- [x] Production built-ins register `Legacy`, `TestA`, and `TestB`. The `sop_test` target intentionally
  builds without production built-ins, so it can prove `Legacy` absence is not silently substituted.
- [x] Registration validation exists in `ValidateSopEnvelope`: rejects zero/over `n_stages`, `HOST`,
  `n_pinned > 0`, multi-stage-without-scratch, and block-set over `M_MAX`.

### B. JobIssuer generic driver

- [x] Program path is now `SopFor(node_kind) -> stage snapshot -> bound ReservedSet scratch claim ->
  SOP-selected tile hooks -> StampOutputPc`.
- [x] JobIssuer remains model-agnostic for the landed slice. Live closed hooks are
  `Single`/`SingleSink`, `Single`/`BulkByDevice`, `GatherByKeyWindow`/`SingleSink`, and
  `Single`/`LocalScatter`; mixed `GatherByKeyWindow`/`LocalScatter` and `HOST` return explicit
  unsupported errors.
- [x] SOP selection comes from `frontier.step.node_kind`; `DataBlock.block_class` and `layer_idx` are caches
  stamped from the flat program.
- [x] Missing SOP reports `D_SOP_NOT_AVAILABLE`, marks the source `B_ERROR`, enqueues no jobs, and publishes
  no sink.
- [x] Reserved 5a capabilities report `D_SOP_UNSUPPORTED`, not silent success.
- [x] Scratch is claimed from the batch's bound `ReservedSet` with all-or-nothing rollback; the program path
  no longer uses `d_config.work_pool[stage % d_config.work_pool_size]` as a global scratch ring.
- [x] Scratch is released back to idle `Spare` on scoreboard completion before parking the bound scoreboard.
- [x] M1/M4/M5 live in the current dependency path: SOP stage dependencies reach
  `IsWaitingJobReady` / `PromoteReadyWaitingJobs`, and the scrutiny gate exercises RowStripe plus
  FullBarrier on the SOP path.

### C. Host load / SDK path

- [x] Minimal compile/link-time `REGISTER_SOP` path is pulled forward and verified.
- [x] Per-device table upload through `InitRegistries()` runs from `HostScheduler::Initialize()`.
- [x] Host-side SOP mirror and `SopWorkDemand()` let program load compute `reserve_peak[]` from declared
  SOP demand.

### D. Tests

Step 3 must be judged by the real scheduler seam, not by type compilation alone.

**Gate A — source/ABI contracts (local, no GPU).**
- [x] `test-phase5a-step3-source-contracts` rejects `TODO(STEP3_WORKEROP_STUB)` and program-path global
  scratch fallback.
- [x] Source contract requires `SopFor(frontier.step.node_kind)`, `D_SOP_NOT_AVAILABLE`, and
  `D_SOP_UNSUPPORTED`.
- [x] Source contract keeps SOP registry separate from WorkerDispatch and preserves `StageDirective.func`
  as `FuncType`.
- [x] Source contract requires developer/test SOP TUs to include public `tapid/sop.cuh` and use
  `REGISTER_SOP`.
- [x] Source contract covers `SopWorkDemand`, `SopRegistered`, and `ValidateSopEnvelope`.

**Gate B/H — descriptor, registry, and claim units (`sop_test`).**
- [x] Host mirror sees `TestA`/`TestB`, absent kinds are null, and `SopWorkDemand()` derives declared
  block-set demand.
- [x] Program `reserve_peak[]` derives from declared SOP demand; fat entry demand above `N_WORK_SLABS` is
  rejected at load.
- [x] `ValidateSopEnvelope` unit-tests accept path plus six rejection rules.
- [x] Device `SopFor` sees `TestA`/`TestB`, treats `Legacy`/unregistered ids as unavailable in the test
  build, and verifies the two-stage `TestB` descriptor.
- [x] `ScratchClaimUnit` directly tests success, release, and all-or-nothing rollback over the real
  pool/ledger.
- [x] Hook selection unit verifies `Single`/`SingleSink -> Single2D` and reserved shapes -> `Unavailable`.

**Gate C — vertical-slice runtime.**
- [x] Runtime program uses registered SOPs through the real daemons and verifies terminal output.
- [x] Deterministic oracle is stronger than identity: `TestA -> TestB -> FullBarrier kind -> TestA`
  produces `out == in + 222`; the old Step-2 stub wheel would produce a different value.
- [x] Runtime trace verifies `pc` advancement and terminal non-requeue.
- [x] Inherited cached `node_kind`/`layer_idx` debt is closed: `IssueTraceRecord` carries the fields, and
  Gate C asserts the expected sequence.
- [x] Budget quiesce verifies work-pool free returns to `N_WORK_SLABS` after scratch release.

**Gate D — negative/failure tests.**
- [x] SOP-absent program loads, then runtime reports unavailable SOP and publishes no result.
- [x] Registered reserved-capability SOP loads, then runtime reports `D_SOP_UNSUPPORTED` and publishes no
  result.
- [x] Because each daemon-stopping error terminates the process, Gate D is split into
  `./build/sop_test 0 1 2` and `./build/sop_test 0 1 2 --unsupported`.
- [x] Registration-time envelope and load-time fat-demand failures are directly unit-tested.

**Gate E — regressions.**
- [x] `datablock_test` remains green on L20X-4.
- [x] `pipeline_test 0 1 2` remains green on L20X-4: Gate A 10/10 + Gate B 22/22 = 32/32.
- [x] Step-3 `sop_test 0 1 2` and `sop_test 0 1 2 --unsupported` pass on L20X-4 after the scrutiny patch.
- [x] Phase-4 bounded cases print PASS on L20X-4, but the process hangs during Shutdown teardown and exits
  124 under watchdog. The same behavior reproduces in the pre-scrutiny binary, so it is not a Step-3
  regression, but it is not an exit-0 regression gate.
- [x] Makefile targets exist: `sop-test` and `test-phase5a-step3-source-contracts`.
- [x] Inherited cached `node_kind`/`layer_idx` debt is closed by trace fields plus Gate C2b.

### E. Verify on node

- [x] Local/source gates: `make test-phase5a-step2-source-contracts test-phase5a-step3-source-contracts` →
  PASS.
- [x] L20X-4 build: `make sop-test pipeline-test datablock-test ARCH=sm_89` → exit 0.
- [x] L20X-4 Step-3 gate: `./build/sop_test 0 1 2` → 24 passed, 0 failed, exit 0.
- [x] L20X-4 reserved-capability gate: `./build/sop_test 0 1 2 --unsupported` → 24 passed, 0 failed,
  exit 0.
- [x] L20X-4 Step-2 regression: `./build/pipeline_test 0 1 2` → 32 passed, 0 failed.
- [x] L20X-4 Step-1 regression: `./build/datablock_test` → 12 passed, 0 failed.
- [x] L20X-4 Phase-4 bounded cross-regression: all four cases print PASS, but watchdog kills Shutdown
  teardown with exit 124. Treat the PASS lines as behavioral evidence only, not process-clean evidence.
