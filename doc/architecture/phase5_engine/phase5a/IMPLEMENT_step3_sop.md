# Phase 5a · Step 3 — SOP implementation notes

**Design:** [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
**Progress:** [PROGRESS_step3_sop.md](PROGRESS_step3_sop.md).

This file is the mutable implementation guide for Step 3. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, implementation-only failure behavior, and test
commands here. Short architectural correspondence is included so an implementer can verify each code
change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-06-30): DESIGN captured, implementation not started; Step 1 is frozen and Step 2 is
> source-landed enough to expose the Step-3 seam.** Current code still runs loaded `PipelineProgram` nodes
> through `TODO(STEP3_WORKEROP_STUB)` in JobIssuer: one legacy single-op wheel is synthesized from the
> `DataBlock` compatibility fields instead of dispatching through `SopFor(node_kind)`. Step 3 starts by
> replacing that stub with the real SOP registry path while keeping WorkerOP bodies deliberately minimal.
> The first durable vertical slice is therefore: Pipeline + public `REGISTER_SOP` dogfood +
> `SopFor(TestA/TestB or bootstrap node_kind)` + one/two simple SOP descriptors + a minimal
> Step-4-compatible WorkerOP body/stub, enough to prove JobIssuer->SOP->scoreboard->worker integration
> without waiting for real MoE WorkerOP math. Test SOPs must enter through the designed SOP SDK surface,
> not by hand-patching private registry tables.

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
  `ClaimPipelineSink`, `StampOutputPc`, feeder `entry_pc`, and scalar bootstrap credit wiring. Gate B is
  still open, but the source seam for Step 3 is explicit: `src/scheduler_daemons.cu` still carries
  `TODO(STEP3_WORKEROP_STUB)`.
- `PipelineDescriptor` and `StageDirective` still exist in
  [buffer_types.cuh](../../../../include/buffer_types.cuh); Step 3 should migrate the Legacy stage-list
  behavior into the `Legacy` SOP without breaking the existing descriptor/Legacy regression path.
- `StageDirective.func` stays a `FuncType` in Step 3. Do not move kernel shape/count/offset metadata into
  SOP; Step 4 adds the descriptor table for `FuncType` and WorkerOp bodies.
- `BlockClass` is currently `Legacy`, `TestA`, and `TestB`; `MAX_BLOCK_CLASS` is already 64. Step 3 may use
  `TestA/TestB` as bootstrap SOP keys, but real model-specific names remain SDK/client registrations later.
- `func_registry.cuh` currently contains only WorkerDispatch; there is no SOP registry yet. Add SOP lookup
  without collapsing it into WorkerDispatch.
- Step 6 defines `include/tapid/sop.cuh` + `REGISTER_SOP` as the public SOP SDK surface. Step 3 now pulls
  forward the minimal subset needed to dogfood SOP registration; Step 6 later unifies the shared registrar
  and completes the broader SDK/API suite.
- `Job` is still single-input/single-output (`input`, `output`) and WorkerDispatch is still direct
  `FuncType` dispatch. Step 3 can keep the first vertical slice on that ABI, but must document and shape
  the `JobDecoder` seam so Step 4 can extend `Job` to multi-input/weight/output-target stamping.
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

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | Add `SOP`, `FetchRule`, `FanoutRule`, `WeightSource`, `CombineRule`, `CombineKeyRule`, `CombineOp`, `EmitRule`, and `OutputPcPolicy`; retain `StageDirective.func` as `FuncType`. |
| `include/tapid/sop.cuh` (new) | Public Step-3 SOP SDK header: re-export public descriptor enums/types as needed, define the minimal `REGISTER_SOP` macro/helper shape, and keep developer SOP TUs away from private scheduler/scoreboard/pool headers. |
| `include/func_registry.cuh` or a new `include/sop_registry.cuh` | Add SOP registry table + `SopFor(BlockClass)` lookup; keep it separate from WorkerDispatch even if both are included by JobIssuer. |
| `src/scheduler_daemons.cu` | JobIssuer selects `SopFor(node_kind)`; reports unavailable SOP as an error; claims the SOP block-set all-or-nothing; uses claimed ping-pong scratch; stamps jobs through `ComputeTotalTile`, `JobDecoder`, fetch/fanout hooks, and the reserved `ReadyEmitSelector` hook; initializes ScoreBoard from SOP. |
| host command path | Add register/load SOP command only after the compiled bootstrap table is green; descriptor ABI should remain compatible with the later host-loadable table. |
| `tests/sop_test.cu` (new) | Device/unit gate for SOP registry, descriptor validation, block-set claim, scoreboard init, dependency predicates, and unavailable-SOP error behavior. |
| `tests/phase5a_step3_source_contracts.sh` (new) | Source contract that proves JobIssuer no longer contains the Step-3 legacy program stub, that `SopFor` is used on the program path, and that missing SOP is explicit. |
| `Makefile` | Add `sop-test` and `test-phase5a-step3-source-contracts` targets, matching the Step-1/Step-2 gate style. |

## Implementation Tasks

### A. Types + registry
- [ ] Add `SOP {n_stages, stage[], n_pingpong, n_pinned, fetch, fanout, weight_src, combine_rule?}`.
  `combine_rule` is empty/default for non-Recombine SOPs.
- [ ] Add `FetchRule {Single, GatherByKeyWindow}`, `FanoutRule {SingleSink, BulkByDevice, LocalScatter}`,
  and `WeightSource {None, RoutedExpert, SharedExpert, DenseWeight}`.
- [ ] Add `CombineKeyRule {SeqKey, TileKey}`,
  `CombineOp {Sum, WeightedSum, SliceAssembleThenSum}`,
  `EmitRule {EmitForwardBlock}` (destination — origin=zig-zag / forward — is `DestRoute` addressing, not an
  emit kind), and `CombineRule {key_rule, op, emit, expected_static}`. `expected_static == 0` means derive
  from `BatchContext` / routing metadata / TP config.
- [ ] Add `OutputPcPolicy {DefaultNext, RecirculateCurrent}`. `DefaultNext` is the normal Step-2
  successor stamp; `RecirculateCurrent` stamps a fresh retry/regroup carrier with the current `pc`.
- [ ] Reserve `ReadyEmitSelector` as the strategy hook behind `CombineRule.emit`: select ready units and
  publish their accumulator output `B_READY` plus the desired `OutputPcPolicy`. It is not a `FetchRule`
  variant. The **per-sequence** ready rule is deferred (D3.6); 5a publishes on scoreboard completion. No
  retained/`JoinMeta` state (D1.15).
- [ ] Remove any remaining `WeightBindKind` wording from implementation comments; the split is
  `WeightSource` (whose weights) plus Step-4 `KernelDescriptor.n_weights` (how many/where).
- [ ] Add the minimal public SOP SDK surface in `include/tapid/sop.cuh` and require in-tree test SOPs to
  use `REGISTER_SOP`.
- [ ] Add `SopFor(BlockClass)` lookup in `func_registry.cuh` or `include/sop_registry.cuh`.
- [ ] Define the unavailable-SOP sentinel/lookup result. A missing entry must be distinguishable from a
  valid `Legacy` SOP.
- [ ] Migrate today's global `PipelineDescriptor` behavior into the `Legacy` node-kind SOP.
- [ ] Keep the Step-3 registrar implementation minimal if needed, but preserve the public contract: SOP
  authors include `tapid/sop.cuh`; private table population is an implementation detail behind
  `REGISTER_SOP`, not the test authoring path.

### B. JobIssuer generic driver
- [ ] Replace the inlined global stage-list path with:
  `load SOP -> claim block-set -> InitScoreboard -> ComputeTotalTile/JobDecoder -> stamp output pc`.
- [ ] Keep JobIssuer as a generic driver. New models add registry rows and strategy hook implementations;
  the JobIssuer body should not gain model-specific branches for MoE TopK, TP, or attention.
- [ ] Resolve SOP selection from Step-2 `program[pc].node_kind`; `block_class`/`layer_idx` are caches, and
  legacy `func_type` is only for the Legacy fallback.
- [ ] Implement `ComputeTotalTile(BatchContext) -> count` and
  `JobDecoder(tile_idx, BatchContext, claimed_blocks) -> Job` as explicit strategy hooks. Legacy SOP's
  decoder is today's inlined logic lifted into the registry.
- [ ] **Job operand ABI (from DESIGN §5 operand-resolution decision):** extend `Job` with multi-input
  `in[]` + `wt[]` (replacing the single `input`) so `JobDecoder` can stamp activation@activation operands
  (e.g. attention `Q@Kᵀ`, `S@V`); resolve inputs from claimed DataBlocks and weights via
  `ResolveWeight(role, layer)` (per-stage). Output stays wrapper-routed (Step 4).
- [ ] **Add a light `transpose_b` flag on `Job`** (implementation detail, not architectural): set by
  `JobDecoder` for `Qᵀ`/`Kᵀ`-style stages, read by the generic GEMM WorkerOP body. Cheap, avoids a separate
  transposed-GEMM op id.
- [ ] Reserve `ReadyEmitSelector(ctx, claimed_blocks) -> ready sequences + output block(s) +
  OutputPcPolicy` for Recombine emit/re-gather SOPs. 5b fills the first body, but Step 3 owns the hook
  slot and the "not a FetchRule" boundary. The per-sequence completion signal + packing policy are
  deferred (D3.6).
- [ ] If `SopFor(node_kind)` is unavailable, report the error explicitly, set the existing daemon/error
  status path, recycle or preserve blocks according to the current failure convention, and do not enqueue
  jobs for that source.
- [ ] Claim `n_pingpong` scratch + `n_pinned` + required sink(s) all-or-nothing; release partial claims and
  retry rather than publishing a partially initialized ScoreBoard.
- [ ] For `BulkByDevice`, claim one destination `DataBlock` only for each device with at least one output
  row. Represent empty destinations with an explicit null/unused output ref so SBW can distinguish them
  from claimed-but-not-issued scoreboards.
- [ ] Replace `ibuf[stage % 3]` usage with `claimed_scratch[stage % n_pingpong]`.
- [ ] Keep PINNED source blocks held until the SOP's consuming stage completes.
- [ ] Implement `FetchRule::Single` and `FanoutRule::SingleSink`; leave `GatherByKeyWindow`,
  `BulkByDevice`, `LocalScatter`, and Recombine combinations of
  `Single/GatherByKeyWindow` + `SingleSink/BulkByDevice` as uniform hooks/stubs for 5b.
- [ ] Stamp job `out_mode` from `FanoutRule` while keeping transport choice in the Step-4 WorkerOp wrapper.
- [ ] Preserve the fan-out tiering boundary: SOP names only the locality class; `JobDecoder` resolves
  locality/target ids (`local` / `intra_node` / `inter_node`); the Step-4 WorkerOp wrapper chooses P2P,
  RDMA, UB, or other transport.
- [ ] **No `BlockRole::Join` / retain policy (D1.15 dropped).** A Recombine accumulator is claimed as an
  ordinary sink (`B_CLEANED→B_FILLING`); it stays `B_FILLING` across the gather window and SBW publishes it
  `B_READY` on scoreboard completion. No retained-anchor stamping.
- [ ] Wire ScoreBoard init + M1–M5 per DESIGN §8 (decisions **settled 2026-06-25, design-cleared**):
  **M1** eager + tile-gated issue (WaitList key = `(stage, row|col)`); **M2a** per-stage counters
  authoritative (flat `n_jobs_*` derived/retired), batch-complete = last-stage-done; **M2b — superseded
  2026-06-30 by Step-2 §5.7.1/D2.28:** do NOT claim/decrement `credits -= n_pingpong+n_pinned+n_sink` per
  SOP. Instead: `term_in` admission reserves `reserve_peak[entry]` from the `free` counter once; a
  mid-pipeline SOP **claims its block-set by indexing the batch's pre-reserved `ReservedSet`** (no new
  global claim); batch-complete/suffix-drop returns `reserve_peak` to `free` (load-floor `cap_work ≥
  combine_M_sop + one local reserve_peak`, §5.9.4); **M3** stamp `stage_jobs_expected` from `BatchContext`
  for data-dependent stages; **M4** `StageDependency {TileLocal, RowStripe, CrossStripe, FullBarrier}`
  predicates (pure `ColStripe` deferred); **M5** `ScoreBoardWatcher` daemon as the unblock actor (extend
  `PromoteReadyWaitingJobs`).

### C. Host load / SDK path
- [ ] Pull forward the minimal `REGISTER_SOP` path from Step 6 for Step-3 test SOPs. This is compile/link-time
  SDK registration, not a runtime `SetProgram`-style API and not device-code hot loading.
- [ ] If descriptor upload/host-loadable SOP tables are introduced in Step 3, keep them behind the same
  public SDK authoring path and validate payloads before table install.
- [ ] If Step 3 starts with a compiled bootstrap table, the table entries must still be produced by
  `REGISTER_SOP` in test/developer TUs so Step 6 can replace only registrar plumbing, not test semantics.

### D. Tests
Step 3 should not stop at a "types compile" test. SOP as a substrate is only meaningful when it drives
the real scheduler seam. The gate should therefore be layered:

**Gate A — source/ABI contracts (local, no GPU).**
- [ ] `test-phase5a-step3-source-contracts`: assert the program path no longer contains
  `TODO(STEP3_WORKEROP_STUB)` or a synthetic one-stage legacy wheel for `program_path`.
- [ ] Assert JobIssuer resolves `SopFor(frontier.step.node_kind)` (or equivalent) before issue, and that a
  null/missing result reaches an explicit SOP-not-available error path.
- [ ] Assert SOP registry code is separate from WorkerDispatch; `StageDirective.func` remains `FuncType`.
- [ ] Assert in-tree test SOPs include `tapid/sop.cuh` and use `REGISTER_SOP`; tests must not populate
  private SOP tables directly or include private scheduler/scoreboard/pool headers.
- [ ] Assert `SOP`/strategy enums/`OutputPcPolicy`/`CombineRule` sizes stay POD/static-table friendly and
  `MAX_BLOCK_CLASS` bounds the table.

**Gate B — descriptor + registry device unit (`sop_test`, single process).**
- [ ] Define bootstrap SOP_A in a test/developer TU through `REGISTER_SOP`: 1 stage,
  `Single`/`SingleSink`, `n_pingpong=0 or 1`, no pinned, `DefaultNext`. Verify
  `SopFor(BlockClass::TestA)` returns SOP_A and missing ids return the unavailable sentinel rather than
  `Legacy`.
- [ ] Define bootstrap SOP_B through `REGISTER_SOP`: 2 stages, `RowStripe`, one claimed scratch block, no
  pinned. Verify `InitScoreboard` sees `n_stages=2`, per-stage expected counts, and
  `stage_snapshot[0].dep=RowStripe`.
- [ ] Unit-test the all-or-nothing block-set claim against a small test pool: success claims exactly
  `n_pingpong + n_pinned + n_sink`; partial pressure releases every tentative claim and leaves no
  `B_FILLING` leaks.
- [ ] Unit-test scratch selection: stage-0 output uses the claimed scratch, last-stage output uses the
  claimed sink, and no code indexes `d_config.work_pool[stage % work_pool_size]` as the SOP scratch ring.
- [ ] Unit-test pinned lifetime with a mini-residual SOP: source stays unreleased until the consuming stage
  completes; release uses `SubstrateReleaseToCleaned` and bumps `slot_epoch`.
- [ ] Unit-test strategy hook dispatch: `ComputeTotalTile` and `JobDecoder` are selected through the SOP
  hook id/enum, not via model-specific JobIssuer branches. For 5a, `GatherByKeyWindow`, `BulkByDevice`,
  `LocalScatter`, and `ReadyEmitSelector` may return explicit unavailable/deferred results.

**Gate C — vertical-slice runtime test (real daemons, simple WorkerOP stub allowed).**
- [ ] Load a tiny program `TestA -> TestB -> Legacy/terminal` with the Step-2 `SetProgram` path, feed one
  terminal block, and run the real daemons until terminal output. Acceptance: the output block reaches
  terminal `B_READY`, `pc` advances through the program, and the program path used `SopFor` rather than
  DataBlock `func_type` fallback.
- [ ] The SOPs used by that program must be the same `REGISTER_SOP` test SOPs from Gate B. No runtime test
  may rely on an unregistered private bootstrap row.
- [ ] Use deterministic math stronger than pure identity when practical: e.g. MatSum-style add with known
  constants or a stage tag written by the stub WorkerOP. The point is not MoE correctness; it is proving
  that different SOPs select different stage lists and output targets through the real scheduler.
- [ ] SOP_B must be two-stage so the test exercises the existing WaitList/PromotionQueue path. Pick a small
  matrix/tile shape or test build constants so the gate is fast and bounded.
- [ ] Verify per-stage completion, `ScoreBoardWatcher` promotion, source cleanup, sink publish, and terminal
  credit release. Success requires process exit 0, not only printed PASS lines.

**Gate D — negative/failure tests.**
- [ ] Unavailable SOP: install a program step with a registered-by-Pipeline but absent-from-SOP `node_kind`;
  JobIssuer reports "SOP not available", sets the existing daemon/status error surface, does not enqueue
  jobs, and does not publish a sink.
- [ ] Block pressure: configure the test pool with fewer free work blocks than SOP_B demands; JobIssuer
  releases partial claims, leaves source retryable or errors according to the chosen failure convention,
  and never publishes a partially initialized ScoreBoard.
- [ ] Deferred hooks: a placeholder Recombine SOP may carry `CombineRule`, but `ReadyEmitSelector`
  unavailable must be explicit and must not be treated as a `FetchRule` or silent success.

**Gate E — regressions.**
- [ ] Legacy no-program path remains green.
- [ ] Existing `pipeline-test` Gate A **and Gate B (22/22 PASS as of 2026-07-03)** remain green — Gate B is
  no longer Step-2-open; Step-3 changes to the JobIssuer program path must not regress it.
- [ ] `datablock_test` remains green.
- [ ] Phase 4 bounded E2E remains green under watchdog.
- [ ] `Makefile` targets: `sop-test` and `test-phase5a-step3-source-contracts`.

**Retrospective test debts inherited from Step-2 Gate B (deferred 2026-07-03; see PROGRESS_step2 task G
for the full rationale — this list exists so Step 3 does not forget them):**
- [ ] **Mode T highest-`pc` drain-priority ORDER** (→ fold into **M2**): Step-2 B4-T could not assert
  issue order because `N_WORK_SLABS=3` + entry `reserve_peak=2` budget-serializes batches — two
  concurrently-ready frontiers at different `pc`s never coexist. Once M2's per-SOP block-set sizes allow
  real multi-frontier pressure, assert from the trace that a ready higher-`pc` frontier is issued before
  a ready lower-`pc` one; consider adding a readiness-snapshot field to `IssueTraceRecord`.
- [ ] **Cached `node_kind`/`layer_idx` assert** (→ fold into **Gate C**): Step-2 B1 asserted only
  `pc`/`pc_out`. Here the caches become load-bearing (`SopFor(node_kind)`), so corruption fails the value
  oracle implicitly — still add explicit `node_kind`/`layer_idx` fields to the trace record + assert, so
  a cache bug localizes instead of surfacing as a wrong-value mystery.
- [ ] **TokenId label landing, D2.16** (→ fold into **Gate C**): unimplementable in Step 2 — the dummy
  single-op wheel never copies sidecars, so `term_out.token_id` was never populated. Once the real SOP
  data path propagates sidecars (`MoveRow`), assert `seq_id`/`pos` land at the right output slot.
- *(Not inherited:* adversarial concurrent-odd-version seqlock stress stays out of scope — the §6.6
  quiesced-swap contract excludes in-flight hot swap; it waits for a future true hot-swap mode.)

### E. Verify on node
- [ ] Local/source gate: `make test-phase5a-step3-source-contracts`.
- [ ] Compile gate: `make clean all sop-test pipeline-test datablock-test ARCH=sm_89`.
- [ ] Device unit: `./build/sop_test` -> PASS, including unavailable-SOP and block-pressure cases.
- [ ] Runtime/regression: bounded daemon vertical slice and existing Phase 4 smoke under `timeout`; record
  both visible PASS lines and process exit code.
- [ ] Record GPU model/topology, node name, commit, and command output in
  [PROGRESS_step3_sop.md](PROGRESS_step3_sop.md). Primary node remains L20X-4 unless the server plan changes.
