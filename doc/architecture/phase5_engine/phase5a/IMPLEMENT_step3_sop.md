# Phase 5a · Step 3 — SOP implementation notes

**Design:** [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
**Progress:** [PROGRESS_step3_sop.md](PROGRESS_step3_sop.md).

This file is the mutable implementation guide for Step 3. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, implementation-only failure behavior, and test
commands here. Short architectural correspondence is included so an implementer can verify each code
change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-06-23): DESIGN captured, implementation not started.** Step 3 should start with the
> durable vertical slice agreed during Step 2 review: Pipeline + one identity SOP + one identity WorkerOp
> body (Step 4 skeleton), all wired through the real `SopFor` and WorkerOp ABI rather than the Legacy
> bypass.

## Architectural Correspondence

Step 3 turns the selected `node_kind` into a scheduling recipe:
- `program[pc].node_kind` (Step 2) keys `SopFor(node_kind)`;
- the `SOP` descriptor supplies the stage DAG, block-set size, fetch/fanout strategy, and weight role;
- JobIssuer becomes a generic driver over the selected descriptor and its closed 5a strategy hooks;
- each `SOP.stage[].func` still names a `FuncType`; Step 4 attaches `KernelDescriptor` and WorkerOp body
  behavior to that same op id.
- `CombineRule` is a SOP-level descriptor type, not a Step-8-only side table. Step 3 reserves the type
  and hook names; Step 8 registers the first MoE/TP clients and wires the mechanics.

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

- `PipelineDescriptor` and `StageDirective` already exist in
  [buffer_types.cuh](../../../../include/buffer_types.cuh); Step 3 should migrate the Legacy stage-list
  behavior into the `Legacy` SOP without breaking the existing regression path.
- `StageDirective.func` stays a `FuncType` in Step 3. Do not move kernel shape/count/offset metadata into
  SOP; Step 4 adds the descriptor table for `FuncType` and WorkerOp bodies.
- `FetchBuffer` is the status-CAS claim surface in
  [scheduler_daemons.cu](../../../../src/scheduler_daemons.cu). The all-or-nothing block-set claim should
  compose from the Step-1 pool primitives rather than reintroducing a separate scratch ring.
- `ScoreBoard` already carries per-stage arrays. Step 3 owns the issue/unblock policy decisions noted in
  DESIGN §8, while Step 4 supplies the runtime stage extents from `dim_rule`.
- The WorkerOp bodies and descriptors are Step 4. Step 3 may use the first identity WorkerOp skeleton only
  to prove the registry path.

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | Add `SOP`, `FetchRule`, `FanoutRule`, `WeightSource`, `CombineRule`, `CombineKeyRule`, `CombineOp`, `EmitRule`, and `OutputPcPolicy`; retain `StageDirective.func` as `FuncType`. |
| `include/func_registry.cuh` | Add SOP registry table + `SopFor(BlockClass)` lookup; reserve the later host-loadable path if D3.1 resolves that way. |
| `src/scheduler_daemons.cu` | JobIssuer selects `SopFor(node_kind)`; reports unavailable SOP as an error; claims the SOP block-set all-or-nothing; uses claimed ping-pong scratch; stamps jobs through `ComputeTotalTile`, `JobDecoder`, fetch/fanout hooks, and the reserved `ReadyEmitSelector` hook; initializes ScoreBoard from SOP. |
| host command path | Add register/load SOP command if D3.1 resolves host-loadable for Step 3. |
| `tests/sop_test.cu` (new) | Two-node-kind SOP test, scratch isolation, pinned-source lifetime, and unavailable-SOP error path. |
| `Makefile` | Add `sop-test` target, single-call nvcc style like the existing phase test targets. |

## Implementation Tasks

### A. Types + registry
- [ ] Add `SOP {n_stages, stage[], n_pingpong, n_pinned, fetch, fanout, weight_src, combine_rule?}`.
  `combine_rule` is empty/default for non-Recombine SOPs.
- [ ] Add `FetchRule {Single, GatherByKeyWindow}`, `FanoutRule {SingleSink, BulkByDevice, LocalScatter}`,
  and `WeightSource {None, RoutedExpert, SharedExpert, DenseWeight}`.
- [ ] Add `CombineKeyRule {SeqKey, TileKey}`,
  `CombineOp {Sum, WeightedSum, SliceAssembleThenSum}`,
  `EmitRule {EmitForwardBlock}` (destination — origin=zig-zag / forward — is `BackRoute` addressing, not an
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
- [ ] Add `SopFor(BlockClass)` lookup in `func_registry.cuh`.
- [ ] Define the unavailable-SOP sentinel/lookup result. A missing entry must be distinguishable from a
  valid `Legacy` SOP.
- [ ] Migrate today's global `PipelineDescriptor` behavior into the `Legacy` node-kind SOP.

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
  OutputPcPolicy` for Recombine emit/re-gather SOPs. Step 8 fills the first body, but Step 3 owns the hook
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
  `Single/GatherByKeyWindow` + `SingleSink/BulkByDevice` as uniform hooks/stubs for Step 8.
- [ ] Stamp job `out_mode` from `FanoutRule` while keeping transport choice in the Step-4 WorkerOp wrapper.
- [ ] Preserve the fan-out tiering boundary: SOP names only the locality class; `JobDecoder` resolves
  locality/target ids (`local` / `intra_node` / `inter_node`); the Step-4 WorkerOp wrapper chooses P2P,
  RDMA, UB, or other transport.
- [ ] **No `BlockRole::Join` / retain policy (D1.15 dropped).** A Recombine accumulator is claimed as an
  ordinary sink (`B_CLEANED→B_FILLING`); it stays `B_FILLING` across the gather window and SBW publishes it
  `B_READY` on scoreboard completion. No retained-anchor stamping.
- [ ] Wire ScoreBoard init + M1–M5 per DESIGN §8 (decisions **settled 2026-06-25, design-cleared**):
  **M1** eager + tile-gated issue (WaitList key = `(stage, row|col)`); **M2a** per-stage counters
  authoritative (flat `n_jobs_*` derived/retired), batch-complete = last-stage-done; **M2b** admission credit
  = per-pool **free-block budget**, `credits -= n_pingpong+n_pinned+n_sink` at the all-or-nothing claim,
  returned on batch-complete (scalar `K_max` = uniform-demand special case; load-floor `cap−reserve ≥ largest
  single SOP block-set`); **M3** stamp `stage_jobs_expected` from `BatchContext` for data-dependent stages;
  **M4** `StageDependency {TileLocal, RowStripe, CrossStripe, FullBarrier}` predicates (pure `ColStripe`
  deferred); **M5** `ScoreBoardWatcher` daemon as the unblock actor (extend `PromoteReadyWaitingJobs`).

### C. Host load path
- [ ] If Step 3 chooses host-loadable SOPs, add host command payload validation and loader wiring.
- [ ] If Step 3 chooses a compiled bootstrap table first, keep the ABI shape compatible with the later
  host-loadable path.

### D. Tests
- [ ] Two-node-kind test: register SOP_A (1-stage, Single/SingleSink) and SOP_B (2-stage RowStripe,
  1 ping-pong scratch); two DataBlocks tagged A and B flow with correct stage sets, deps, block-sets,
  and output.
- [ ] Unavailable-SOP test: a source stamped with an unregistered `node_kind` reports SOP-not-available
  and does not silently run `Legacy`.
- [ ] Scratch isolation: SOP_B's intermediate is a claimed scratch block, recycled on complete; two
  concurrent SOP_B batches do not collide.
- [ ] PINNED lifetime: source held across stages (mini-residual), recycled only after the consuming stage.
- [ ] Strategy-hook tests: `ComputeTotalTile` / `JobDecoder` are invoked through the registry path, not
  hardcoded in JobIssuer; a placeholder Recombine SOP can register `CombineRule` and prove
  `ReadyEmitSelector` is unavailable/stubbed without being treated as a `FetchRule`.
- [ ] Regression: Legacy SOP path remains green.
- [ ] `Makefile` target `sop-test`.

### E. Verify on node
- [ ] `make sop-test ARCH=sm_89 && ./build/sop_test` -> PASS.
- [ ] Record GPU model/topology, node name, commit, and command output in
  [PROGRESS_step3_sop.md](PROGRESS_step3_sop.md).
