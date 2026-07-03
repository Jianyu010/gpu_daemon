# Phase 5a · Step 3 — SOP (per-node-kind procedure) (progress)

**Status (2026-07-03): NOT STARTED; ready to implement against the current Step-1/Step-2 substrate.**
Design: [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
Implementation notes: [IMPLEMENT_step3_sop.md](IMPLEMENT_step3_sop.md).
**Preconditions:** Step 1 is implemented and GPU-verified. Step 2 has the program/control-plane substrate
landed and exposes the Step-3 seam; **Step-2 Gate B is COMPLETE (2026-07-03, Gate A 10/10 + Gate B 22/22
PASS on L20X-4)** — real `SopFor(node_kind)` + WorkerOP ABI integration is the Step-3 bring-up vertical
slice. Step 2 hands Step 3 **three deferred test debts** (see the "Retrospective test debts from Step-2
Gate B" block in §D below).

Dependency notes:
- Current code already provides `DataBlock.pc` + `PipelineProgram`; Step 3 selects SOPs from
  `program[pc].node_kind`, not from legacy `func_type`.
- Current JobIssuer still contains `TODO(STEP3_WORKEROP_STUB)`: loaded program nodes synthesize a one-stage
  legacy wheel from `DataBlock.func_type`/`directive_type`. Step 3 is complete only when the program path
  uses `SopFor(node_kind)` and missing SOPs fail explicitly.
- Step 3 must pull forward the minimal SOP SDK surface: test SOPs are authored through public
  `include/tapid/sop.cuh` + `REGISTER_SOP`, not by direct private table mutation. Step 6 later completes
  the shared registrar and broader SDK/API suite.
- Recombine needs **no** Step-1 retained substrate (D1.15 dropped): the accumulator is an ordinary
  `B_FILLING` sink published `B_READY` on scoreboard completion. Step 3 owns the SOP ABI + `CombineRule` +
  `ReadyEmitSelector`; the per-sequence ready rule is deferred (D3.6).
- WorkerOP bodies/descriptors remain Step 4. Step 3 may use a minimal deterministic WorkerOP stub to prove
  the SOP scheduling path, but must not claim real MoE/attention compute coverage.

## Current code audit (2026-07-03)

Checked against source before updating this checklist:
- [x] Step-2 substrate exists: `BlockClass`, `Step`, `PipelineProgram`, `SetProgramPayload`,
      `reserve_peak[]`, `DataBlock.pc`, `DataBlock.bound_sb`, and `ReservedSet` are in
      `include/buffer_types.cuh`.
- [x] Program-path seam exists: `src/scheduler_daemons.cu` still contains `TODO(STEP3_WORKEROP_STUB)` and
      synthesizes a one-stage Legacy wheel from `DataBlock.func_type` / `directive_type`.
- [x] Stage tracking substrate exists: `ScoreBoard` stage arrays, `IsWaitingJobReady`, and
      `PromoteReadyWaitingJobs` already cover `TileLocal`, `RowStripe`, `CrossStripe`, and `FullBarrier`.
- [ ] No `SOP` descriptor / `SopFor` / `REGISTER_SOP` code exists yet.
- [ ] No public `include/tapid/sop.cuh` exists yet.
- [ ] `Job` is still single-input/single-output and cannot carry Step-3 pre-stamped multi-operand targets.
- [ ] Program path still uses `d_config.work_pool[stage % work_pool_size]` as implicit scratch instead of
      SOP-claimed `ReservedSet` scratch.
- [ ] No Step-3 tests or Makefile targets exist yet.

## Task checklist

### A. Types + registry
- [ ] `SOP` struct (§2): stage list, `n_pingpong`, `n_pinned`, `FetchRule`, `FanoutRule`,
      `WeightSource`, optional/default `CombineRule`.
- [ ] Add `JobHandlerMode {WORKER, HOST}` to the SOP descriptor as a reserved 5a field; all running 5a SOPs
      use `WORKER`, and `HOST` remains inert until 5b.
- [ ] `FetchRule {Single, GatherByKeyWindow}` + `FanoutRule {SingleSink, BulkByDevice, LocalScatter}` (selects wrapper out_mode, Step 4) + `WeightSource {None, RoutedExpert, SharedExpert, DenseWeight}` enums.
- [ ] `CombineRule` + `CombineKeyRule {SeqKey, TileKey}`/`CombineOp`/`EmitRule {EmitForwardBlock}` for Recombine SOPs.
- [ ] `OutputPcPolicy {DefaultNext, RecirculateCurrent}` reserved for SOP emit: normal outputs advance to
      `next_pc`; retry/regroup carriers are fresh blocks stamped with the current `pc`.
- [ ] Document/code-comment `n_pinned` precisely as held work-pool block lifetime, not terminal eligibility
      and not pinned host memory. If renamed to `n_held`, update DESIGN / IMPLEMENT / PROGRESS together.
- [ ] `ReadyEmitSelector` hook is explicitly reserved behind `CombineRule.emit`; it is not a
      `FetchRule` variant. It returns ready output blocks plus `OutputPcPolicy`; per-sequence ready rule
      deferred (D3.6); 5a publishes on scoreboard completion.
- [ ] **Remove `WeightBindKind`** — replaced by `WeightSource` (SOP) + op `n_weights` (Step 4). (resolves D3.2)
- [ ] SOP registry table (size `MAX_BLOCK_CLASS`) + `__device__ SopFor(BlockClass)` in `func_registry.cuh`.
- [ ] Prefer a separate `include/sop_registry.cuh` or a clearly separated SOP section; do not collapse SOP
      lookup into `WorkerDispatch`.
- [ ] Missing-SOP lookup result is explicit; unavailable SOP is distinguishable from `Legacy`.
- [ ] Migrate today's global `PipelineDescriptor` into the `Legacy`-class SOP.
- [ ] Wire the registry per **D3.1 (RESOLVED)** — host-loadable descriptor table; compiled bootstrap entry first (see Decisions log / DESIGN §7).
- [ ] Minimal SOP SDK dogfood: `include/tapid/sop.cuh` + `REGISTER_SOP`; all Step-3 test SOPs enter through
      that public surface.

### B. JobIssuer — generic driver (NOT a tiling machine; DESIGN §9)
- [ ] Driver loop: `load SOP → claim block-set → InitScoreboard → for t in ComputeTotalTile(ctx): stamp JobDecoder(t,ctx,claimed) → stamp output pc`.
- [ ] Replace `TODO(STEP3_WORKEROP_STUB)` in `src/scheduler_daemons.cu`; loaded program nodes must no
      longer synthesize a one-stage Legacy wheel from `DataBlock.func_type` / `directive_type`.
- [ ] Strategy hooks lifted out of JobIssuer: `ComputeTotalTile(BatchContext)→count`, `JobDecoder(tile_idx,ctx,claimed)→Job` (op-specific tiling/gather/scatter address math). Legacy SOP's decoder = today's inlined logic.
- [ ] `ReadyEmitSelector(ctx, claimed)→ready sequences + output blocks + OutputPcPolicy` for Recombine
  emit/re-gather; leave per-sequence mechanics (signal + packing) to phase 5b (D3.6 →
  ../phase5b/README.md).
- [ ] JobIssuer body stays model-agnostic: new models add registry rows/hooks, not MoE/TP/attention
      branches in the driver.
- [ ] **(Reserved, D3.7 — wired in 5b, not 5a)** `SOP.handler` = `JobHandlerMode{WORKER,HOST}` (default
      WORKER). JobIssuer `HOST` fork: no compute job; post `WriteRemote` host-transport to the **dedicated
      JobHandling host-action queue** (isolated 2nd instance of the coord host-action mechanism); completion
      = host `B_READY`/`B_CLEANED` status-flip (Model B, no handshake). 5a runs WORKER only.
- [ ] Replace global snapshot read with `SopFor(class)`.
- [ ] JobIssuer reports SOP-not-available as an error and does not silently run `Legacy` or publish a sink.
- [ ] Extend `Job` from current single `input`/`output` fields to pre-stamped operand/target fields needed
      by Step 4 (`in[]`, `wt[]`, output target refs/locality/out_mode, sidecar refs, `transpose_b`) while
      keeping JobQueue POD/simple.
- [x] **Job target-storage decision (2026-07-03):** keep `Job` compact. Per-device output refs live in
      batch/scoreboard state (`ScoreBoard`/`ReservedSet`-adjacent target table); `Job` carries small target
      indices/tags plus pre-stamped operands. Do not duplicate ≤`N_DEVICES` refs into every queued job.
- [ ] **All-or-nothing block-set claim** at issue: `n_pingpong` scratch + `n_pinned` + sink(s); release+retry on partial.
- [ ] Mid-pipeline SOP block-set claim indexes `this_buffer_in->bound_sb->reserved_set`; it never decrements
      a fresh global budget after entry admission.
- [ ] Ping-pong = modulo over **claimed scratch** (`claimed_scratch[stage % n_pingpong]`, replaces `ibuf[stage%3]`).
- [ ] Delete program-path scratch fallback to `d_config.work_pool[stage % d_config.work_pool_size]`.
- [ ] PINNED = held source (residual); recycle only after consuming stage.
- [ ] `fetch(SOP.fetch)` hook — `Single` impl now; `GatherByKeyWindow` stub → 5b.
- [ ] `fanout(SOP.fanout)` → stamps job `out_mode` — `SingleSink`/`WriteLocal` impl now; `BulkByDevice`/`LocalScatter` stub → Step 4 + 5b.
- [ ] **Fan-out three-tier (DESIGN §9):** SOP = locality **class** (`FanoutRule`); Job = resolved dst `{local|intra_node|inter_node}` + targets (JobDecoder fills); WorkerOp wrapper = **transport** (P2P/RDMA/UB). Transport never in SOP or JobIssuer.
- [ ] `BulkByDevice` destination refs: JobIssuer claims one remote `DataBlock` per used destination device;
  empty destinations are explicit null/unused refs, not zero-job scoreboards.
- [ ] Split decomposition support is budget-honest: if a developer chooses `Router -> Dispatch` rather than
      fused route-then-write, the later layer-shape template must declare that ordering and its own
      per-fragment demand; no split path may borrow a fused template budget.
- [ ] **No Join-role claim (D1.15 dropped):** the Recombine accumulator is claimed as an ordinary sink
      (`B_CLEANED→B_FILLING`), published `B_READY` on scoreboard completion. No retain-policy stamping.
- [ ] `InitScoreboard` driven by the selected SOP.
- [ ] **(M1–M5 design decisions are settled in [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8, 2026-06-25; these checkboxes track the wiring.)**
- [ ] M1 — **DECIDED: eager + tile-gated, WaitList key = (stage, row|col)**; implement the issue + waitlist parking.
- [ ] M2 — **DECIDED:** per-stage counters authoritative (flat `n_jobs_*` derived/retired); batch-complete = last-stage-done triggers the reservation release. **Superseded 2026-06-30 by Step-2 §5.7.1/D2.28:** the block-set is *not* claimed/decremented per-SOP (`credits -= n_pingpong+n_pinned+n_sink`) — it is reserved once at `term_in` admission (`reserve_peak[entry]`, taken from the `free` counter) and a mid-pipeline SOP **indexes the pre-reserved `ReservedSet`**; batch-complete returns `reserve_peak` to `free`. Wire: per-stage completion detection (unchanged) + index-into-`ReservedSet` at claim + `free`-counter return at batch-complete/suffix-drop. See [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8 M2 reconciliation note.
- [ ] M3: stamp runtime `stage_jobs_expected` from `BatchContext` for data-dependent SOPs.
- [ ] M4: implement predicates for the live `StageDependency {TileLocal, RowStripe, CrossStripe, FullBarrier}` (pure `ColStripe` deferred — col-only half of `CrossStripe`).
- [ ] M5 — **DECIDED:** `ScoreBoardWatcher` daemon is the unblock actor (extend `PromoteReadyWaitingJobs` / `IsWaitingJobReady`). Split a dedicated `DepDaemon` only if scan-cost measurement later warrants.

### C. Host load / SDK path
- [ ] Minimal compile/link-time `REGISTER_SOP` path pulled forward from Step 6 for Step-3 test SOPs.
- [ ] Command to register/load SOP descriptors only if host-loadable tables are implemented in this step;
      authoring still goes through `REGISTER_SOP`.

### D. Tests
- [ ] **Gate A source contract:** `test-phase5a-step3-source-contracts` proves the program path no longer
      contains `TODO(STEP3_WORKEROP_STUB)`, uses `SopFor(node_kind)`, keeps SOP registry separate from
      WorkerDispatch, preserves `StageDirective.func` as `FuncType`, and rejects test SOPs that bypass
      public `tapid/sop.cuh` / `REGISTER_SOP`.
- [ ] Gate A also rejects program-path scratch fallback to `d_config.work_pool[stage % d_config.work_pool_size]`
      and requires a missing-SOP error string/path.
- [ ] **Gate B `sop_test` descriptor/registry:** SOP_A (1-stage, `Single`/`SingleSink`) +
      SOP_B (2-stage `RowStripe`, 1 ping-pong scratch) are defined through `REGISTER_SOP`; class→SOP
      selection; missing lookup distinct from `Legacy`.
- [ ] **Gate B block-set claim:** all-or-nothing claim reserves exactly `n_pingpong + n_pinned + n_sink`;
      partial pressure releases tentative claims and leaves no `B_FILLING` leak.
- [ ] **Gate B scratch isolation:** SOP_B intermediate is a claimed scratch block; no fallback to
      `d_config.work_pool[stage % work_pool_size]`; two concurrent SOP_B batches do not collide.
- [ ] **Gate B PINNED lifetime:** source/pinned residual is held across stages and recycled only after the
      consumer; release uses `SubstrateReleaseToCleaned`.
- [ ] **Gate B strategy hooks:** registry path invokes SOP-selected `ComputeTotalTile` / `JobDecoder`;
      placeholder Recombine exposes `CombineRule`/`ReadyEmitSelector` as reserved/deferred without treating
      emit as a `FetchRule`.
- [ ] **Gate C vertical slice:** load a tiny `TestA -> TestB -> terminal` program via `SetProgram`, run real
      daemons, prove terminal `B_READY`, pc advancement, per-stage scoreboard completion, SBW promotion,
      source cleanup, and terminal credit release. The SOPs in this runtime test must be the same
      `REGISTER_SOP` dogfood entries from Gate B. Simple WorkerOP stub is allowed; pure identity is weaker
      than a deterministic MatSum/tagged-output oracle.
- [ ] **Gate D unavailable-SOP runtime:** program step with no SOP reports SOP-not-available, enqueues no
      jobs, and publishes no sink.
- [ ] **Gate E regressions:** Legacy no-program path, `pipeline-test` Gate A **+ Gate B (22/22 as of
      2026-07-03 — no longer Step-2-open)**, `datablock_test`, and bounded Phase 4 smoke remain green.
- [ ] **Retrospective test debts from Step-2 Gate B (deferred 2026-07-03 — do NOT forget; owed to the
      Step-3 testbed, marked in PROGRESS_step2 task G):**
  - [ ] **Mode T highest-`pc` drain-priority ORDER assert** — Step-2 B4-T proved counts/budget/values
        only; the order assert needs ≥2 concurrently-ready frontiers at different `pc`s, which the 3-slab
        budget serialization forbids. Owed to **M2** here (real per-SOP block-set sizes create real
        multi-frontier pressure). Consider a readiness-snapshot field in the `IssueTraceRecord`.
  - [ ] **Cached `node_kind`/`layer_idx` assert** — Step-2 B1 asserted `pc`/`pc_out` only; the caches
        become load-bearing here (`SopFor(node_kind)` dispatch), so a wrong cache fails the Gate-C value
        oracle implicitly — still add explicit trace fields + assert so the failure localizes.
  - [ ] **TokenId label landing (D2.16 "labels land at the right slot")** — unimplementable in Step 2
        (the dummy wheel never copies sidecars); assert `seq_id`/`pos` land correctly once the real SOP
        data path (`MoveRow`/sidecar propagation) exists, in Gate C.
  - *(Not owed here:* the adversarial concurrent-odd-version seqlock stress is out of the §6.6
    quiesced-swap contract and waits for a future true hot-swap mode, not Step 3.)
- [ ] `Makefile` targets `sop-test` and `test-phase5a-step3-source-contracts`.

### E. Verify on node
- [ ] `make test-phase5a-step3-source-contracts` → PASS.
- [ ] `make clean all sop-test pipeline-test datablock-test ARCH=sm_89` → exit 0.
- [ ] `./build/sop_test` → PASS.
- [ ] Bounded daemon vertical-slice run → visible PASS lines and process exit 0.
- [ ] Existing bounded regression (`datablock_test`, `pipeline_test` Gate A, Phase 4 smoke) → exit 0.
- [ ] Record commit + node result; primary verification node is **L20X-4** unless the server plan changes.

## Decisions log
- **D3.2 resolved** — `WeightSource` (SOP, whose weights) vs op `n_weights` (how many/where); `WeightBindKind` removed.
- **D3.4 resolved 2026-06-22 (DESIGN §9)** — fetch/fanout enums = a **closed library of named prebuilt `JobDecoder`/`out_mode` strategies** for 5a; 5b promotes enum→callback table, driver loop unchanged. Enum is the closed instantiation of the callback contract.
- **Rename 2026-06-22** — `FetchRule::GatherByExpertWindow` → `GatherByKeyWindow` (key-generic: expert_id / seq-pos / KV-page); `WeightSource += DenseWeight` (attn QKVO + dense MLP; expert roles kept — each is a distinct base-selection). De-MoEs the vocabulary → topology, not per-model ops.
- **Model fit documented 2026-06-22 (DESIGN §10)** — FlashAttention = standard tiled mapping (1 Job = (head, query-block); online softmax inside the worker; no grid sync; no new `StageDependency`). Qwen3 flagship = MoE but every layer's attention is dense → `DenseWeight` needed regardless. KV-cache transient in prefill; paged KV = 5b.
- **D3.1 RESOLVED 2026-06-25 (DESIGN §7)** — host-loadable descriptor TABLE (DATA) + compiled strategy hooks/WorkerOPs (CODE); SOP is two halves, **not pure data**; JobIssuer is a generic driver compiled once. Bring-up may ship a compiled bootstrap entry first.
- D3.3 (tiling split SOP vs `dim_rule`) — finalize with Step 4.
- **D3.5 RESOLVED 2026-06-25 (DESIGN §7)** — conditioned `GatherByKeyWindow` fetch in JobIssuer's fetch step; **streaming per-block issuance** (no window-close barrier); window = fetch-loop termination + slab-fill cap; body lands in 5b.

## Notes
- **`n_in`/`n_out` are NOT fixed integers** (decided 2026-06-16): gather fan-in / dispatch fan-out are
  data-dependent. Declared as `FetchRule`/`FanoutRule` strategies; counts come from batch metadata
  (pool scan / histogram) at issue. Dispatch fan-out is wrapper-side `BulkByDevice`: normal issued
  tiles write directly into one destination block per used device; it is not SOP-level N-job fan-out.
  Workers use pointer+offset stores; daemon-level atomics remain JobIssuer claim + SBW ready publish.
- **Scratch merged into the pool** (Step 1): the old "scratch stays in `ibuf`" task is gone — scratch
  is a claimed DataBlock role. Stages still name a bare `FuncType`; Step 4 attaches a descriptor to
  the same value (no field change). Don't hardcode dims in the SOP beyond batch shape.
