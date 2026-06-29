# Phase 5a · Step 3 — SOP (per-node-kind procedure) (progress)

**Status: NOT STARTED.** Design: [DESIGN_step3_sop.md](DESIGN_step3_sop.md).
Implementation notes: [IMPLEMENT_step3_sop.md](IMPLEMENT_step3_sop.md).
**Blocked on:** Steps 1, 2.

Dependency notes:
- Step 2 must provide `DataBlock.pc` + `PipelineProgram`; Step 3 selects SOPs from
  `program[pc].node_kind`, not from legacy `func_type`.
- Recombine needs **no** Step-1 retained substrate (D1.15 dropped): the accumulator is an ordinary
  `B_FILLING` sink published `B_READY` on scoreboard completion. Step 3 owns the SOP ABI + `CombineRule` +
  `ReadyEmitSelector`; the per-sequence ready rule is deferred (D3.6).

## Task checklist

### A. Types + registry
- [ ] `SOP` struct (§2): stage list, `n_pingpong`, `n_pinned`, `FetchRule`, `FanoutRule`,
      `WeightSource`, optional/default `CombineRule`.
- [ ] `FetchRule {Single, GatherByKeyWindow}` + `FanoutRule {SingleSink, BulkByDevice, LocalScatter}` (selects wrapper out_mode, Step 4) + `WeightSource {None, RoutedExpert, SharedExpert, DenseWeight}` enums.
- [ ] `CombineRule` + `CombineKeyRule {SeqKey, TileKey}`/`CombineOp`/`EmitRule {EmitForwardBlock}` for Recombine SOPs.
- [ ] `OutputPcPolicy {DefaultNext, RecirculateCurrent}` reserved for SOP emit: normal outputs advance to
      `next_pc`; retry/regroup carriers are fresh blocks stamped with the current `pc`.
- [ ] `ReadyEmitSelector` hook is explicitly reserved behind `CombineRule.emit`; it is not a
      `FetchRule` variant. It returns ready output blocks plus `OutputPcPolicy`; per-sequence ready rule
      deferred (D3.6); 5a publishes on scoreboard completion.
- [ ] **Remove `WeightBindKind`** — replaced by `WeightSource` (SOP) + op `n_weights` (Step 4). (resolves D3.2)
- [ ] SOP registry table (size `MAX_BLOCK_CLASS`) + `__device__ SopFor(BlockClass)` in `func_registry.cuh`.
- [ ] Missing-SOP lookup result is explicit; unavailable SOP is distinguishable from `Legacy`.
- [ ] Migrate today's global `PipelineDescriptor` into the `Legacy`-class SOP.
- [ ] Wire the registry per **D3.1 (RESOLVED)** — host-loadable descriptor table; compiled bootstrap entry first (see Decisions log / DESIGN §7).

### B. JobIssuer — generic driver (NOT a tiling machine; DESIGN §9)
- [ ] Driver loop: `load SOP → claim block-set → InitScoreboard → for t in ComputeTotalTile(ctx): stamp JobDecoder(t,ctx,claimed) → stamp output pc`.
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
- [ ] **All-or-nothing block-set claim** at issue: `n_pingpong` scratch + `n_pinned` + sink(s); release+retry on partial.
- [ ] Ping-pong = modulo over **claimed scratch** (`claimed_scratch[stage % n_pingpong]`, replaces `ibuf[stage%3]`).
- [ ] PINNED = held source (residual); recycle only after consuming stage.
- [ ] `fetch(SOP.fetch)` hook — `Single` impl now; `GatherByKeyWindow` stub → Step 8.
- [ ] `fanout(SOP.fanout)` → stamps job `out_mode` — `SingleSink`/`WriteLocal` impl now; `BulkByDevice`/`LocalScatter` stub → Steps 4/8.
- [ ] **Fan-out three-tier (DESIGN §9):** SOP = locality **class** (`FanoutRule`); Job = resolved dst `{local|intra_node|inter_node}` + targets (JobDecoder fills); WorkerOp wrapper = **transport** (P2P/RDMA/UB). Transport never in SOP or JobIssuer.
- [ ] `BulkByDevice` destination refs: JobIssuer claims one remote `DataBlock` per used destination device;
  empty destinations are explicit null/unused refs, not zero-job scoreboards.
- [ ] **No Join-role claim (D1.15 dropped):** the Recombine accumulator is claimed as an ordinary sink
      (`B_CLEANED→B_FILLING`), published `B_READY` on scoreboard completion. No retain-policy stamping.
- [ ] `InitScoreboard` driven by the selected SOP.
- [ ] **(M1–M5 design decisions are settled in [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8, 2026-06-25; these checkboxes track the wiring.)**
- [ ] M1 — **DECIDED: eager + tile-gated, WaitList key = (stage, row|col)**; implement the issue + waitlist parking.
- [ ] M2 — **DECIDED:** per-stage counters authoritative (flat `n_jobs_*` derived/retired); batch-complete = last-stage-done triggers credit release; **credit = per-pool free-block budget** (`credits -= n_pingpong+n_pinned+n_sink`, returned on complete; scalar `K_max` = uniform-demand case). Wire the per-stage completion + credit-return path.
- [ ] M3: stamp runtime `stage_jobs_expected` from `BatchContext` for data-dependent SOPs.
- [ ] M4: implement predicates for the live `StageDependency {TileLocal, RowStripe, CrossStripe, FullBarrier}` (pure `ColStripe` deferred — col-only half of `CrossStripe`).
- [ ] M5 — **DECIDED:** `ScoreBoardWatcher` daemon is the unblock actor (extend `PromoteReadyWaitingJobs` / `IsWaitingJobReady`). Split a dedicated `DepDaemon` only if scan-cost measurement later warrants.

### C. Host load path
- [ ] Command to register/load SOPs (if host-loadable per D3.1).

### D. Tests
- [ ] `tests/sop_test.cu` — SOP_A (1-stage, Single/SingleSink) + SOP_B (2-stage RowStripe, 1 ping-pong); class→SOP selection; both correct.
- [ ] Unavailable-SOP test: unregistered `node_kind` reports the error and does not fall back to `Legacy`.
- [ ] Scratch isolation: SOP_B intermediate is a **claimed** scratch block; two concurrent SOP_B batches don't collide.
- [ ] PINNED: source held across stages (mini-residual), recycled only after consumer.
- [ ] Strategy-hook test: registry path invokes `ComputeTotalTile` / `JobDecoder`; placeholder
      Recombine SOP can expose `CombineRule`/`ReadyEmitSelector` as reserved hooks without treating emit
      as a `FetchRule`.
- [ ] Regression: Legacy SOP green.
- [ ] `Makefile` target `sop-test`.

### E. Verify on node
- [ ] `make sop-test ARCH=sm_89 && ./build/sop_test` → PASS.
- [ ] Record commit + node result.

## Decisions log
- **D3.2 resolved** — `WeightSource` (SOP, whose weights) vs op `n_weights` (how many/where); `WeightBindKind` removed.
- **D3.4 resolved 2026-06-22 (DESIGN §9)** — fetch/fanout enums = a **closed library of named prebuilt `JobDecoder`/`out_mode` strategies** for 5a; 5b promotes enum→callback table, driver loop unchanged. Enum is the closed instantiation of the callback contract.
- **Rename 2026-06-22** — `FetchRule::GatherByExpertWindow` → `GatherByKeyWindow` (key-generic: expert_id / seq-pos / KV-page); `WeightSource += DenseWeight` (attn QKVO + dense MLP; expert roles kept — each is a distinct base-selection). De-MoEs the vocabulary → topology, not per-model ops.
- **Model fit documented 2026-06-22 (DESIGN §10)** — FlashAttention = standard tiled mapping (1 Job = (head, query-block); online softmax inside the worker; no grid sync; no new `StageDependency`). Qwen3 flagship = MoE but every layer's attention is dense → `DenseWeight` needed regardless. KV-cache transient in prefill; paged KV = 5b.
- **D3.1 RESOLVED 2026-06-25 (DESIGN §7)** — host-loadable descriptor TABLE (DATA) + compiled strategy hooks/WorkerOPs (CODE); SOP is two halves, **not pure data**; JobIssuer is a generic driver compiled once. Bring-up may ship a compiled bootstrap entry first.
- D3.3 (tiling split SOP vs `dim_rule`) — finalize with Step 4.
- **D3.5 RESOLVED 2026-06-25 (DESIGN §7)** — conditioned `GatherByKeyWindow` fetch in JobIssuer's fetch step; **streaming per-block issuance** (no window-close barrier); window = fetch-loop termination + slab-fill cap; body lands Step 8.

## Notes
- **`n_in`/`n_out` are NOT fixed integers** (decided 2026-06-16): gather fan-in / dispatch fan-out are
  data-dependent. Declared as `FetchRule`/`FanoutRule` strategies; counts come from batch metadata
  (pool scan / histogram) at issue. Dispatch fan-out is wrapper-side `BulkByDevice`: normal issued
  tiles write directly into one destination block per used device; it is not SOP-level N-job fan-out.
  Workers use pointer+offset stores; daemon-level atomics remain JobIssuer claim + SBW ready publish.
- **Scratch merged into the pool** (Step 1): the old "scratch stays in `ibuf`" task is gone — scratch
  is a claimed DataBlock role. Stages still name a bare `FuncType`; Step 4 attaches a descriptor to
  the same value (no field change). Don't hardcode dims in the SOP beyond batch shape.
