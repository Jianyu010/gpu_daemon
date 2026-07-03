# Phase 5a · Step 3 — SOP (per-node-kind procedure) (progress)

**Status (2026-07-03): SOURCE SLICE LANDED + GPU-VERIFIED on L20X-4.**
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
- Current JobIssuer no longer contains `TODO(STEP3_WORKEROP_STUB)` on the program path. Loaded program
  nodes resolve `SopFor(node_kind)` and missing/unsupported SOPs fail explicitly.
- Step 3 has pulled forward the minimal SOP SDK surface: test and built-in SOPs are authored through public
  `include/tapid/sop.cuh` + `REGISTER_SOP`, not by direct private table mutation. Step 6 still owns the
  broader SDK/API suite.
- Recombine needs **no** Step-1 retained substrate (D1.15 dropped): the accumulator is an ordinary
  `B_FILLING` sink published `B_READY` on scoreboard completion. Step 3 owns the SOP ABI + `CombineRule` +
  `ReadyEmitSelector`; the per-sequence ready rule is deferred (D3.6).
- WorkerOP full migration remains Step 4. This slice landed only the Step-4 ABI skeleton needed for the
  vertical slice: `TileCtx`, `KernelDescriptor`, descriptor-guarded weight lookup, and Tier-2
  `REGISTER_WORKER_OP` dispatch.

## Current code audit (2026-07-03)

Checked against source before updating this checklist:
- [x] Step-2 substrate exists: `BlockClass`, `Step`, `PipelineProgram`, `SetProgramPayload`,
      `reserve_peak[]`, `DataBlock.pc`, `DataBlock.bound_sb`, and `ReservedSet` are in
      `include/buffer_types.cuh`.
- [x] Program-path seam replaced: `src/scheduler_daemons.cu` resolves `SopFor(frontier.step.node_kind)`,
      copies the SOP stage list, and returns `D_SOP_NOT_AVAILABLE` / `D_SOP_UNSUPPORTED` on explicit
      failure boundaries.
- [x] Stage tracking substrate exists: `ScoreBoard` stage arrays, `IsWaitingJobReady`, and
      `PromoteReadyWaitingJobs` already cover `TileLocal`, `RowStripe`, `CrossStripe`, and `FullBarrier`.
- [x] `SOP` descriptor / `SopFor` / `REGISTER_SOP` code exists.
- [x] Public `include/tapid/sop.cuh` exists.
- [x] `Job` carries Step-4 ABI skeleton fields (`in[]`, `wt[]`, arity, out-mode/locality, target index,
      `transpose_b`) while retaining legacy `input`/`output` aliases.
- [x] Program path uses SOP-claimed `ReservedSet` scratch; the source contract rejects program-path global
      work-pool scratch fallback.
- [x] Step-3 tests and Makefile targets exist (`sop-test`, `test-phase5a-step3-source-contracts`).

## Task checklist

### A. Types + registry
- [x] `SOP` struct (§2): stage list, `n_pingpong`, `n_pinned`, `FetchRule`, `FanoutRule`,
      `WeightSource`, optional/default `CombineRule`.
- [x] Add `JobHandlerMode {WORKER, HOST}` to the SOP descriptor as a reserved 5a field; all running 5a SOPs
      use `WORKER`, and `HOST` remains inert until 5b.
- [x] `FetchRule {Single, GatherByKeyWindow}` + `FanoutRule {SingleSink, BulkByDevice, LocalScatter}` (selects wrapper out_mode, Step 4) + `WeightSource {None, RoutedExpert, SharedExpert, DenseWeight}` enums.
- [x] `CombineRule` + `CombineKeyRule {SeqKey, TileKey}`/`CombineOp`/`EmitRule {EmitForwardBlock}` for Recombine SOPs.
- [x] `OutputPcPolicy {DefaultNext, RecirculateCurrent}` reserved for SOP emit: normal outputs advance to
      `next_pc`; retry/regroup carriers are fresh blocks stamped with the current `pc`.
- [x] Document/code-comment `n_pinned` precisely as held work-pool block lifetime, not terminal eligibility
      and not pinned host memory. If renamed to `n_held`, update DESIGN / IMPLEMENT / PROGRESS together.
- [ ] `ReadyEmitSelector` hook is explicitly reserved behind `CombineRule.emit`; it is not a
      `FetchRule` variant. It returns ready output blocks plus `OutputPcPolicy`; per-sequence ready rule
      deferred (D3.6); 5a publishes on scoreboard completion.
- [x] **Remove `WeightBindKind`** — replaced by `WeightSource` (SOP) + op `n_weights` (Step 4). (resolves D3.2)
- [x] SOP registry table (size `MAX_BLOCK_CLASS`) + `__device__ SopFor(BlockClass)` in a separate
      `include/sop_registry.cuh`.
- [x] Prefer a separate `include/sop_registry.cuh` or a clearly separated SOP section; do not collapse SOP
      lookup into `WorkerDispatch`.
- [x] Missing-SOP lookup result is explicit; unavailable SOP is distinguishable from `Legacy`.
- [x] Migrate today's one-stage Legacy program recipe into a `Legacy`-class built-in SOP. The no-program
      `PipelineDescriptor` compatibility path still remains for legacy execution and is not Step-3 full
      removal.
- [x] Wire the registry per **D3.1 (RESOLVED)** — compiled bootstrap descriptors plus host mirror and
      per-device upload through `InitRegistries()` (full host-loadable model descriptors remain Step 6).
- [x] Minimal SOP SDK dogfood: `include/tapid/sop.cuh` + `REGISTER_SOP`; all Step-3 test SOPs enter through
      that public surface.

### B. JobIssuer — generic driver (NOT a tiling machine; DESIGN §9)
- [x] Driver loop: `load SOP → claim block-set → InitScoreboard → for t in ComputeTotalTile(ctx): stamp JobDecoder(t,ctx,claimed) → stamp output pc`.
- [x] Replace `TODO(STEP3_WORKEROP_STUB)` in `src/scheduler_daemons.cu`; loaded program nodes must no
      longer synthesize a one-stage Legacy wheel from `DataBlock.func_type` / `directive_type`.
- [x] Strategy hooks lifted out of JobIssuer: `ComputeTotalTile(BatchContext)→count`, `JobDecoder(tile_idx,ctx,claimed)→Job` (op-specific tiling/gather/scatter address math). Legacy SOP's decoder = today's inlined logic.
- [ ] `ReadyEmitSelector(ctx, claimed)→ready sequences + output blocks + OutputPcPolicy` for Recombine
  emit/re-gather; leave per-sequence mechanics (signal + packing) to phase 5b (D3.6 →
  ../phase5b/README.md).
- [ ] JobIssuer body stays model-agnostic: new models add registry rows/hooks, not MoE/TP/attention
      branches in the driver.
- [x] **(Reserved, D3.7 — wired in 5b, not 5a)** `SOP.handler` = `JobHandlerMode{WORKER,HOST}` (default
      WORKER). JobIssuer `HOST` fork: no compute job; post `WriteRemote` host-transport to the **dedicated
      JobHandling host-action queue** (isolated 2nd instance of the coord host-action mechanism); completion
      = host `B_READY`/`B_CLEANED` status-flip (Model B, no handshake). 5a runs WORKER only.
- [x] Replace global snapshot read with `SopFor(class)` on the loaded-program path.
- [x] JobIssuer reports SOP-not-available as an error and does not silently run `Legacy` or publish a sink.
- [x] Extend `Job` from current single `input`/`output` fields to pre-stamped operand/target fields needed
      by Step 4 (`in[]`, `wt[]`, output target refs/locality/out_mode, sidecar refs, `transpose_b`) while
      keeping JobQueue POD/simple.
- [x] **Job target-storage decision (2026-07-03):** keep `Job` compact. Per-device output refs live in
      batch/scoreboard state (`ScoreBoard`/`ReservedSet`-adjacent target table); `Job` carries small target
      indices/tags plus pre-stamped operands. Do not duplicate ≤`N_DEVICES` refs into every queued job.
- [x] **All-or-nothing block-set claim** at issue for the 5a slice: sink + declared ping-pong scratch claim
      release+retry on partial. `n_pinned` is rejected by registrar validation until the residual client lands.
- [x] Mid-pipeline SOP block-set claim indexes `this_buffer_in->bound_sb->reserved_set`; it never decrements
      a fresh global budget after entry admission.
- [x] Ping-pong = modulo over **claimed scratch** (`claimed_scratch[stage % n_pingpong]`, replaces `ibuf[stage%3]`).
- [x] Delete program-path scratch fallback to `d_config.work_pool[stage % d_config.work_pool_size]`.
- [ ] PINNED = held source (residual); recycle only after consuming stage.
- [x] `fetch(SOP.fetch)` hook — `Single` impl now; `GatherByKeyWindow` stub → 5b.
- [x] `fanout(SOP.fanout)` → stamps job `out_mode` — `SingleSink`/`WriteLocal` impl now; `BulkByDevice`/`LocalScatter` stub → Step 4 + 5b.
- [ ] **Fan-out three-tier (DESIGN §9):** SOP = locality **class** (`FanoutRule`); Job = resolved dst `{local|intra_node|inter_node}` + targets (JobDecoder fills); WorkerOp wrapper = **transport** (P2P/RDMA/UB). Transport never in SOP or JobIssuer.
- [ ] `BulkByDevice` destination refs: JobIssuer claims one remote `DataBlock` per used destination device;
  empty destinations are explicit null/unused refs, not zero-job scoreboards.
- [ ] Split decomposition support is budget-honest: if a developer chooses `Router -> Dispatch` rather than
      fused route-then-write, the later layer-shape template must declare that ordering and its own
      per-fragment demand; no split path may borrow a fused template budget.
- [ ] **No Join-role claim (D1.15 dropped):** the Recombine accumulator is claimed as an ordinary sink
      (`B_CLEANED→B_FILLING`), published `B_READY` on scoreboard completion. No retain-policy stamping.
- [x] `InitScoreboard` driven by the selected SOP on the loaded-program path.
- [ ] **(M1–M5 design decisions are settled in [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8, 2026-06-25; these checkboxes track the wiring.)**
- [x] M1 — **DECIDED: eager + tile-gated, WaitList key = (stage, row|col)**; implement the issue + waitlist parking.
- [ ] M2 — **DECIDED:** per-stage counters authoritative (flat `n_jobs_*` derived/retired); batch-complete = last-stage-done triggers the reservation release. **Superseded 2026-06-30 by Step-2 §5.7.1/D2.28:** the block-set is *not* claimed/decremented per-SOP (`credits -= n_pingpong+n_pinned+n_sink`) — it is reserved once at `term_in` admission (`reserve_peak[entry]`, taken from the `free` counter) and a mid-pipeline SOP **indexes the pre-reserved `ReservedSet`**; batch-complete returns `reserve_peak` to `free`. Wire: per-stage completion detection (unchanged) + index-into-`ReservedSet` at claim + `free`-counter return at batch-complete/suffix-drop. See [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8 M2 reconciliation note.
- [ ] M3: stamp runtime `stage_jobs_expected` from `BatchContext` for data-dependent SOPs.
- [x] M4: implement predicates for the live `StageDependency {TileLocal, RowStripe, CrossStripe, FullBarrier}` (pure `ColStripe` deferred — col-only half of `CrossStripe`).
- [x] M5 — **DECIDED:** `ScoreBoardWatcher` daemon is the unblock actor (extend `PromoteReadyWaitingJobs` / `IsWaitingJobReady`). Split a dedicated `DepDaemon` only if scan-cost measurement later warrants.

### C. Host load / SDK path
- [x] Minimal compile/link-time `REGISTER_SOP` path pulled forward from Step 6 for Step-3 test SOPs.
- [ ] Command to register/load SOP descriptors only if host-loadable tables are implemented in this step;
      authoring still goes through `REGISTER_SOP`.

### D. Tests
- [x] **Gate A source contract:** `test-phase5a-step3-source-contracts` proves the program path no longer
      contains `TODO(STEP3_WORKEROP_STUB)`, uses `SopFor(node_kind)`, keeps SOP registry separate from
      WorkerDispatch, preserves `StageDirective.func` as `FuncType`, and rejects test SOPs that bypass
      public `tapid/sop.cuh` / `REGISTER_SOP`.
- [x] Gate A also rejects program-path scratch fallback to `d_config.work_pool[stage % d_config.work_pool_size]`
      and requires a missing-SOP error string/path.
- [x] **Gate B `sop_test` descriptor/registry is authored but not CUDA-run locally:** SOP_A (1-stage, `Single`/`SingleSink`) +
      SOP_B (2-stage `RowStripe`, 1 ping-pong scratch) are defined through `REGISTER_SOP`; class→SOP
      selection; missing lookup distinct from `Legacy`.
- [x] **Gate B block-set claim (scrutiny patch 2026-07-03):** `ScratchClaimUnit` (sop_test B5–B7) runs
      `ClaimScratchFromReserved`/`ReleaseScratchToSpare` over the REAL pool/ledger pre-daemon-launch:
      success claims exactly the idle spares in ledger order; shortfall fails all-or-nothing with full
      rollback (no partial claim survives). Added because the Gate-C value oracle cannot distinguish
      claimed scratch from the old global ring (a 2-stage chain through `work_pool[0]` computes identical
      values) — the source contract covered code shape only, not behavior.
- [x] **Gate B scratch isolation:** claimed-scratch selection unit (B5) + source contract (no program-path
      `work_pool[stage %]`). *Two CONCURRENT SOP_B batches cannot yet coexist* (3-slab budget serializes) —
      concurrency collision test owed to the M2 multi-frontier testbed with the Mode-T order debt.
- [ ] **Gate B PINNED lifetime:** deferred with the capability — `n_pinned > 0` is REJECTED by
      `ValidateSopEnvelope` in the 5a slice (unit-tested, H8); the lifetime test lands with the residual
      client that unlocks it.
- [x] **Gate B strategy hooks (fetch/fanout half):** hook-id selection unit (H6/B3) + RUNTIME
      reserved-capability refusal (D2, `--unsupported`: registered `GatherByKeyWindow` SOP loads, JobIssuer
      refuses with explicit `D_SOP_UNSUPPORTED` — never silent success, D3.4). `ReadyEmitSelector` remains a
      reserved hook with no runtime selector until the first Recombine client (5b) — nothing to execute yet.
- [x] **Gate C vertical slice is authored but not CUDA-run locally:** load a tiny `TestA -> TestB -> terminal` program via `SetProgram`, run real
      daemons, prove terminal `B_READY`, pc advancement, per-stage scoreboard completion, SBW promotion,
      source cleanup, and terminal credit release. The SOPs in this runtime test must be the same
      `REGISTER_SOP` dogfood entries from Gate B. Simple WorkerOP stub is allowed; pure identity is weaker
      than a deterministic MatSum/tagged-output oracle.
- [x] **Gate D unavailable-SOP runtime:** program step with no SOP reports SOP-not-available, enqueues no
      jobs, and publishes no sink (GPU-verified, D1).
- [x] **Gate D reserved-capability runtime (scrutiny patch 2026-07-03):** a REGISTERED SOP declaring a 5a
      declaration-tag capability loads fine but hits the explicit `D_SOP_UNSUPPORTED` refusal at issue
      (D2). One daemon-stopping error case per process ⇒ Gate D runs in TWO invocations:
      `./build/sop_test 0 1 2` and `./build/sop_test 0 1 2 --unsupported`.
- [x] **Gate D block pressure at LOAD + registration envelope (scrutiny patch 2026-07-03):** fat-demand
      entry (declared demand 4 > `N_WORK_SLABS`) rejected by `ValidateAndUnrollProgram` (H4); every
      `ValidateSopEnvelope` rejection rule unit-tested (H8: zero/over n_stages, HOST reserved, n_pinned
      reserved, multi-stage-without-scratch, over M_MAX). Runtime entry pressure = admission-retry path
      (pipeline_test B4/B7).
- [ ] **Gate E regressions:** Legacy no-program path, `pipeline-test` Gate A **+ Gate B (22/22 as of
      2026-07-03 — no longer Step-2-open)**, `datablock_test`, and bounded Phase 4 smoke remain green.
- [ ] **Retrospective test debts from Step-2 Gate B (deferred 2026-07-03 — do NOT forget; owed to the
      Step-3 testbed, marked in PROGRESS_step2 task G):**
  - [ ] **Mode T highest-`pc` drain-priority ORDER assert** — Step-2 B4-T proved counts/budget/values
        only; the order assert needs ≥2 concurrently-ready frontiers at different `pc`s, which the 3-slab
        budget serialization forbids. Owed to **M2** here (real per-SOP block-set sizes create real
        multi-frontier pressure). Consider a readiness-snapshot field in the `IssueTraceRecord`.
  - [x] **Cached `node_kind`/`layer_idx` assert — CLOSED by scrutiny patch 2026-07-03:**
        `IssueTraceRecord` gained `node_kind`/`layer_idx` (test-only struct); the Issue emit stamps
        `frontier.step` values; sop_test C2b asserts the full `{kind, layer}` sequence
        `{(1,0),(2,1),(5,2),(1,0)}` over the 4-step program. A cache bug now localizes in the trace
        instead of surfacing as a wrong-value mystery.
  - [ ] **TokenId label landing (D2.16 "labels land at the right slot")** — unimplementable in Step 2
        (the dummy wheel never copies sidecars); assert `seq_id`/`pos` land correctly once the real SOP
        data path (`MoveRow`/sidecar propagation) exists, in Gate C.
  - *(Not owed here:* the adversarial concurrent-odd-version seqlock stress is out of the §6.6
    quiesced-swap contract and waits for a future true hot-swap mode, not Step 3.)
- [x] `Makefile` targets `sop-test` and `test-phase5a-step3-source-contracts`.

### E. Verify on node
- [x] `make test-phase5a-step3-source-contracts` → PASS locally (source-only).
- [x] CUDA-container compile (no GPU driver): `make sop-test ARCH=sm_89` → exit 0.
- [x] CUDA-container compile (no GPU driver): `make all datablock-test pipeline-test ARCH=sm_89` → exit 0
      (`scheduler_daemons.cu` emits one trace-only unused-local warning).
- [x] `./build/sop_test` in CUDA container → Gate H 7/7 PASS, device Gates B/C/D SKIP (0 CUDA devices).
- [x] `./build/pipeline_test` in CUDA container → Gate A 10/10 PASS, device Gate B SKIP (0 CUDA devices).
- [x] L20X-4 sync path: `/home/jylong/GPU_Daemon_step3_verify_20260703_165644` (fresh rsync copy; existing
      `/home/jylong/GPU_Daemon` untouched).
- [x] L20X-4 source gates: `make test-phase5a-step2-source-contracts test-phase5a-step3-source-contracts`
      → PASS.
- [x] L20X-4 clean build: `make clean && make all datablock-test pipeline-test sop-test phase4-e2e ARCH=sm_89`
      → exit 0 (`scheduler_daemons.cu` emits one trace-only unused-local warning).
- [x] L20X-4 Step-1 regression: `./build/datablock_test` → 12 passed, 0 failed.
- [x] L20X-4 Step-2 regression: `./build/pipeline_test 0 1 2` → Gate A 10/10 + Gate B 22/22, summary
      `32 passed, 0 failed`, exit 0.
- [x] L20X-4 Step-3 dedicated gate: `./build/sop_test 0 1 2` → Gate H/B/C/D, summary
      `19 passed, 0 failed`, exit 0. This covers SOP registry, device table upload, StageTag Tier-2 body,
      `reserve_peak=3`, claimed scratch/no leak, and unavailable-SOP/no-legacy-fallback.
- [x] L20X-4 bounded cross-regression: `./build/phase4_e2e_runner 0 1 2 --all` → defaults, round-trip,
      zero-reject, hotspot-threshold all PASS, exit 0.
- [x] Bounded daemon vertical-slice run → visible PASS lines and process exit 0 (sop_test Gate C).
- [x] Existing bounded regression (`datablock_test`, `pipeline_test` Gate A, Phase 4 smoke) → exit 0.
- [x] Record commit + node result; primary verification node is **L20X-4** unless the server plan changes.

## Scrutiny pass (2026-07-03) — DESIGN→test coverage audit + patches, re-verified

Audit mapped every sop_test/pipeline_test assertion to DESIGN_step3 §§2/5/6/8/9 and found five gaps; all
patched and re-verified the same day:

1. **Registration envelope untested** → `ValidateSopEnvelope` made public (tapid/registry.cuh) + Gate H8
   units for all six rejection rules.
2. **Reserved-capability runtime path never executed** (D3.4 "explicit deferred, never silent") →
   `SOP_RESERVED` (kind 4, `GatherByKeyWindow`) + `--unsupported` invocation → D2 exercises the
   `D_SOP_UNSUPPORTED` refusal end-to-end.
3. **Scratch claim/rollback had no behavioral proof** (value oracle can't distinguish claimed scratch from
   the old global ring) → `ScratchClaimUnit` (B5–B7) over the real pool/ledger.
4. **M4 predicates: only RowStripe exercised on the SOP path** → `SOP_FULLBAR` (kind 5, FullBarrier edge);
   Gate C program is now 4 steps, oracle `out = in + 222`, exercising per-stripe AND whole-stage gating.
5. **Inherited node_kind/layer_idx trace debt** → trace fields + C2b assert (closed above).

Honestly still deferred (not patchable without faking): TokenId sidecar landing (needs MoveRow in the
worker data path — Step 4), Mode-T order + concurrent-batch scratch collision (need M2 multi-frontier
pressure; 3-slab budget serializes), `ReadyEmitSelector` execution (no Recombine client until 5b),
PINNED lifetime (capability rejected in slice; test lands with the residual client).

Re-verification on **L20X-4**, fresh tar-sync copy `/home/jylong/GPU_Daemon_step3_scrut`, ARCH=sm_89,
GPUs 0 1 2 (logs on node: `sop_test_scrut.log`, `sop_test_unsup.log`, `pipeline_scrut.log`,
`datablock_scrut.log`):
- local: `make test-phase5a-step2-source-contracts test-phase5a-step3-source-contracts` → PASS;
  `git diff --check` clean.
- `make sop-test pipeline-test datablock-test ARCH=sm_89` → exit 0.
- `./build/sop_test 0 1 2` → **24 passed, 0 failed**, exit 0 (D1 fires
  `[gpu0] SOP not available for node_kind 0 (pc 1)`).
- `./build/sop_test 0 1 2 --unsupported` → **24 passed, 0 failed**, exit 0 (D2 fires
  `[gpu0] SOP for node_kind 4 uses a reserved 5a capability`).
- `./build/pipeline_test 0 1 2` → **32 passed, 0 failed** (trace-record extension did not regress Step 2).
- `./build/datablock_test` → **12 passed, 0 failed**.
- `./build/phase4_e2e_runner 0 1 2 --all` → all 4 cases `RESULT ... PASS`, **but the process hangs in
  Shutdown teardown after the last case** (stuck joining a device `MoveOut` thread; `timeout` kills it,
  exit 124). **PRE-EXISTING, not a Step-3 regression:** the untouched pre-scrutiny binary in
  `GPU_Daemon_step3_verify_20260703_165644` reproduces the identical hang (4/4 PASS, exit 124). Earlier
  "all cases PASS" reports were reading PASS lines, not exit codes. Violates the "exit 0, not only PASS
  lines" standard — tracked as a separate phase4 teardown fix (MoveOut join), outside Step-3 scope.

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
