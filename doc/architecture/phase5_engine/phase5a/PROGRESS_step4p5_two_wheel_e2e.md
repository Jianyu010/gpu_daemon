# Phase 5a · Step 4.5 — Two-Wheel E2E Harness (progress)

**Status (2026-07-04): TIER 1 GPU-VERIFIED on L20X-4 — `wheel_e2e_test 0 1 2` → 20 passed,
0 failed, 1 blocked (T1.2, awaiting #30/#31/#34), stable 5/5 consecutive runs. Tiers 2–3 not started.**

## Tier-1 verification record (2026-07-04, L20X-4, sm_89)

- Build: `make wheel-e2e-test ARCH=sm_89` (single-shot, `-DTAPID_TEST_PIPELINE_TRACE
  -DTAPID_TEST_WORK_SLABS=9`); run `timeout 300s ./build/wheel_e2e_test 0 1 2` (exit code
  unreliable until #40 — parse the gate line).
- Green: T1.1 ragged corpus exact (27f+160832, OOO fetch, budgets restored) · T1.3 modes T/L
  (fill + no-starvation + L-contiguity, trace-based; SlowIdentity 150 ms/tile row-threshold skew)
  · T1.4 concurrency (admission peak 2 ≤ budget cap 3; quiesced swap).
- Blocked (by design): T1.2 dispatch–combine — documents #30 (emit_row port), #31 (BulkByDevice
  issue path), #34 (ReadyEmitSelector).
- Pending witnesses: TokenId sidecar (T1.1c) — #29 readback + #38 propagation.
- **Bug found + fixed: issue #39** — hold-and-wait deadlock (multi-stage SOP scoreboard fetch
  required AllScoreBoardsIdle + sb[0], a Phase-3C relic; two queued multi-stage batches froze the
  JobIssuer after budget admission). Fix: program-path entry issue uses any-idle `FetchScoreBoard()`.
  Regression-clean: sop_test 27/27, datablock_test 12/12.
- **Node finding: P2P ENABLED between all L20 pairs** (`peer access gpuX->gpuY enabled`) — the
  Tier-2 inline `WriteRemote` branch is viable on this node; staged-DMA fallback stays as the
  portability branch (§2.7).
- Open core issues from this pass: #40 (Shutdown hangs joining idle-device threads — every run
  needs `timeout`), #41 (WATCH: one-off lost batch under concurrent scoreboards, self-documenting
  trace dump now in place).
- Landed core deltas (issue-tracked): #28 variable-row ingest (`SubmitToken(..., n_rows)`),
  #33 `TileCtx.params`, #37 `TAPID_TEST_WORK_SLABS` knob, #39 scoreboard-fetch fix.

**Status history: 2026-07-04 (earlier) — design consolidated, build blocked on Step 4.**
Design: [DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md).
Implementation notes: [IMPLEMENT_step4p5_two_wheel_e2e.md](IMPLEMENT_step4p5_two_wheel_e2e.md).

**Why this step exists (2026-07-04 decision):** prove the JobHandling + Computation wheels E2E —
including cross-device dispatch → regroup → combine with trivial, fully predictable WorkerOPs —
*before* Step 5/6 and before 5b, so 5b concentrates on real kernel development instead of
co-debugging TAPID core coordination. Not a replacement for 5b; its harness and oracles are reused
by 5b.

## Task checklist (tiered; detail in IMPLEMENT)

### Tier 1 — single device (`wheel_e2e_test`)
- [x] SDK audit is satisfied in implementation plan: current `REGISTER_SOP`, `REGISTER_WORKER_OP`,
      `PipelineBuilder`, `HostScheduler::{set_program,update_config,SubmitToken,FetchResult}` are used by name;
      `ReadyEmitSelector` and boundary trace events are explicitly Step-4.5 expected APIs.
- [x] Framework header `tests/tapid_e2e_harness.cuh` (BatchPlan, feeder, identity oracle,
      comparators, trace/budget asserts).
- [x] Delay profile (row-threshold axis via `SlowIdentity` stage params; the by-seq/by-token axes
      need TokenId in TileCtx — noted on #33, lands with Tier-3 re-batch skew).
- [x] Ragged/tile-boundary batch corpus: singleton, `tile-1`, `tile`, `tile+1`, multi-tile+1;
      OOO fetch. (Max-admitted-rows soak + shuffled admission + failure artifact bundle: Tier-1
      follow-up, non-gating.)
- [ ] Cross-boundary frontier-lineage trace schema (`pc`, `seq_id`, `slot_epoch`, boundary, src/dst,
      event, budget snapshot) and host predicates — issue #32, Tier 2.
- [x] SDK-pure TU: stress SOPs, `StageAffineTag`, `SlowIdentity`, four movement ops (bodies in;
      the WriteLocal transport port for T1.2 is issue #30).
- [x] T1.1 straight pipeline · T1.3 multi-frontier (Mode-T fill/no-starvation, Mode-L contiguity,
      soak/budget) · T1.4 scoreboard concurrency + quiesced swap. T1.2 = [BLOCKED #30/#31/#34].
      (Scratch-collision negative assert: with §2.9 fault pass.)
- [x] Non-commutative exact computation oracle for straight pipeline stage order / skip / duplicate /
      wrong-`pc` detection (`StageAffineTag`, out = 27f + 160832 exact).
- [ ] SBW thread-0 scan measurement (perf investigation — pending).
- [x] Source contract + Makefile targets (`wheel-e2e-test`, `test-phase5a-step4p5-source-contracts`).
- [x] Verify on node; record commit + output (see Tier-1 verification record above).

### Tier 2 — cross-device, no re-batch (AFD zig-zag)
- [ ] P2P probe + transport port branches (inline / staged-DMA).
- [ ] Pre-claim, sender-local flip, recv-ring budget mirror; boundary trace events.
- [ ] T2.1 AFD zig-zag skeleton from IMPLEMENT: `dev0 -> dev1 -> dev0`, exact path-tag oracle,
      Mode-P leave-before-return assertion.
- [ ] T2.2 cross-device Mode-L skeleton: traveling `TokenId.seq_id` + remote-terminal signal blocks
      next admission until traced batch terminates.
- [ ] Cross-device Mode-L (traveling label) + Mode-P detector asserts.
- [ ] Verify on node; record probe matrix + branch used.

### Tier 3 — cross-device re-batch
- [ ] Fan-out k=2 slice; ReadyEmitSelector row-level early advance + SlowIdentity skew.
- [ ] Two-level re-batch gate: fast rows/tokens move early inside the window; final sequence output waits
      for all in-sequence peers.
- [ ] T3.1 slow-token/row re-batch skeleton: `SeqSpec{101,1}`, `SeqSpec{202,tile-1}`,
      `SeqSpec{303,3*tile+1}` with `DelayConfig` pinning selected rows/tokens slow.
- [ ] T3.2 mixed-sequence recombine-block skeleton: ready seq advances while slow seq waits in the
      same `B_FILLING` sink; no per-`DataBlock` fire.
- [ ] T3.3 zero-row destination skeleton: explicit null/unused ref, no `expected == finished == 0`
      cleanup.
- [ ] Phase (a) static fan-out; phase (b) zero-row destination (explicit null ref).
- [ ] Full oracle (`k·f + Σ tags`, landing table, budgets, zero remote atomics).
- [ ] Verify on node; record commit + output.

### Source / build gates
- [ ] `tests/phase5a_step4p5_source_contracts.sh`: SDK-pure developer TU includes only public
      `tapid/*.cuh`, Makefile targets exist, and `STEP45_EXPECTED_API` markers remain until the hooks land.
- [ ] `Makefile`: `wheel-e2e-test`, `movement-e2e-test`, `test-phase5a-step4p5-source-contracts`.
- [ ] Run order recorded: source contract -> Tier 1 -> Tier 2/3, each verified before the next.

## Decisions log
- 2026-07-04: Step created; positioned after Step 4, before Step 5/6 (coordination wheel is
  comparatively independent). Movement slice = 5b entry gate ("gate zero"), implementing frozen
  contracts only; backward-patch rule applies.
- 2026-07-04 (consolidation): three pull-forwards from 5b — Mode-P detector, cross-device Mode-L
  traveling label, ReadyEmitSelector substrate (DESIGN §1). Re-gather readiness is row-granular
  where a SOP declares a selector; counters==K stays the default.
- 2026-07-04: structure = two binaries (`wheel_e2e_test` single-GPU Tier 1; `movement_e2e_test`
  multi-GPU Tiers 2–3) sharing one harness header + one SDK-pure SOP TU. Build gated tier-by-tier,
  each GPU-verified before the next.
- 2026-07-04: transport = probe-first; P2P-absent fallback is staged-DMA inside the transport port
  (NOT a `JobHandlerMode::HOST` pull-forward; D3.7 stays reserved).
- 2026-07-04: "multi-pipeline" in this step means Step-2 scoreboard/frontier concurrency under one
  active `PipelineProgram`; a second program shape is installed only across quiesced subtests.
- 2026-07-04: delay configuration is part of the design contract. Re-batch tests use deterministic
  per-sequence/per-row/per-token `SlowIdentity` skew over ragged batches, and assertions are trace-based,
  not wall-clock based.
