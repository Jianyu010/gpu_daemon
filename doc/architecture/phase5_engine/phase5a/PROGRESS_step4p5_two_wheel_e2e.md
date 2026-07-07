# Phase 5a · Step 4.5 — Two-Wheel E2E Harness (progress)

**Status (2026-07-05): TIERS 1+2+3(phase a) GPU-VERIFIED on L20X-4 —
`movement_e2e_test 0 1 2` → 25 passed, 0 failed, 1 blocked, stable 10/10 consecutive runs;
`wheel_e2e_test 0 1 2` → 23 passed, 0 failed, 0 blocked. The cross-device movement
substrate landed (#30 inline branch/#31/#32 current trace ABI/#35/#36/#29/#38/#43 closed; two new core
bugs #44/#45 found by the T3 schedule and fixed). #34 per-sequence ReadyEmit is landed for the
static k=2 slice and closed; #46 tracks T3.3b dynamic zero-row destination (M3 dynamic counts) and
the staged-DMA transport branch (#30 portability arm).**

## Tier-2/3 verification record (2026-07-05, L20X-4, sm_89)

- Build: `make movement-e2e-test ARCH=sm_89` (single-shot, `-DTAPID_TEST_PIPELINE_TRACE
  -DTAPID_TEST_WORK_SLABS=9`); run `timeout 240s ./build/movement_e2e_test 0 1 2`.
- Green (25 checks, 10/10 stable): T2.0 P2P probe (all pairs inline) · T2.1 AFD zig-zag
  dev0→dev1→dev0 exact payload oracle (3(f+2000)+10064) + **TokenId two-witness at the
  terminal** (#29/#38) + boundary chain leave(d0)→arrive(d1)→leave(d1)→arrive(d0)→terminal
  (#32) + **Mode-P leave-before-return admission** (#35) · T2.2 **cross-device Mode-L
  traveling-label gate** (#36: no foreign admission until the traced batch's terminal) ·
  T3.1 fan-out k=2 dispatch→regroup→tag→return→combine exact (6f+19064, ragged corpus, OOO
  fetch) + per-sequence boundary lineage + budgets restored both devices · **T3.2 per-sequence
  ReadyEmit** (mixed sink, fast sequence emits before slow sequence completes, TokenId.seq_rows
  witness, budgets restored) · T3.3 explicit-null-ref empty destination (dev2 rings untouched).
- Blocked (expected): T3.3b dynamic zero-row destination — M3 dynamic per-destination row counts.
- Regression-clean after the core deltas: wheel_e2e_test 23/23, sop_test 27/27 both
  modes, datablock_test 12/12, pipeline_test 32/32, workerop_test 4/4.

### Movement substrate landed (issue-tracked core deltas)

- **Reception rings (#31)**: each device appends `N_RECV_RING_DEPTH × N_DEVICES` ring slots
  AFTER the locally claimable work slabs (ids ≥ `N_WORK_SLABS`; local budget invariants
  untouched). Masked `BulkByDevice` fan-out (`stage[0].params.gemm.split_k` = device bitmask)
  pre-claims one ring slot per masked destination — self included, so an emitting batch fully
  leaves its sender ledger and a later combine never joins two bound ledgers. Sender-local
  claim mirror + receiver-owned **per-slot** release counters (P2P plain reads, zero remote
  atomic RMW); slot_epoch is sender-computable (`floor(claims/depth)`).
- **Land ≠ run receiver (#31)**: `entry_source := terminal || bound_sb == nullptr`; a landed
  block budget-admits with a fresh scoreboard and never enters a ledger (released back to its
  ring via `RecvReleaseSlab`, like a terminal source on HBM).
- **WriteRemote inline P2P (#30)**: `emit_row` peer branch = pure arena arithmetic (payload
  packed at the stage's logical stride + DestRoute/TokenId/valid via peer sidecar bases);
  worker fences `__threadfence_system()` before completion accounting; sender SBW publishes
  the remote `B_READY` flip LAST (post cleanup/park/reset — the #41 rule). Staged-DMA branch
  still pending on #30.
- **Trace (#32 current ABI + #34)**: `BoundaryLeave/BoundaryArrive/Terminal/ReadyEmit`
  (+ debug `IssueFail`/`ParkPublish`) with `src_device/dst_device` lineage. Strict
  trace-schema cleanup (#32) remains non-blocking observability work: dedicated `seq_id`,
  `slot_epoch`, `boundary_id`, `mode`, and `RemoteTerminal` naming.
- **Mode-P (#35)**: `STEP_FLAG_DEVICE_BOUNDARY` + detector in the traced-follow machinery —
  gate releases at the leaving-boundary issue (D2.14), trace-asserted before the return.
- **Cross-device Mode-L (#36)**: `AWAIT_RETURN` keyed on the traveling label
  (`request_id == TokenId.seq_id`) at the ORIGIN; transit devices drop the trace on leave.
- **TokenId (#29/#38)**: ingest→InitOutBuffer row-copy→emit_row hop-copy→term_out arena→
  `FetchResultWithTokenIds` readback; two-witness oracle green in T2.1d.
- **ReadyEmitSelector (#34)**: `TokenId.seq_rows` fills the existing `TokenId` pad; fan-out
  stamps `ContribCount.expected`; JobIssuer opens a retained window sink, consumes arrivals
  one block at a time, releases reception rings after consume, emits ready sequence cohorts via
  `EmitRule::EmitPerSequence`, and charges only the successor suffix peak for emit.
- **#43 fixed**: work sidecar arenas sized to the allocated row capacity.
- **Bug #44 (new, fixed)**: mid-pipeline transient issue failure tore down the bound ledger
  (READY+INVALID-pc orphan → batch deadlock); now reverts only the failed issue's claims.
- **Bug #45 (new, fixed)**: ring credit was count-based while consumption is drain-priority
  (out-of-order) — sender could overwrite an unconsumed slot; per-slot release counters now
  enforce slot identity.
- **#34 flake fixed**: retained-window consume initially charged the whole fixed-count combine
  suffix peak (`want=3` with `free=2`), stranding arrivals. Consume now uses zero work-pool
  budget because the retained sink is already pinned; emit charges `reserve_peak[pc_out]`.

**Status history: 2026-07-04 — TIER 1 GPU-VERIFIED on L20X-4 — `wheel_e2e_test 0 1 2` → 22
passed, 0 failed, 0 blocked, stable 5/5 after the #41 SBW publication-order fix. Tier 2 T2.0
P2P probe verified; T2.1+ was blocked on #30/#31/#32/#35/#36/#34.**

## Tier-1 verification record (2026-07-04, L20X-4, sm_89)

- Build: `make wheel-e2e-test ARCH=sm_89` (single-shot, `-DTAPID_TEST_PIPELINE_TRACE
  -DTAPID_TEST_WORK_SLABS=9`); run `timeout 300s ./build/wheel_e2e_test 0 1 2` (exit code
  unreliable until #40 — parse the gate line).
- Green: T1.1 ragged corpus exact (27f+160832, OOO fetch, terminal TokenId witness, budgets restored) · T1.2 k=2 local
  dispatch/regroup/combine exact via `BulkByDevice` WriteLocal + `GatherByKeyWindow` · T1.3 modes
  T/L (fill + no-starvation + L-contiguity, trace-based; SlowIdentity 400 ms/tile row-threshold
  skew) · T1.4 concurrency (admission peak 2-3 ≤ budget cap 3; quiesced swap).
- No Tier-1 blocked checks remain. At this 2026-07-04 checkpoint, #30/#31/#34 stayed open for
  remote/Tier-3 semantics; #42 was closed for the local k=2 fan-out cardinality slice.
- TokenId sidecar witness: #29 readback + #38 propagation landed after this Tier-1 checkpoint and
  are asserted by T1.1c plus the Tier-2/3 movement witnesses above.
- **Bug found + fixed: issue #39** — hold-and-wait deadlock (multi-stage SOP scoreboard fetch
  required AllScoreBoardsIdle + sb[0], a Phase-3C relic; two queued multi-stage batches froze the
  JobIssuer after budget admission). Fix: program-path entry issue uses any-idle `FetchScoreBoard()`.
  Regression-clean: sop_test 27/27, datablock_test 12/12.
- **Node finding: P2P ENABLED between all L20 pairs** (`peer access gpuX->gpuY enabled`) — the
  Tier-2 inline `WriteRemote` branch is viable on this node; staged-DMA fallback stays as the
  portability branch (§2.7).
- Open core issues from this pass: #40 (WATCH: shutdown hang; 2026-07-04 rerun in a fresh
  disposable tree did not reproduce, both `--corpus 6` and full Tier-1 exited 0). #41 is diagnosed
  and fixed: SBW published nonterminal `B_READY` before parking the bound scoreboard, allowing
  JobIssuer to reuse the same scoreboard while cleanup was still in flight; readiness publication is
  now the final cleanup step. #42 is fixed for the local k=2 fan-out/gather slice.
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
      boundary trace and #34 ReadyEmit events are exercised through the Step-4.5 trace ring.
- [x] Framework header `tests/tapid_e2e_harness.cuh` (BatchPlan, feeder, identity oracle,
      comparators, trace/budget asserts).
- [x] Delay profile (row-threshold axis via `SlowIdentity` stage params; the by-seq/by-token axes
      need TokenId in TileCtx — noted on #33, lands with Tier-3 re-batch skew).
- [x] Ragged/tile-boundary batch corpus: singleton, `tile-1`, `tile`, `tile+1`, multi-tile+1;
      OOO fetch. (Max-admitted-rows soak + shuffled admission + failure artifact bundle: Tier-1
      follow-up, non-gating.)
- [x] Cross-boundary frontier-lineage trace predicates needed by Step 4.5: boundary leave/arrive,
      terminal, ReadyEmit, src/dst, and traveling-label correlation.
- [ ] Strict host-visible trace ABI cleanup (`seq_id`, `slot_epoch`, boundary id, explicit mode,
      `RemoteTerminal` naming) — issue #32, observability follow-up.
- [x] SDK-pure TU: stress SOPs, `StageAffineTag`, `SlowIdentity`, four movement ops (bodies in;
      the WriteLocal transport port for T1.2 is issue #30).
- [x] T1.1 straight pipeline · T1.2 local dispatch/combine · T1.3 multi-frontier (Mode-T
      fill/no-starvation, Mode-L contiguity, soak/budget) · T1.4 scoreboard concurrency +
      quiesced swap.
      (Scratch-collision negative assert: with §2.9 fault pass.)
- [x] Non-commutative exact computation oracle for straight pipeline stage order / skip / duplicate /
      wrong-`pc` detection (`StageAffineTag`, out = 27f + 160832 exact).
- [ ] SBW thread-0 scan measurement (perf investigation — pending).
- [x] Source contract + Makefile targets (`wheel-e2e-test`, `test-phase5a-step4p5-source-contracts`).
- [x] Verify on node; record commit + output (see Tier-1 verification record above).

## Tier-2 verification record (2026-07-04, L20X-4, sm_89)

- Build: `make movement-e2e-test ARCH=sm_89`; run `./build/movement_e2e_test 0 1 2`.
- Green: T2.0 P2P matrix probe. All six logical peer pairs reported `cudaDeviceCanAccessPeer = 1`;
  peer access enable succeeded; selected branch = `WriteRemoteInlineP2P`; gate line =
  `movement e2e gate: 3 passed, 0 failed, 5 blocked`.
- Not yet runnable: T2.1/T2.2 payload movement and cross-device frontier assertions need #30/#31
  remote peer descriptors + sidecar publication + destination ownership, #32 boundary lineage,
  #35 Mode-P, and #36 cross-device Mode-L.

### Tier 2 — cross-device, no re-batch (AFD zig-zag)
- [x] P2P probe + transport port branch selection (inline verified on L20X-4; staged-DMA branch
      remains the portability arm of #30).
- [x] Pre-claim, sender-local flip, recv-ring budget mirror (per-slot, #45); boundary trace events.
- [x] T2.1 AFD zig-zag: `dev0 -> dev1 -> dev0`, exact path-tag oracle (3(f+2000)+10064),
      Mode-P leave-before-return assertion, TokenId two-witness.
- [x] T2.2 cross-device Mode-L: traveling `TokenId.seq_id` (request_id) gate blocks
      next admission until the traced batch's terminal on the origin.
- [x] Cross-device Mode-L (traveling label) + Mode-P detector asserts (trace-based).
- [x] Verify on node; record probe matrix + branch used (2026-07-05 record above).

### Tier 3 — cross-device re-batch
- [x] Fan-out k=2 slice, phase (a) static full-row fan-out (dev0+dev1 masks); exact oracle
      `6f+19064`, ragged corpus (1 / tile-1 / 2·tile+1), OOO fetch, budgets restored.
- [x] ReadyEmitSelector row-level early advance + SlowIdentity skew — #34.
- [x] Two-level re-batch gate (fast sequence early, slow sequence output waits) — #34.
- [x] T3.2 mixed-sequence recombine-block: per-sequence fire, no per-`DataBlock` fire — #34.
- [x] T3.3 explicit-null-ref flavor: unmasked destination = explicit null `BlockRef`; dev2
      rings + budget untouched; no `expected == finished == 0` path exists.
- [ ] T3.3b declared destination receiving ZERO rows (dynamic per-destination counts) — #46 / M3.
- [x] Verify on node; record commit + output (2026-07-05 record above).

### Source / build gates
- [x] `tests/phase5a_step4p5_source_contracts.sh`: SDK-pure developer TU includes only public
      `tapid/*.cuh`, and Makefile targets exist.
- [x] `Makefile`: `wheel-e2e-test`, `movement-e2e-test`, `test-phase5a-step4p5-source-contracts`.
- [x] Run order recorded: source contract -> Tier 1 -> Tier 2/3, each verified before the next.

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
