# Phase 5a · Step 4.5 — Two-Wheel E2E Harness (progress)

**Status (2026-07-04): DESIGN CONSOLIDATED; BUILD NOT STARTED — blocked on Step 4 (WorkerOp ABI).**
Design: [DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md).
Implementation notes: [IMPLEMENT_step4p5_two_wheel_e2e.md](IMPLEMENT_step4p5_two_wheel_e2e.md).

**Why this step exists (2026-07-04 decision):** prove the JobHandling + Computation wheels E2E —
including cross-device dispatch → regroup → combine with trivial, fully predictable WorkerOPs —
*before* Step 5/6 and before 5b, so 5b concentrates on real kernel development instead of
co-debugging TAPID core coordination. Not a replacement for 5b; its harness and oracles are reused
by 5b.

## Task checklist (tiered; detail in IMPLEMENT)

### Tier 1 — single device (`wheel_e2e_test`)
- [ ] Framework header `tests/tapid_e2e_harness.cuh` (BatchPlan, feeder, identity oracle,
      comparators, trace/budget asserts).
- [ ] Ragged/tile-boundary batch corpus; failure artifact bundle for 5b precision/debug reuse.
- [ ] Cross-boundary frontier-lineage trace schema (`pc`, `seq_id`, `slot_epoch`, boundary, src/dst,
      event, budget snapshot) and host predicates.
- [ ] SDK-pure TU: stress SOPs, `StageAffineTag`, `SlowIdentity`, four movement ops (WriteLocal).
- [ ] T1.1 straight pipeline · T1.2 local dispatch–combine · T1.3 multi-frontier + debt closure
      (Mode-T drain order, scratch collision, soak/budget) · T1.4 bound-scoreboard pipeline
      concurrency under one active program.
- [ ] Non-commutative exact computation oracle for straight pipeline stage order / skip / duplicate /
      wrong-`pc` detection.
- [ ] SBW thread-0 scan measurement; source contract; Makefile targets.
- [ ] Verify on node; record commit + output.

### Tier 2 — cross-device, no re-batch (AFD zig-zag)
- [ ] P2P probe + transport port branches (inline / staged-DMA).
- [ ] Pre-claim, sender-local flip, recv-ring budget mirror; boundary trace events.
- [ ] Cross-device Mode-L (traveling label) + Mode-P detector asserts.
- [ ] Verify on node; record probe matrix + branch used.

### Tier 3 — cross-device re-batch
- [ ] Fan-out k=2 slice; ReadyEmitSelector row-level early advance + SlowIdentity skew.
- [ ] Two-level re-batch gate: fast rows/tokens move early inside the window; final sequence output waits
      for all in-sequence peers.
- [ ] Phase (a) static fan-out; phase (b) zero-row destination (explicit null ref).
- [ ] Full oracle (`k·f + Σ tags`, landing table, budgets, zero remote atomics).
- [ ] Verify on node; record commit + output.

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
