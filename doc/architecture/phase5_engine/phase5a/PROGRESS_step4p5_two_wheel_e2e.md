# Phase 5a · Step 4.5 — Two-Wheel E2E Harness (progress)

**Status (2026-07-04): NOT STARTED — placeholder docs only. Blocked on Step 4 (WorkerOp ABI).**
Design: [DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md).
Implementation notes: [IMPLEMENT_step4p5_two_wheel_e2e.md](IMPLEMENT_step4p5_two_wheel_e2e.md).

**Why this step exists (2026-07-04 decision):** prove the JobHandling + Computation wheels E2E —
including cross-device dispatch → regroup → combine with trivial, fully predictable WorkerOPs —
*before* Step 5/6 and before 5b, so 5b concentrates on real kernel development instead of
co-debugging TAPID core coordination. Not a replacement for 5b; its harness and oracles are reused
by 5b.

## Task checklist (skeleton)

### A. E2E harness
- [ ] Multi-sequence variable-size batch feed via public submit/fetch.
- [ ] Sequence-identity oracle: per-row-unique payloads + TokenId terminal asserts.
- [ ] Interleaved requests, out-of-order fetch, soak + budget restoration.

### B. Stress SOPs (SDK-pure, nothing hardcoded)
- [ ] Single-stage SOP.
- [ ] Multi-stage SOP: RowStripe stage + FullBarrier stage (SBW WaitList stress).
- [ ] SBW per-ScoreBoard-thread check investigation (measure thread-0 scan first).

### C. Movement slice (5b gate zero)
- [ ] Thin infra: `WriteRemote` P2P branch, `recv_blocks[]` pre-claim, sender-local SBW flip,
      recv-ring budget mirror (all frozen contracts).
- [ ] WorkerOPs: `RouteByRule`, `RegroupLocal`, `DeviceTag`, `SumCombineBySeq`.
- [ ] Phase (a) static fan-out; phase (b) zero-row destination as explicit null ref.
- [ ] Oracles: landing table, `out = k·f + Σ tags`, zero remote atomics, budget restored.

### D. Deferred-debt closure
- [ ] Mode-T highest-`pc` drain-order assert (Step-2 debt, needs multi-frontier pressure).
- [ ] Concurrent-batch scratch collision (Step-3 debt).
- [ ] `N_WORK_SLABS` test knob if the 3-slab budget still serializes.

### E. Verify on node (L20X-4)
- [ ] Build + run `wheel_e2e_test`; record commit, node, command output here.

## Decisions log
- 2026-07-04: Step created; positioned after Step 4, before Step 5/6 (coordination wheel is
  comparatively independent). Movement slice = 5b entry gate ("gate zero"), implementing frozen
  contracts only; backward-patch rule applies.
