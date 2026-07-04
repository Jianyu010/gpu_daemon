# Phase 5a · Step 4.5 — Two-Wheel E2E Harness implementation notes

**Design:** [DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md).
**Progress:** [PROGRESS_step4p5_two_wheel_e2e.md](PROGRESS_step4p5_two_wheel_e2e.md).

**Status (2026-07-04): placeholder.** This file is the mutable implementation guide for Step 4.5.
Scope and intent are frozen in the design doc; file-level edits, test commands, and failure behavior
get filled in once Step 4 is fully developed (the Step-4 `workerop_test`, TileCtx emit helpers, and
`MoveRow` worker-path landing are hard prerequisites).

## Architectural Correspondence (sketch)

- The harness dogfoods the full authoring chain: `REGISTER_WORKER_OP` bodies + `REGISTER_SOP`
  descriptors + `PipelineBuilder` programs, all through public `tapid/*.cuh` — zero hardcoded dims,
  zero scheduler-header includes in developer TUs.
- The movement slice implements the frozen contracts (Step-2 boundary budget, BulkByDevice
  reservation, Step-4 emit ABI) against trivial payload ops; it is 5b's entry gate, not 5b itself.
- The sequence-identity oracle (per-row-unique payload + TokenId sidecar) becomes the standard
  terminal-boundary check reused by 5b.

## File-Level Edit Plan (draft — revise after Step 4)

| File | Change |
|------|--------|
| `tests/wheel_e2e_sops.cu` (new) | SDK-pure developer TU: stress SOPs (single-stage; RowStripe+FullBarrier multi-stage) + movement-slice WorkerOPs (`RouteByRule`, `RegroupLocal`, `DeviceTag`, `SumCombineBySeq`). |
| `tests/wheel_e2e_test.cu` (new) | Harness: multi-sequence variable-size batch feed, sequence-identity oracle, interleaved/out-of-order fetch, soak + budget asserts, movement-slice phases (a)/(b). |
| `tests/phase5a_step4p5_source_contracts.sh` (new) | Extend Gate-A style source contract to the new developer TU. |
| `src/...` (movement slice) | Thin `WriteRemote` P2P branch, `recv_blocks[]` pre-claim in JobIssuer, sender-local SBW flip, recv-ring budget mirror — exact files decided after Step 4 lands the wrapper. |
| `Makefile` | `wheel-e2e-test` target, single-shot nvcc like existing phase targets. |

## Implementation Tasks (skeleton — expand after Step 4)

### A. E2E harness (two wheels, local)
- [ ] Multi-sequence, variable-size batch feed through public submit/fetch.
- [ ] Per-row-unique payload oracle `f(req, row, col)` + TokenId `(seq_id, pos)` terminal asserts.
- [ ] Interleaved distinct-payload requests; out-of-order fetch; soak + budget restoration.

### B. Stress SOPs
- [ ] Single-stage SOP; multi-stage RowStripe + FullBarrier SOP (SBW WaitList stress).
- [ ] Measure SBW thread-0 scan under load; decide per-ScoreBoard-thread check.

### C. Movement slice (5b gate zero)
- [ ] `WriteRemote` P2P branch; `recv_blocks[]` pre-claim; sender-local flip; recv-ring budget mirror.
- [ ] Four movement WorkerOPs; landing-table + combined-value oracle; zero-remote-atomics assert.
- [ ] Phase (a) static fan-out; phase (b) zero-row destination (explicit null ref).

### D. Deferred-debt closure
- [ ] Mode-T drain-order assert under real multi-frontier pressure; scratch-collision test;
      `N_WORK_SLABS` test knob if budget still serializes.

### E. Verify on node
- [ ] `make wheel-e2e-test ARCH=sm_89 && ./build/wheel_e2e_test <gpus>` → PASS on L20X-4.
- [ ] Record commit + node result in the progress doc.
