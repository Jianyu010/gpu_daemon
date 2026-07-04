# Phase 5a · Step 4.5 — Two-Wheel E2E Harness implementation notes

**Design:** [DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md).
**Progress:** [PROGRESS_step4p5_two_wheel_e2e.md](PROGRESS_step4p5_two_wheel_e2e.md).

**Status (2026-07-04): design consolidated; build tiered 1 → 2 → 3, blocked on Step 4 close**
(TileCtx emit helpers, `MoveRow` worker path, `workerop_test` green are hard prerequisites).

## Architectural Correspondence

- The harness dogfoods the full authoring chain: `REGISTER_WORKER_OP` bodies + `REGISTER_SOP`
  descriptors + `PipelineBuilder` programs, all through public `tapid/*.cuh` — zero hardcoded dims,
  zero scheduler-header includes in developer TUs.
- The movement slice implements the frozen contracts (Step-2 boundary budget, BulkByDevice
  reservation, Step-4 emit ABI) against trivial payload ops; it is 5b's entry gate, not 5b itself.
- Three pull-forwards (DESIGN §1): Mode-P detector, cross-device Mode-L traveling label
  (`TokenId.seq_id` + remote-terminal signal), ReadyEmitSelector row-granular re-gather readiness.
- The sequence-identity oracle (per-row-unique payload + TokenId sidecar) becomes the standard
  terminal-boundary check reused by 5b; `ExpectClose(tol)` is the 5b precision-comparison hook.
- Straight-pipeline correctness must use non-commutative exact transforms (`StageAffineTag`) rather
  than identity-only payloads, so wrong `pc`, stage order, skip, or duplicate execution is visible.
- Multi-pipeline in this step means Step-2's bound-scoreboard concurrency under one active
  `PipelineProgram`; alternate program shapes are installed only across quiesced subtests.

## File-Level Edit Plan

| File | Change | Tier |
|------|--------|------|
| `tests/tapid_e2e_harness.cuh` (new) | Host-side framework: `BatchPlan`/`SeqSpec` + exact payload `f(req,row,col)`; mandatory ragged/tile-boundary corpus; Feeder interleave schedules; Fetcher + two-witness identity oracle; `ExpectExact`/`ExpectClose`; failure artifact bundle for 5b reuse; `IssueTraceRing` decoder + frontier-lineage schema (`mode/device/program_version/pc/frontier_ref/seq_id/slot_epoch/boundary/src/dst/event/budget`) + `AssertIssueOrder`/`AssertBoundaryEvent`/`AssertNoRemoteAtomics`; budget-restoration asserts. | 1 |
| `tests/wheel_e2e_sops.cu` (new) | SDK-pure developer TU shared by both binaries: single-stage SOP; RowStripe+FullBarrier multi-stage SOP; `StageAffineTag`; `SlowIdentity`; `RouteByRule`, `RegroupLocal`, `DeviceTag`, `SumCombineBySeq`. | 1 |
| `tests/wheel_e2e_test.cu` (new) | Tier-1 binary: scenarios T1.1–T1.4 (straight pipeline with non-commutative exact oracle; local dispatch–combine via WriteLocal; multi-frontier + SlowIdentity + Mode-T order + scratch-collision + soak/budget; bound-scoreboard pipeline concurrency under one active program plus quiesced second-program shape). | 1 |
| `tests/movement_e2e_test.cu` (new) | Tiers 2–3 binary: P2P probe step zero; Tier-2 AFD zig-zag (dev0→dev1→dev0, k=1); Tier-3 re-batch (fan-out k=2, ReadyEmitSelector early advance, phases (a)/(b)). | 2–3 |
| `tests/phase5a_step4p5_source_contracts.sh` (new) | Gate-A source contract extended to the new developer TU + harness header (host-only, public getters). | 1 |
| `src/scheduler_daemons.cu` | Mode-P detector (leaving-boundary flag scan → admit+trace next furthest-`pc` READY); cross-device Mode-L admission gate on remote-terminal signal; ReadyEmitSelector hook at re-gather (default stays counters==K); recv-ring budget mirror; boundary-leave/arrive/remote-terminal trace events. | 2–3 |
| `src/device_agent.cu` | Peer-access probe/enable matrix; staged-DMA machinery (`cudaMemcpyPeerAsync` + completion event → deferred sender-local flip). | 2 |
| `include/buffer_types.cuh` | Leaving-boundary step flag (`node_kind`); new trace event kinds. | 2 |
| `include/tapid/worker_op.cuh` | `emit_row` routed through the transport port (WriteLocal / WriteRemote-inline / WriteRemote-staged). | 1–2 |
| `Makefile` | `wheel-e2e-test`, `movement-e2e-test` targets (single-shot nvcc like existing phase targets) + source-contract target. | 1 |

## Implementation Tasks

### Tier 1 — single device (`wheel_e2e_test`)
- [ ] `tests/tapid_e2e_harness.cuh`: BatchPlan/payload/Feeder/Fetcher/comparators/trace+budget asserts.
- [ ] Add mandatory ragged/tile-boundary `BatchPlan` corpus and failure artifact bundle
      (`BatchPlan`, program summary, transport branch, trace slice, actual/expected rows, comparator policy).
- [ ] Define the trace-lineage record fields needed to reconstruct cross-boundary L/P frontier movement.
- [ ] `tests/wheel_e2e_sops.cu`: stress SOPs + `StageAffineTag` + `SlowIdentity` + four movement ops
      (WriteLocal port).
- [ ] T1.1 straight pipeline (single-stage, then RowStripe+FullBarrier) — identity oracle, OOO fetch.
- [ ] T1.1 exact computation oracle: non-commutative stage tags catch wrong `pc`, stage order, skip,
      duplicate execution, and wrong output pairing.
- [ ] T1.2 local dispatch–combine (`RouteByRule → RegroupLocal → DeviceTag → SumCombineBySeq`).
- [ ] T1.3 multi-frontier: interleave, soak + budget restoration; Mode-T drain-order assert
      (Step-2 debt); scratch-collision (Step-3 debt); Mode-L single-batch trace assert.
- [ ] T1.4 pipeline concurrency: `N_SCORE_BOARD` concurrent frontiers under one active program, plus a
      quiesced second program shape to catch stale per-program state; frontier isolation + accounting.
- [ ] SBW thread-0 scan measurement under T1.3 load; decide per-ScoreBoard-thread change.
- [ ] Source contract + Makefile targets.

### Tier 2 — cross-device, no re-batch (`movement_e2e_test`)
- [ ] P2P probe step zero; transport port branches (inline `st.global` / staged-DMA per DESIGN §2.7).
- [ ] `recv_blocks[]` pre-claim (one used destination); sender-local flip; recv-ring budget mirror.
- [ ] AFD zig-zag dev0→dev1→dev0, k=1; landing table + `out = f + Σ path-tags` oracle.
- [ ] Boundary-leave/arrive/remote-terminal trace events with `seq_id`.
- [ ] Cross-device Mode-L: admission gated on remote-terminal signal (traveling label).
- [ ] Mode-P detector + assert: next batch admitted after leave event, before outgoing return.
- [ ] Zero-remote-atomics + budget-restoration asserts.

### Tier 3 — cross-device re-batch
- [ ] Fan-out k=2 `RouteByRule` (`seq_id % N_DEVICES`) → regroup → tag → combine.
- [ ] ReadyEmitSelector at re-gather: row advances when its k copies arrive; `SlowIdentity` skew;
      trace assert fast-row emits precede slow-device arrivals; terminal re-sync via identity oracle.
- [ ] Assert the two-level re-batch gate: fast rows/tokens may move inside the window, but final
      sequence/attention-boundary output waits for every in-sequence peer.
- [ ] Phase (a) static fan-out all devices; phase (b) zero-row destination as explicit null ref.
- [ ] Full oracle: `out = k·f + Σ tags`, landing table, budgets, zero remote atomics.

### Verify on node (per tier, before next tier starts)
- [ ] Tier 1: `make wheel-e2e-test ARCH=sm_89 && ./build/wheel_e2e_test` → PASS on L20X-4.
- [ ] Tier 2/3: `make movement-e2e-test ARCH=sm_89 && ./build/movement_e2e_test <gpus>` → PASS;
      record the P2P probe matrix + which transport branch ran.
- [ ] Record commit + node result in the progress doc.
