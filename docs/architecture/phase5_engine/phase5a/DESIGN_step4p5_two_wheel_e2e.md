# Phase 5a · Step 4.5 — Two-Wheel E2E Harness + 5b Gate-Zero Movement Slice

**Depends on:** Step 4 (WorkerOp ABI) complete — TileCtx emit helpers, `MoveRow`, `workerop_test` are hard
prerequisites; Steps 1–3 substrate. Independent of Step 5 (CoordOp).
**Status:** DESIGN CONSOLIDATED 2026-07-04 (was placeholder). Build is tiered; see §2.8.
**Implementation notes:** [IMPLEMENT_step4p5_two_wheel_e2e.md](IMPLEMENT_step4p5_two_wheel_e2e.md).
**Progress:** [PROGRESS_step4p5_two_wheel_e2e.md](PROGRESS_step4p5_two_wheel_e2e.md).

**Position (decided 2026-07-04):** runs immediately after Step 4, before Steps 5/6. The coordination
wheel (Step 5) is comparatively independent; this step proves the **JobHandling + Computation wheels
together, end to end**, before Step 5/6 work and before any 5b kernel work starts.

## 1. Purpose — what this step is and is not

- **IS** the correctness ground for 5b: retire coordination-protocol risk (claims, credits, valid-flip
  ordering, sender-local publication, budget mirrors) using trivial, fully predictable payload ops —
  so that 5b debugging is *kernel* debugging, never TAPID-core debugging. The bugs that have cost this
  project time historically live in cross-device coordination (see the multi-entry split deadlock),
  not in tile math (`expert_ffn` cores match numpy to 1.7e-16).
- **IS** a reusable E2E test framework for the two wheels — host feed/fetch, sequence identity,
  precision comparators, budget accounting — that 5b reuses as-is with real kernels swapped in (§2.2).
- **IS NOT** a replacement for 5b. Real router/attention/FFN kernels, dynamic expected counts
  (Step-3 M3), EPLB, RDMA/message-fabric transports, and the full Reduction SOP remain 5b.
- **Discipline:** this step implements **frozen contracts only** (Step-2 boundary budget,
  BulkByDevice reservation strategy, the Step-4 TileCtx emit ABI). The backward-patch rule applies:
  a contract failing under this harness is the freeze gate doing its job early, not license to
  redesign ad hoc.

**Pull-forward decisions (2026-07-04).** Three items previously deferred to 5b are pulled into this
step, because the movement slice creates exactly the conditions their deferral was waiting on, and
proving them here is what makes 5b kernel-only work:

1. **Mode-P detector** (Step-2 §5.3 deferred it "until `DeviceScatter` exists") — the movement
   slice's route step **is** the device-leaving boundary; the detector and its test land now.
2. **Cross-device Mode L traveling label** (Step-2 §5.3 caveat 2) — realized as the traveling
   `TokenId.seq_id` (D1.8) plus a remote-terminal completion signal gating next-batch admission.
3. **ReadyEmitSelector substrate** (Step-3 deferred) — row-granular readiness at the re-gather
   boundary, so rows whose k copies have landed advance ahead of slower in-sequence peers (§2.4
   Tier 3). Block-level counters==K remains the default for SOPs that do not declare a selector.

These are frozen-contract *realizations*, not new design: each was specified in Steps 2–3 and only
its implementation was deferred. The backward-patch rule covers all three.

## 2. Deliverables

### 2.1 SDK-pure vocabulary (nothing hardcoded)

Super-simple, fully predictable Pipeline + SOPs + WorkerOPs authored **only** through the public
`tapid/*.cuh` SDK surface (`PipelineBuilder`, `REGISTER_SOP`, `REGISTER_WORKER_OP`) — the same
authoring model as [examples/qwen_moe_sdk_mock.cu](../../../../examples/qwen_moe_sdk_mock.cu). The
Gate-A source contract extends to these TUs: no scheduler headers, no test-harness privileges, no
hardcoded dims.

### 2.2 Reusable host-side E2E framework — `tests/tapid_e2e_harness.cuh`

Host-only header (public getters only, no scheduler internals); promoted to `include/` in 5b once
its shape has survived a real consumer. Five components:

1. **`BatchPlan`** — declares a batch as a list of `SeqSpec{seq_id, n_rows}` with **variable sizes**;
   expands to per-row `(req, row)` coordinates. Payload generator `f(req, row, col)` produces
   per-row-unique, **exactly-representable** float values (small-integer encoding, e.g.
   `req·2^16 + row·2^8 + col`, bounded so k-copy sums plus `Σ 1000·device_id` tags stay inside
   f32's 24-bit exact-integer range) — movement/tag ops are bit-exact, no tolerance needed.
   Mandatory corpus: singleton sequences, ragged mixed sizes, tile-boundary sizes (`tile-1`,
   `tile`, `tile+1`), max-admitted rows, and fixed-seed shuffled admission. Zero-row is tested only
   for **destination** refs (§2.4 Tier 3 phase b), not as a user sequence unless the feeder API later
   declares zero-length inputs legal.
2. **Feeder** — drives `HostScheduler::SubmitToken` (later the Step-6 `feed`/`gather`) per sequence
   with pluggable interleave schedules: in-order, round-robin across requests, fixed-seed shuffle.
   The "data in" half 5b reuses.
3. **Fetcher + sequence-identity oracle** — out-of-order `FetchResult`; asserts input/output pairing
   by **two independent witnesses**: the `TokenId (seq_id, pos)` sidecar at the terminal block, and
   the payload identity itself. Misroute, loss, duplication, reorder, and combine errors each produce
   a *distinguishable* signature. (Replaces the uniform-`TEST_INPUT_VALUE` oracles of Steps 2–4,
   which are blind to permutation.)
4. **Comparators** — `ExpectExact` (this step's ops) and `ExpectClose(tol)` (the 5b hook for
   real-kernel precision comparison, same shape as `expert_ffn` vs `ffn_reference.py`). A failing
   comparison emits a reusable artifact bundle: `BatchPlan`, loaded program summary, transport branch,
   trace slice, actual terminal rows, expected rows, and comparator policy. 5b consumes the same bundle
   with real kernels and dtype-specific tolerances.
5. **Trace + budget asserts** — host-side `IssueTraceRing` decoder with predicate helpers
   (`AssertIssueOrder`, `AssertBoundaryEvent`, `AssertNoRemoteAtomics`) and post-drain budget checks
   (work-pool `free == N_WORK_SLABS`, scratch restored, recv-ring mirror restored). Ordering asserts
   are **trace-based, never wall-clock** (Step-2 rule). The fault/invariant predicates
   (`AssertReservedSetReleasedOnError`, `AssertLandedBlockHoldsZeroSlabs`, `AssertNoB_DroppedOnCombine`,
   `AssertStaleGuardRejected`) are added with §2.9 — the framework's full predicate surface is what
   5b inherits. Every cross-boundary frontier trace record must be joinable by lineage, carrying at
   least `{mode, device_id, program_version, pc, node_kind, step_flags, frontier_ref, seq_id, slot_epoch,
   boundary_id, src_device, dst_device, event_kind, budget_snapshot}`. A test fails if JobHandling cannot
   reconstruct `boundary-leave -> boundary-arrive -> remote-terminal/re-entry` for L/P assertions.

### 2.3 TAPID-stress SOPs + SlowIdentity

- One **single-stage** SOP.
- One **multi-stage** SOP with one **RowStripe** (row-dependent) stage and one **FullBarrier**
  (full-matrix-dependent) stage — stress-tests SBW's WaitList unblocking under real dependency mixes.
- **`StageAffineTag`** WorkerOP: exact, non-commutative payload transform keyed by `(pc, layer_idx,
  stage_idx)` so straight-pipeline tests catch skipped stages, duplicated stages, wrong stage order, and
  wrong `pc` stamping. Identity-only oracles are not sufficient for this gate.
- **`SlowIdentity`** WorkerOP: calibrated-spin identity body (configurable µs). Creates READY-frontier
  churn for the Mode-T drain-order assert (§2.6) and per-device completion skew for Tier-3
  heterogeneous-completion tests.
- **`DelayConfig` for `SlowIdentity`:** delay is selected from public stage parameters plus the travelling
  row identity, not from hidden scheduler state. The test profile supports `{by_device, by_seq, by_row,
  by_token_pos}` with millisecond-scale waits so a batch can contain drastically different sequence
  lengths and intentionally staggered tokens. Canonical re-batch profile: short sequences route only
  through fast rows; a long sequence has one or more token rows routed through `SlowIdentity(ms=slow)`;
  another mixed sequence shares the same recombine sink to prove the ready selector is per-sequence, not
  per-`DataBlock`. Delay is deterministic from `(seq_id, row, token_pos, dst_device)` so assertions never
  depend on wall-clock ordering; traces assert the resulting frontier order.
- **SBW parallel-check candidate:** have SBW check each ScoreBoard by thread rather than thread-0
  iterating over all of them. Perf investigation — measure the thread-0 loop under the Tier-1 load
  first, then decide.

### 2.4 Movement slice — cross-device with trivial ops, in three tiers

Minimal WorkerOP set (all payload movement / tagging, no math), shared by all tiers:

1. **`RouteByRule`** (dispatch sender) — deterministic route; `ctx.set_route` + `ctx.emit_row`
   through the writer port into pre-claimed reception blocks. Deterministic routing ⇒ host computes
   the exact expected landing table.
2. **`RegroupLocal`** (receiver) — reads `valid[]`/`DestRoute` sidecars off the reception block,
   `MoveRow`s into grouped local slabs. This is the `LocalScatter` SDK exemplar.
3. **`DeviceTag`** (stand-in "expert compute") — adds `1000 * device_id` per element: a misrouted
   row produces a wrong tag, never a silently-correct answer.
4. **`SumCombineBySeq`** — reduces the k copies keyed by `seq_id`, restores sequence order at the
   terminal.

Thin infrastructure (all design-frozen already): `WriteRemote` transport port (§2.7); JobIssuer
**pre-claims `recv_blocks[]`** — one reception block per *used* destination device (the locked
BulkByDevice strategy); **sender-local SBW flip** publication; **zero remote atomics**;
**recv-ring-depth budget** with sender-local mirror (Step-2 boundary-budget freeze).

**Tier 1 — single device, WriteLocal (`wheel_e2e_test`).** The same four ops with the local writer
port, fan-out k=2 into local grouped slabs. Scenarios:

- **T1.1 Straight pipeline** — single-stage SOP, then the RowStripe+FullBarrier stress SOP;
  variable-size sequence batches, identity oracle, out-of-order fetch.
- **T1.2 Local dispatch–combine** — `RouteByRule → RegroupLocal → DeviceTag → SumCombineBySeq`
  locally; tiers 2–3 then change *only the transport port*, never the ops.
- **T1.3 Multi-frontier + debt closure** — interleaved distinct-payload requests; back-to-back soak
  with budget-restoration asserts; `SlowIdentity` churn → Mode-T drain-order + scratch-collision
  asserts (§2.5); Mode-L traced single-batch assert.
- **T1.4 Pipeline-concurrency / multi-shape coverage** — one active `PipelineProgram` at a time
  (Step-2 mono-program rule), with `N_SCORE_BOARD` concurrent in-flight pipelines/frontiers inside that
  program. A second program shape is installed only after quiesce/drain between subtests to prove no
  stale per-program state leaks. Assertions: frontier isolation, per-frontier budget accounting, and
  clean program-version lineage.

**Tier 2 — cross-device, no re-batch (AFD-style; `movement_e2e_test`).** Whole-matrix handoff:
dev0 tag stage → full block to dev1 tag stage → **return to dev0 terminal** (the zig-zag layout,
deliberately: Step-2 §5.5 shows zig-zag is where Mode P must earn its keep; forward-only makes P
trivially free). `RouteByRule` with a constant rule ("all rows → dev1"), k=1, no regroup — Tier 2
exercises **only** boundary machinery: transport, one-destination pre-claim (BulkByDevice degenerate
case), sender-local flip, recv-ring budget mirror, zero remote atomics. Trace ring records
**boundary-leave / boundary-arrive / remote-terminal events carrying `seq_id`** — the cross-device
frontier tracing and the Mode-L traveling label made concrete. Oracle: identity + landing table +
`out = f + Σ path-tags`, exact.

**Tier 3 — cross-device with re-batch.** Full slice: `RouteByRule` (`seq_id % N_DEVICES`, fan-out
k=2) → remote recv blocks → `RegroupLocal` → `DeviceTag` → return → `SumCombineBySeq`. The
**ReadyEmitSelector** lands at the re-gather boundary: a row advances the moment its k copies have
arrived, ahead of slower in-sequence peers; `SlowIdentity` planted on one device makes the skew
real (trace assert: fast-row emit events precede the slow device's arrivals); rows re-sync at the
terminal per-sequence gather, where the identity oracle enforces reassembly. This deliberately separates
two gates: **row/token-level early movement is allowed inside the re-batch window**, but **sequence-level
terminal/attention-boundary release waits for every row/token in the sequence**. Tests must prove both:
fast rows can move ahead, and no final sequence output is published until its in-sequence peers arrive.
Two phases:
**(a)** static fan-out, every device used, fixed expected counts (dodges M3 dynamic
`stage_jobs_expected`); **(b)** a **zero-row destination** — must be an explicit null/unused output
ref, never `expected == finished == 0` cleanup (the design's forbidden case).
The mandatory ragged corpus contains at least three simultaneously admitted batches:
`SeqSpec{101, 1}`, `SeqSpec{202, tile-1}`, `SeqSpec{303, 3*tile+1}` plus a shuffled follow-up batch.
`DelayConfig` pins one row of seq 303 and one row of seq 202 to the slow branch, while seq 101 stays
fast. Assertions: seq 101 may terminal-publish first; fast rows from seq 303 may advance inside the
window; seq 303's final sequence output waits for its slow row; and the mixed recombine block never
fires as a whole block just because one sequence is complete.
Oracle: `out[row] = k·f(req,row,col) + Σ device_tags(row)`; landing table; budget restoration;
zero-remote-atomics trace assert.

### 2.5 Deferred-debt closure (assigned to Tier 1)

- **Mode-T highest-`pc` drain-priority ORDER** assert (Step-2 debt) — `SlowIdentity` supplies the
  multi-frontier pressure; trace-based.
- **Concurrent-batch scratch collision** (Step-3 debt).
- If the slab budget still serializes, add a test-config knob (larger `N_WORK_SLABS`) rather than
  re-deferring to 5b.

### 2.6 Mode coverage × multi-pipeline/multi-frontier matrix

All ordering asserts read the issue/admission trace, never wall-clock.

| Assert | Mode | Tier | Notes |
|---|---|---|---|
| Highest-`pc` drain-order under READY churn | T | 1 | `SlowIdentity` churn; closes Step-2 debt |
| Auto-adaptive fill (A stalled at boundary, B's jobs fill) | T | 2–3 | qualitative → assertable via trace |
| Traced single-batch follow; no foreign admission until terminal | L | 1 | Step-2 machinery under real ABI ops |
| Cross-device L: traveling `seq_id` + remote-terminal signal gates next admission | L | 2 | pull-forward #2 |
| Mode-P detector: next batch admitted after leaving-boundary event, before outgoing batch's return | P | 2 (zig-zag) + 3 | detector fires on leaving-boundary flag; pull-forward #1 |
| Multi-frontier soak: `K_max` inflight, budgets restored after drain | T | 1 + 3 | |
| Pipeline concurrency: many scoreboards/frontiers in one active program; second program only after quiesce | T/L | 1 | T1.4; respects Step-2 mono-program rule |

### 2.7 Transport probe + fallback

Movement step zero: log the `cudaDeviceCanAccessPeer` matrix for the node. Two branches behind the
**same transport port**; the coordination contracts (pre-claim, sender-local flip, budget mirror) —
which are what this step exists to prove — are identical in both:

- **P2P present:** inline branch — `emit_row` = address-compute + `st.global` to peer + `valid[]`
  byte (a peer address is just an address).
- **P2P absent (plausible on L20):** **staged-DMA branch inside the port** — payload via
  `cudaMemcpyPeerAsync` issued by the DeviceAgent host thread; sender-local flip deferred until the
  copy-completion event. Deliberately *not* a `JobHandlerMode::HOST` pull-forward (D3.7 stays
  reserved); this is transport-internal staging. The inline branch stays code-complete and verifies
  later on P2P-capable hardware.

### 2.8 Build order and gating

Tier 1 → Tier 2 → Tier 3, each GPU-verified on the current node before the next starts. The whole
step is blocked on Step 4 closing (TileCtx emit helpers, `MoveRow`, `workerop_test` green).
Structure: **two binaries sharing one harness header and one SDK-pure SOP TU** — `wheel_e2e_test`
(Tier 1, single GPU, no P2P dependency) and `movement_e2e_test` (Tiers 2–3, multi-GPU, probe first).

### 2.9 Fault-injection + frozen-contract invariant asserts

§2.4–§2.6 prove the frozen contracts on the *happy path*. Six invariant classes and four cheap
negative-trace asserts only fire under *faulty or adversarial* conditions; each is a TAPID-core bug
class this step exists to retire, not a 5b concern. All are trace-based, never wall-clock. Each names
the frozen contract, the wrong-behavior it distinguishes, the scenario, and the tier it lives in.

**Six fault / invariant scenarios:**

1. **Error-path reserved-set walk (Step-2 §5.6.7).** Inject a mid-pipeline fault: a `SlowIdentity`
   variant that sets `b_exit` on a chosen tile, fault site configurable via `RuntimeConfig`. Assert
   the error path **walks the reserved-set array and releases every held slab** — not just source+sink
   (the legacy path). Failure mode: `B_INUSE`-forever → pool starvation after a few faults. Lives in
   T1.3 (single-device, no cross-device confound). This is the canonical "TAPID-core bug, not kernel
   bug" test: tile math is irrelevant; only the release walk is under test.

2. **Land ≠ Run (Step-2 §5.8.2).** Construct the cross-device arrival that would re-enter
   hold-and-wait if the guard were absent: a landed combine/reception block arrives on dev1 while
   dev1's `free < reserve_peak` locally. Assert the landed block **waits as a `B_READY` frontier
   holding zero work-pool slabs** — it does not grab sinks mid-flight; local pipelines drain, `free`
   rises, then it reserves and runs. Trace assert: between `boundary-arrive` and the consumer SOP's
   first issue, the work-pool `free` counter dips (reservation) but never goes negative, and the
   landed block owns zero slabs during the wait. Lives in Tier 3 (the re-batch path forces the §5.7.1
   gate on a landed source). This is the cross-device back-door into the §5.6.2 deadlock — the guard
   that makes the whole reservation model deadlock-free.

3. **Meta-pool keys on the *current* step, not the successor (Step-2 §5.6.10 Finding-2 fix).** A
   2-step program: step 0 non-terminal (`IdentityTag`, `TERMINAL=0`), step 1 `TERMINAL_META`. Assert
   step 0's sink lands in `work_pool` (re-fetched by JobIssuer for step 1), **not** in `term_out`.
   Wrong-behavior: keying on `program[pc_out].flags` mis-routes the pre-terminal intermediate into the
   terminal pool, which the frontier scan never covers → step 1 never runs → deadlock or dropped
   output. Cheap, single-device, no cross-device confound; lives in T1.1.

4. **`OutputPcPolicy::RecirculateCurrent` partial-source rollback (Step-2 §5.9.2 step 6; the
   asymmetric window-close).** Tier 3 phase (c): a Reduction-SOP window closes with **some rows of a
   source unconsumed** (construct by routing k-1 of a seq's rows to a fast device and 1 to a
   `SlowIdentity` device, then closing the window on timeout). Assert the **partial source rolls back
   to `B_READY` at the same `pc`** (recirculate) while the **partial sink stays a retained sink**
   (carried into the next window, NOT rolled back to a source — collapsing the two loses tokens). The
   identity oracle enforces lossless reassembly across windows. This is the Reduction-vs-regular
   discriminant; phase (a)/(b) only exercise the all-branches-arrived and zero-row cases.

5. **`slot_epoch` stale guard on zig-zag return (Step-2 §3; Step-1).** Tier 2 is zig-zag by design
   (§2.4 Tier 2) — the natural place. Construct a late return: dev1's `DeviceTag` completes *after*
   dev0's home slot has been recycled (admit a second batch that reuses the slot). Assert the late
   contribution **does not write into the recycled slot** (stale-guard reject) and the combine
   accounts it correctly against the original `DestRoute` epoch. Failure mode: silent data
   corruption of batch B by batch A's late return — the canonical cross-device return hazard.

6. **Program-swap quiesce with a cross-device handoff in flight (Step-2 §6.6).** Start a Tier-2/3
   handoff, mid-flight issue `SetProgram(new)`. Assert the swap **waits for the in-flight handoff to
   drain** before installing: no row reaches a peer whose `program[pc]` interpretation differs from
   the sender's. Failure mode: a row stamped with `pc` under the old program is reinterpreted under
   the new `steps[pc]` on the peer → wrong `node_kind`/`layer_idx`/`next_pc` → silent misroute. The
   harness already switches programs between subtests (§2.8), so the second program exists; this test
   makes the *quiesce* itself the subject. Lives in Tier 2 (simplest cross-device handoff).

**Four cheap negative-trace / admission asserts** (appended to the tier that naturally hosts them):

- **`contrib_count` lossless (Step-2 §5.9.2) — negative trace.** No combine sink ever transits
  `B_DROPPED`; the drop-handshake is illegal at combine. Assert the *absence* of `B_DROPPED` events
  on combine sinks across the Tier-3 soak.
- **Per-sequence vs per-`DataBlock` fire discriminant (Step-3 D3.6).** Construct a **mixed-sequence
  recombine block**: seq A's fast rows + seq B's slow rows in the *same* `B_FILLING` sink. Assert the
  `ReadyEmitSelector` fires **per-sequence** (A advances, B waits) — NOT per-block (which would run
  the next node on incomplete sequences). The wrong-behavior is exactly the §5.4 / D3.6 hazard the
  substrate was designed to avoid; Tier 3 phase (a)'s homogeneous arrival does not exercise it.
- **`N_SCORE_BOARD` admission ceiling (Step-2 §5.6.9).** Admit `N_SCORE_BOARD+1` batches; assert the
  +1th waits at the admission gate, and that completing one batch admits exactly one pending. Lives
  in T1.3.
- **Mid-pipeline steal guard (Step-2 §5.6.7 "steal fix").** Concurrent batches; assert a mid-pipeline
  slab is `B_INUSE` (unclaimable by another batch) until terminal/drop — the condition the §5.6.2
  deadlock model requires. Distinct from #1 (error-path release) and #2 (land-≠-run): this is the
  *happy-path* in-place recycle that must stay batch-private. Lives in T1.4 (pipeline-concurrency,
  the natural place for cross-batch contention).

> **Coverage note.** §2.9 closes every "only fires under fault/adversarial" gap in the Step-2/3
> frozen contracts that the happy-path tiers leave open. None of these is a 5b concern; all are
> TAPID-core correctness. A failure here is the freeze gate doing its job early (§1 discipline).

## 3. Resolved questions (were open in the 2026-07-04 placeholder)

- **Binary split:** split (§2.8) — Tier 1 must never block on multi-GPU/P2P concerns.
- **Recv-ring budget mirror:** inlined in this step's movement infrastructure; CoordOp (Step 5)
  stays entirely out of scope.
- **SBW per-ScoreBoard-thread check:** measure-first under Tier-1 load (§2.3), then decide.
