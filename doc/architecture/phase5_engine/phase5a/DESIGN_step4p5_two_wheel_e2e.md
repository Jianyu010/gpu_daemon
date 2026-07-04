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
2. **Feeder** — drives `HostScheduler::SubmitToken` (later the Step-6 `feed`/`gather`) per sequence
   with pluggable interleave schedules: in-order, round-robin across requests, fixed-seed shuffle.
   The "data in" half 5b reuses.
3. **Fetcher + sequence-identity oracle** — out-of-order `FetchResult`; asserts input/output pairing
   by **two independent witnesses**: the `TokenId (seq_id, pos)` sidecar at the terminal block, and
   the payload identity itself. Misroute, loss, duplication, reorder, and combine errors each produce
   a *distinguishable* signature. (Replaces the uniform-`TEST_INPUT_VALUE` oracles of Steps 2–4,
   which are blind to permutation.)
4. **Comparators** — `ExpectExact` (this step's ops) and `ExpectClose(tol)` (the 5b hook for
   real-kernel precision comparison, same shape as `expert_ffn` vs `ffn_reference.py`).
5. **Trace + budget asserts** — host-side `IssueTraceRing` decoder with predicate helpers
   (`AssertIssueOrder`, `AssertBoundaryEvent`, `AssertNoRemoteAtomics`) and post-drain budget checks
   (work-pool `free == N_WORK_SLABS`, scratch restored, recv-ring mirror restored). Ordering asserts
   are **trace-based, never wall-clock** (Step-2 rule).

### 2.3 TAPID-stress SOPs + SlowIdentity

- One **single-stage** SOP.
- One **multi-stage** SOP with one **RowStripe** (row-dependent) stage and one **FullBarrier**
  (full-matrix-dependent) stage — stress-tests SBW's WaitList unblocking under real dependency mixes.
- **`SlowIdentity`** WorkerOP: calibrated-spin identity body (configurable µs). Creates READY-frontier
  churn for the Mode-T drain-order assert (§2.6) and per-device completion skew for Tier-3
  heterogeneous-completion tests.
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
- **T1.4 Multi-pipeline** — two distinct programs registered simultaneously, concurrent batches on
  each; frontier isolation and per-program budget accounting.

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
terminal per-sequence gather, where the identity oracle enforces reassembly. Two phases:
**(a)** static fan-out, every device used, fixed expected counts (dodges M3 dynamic
`stage_jobs_expected`); **(b)** a **zero-row destination** — must be an explicit null/unused output
ref, never `expected == finished == 0` cleanup (the design's forbidden case).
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
| Multi-pipeline: two programs concurrent; frontier isolation + per-program accounting | T/L | 1 | T1.4 |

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

## 3. Resolved questions (were open in the 2026-07-04 placeholder)

- **Binary split:** split (§2.8) — Tier 1 must never block on multi-GPU/P2P concerns.
- **Recv-ring budget mirror:** inlined in this step's movement infrastructure; CoordOp (Step 5)
  stays entirely out of scope.
- **SBW per-ScoreBoard-thread check:** measure-first under Tier-1 load (§2.3), then decide.
