# Phase 5a · Step 4.5 — Two-Wheel E2E Harness + 5b Gate-Zero Movement Slice

**Depends on:** Step 4 (WorkerOp ABI) complete; Steps 1–3 substrate. Independent of Step 5 (CoordOp).
**Status:** placeholder — intentions and scope recorded 2026-07-04; full detail lands after Step 4 closes.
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
  budget accounting — that 5b reuses as-is with real kernels swapped in.
- **IS NOT** a replacement for 5b. Real router/attention/FFN kernels, dynamic expected counts
  (Step-3 M3), EPLB, RDMA/message-fabric transports, and the full Reduction SOP remain 5b.
- **Discipline:** this step implements **frozen contracts only** (Step-2 boundary budget,
  BulkByDevice reservation strategy, the Step-4 TileCtx emit ABI). The backward-patch rule applies:
  a contract failing under this harness is the freeze gate doing its job early, not license to
  redesign ad hoc.

## 2. Deliverables (scope sketch — detail after Step 4)

### 2.1 SDK-pure vocabulary (nothing hardcoded)

Super-simple, fully predictable Pipeline + SOPs + WorkerOPs authored **only** through the public
`tapid/*.cuh` SDK surface (`PipelineBuilder`, `REGISTER_SOP`, `REGISTER_WORKER_OP`) — the same
authoring model as [examples/qwen_moe_sdk_mock.cu](../../../../examples/qwen_moe_sdk_mock.cu). The
Gate-A source contract extends to these TUs: no scheduler headers, no test-harness privileges, no
hardcoded dims.

### 2.2 E2E harness for the two wheels (reusable in 5b)

- Feeds **batches of multiple sequences of different sizes** through public `SubmitToken`/`FetchResult`
  (later the Step-6 `feed`/`gather`).
- **Sequence-identity oracle:** per-row-unique payloads `f(req, row, col)`; `TokenId (seq_id, pos)`
  sidecars asserted at the terminal block against payload identity — two independent witnesses of
  ordering. Distinguishably catches misroute, loss, duplication, reorder, and combine errors.
  (Replaces the uniform-`TEST_INPUT_VALUE` oracles of Steps 2–4, which are blind to permutation.)
- Interleaved requests with distinct payloads; out-of-order fetch; back-to-back soak with budget
  restoration asserts (work-pool free returns to `N_WORK_SLABS`, no scratch leak).

### 2.3 TAPID-stress SOPs

- One **single-stage** SOP.
- One **multi-stage** SOP with one **RowStripe** (row-dependent) stage and one **FullBarrier**
  (full-matrix-dependent) stage — stress-tests SBW's WaitList unblocking under real dependency mixes.
- **SBW parallel-check candidate:** have SBW check each ScoreBoard by thread rather than thread-0
  iterating over all of them. Perf investigation — measure the thread-0 loop under this harness's
  load first, then decide.

### 2.4 5b gate-zero movement slice — cross-device dispatch → regroup → combine with trivial ops

Minimal WorkerOP set (all payload movement / tagging, no math):

1. **`RouteByRule`** (dispatch sender) — deterministic route (`seq_id % N_DEVICES`, fan-out k=2);
   `ctx.set_route` + `ctx.emit_row` through `WriteRemote` into pre-claimed per-device reception
   blocks. Deterministic routing ⇒ host can compute the exact expected landing table.
2. **`RegroupLocal`** (receiver) — reads `valid[]`/`DestRoute` sidecars off the reception block,
   `MoveRow`s into grouped local slabs. This is the `LocalScatter` SDK exemplar.
3. **`DeviceTag`** (stand-in "expert compute") — adds `1000 * device_id` per element, making *which
   device processed a row* visible in the value: a misrouted row produces a wrong tag, never a
   silently-correct answer.
4. **`SumCombineBySeq`** — reduces the k copies keyed by `seq_id`, restores sequence order at the
   terminal.

Thin infrastructure pulled forward (all design-frozen already):

- `WriteRemote` **P2P branch** of the transport port (under NVLink/P2P, `emit_row` inlines to
  address-compute + `st.global` + `valid[]` byte — a peer address is just an address);
- JobIssuer **pre-claims `recv_blocks[]`** — one reception block per *used* destination device
  (the locked BulkByDevice strategy);
- **sender-local SBW flip** publication, **zero remote atomics**;
- **recv-ring-depth budget** with sender-local mirror (Step-2 boundary-budget freeze).

Oracle: `out[row] = k · f(req, row, col) + Σ device_tags(row)` — one check catching every boundary
failure mode, each distinguishable. Plus budget-restoration and zero-remote-atomics asserts (trace).

Two phases: **(a)** static fan-out, every device used, fixed expected counts (dodges M3 dynamic
`stage_jobs_expected` initially); **(b)** a **zero-row destination** — must be an explicit
null/unused output ref, never `expected == finished == 0` cleanup (the design's forbidden case).

### 2.5 Deferred-debt closure opportunities

Real multi-device block-set sizes likely create the multi-frontier pressure that finally closes:
- **Mode-T highest-`pc` drain-priority ORDER** assert (Step-2 debt, owed to M2 pressure);
- **concurrent-batch scratch collision** (Step-3 debt);
- if the slab budget still serializes, add a test-config knob (larger `N_WORK_SLABS`) rather than
  re-deferring to 5b.

## 3. Open questions (fill after Step 4)

- Exact SOP shapes/dims for the stress programs; whether the movement slice shares one binary with
  the two-wheel harness or splits.
- How much of the recv-ring budget mirror is Step-5-adjacent vs. inlined here (keep CoordOp itself
  out of scope).
- SBW per-ScoreBoard-thread check: measure-first threshold and where the change lives.
