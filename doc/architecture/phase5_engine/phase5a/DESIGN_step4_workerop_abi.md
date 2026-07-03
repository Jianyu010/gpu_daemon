# Phase 5a · Step 4 — WorkerOp ABI

**Depends on:** Steps 1 (DataBlock), 3 (SOP references ops). **Status:** not started.
**Implementation notes:** [IMPLEMENT_step4_workerop_abi.md](IMPLEMENT_step4_workerop_abi.md).
**Progress:** [PROGRESS_step4_workerop_abi.md](PROGRESS_step4_workerop_abi.md).
**First client:** the **fused 2-stage** `ExpertFFN` — two scoreboard stages `GateUpSwiGLU` (X→H) and
`Down` (H→Y) with a `RowStripe` dep; the SwiGLU fan-in is fused *inside* stage-0's body (not a
collapse to one stage). Already implemented as tile cores (`src/kernels/expert_ffn.cu`, verified vs
numpy golden, max err 1.7e-16).

## 1. Scope

Draw the **kernel-author boundary** as **two contracts** (D1/D2), not one:

1. **Compute body** (the WorkerOp ABI) — a *pure* `body(TileCtx) -> done` + a declared **descriptor**
   the scheduler reads. The body knows nothing about *where* inputs come from or *where* the result
   lands; it reads `TileCtx` and produces a tile. **Intra-op kernel fusion + L1 ping-pong live inside
   the body** (e.g. the dual `accg/accu` accumulation in `GateUpSwiGLUTile`) — invisible to the
   scheduler.
2. **Wrapper I/O** (PersistentCore, *around* the body) — **mechanical output execution only**
   (input/weight/output-target resolution moved UP to the Step-3 `JobDecoder`, decided 2026-06-25 — see
   [DESIGN_step3](DESIGN_step3_sop.md) §5). `JobDecoder` stamps the resolved input/weight pointers and the
   output target descriptor/ref into the `Job`; the wrapper reads those pre-stamped fields, builds
   `TileCtx`, and invokes the selected writer/transport. It does **not** choose destinations, consult routing
   tables, claim remote blocks, or run the old input map lookup (`FindExpertById`,
   [workers.cu:141](../../../../src/workers.cu) — that moves into `JobDecoder`). **Output-writing moves out of
   the compute func into the wrapper** (today `MatrixSum` writes `job->output` itself,
   [matrix_sum.cu:29](../../../../src/kernels/matrix_sum.cu) — that comes out). Output is selected by a job
   `out_mode` label: **`WriteLocal`** (local target) / **`WriteRemote`** (use a pre-stamped remote target;
   Step-5 channel + 5b dispatch work supplies the transport branch). **The split (decided 2026-06-25):** `JobDecoder` (Step 3) decodes
   **every knowable pointer/ref** — inputs, weights, and the output target (local sink, peer reception block,
   or other SOP-declared destination). The wrapper **decodes no addresses**; it performs only the intrinsically
   execute-time residuals — `LocalScatter`'s per-row slot (atomic `count`) and the transport-primitive
   invocation (P2P/RDMA/UB, §9 tiering). Worker = mechanical.

This removes the scheduler's hardcoded square-dim and one-weight-per-expert assumptions and makes
adding a kernel "author a `.cu` body against the ABI + pick I/O modes," not "edit the scheduler."
The body and the SOP are registered as a **pair** (Step 3). Tier 1 (this step) keeps the dispatch
`switch` behind the ABI; Tier 2 (later, optional) replaces it with a device function-pointer registry.

### In scope
- `TileCtx` — opaque accessor: input(s), output, weight(s), tile bounds, runtime `K/N`, params,
  thread layout. Bodies include only `worker_op.cuh`, never scheduler headers.
- `KernelDescriptor` — `n_inputs, n_weights, produces_dep, dim_rule(params, M, K_in) → (rows, cols, inner_K)`.
- Scheduler reads the descriptor for per-stage dims (kills hardcoded `EXPERT_DIM_0`/`EXPERT_DIM_1`,
  e.g. [gemm.cu:23](../../../../src/kernels/gemm.cu) `K=EXPERT_DIM_0; N=EXPERT_DIM_1`, and the square
  scoreboard col arrays) and weight count.
- **I/O split:** input/weight resolution and output-target selection **move to the Step-3 `JobDecoder`**
  (decided 2026-06-25, DESIGN_step3 §5). The old worker-side `resolve_in`/`FindExpertById` method is removed.
  Step 4 keeps only the mechanical **output writer port** — the `out_mode` labels `WriteLocal`/`WriteRemote`
  and wrapper calls around the body. `WriteRemote`'s transport implementation is Step-5 channel work (static P2P branch)
  / 5b dispatch clients; Step 4 defines the mode label + writer interface and routes
  `WriteLocal` through it.
- Port `GateUpSwiGLU` + `Down` to the ABI as the first client; per-stage weight selection
  (`Wg‖Wu` for stage 0, `Wd` for stage 1) via `n_weights` + offset rule (B2/B4 from
  [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md)).
- Tier-1 dispatch: `switch` mapping `FuncType → body(TileCtx)`, but everything op-specific behind
  the ctx/descriptor.

### Out of scope
- Tier-2 device fn-ptr registry (note it; RDC already on so it's feasible later).
- Remote transport activation and peer address maps (Step-5 PeerWrite/channel revision — `TileCtx.out()` may point at peer HBM once the
  pre-stamped target is materialized by the wrapper).
- Non-FFN ops (RMSNorm/Router/Attention) — 5b authors them against this ABI.

> **Abstraction note (settled here).** `out_mode = WriteRemote` is the **remote-dst contract**:
> this step owns the mode label + writer interface; Step-5 channel + 5b dispatch work supplies transport implementations,
> dst-table/grouping mechanics, and dynamic dispatch clients. The writer is a small transport port:
> materialize a **JobDecoder-stamped** `{device_id, block_ref, offset, length, locality}` target into a
> device-visible output pointer plus publish metadata, then let the body write through `ctx.out()`. The
> **reservation strategy** (for example MoE's current "one reception block per used destination device") is
> SOP/JobIssuer/JobDecoder territory because it affects claims, credits, and scoreboards. It is not a
> WorkerOp rule, and it is never "one block for every device" by default. The **`device_id → transport`**
> decision stays inside the wrapper, never in the body — local-node P2P is the 5a implementation branch,
> and future inter-node RDMA/UB/network transport is an additional branch behind the same port. Empty
> fan-out destinations are explicit null/unused refs; they are not represented by zero-job scoreboards.

## 2. Model

```cpp
struct TileCtx {
    const float* in(int i);       // input tile i  (i < n_inputs)
    float*       out();           // output tile
    const float* weight(int i);   // weight matrix i (i < n_weights) — Wg/Wu/Wd by index
    uint32_t row_beg, row_end, col_beg, col_end;
    uint32_t K, N;                // runtime dims (no compile-time EXPERT_DIM)
    KernelParams p;               // the union already in StageDirective
    ThreadLayout t;
};

struct KernelDescriptor {
    uint8_t n_inputs, n_weights;
    StageDependency produces_dep;                 // e.g. GateUp → RowStripe-consumable rows
    void (*dim_rule)(const KernelParams&, uint32_t M, uint32_t K_in,
                     uint32_t* out_rows, uint32_t* out_cols, uint32_t* inner_K);
};

// body signature
__device__ bool WorkerBody(TileCtx& ctx);   // returns done (mirrors today's MatrixSum bool)

// registration (Tier 1: populates switch + descriptor table)
// macro is REGISTER_WORKER_OP (Step 6 vocabulary)
REGISTER_WORKER_OP(GateUpSwiGLU, GateUpSwiGLUBody, GATEUP_DESC);
REGISTER_WORKER_OP(Down,         DownBody,         DOWN_DESC);
```

`dim_rule` is the highest-value piece: it lets `JobIssuer`/`InitScoreboard` build the per-stage grid
generically (B3/B4 dissolve). `n_weights` dissolves B2 (one→three matrices).

The existing tile cores `GateUpSwiGLUTile`/`DownTile` become the bodies' inner compute (they already
take runtime `K, N` and explicit pointers — the ctx just supplies them).

**`ThreadLayout` already exists (reviewer note — not a new type).** Defined at
[auxiliary.cuh:6](../../../../include/auxiliary.cuh), produced by `LinearThreadLayout()`
([auxiliary.cu:80](../../../../src/auxiliary.cu)); the existing tile cores already take
`const ThreadLayout&`. `TileCtx.t` reuses it as-is.

**`KernelParams` survives (reviewer gap).** The existing union ([buffer_types.cuh:64](../../../../include/buffer_types.cuh):
`gemm/norm/act/comm`) is **retained** and carried in `TileCtx.p`. `dim_rule` *consumes* it (reads the
batch `M`, expert dims, `epsilon`, etc.) — no field is removed in 5a; ops that don't need a field
ignore it. The runtime `K/N` that `dim_rule` *outputs* are derived, not stored in the union. So
`KernelParams` is an input to the ABI, not deprecated by it.

## 3. Scheduler reads the descriptor

```
InitScoreboard(sb, sop):
  for each stage s with op O_s:
     desc = DescriptorFor(O_s)
     desc.dim_rule(params_s, M, K_in) → (rows_s, cols_s, inner_K_s)   // no hardcoded dims
     size stage_tile_rows/cols + col-finished arrays from (rows_s, cols_s)
worker (PersistentCore = the wrapper):
  ctx  = BuildTileCtx(job, sb)        // materialize stamped targets; in/weight ptrs PRE-RESOLVED by JobDecoder (Step 3)
  done = WorkerBody[op](ctx)          // Tier-1 switch → compute or movement body over pre-stamped targets
```

For single-destination compute modes, the body writes to `ctx.out()` — it never names a destination, so
it is reusable across local and remote targets (the D2 split). For multi-destination movement/regroup
modes, the wrapper exposes an output target set stamped by JobDecoder rather than pretending one pointer
can describe every row destination. **Where output lands is dictated by the JobDecoder-stamped target and
materialized by the wrapper in `BuildTileCtx`:**

| `out_mode` | `ctx.out()` points at | extra store? |
|---|---|---|
| `WriteLocal` | local sink block | none — body's write is final |
| `WriteRemote` | pre-stamped destination block materialized through the transport port (Step-5 channel P2P; future inter-node branch behind same port) — incl. a claimed **reception** block for dispatch (bulk-send/local-regroup dispatch) | none — body writes destination memory directly (the round-trip saving) |
| `LocalScatter` (local-regroup / re-batch) | output target set: reserved local sink blocks plus row-placement descriptors | no generic scratch copy — the movement/regroup op writes rows directly into reserved sink rows (ready/retry cohorts before attention, or per-expert local slabs before MoE); local row placement may use `atomicAdd(sink.count)` or precomputed offsets, but dst is local-HBM |

**Core vs SDK (layering).** `WriteLocal`/`WriteRemote` are **TAPID core** out-writers — transport
(intra+inter-node) is irreducible, no SDK composition can synthesize it. `LocalScatter` is **not a core
writer**: it is an **SDK exemplar WorkerOp** (declared by `SOP.fanout`, Step 3) that loops rows and calls
the core **`MoveRow`** carry primitive (Step 1 §"Permutation") + `WriteLocal`. The reusable scatter
*mechanism* may itself be a tier-2 SDK helper (`LocalScatter(src, dst, selector)`) into which the *policy*
WorkerOp (`RegroupByExpert`, …) injects a selector — all in SDK land, calling core, never folded into the
core writer set. (Common ≠ core: membership is by irreducibility, not call frequency.)

**bulk-send/local-regroup dispatch (5b, locked):** dispatch send = `WriteRemote` of each used
dest-device chunk into a claimed **reception** block (bulk, contiguous — no per-token remote atomic);
the per-row regroup is `LocalScatter` on the **receiver**, into reserved local `ExpertGrouped` slabs.
Workers write with pointer+offset only. JobIssuer claims the used destination blocks; SBW publishes the
used blocks with the normal ready flip after all jobs targeting each block complete. A destination with
zero rows is an explicit null/unused output ref and must not rely on `expected == finished == 0` cleanup.
That per-used-destination reception block is the **current MoE `BulkByDevice` strategy**, not a universal
WorkerOp rule: another SOP may declare a finer reservation strategy (multiple blocks per destination,
bucketed/windowed blocks, host-staged destinations, etc.), but JobIssuer/JobDecoder still own the
reservation and stamped refs.
So static local/remote writes incur **no extra copy** (the body's store lands directly). Local regroup is
a direct local movement op, not "compute writes scratch, wrapper later scatters." In the attention
re-batch case, one READY source may reserve two fresh sink cohorts (finishable within the time window vs
retry/not-yet-finishable), restore sequence order while distributing rows, and keep accumulating later
blocks with the same `pc`. In the MoE regroup case, sinks are the per-expert local slabs on this device.
Scratch remains an SOP-claimed temporary workspace for multi-stage compute; it is not the official output
path for local regroup. The planner "write-local then re-read then write-remote" round-trip is avoided
(D4).

**`BuildTileCtx` placement (reviewer gap; refined 2026-06-25).** It runs **in the worker**, immediately
before the body call — replacing today's direct `job.input`/`job.output` reads in the worker dispatch path
(`src/workers.cu`). **Input/weight pointer resolution and output-target selection have moved UP to the
Step-3 `JobDecoder`** (which stamps them into the Job; see [DESIGN_step3](DESIGN_step3_sop.md) §5), so
`BuildTileCtx` now **reads the pre-resolved input/weight pointers AND the pre-stamped output target(s) from the
Job** and performs only the execute-time residuals: single-destination materialization, local row-slot
assignment for regroup, or the transport-primitive invocation, plus tile bounds and runtime `K/N` (from the stage's `dim_rule`). It
**decodes no addresses and does not claim or choose destinations**. The input/weight *counts* still come from
the op's `KernelDescriptor` (`n_inputs`/`n_weights`). JobIssuer does **not** build the ctx; it sizes the
scoreboard, claims/reserves the SOP-declared block set, and its `JobDecoder` hook stamps every resolved
pointer/ref.

**Wrapper = resolve + publish, never payload movement (clarified 2026-07-03).** The wrapper is **not a
temporal phase that executes stores after the body returns** — it is the **core-owned half of the TileCtx
ABI**, running on the *same threads, same CTA* as the body. The durable statement:

- **Wrapper owns resolution and publication:** pre-body, `BuildTileCtx` decodes the Job's pre-stamped refs
  into raw pointers; post-body, completion accounting (per-stage counter bump; the system-scope fence +
  `B_READY` flip remain SBW's, never the worker's).
- **Body owns ALL payload movement**, through pointers/helpers it was handed and cannot decode. This was
  always true: under NVLink P2P a peer-mapped address is just an address, so `WriteLocal` vs `WriteRemote`
  for `SingleSink` differs only in *which pointer `ctx.out()` resolves to* — the body's store instructions
  are byte-identical and the body cannot tell local from remote.
- **Row-scatter fanouts** (`BulkByDevice`/`LocalScatter`) move *resolution timing*, not execution: the
  per-row destination is data-dependent at write (§5 residual (a)), so a **core-inline emission helper is
  invoked in-body** — the typed front door to the core primitives. Named TileCtx emission/sidecar ABI
  (this is the one compute→movement contract a kernel author touches; dogfooded via Step 6 §2.3):
  `ctx.out()` (pre-resolved single sink), `ctx.emit_row(dst_ref, row, DestRoute)` (static-offset write via
  the transport port + `valid[offset] = 1` + sidecar carry), `ctx.out_ref_for_device(dev)` (select among
  the ≤`N_DEVICES` pre-stamped refs), `ctx.set_route(row, DestRoute)` / `ctx.route(in_idx, row)` (write /
  read routing sidecars for split-decomposition producers/consumers). Under P2P, `emit_row` inlines to
  address-compute + `st.global` + a `valid[]` byte — zero abstraction cost.
- **Why SMEM cannot be a body→wrapper handoff medium:** there is nobody on the other side — the wrapper is
  the same threads, so staging a tile in SMEM for "the wrapper to write out afterwards" is the same threads
  copying SMEM→HBM with an extra roundtrip and sync, and SMEM dies at CTA scope so no *other* agent can
  read it. Handoff to a genuinely different executor requires HBM, and the design already has exactly those
  escape hatches: (1) **message-fabric transports** (inter-node RDMA, later): `ctx.out()` resolves to a
  local **send-staging block**, and the post-body wrapper half becomes a real send-post (descriptor to the
  proxy) — body unchanged; the locality tag decides load/store-fabric (final peer address, zero-copy) vs
  message-fabric (staging + post). (2) **`JobHandlerMode::HOST`** (Step 3 D3.7): bulk scheduled moves go to
  the host DMA executor — correctly a separate pipeline node, not a wrapper phase. Kernels remain free to
  use SMEM *internally* (epilogue staging for coalescing); the final stores still target `ctx.out()`.

**Per-stage *expected* counts (mark, deferred).** Step 4 sizes the per-stage *extent* from `dim_rule`,
but the **`stage_jobs_expected[s]` value** for data-dependent stages (Gather/Dispatch) comes from
`BatchContext` at issue, not `dim_rule` — see [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8 M3 (and
M1–M5 for the stage-tracking / tile-unblock policy this `InitScoreboard` feeds).

The scoreboard arrays (`stage_col_finished[...][EXPERT_DIM_1/COL_DIM_PER_BLOCK]`,
[buffer_types.cuh:386](../../../../include/buffer_types.cuh)) stay **upper-bound-sized**; Step 4
computes the *used extent* per stage from `dim_rule` (it does **not** shrink the arrays — see Step 1
§8). So Steps 1–3 keep the compile-time arrays and only Step 4 changes the init extent.

File-level edits, test commands, and implementation-only error behavior live in
[IMPLEMENT_step4_workerop_abi.md](IMPLEMENT_step4_workerop_abi.md).

## 4. Resolved notes / deferred optimization

- **D4.1 — Tier-2 timing.** "Tier 2" means the optional device function-pointer registry that would
  replace the initial Tier-1 `switch` once enough WorkerOPs exist to justify measuring indirect-call
  overhead. It is a performance/maintainability timing question, not a substrate correctness issue.
- **D4.2 — weight offset rule home.** Not a substrate question. WorkerOP descriptors expose
  `n_weights`/shape expectations; the SOP/JobDecoder family binds concrete `WeightRef`s and pointer
  offsets appropriate to the realization (plain SOP vs FlashAttention SOP, FFN variants, etc.).
- **D4.3 — `TileCtx` cost.** "Cost" means the micro-cost of accessors/indirection versus a plain inlined
  struct of pre-resolved pointers and target descriptors. Use the plain struct contract first; measure
  only after real non-FFN WorkerOPs exist.
- **D4.4 — output targets / scatter.** There is no generic scratch+scatter path. Single-destination
  compute bodies use `ctx.out()` as the final output pointer. Multi-destination re-batch/regroup ops use
  explicit target descriptors from the Job (`ctx.out(i,row)` or equivalent), writing directly into
  reserved local sink rows. Remote vs local is a transport/protocol branch behind the writer; intra-node
  remote is effectively a device-visible pointer, inter-node is a later transport branch.
