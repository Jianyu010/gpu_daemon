# Phase 5a · Step 4 — WorkerOp ABI

**Depends on:** Steps 1 (DataBlock), 3 (SOP references ops). **Status:** not started.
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
2. **Wrapper I/O** (PersistentCore, *around* the body) — **input-resolve** + **output-route**. Today
   the wrapper already does an input map lookup (`FindExpertById`, [workers.cu:141](../../../../src/workers.cu));
   this generalizes to a resolve mode, and **output-writing moves out of the compute func into the
   wrapper** (today `MatrixSum` writes `job->output` itself, [matrix_sum.cu:29](../../../../src/kernels/matrix_sum.cu)
   — that comes out). Output is selected by a job `out_mode` label: **`WriteLocal`** (local tile) /
   **`WriteRemote`** (resolve dst from a table → scatter; Step 7/8).

This removes the scheduler's hardcoded square-dim and one-weight-per-expert assumptions and makes
adding a kernel "author a `.cu` body against the ABI + pick I/O modes," not "edit the scheduler."
The body and the SOP are registered as a **pair** (Step 3). Tier 1 (this step) keeps the dispatch
`switch` behind the ABI; Tier 2 (later, optional) replaces it with a device function-pointer registry.

### In scope
- `TileCtx` — opaque accessor: input(s), output, weight(s), tile bounds, runtime `K/N`, params,
  thread layout. Bodies include only `tapid_kernel.cuh`, never scheduler headers.
- `KernelDescriptor` — `n_inputs, n_weights, produces_dep, dim_rule(params, M, K_in) → (rows, cols, inner_K)`.
- Scheduler reads the descriptor for per-stage dims (kills hardcoded `EXPERT_DIM_0`/`EXPERT_DIM_1`,
  e.g. [gemm.cu:23](../../../../src/kernels/gemm.cu) `K=EXPERT_DIM_0; N=EXPERT_DIM_1`, and the square
  scoreboard col arrays) and weight count.
- **Wrapper I/O split:** a small `resolve_in` set (`None | RoutedExpert | RoutingTable`, generalizing
  `FindExpertById`) and the two `out_mode` writers `WriteLocal`/`WriteRemote`, called by PersistentCore
  around the body. `WriteRemote`'s dst-table + scatter mechanics are Step 7 (static) / Step 8 (dynamic);
  Step 4 defines the **mode label + the two writer functions** and routes `WriteLocal` through them.
- Port `GateUpSwiGLU` + `Down` to the ABI as the first client; per-stage weight selection
  (`Wg‖Wu` for stage 0, `Wd` for stage 1) via `n_weights` + offset rule (B2/B4 from
  [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md)).
- Tier-1 dispatch: `switch` mapping `FuncType → body(TileCtx)`, but everything op-specific behind
  the ctx/descriptor.

### Out of scope
- Tier-2 device fn-ptr registry (note it; RDC already on so it's feasible later).
- Remote output pointers (Step 7 — `TileCtx.out()` may resolve to peer HBM there).
- Non-FFN ops (RMSNorm/Router/Attention) — 5b authors them against this ABI.

> **Abstraction note (light — settle at this step).** `out_mode = WriteRemote` is the **remote-dst
> contract**: this step owns the mode label + the two writer functions; Steps 7/8 only supply the
> dst-table + scatter mechanics. Design the writer so the **`device_id → transport` decision stays inside
> the resolver/wrapper**, never in the body — `WriteRemote` should look identical to a body whether the
> dst is local-node P2P (Step 7, 5a) or a future inter-node transport (phase 6). If that seam holds, Step 7
> shrinks to "activate the remote branch" and inter-node is purely additive (no SOP/kernel edits). Confirm
> here vs deferring the contract to Step 7.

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
REGISTER_TAPID_KERNEL(GateUpSwiGLU, GateUpSwiGLUBody, GATEUP_DESC);
REGISTER_TAPID_KERNEL(Down,         DownBody,         DOWN_DESC);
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
  ctx  = BuildTileCtx(job, sb)        // resolve_in + point ctx.out() at the dst the out_mode implies
  done = WorkerBody[op](ctx)          // Tier-1 switch → PURE compute body; writes its tile to ctx.out()
  if (out_mode == LocalScatter) scatter_rows(ctx)   // ONLY the local-regroup needs a post-store (local)
```

The body always writes to `ctx.out()` — it never names a destination, so it is reusable across
targets (the D2 split). **Where `ctx.out()` points is the wrapper's choice, set in `BuildTileCtx`:**

| `out_mode` | `ctx.out()` points at | extra store? |
|---|---|---|
| `WriteLocal` | local sink block | none — body's write is final |
| `WriteRemote` | **peer-mapped** block (Step 7) — incl. a claimed **reception** block for dispatch (bulk-send/local-regroup dispatch) | none — body writes peer HBM directly (the round-trip saving) |
| `LocalScatter` (local-regroup) | a local scratch | yes — wrapper scatters each row to its per-expert **local** `ExpertGrouped` slab via `atomicAdd(slab.count)` (Step 8); dst is per-row, local-HBM, no remote atomic |

**bulk-send/local-regroup dispatch (Step 8, locked):** dispatch send = `WriteRemote` of a whole dest-device chunk into a
claimed **reception** block (bulk, contiguous — no per-token remote atomic); the per-row regroup is
`LocalScatter` on the **receiver**, into local `ExpertGrouped` slabs. So static local/remote writes
incur **no extra copy** (the body's store lands directly); only the local regroup needs a scatter pass,
and it is **local** (the skew-robust choice — the dropped per-expert-bump dispatch did this scatter *remotely* per
token). The planner "write-local then re-read then write-remote" round-trip is avoided (D4).

**`BuildTileCtx` placement (reviewer gap).** It runs **in the worker**, immediately before the body
call — replacing today's direct `job.input`/`job.output` reads in the worker dispatch path
(`src/workers.cu`, where `ControlDispatch`/the op is currently invoked). It resolves: input/weight
base pointers (weight base from the SOP's `weight_src` + `n_weights` offsets), output pointer (local,
or peer-mapped in Step 7), tile bounds, and runtime `K/N` (from the stage's `dim_rule`). JobIssuer
does **not** build the ctx; it only sizes the scoreboard.

**Per-stage *expected* counts (mark, deferred).** Step 4 sizes the per-stage *extent* from `dim_rule`,
but the **`stage_jobs_expected[s]` value** for data-dependent stages (Gather/Dispatch) comes from
`BatchContext` at issue, not `dim_rule` — see [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §10 M3 (and
M1–M5 for the stage-tracking / tile-unblock policy this `InitScoreboard` feeds).

The scoreboard arrays (`stage_col_finished[...][EXPERT_DIM_1/COL_DIM_PER_BLOCK]`,
[buffer_types.cuh:276](../../../../include/buffer_types.cuh)) stay **upper-bound-sized**; Step 4
computes the *used extent* per stage from `dim_rule` (it does **not** shrink the arrays — see Step 1
§8). So Steps 1–3 keep the compile-time arrays and only Step 4 changes the init extent.

## 4. Files touched

| File | Change |
|------|--------|
| `include/kernels/tapid_kernel.cuh` (new) | `TileCtx`, `KernelDescriptor`, `WorkerBody` sig, `REGISTER_TAPID_KERNEL` |
| `include/func_registry.cuh` | descriptor table + Tier-1 dispatch behind the ABI |
| `src/kernels/expert_ffn.cu` | add `GateUpSwiGLUBody`/`DownBody` wrapping the existing tile cores + descriptors |
| `src/scheduler_daemons.cu` | `InitScoreboard` computes per-stage *used extent* from `dim_rule` (was `EXPERT_DIM_1/COL`) |
| `src/workers.cu` | `BuildTileCtx` (resolve_in + point `ctx.out()`) before the body; `route_out` after (`WriteLocal` now; `WriteRemote`/`scatter_rows` stubs → Steps 7/8); per-stage weight offsets via `n_weights`. Output-write removed from the compute bodies. |
| `include/buffer_types.cuh` | (arrays stay upper-bound-sized; no struct change in Step 4) |
| `tests/` | FFN-via-ABI vs numpy golden |

## 5. Test gate

- **FFN-via-ABI** — drive `GateUpSwiGLU` then `Down` through the ABI (ctx + descriptor + Tier-1
  dispatch) on a small expert; output matches `scripts/eplb_sim/ffn_reference.py` to F32 tolerance
  (the cores already hit 1.7e-16 standalone). Golden runs with the **active target's** dims
  (Qwen3.6 debug target, per the milestone plan; the golden is parameterized — DeepSeek-V2-Lite is
  dropped, see OVERVIEW Decision D0). No dims are compiled into the core.
- **Dim-agnostic** — run a non-square shape (`K≠N`, both `≠ EXPERT_DIM_0`) end-to-end; per-stage
  extent from `dim_rule`; correct result. Proves no compile-time-square assumption.
- **Two-weight & three-weight** — `n_weights=2` (GateUp reads Wg,Wu) and the Down stage reads Wd at
  offset `2*K*N`; assert correct weight selection.
- **Regression** — an existing single-weight op (e.g. `Gemm`) still runs via the ABI.

`make workerop-test ARCH=sm_89 && ./build/workerop_test` → PASS.

## 6. Open questions

- **D4.1 — Tier-2 timing.** Move to a device fn-ptr registry once ≥3 ops exist? *Lean: defer until
  5b adds RMSNorm/Router/Attention; measure indirect-call cost then.*
- **D4.2 — weight offset rule home.** Encode `Wg@0, Wu@K*N, Wd@2*K*N` in the descriptor vs the SOP
  weight-bind. *Lean: descriptor `n_weights` + a stride convention; SOP picks the expert base.*
- **D4.3 — `TileCtx` cost.** Accessor indirection vs inlined struct of pointers. *Lean: plain struct
  of resolved pointers built once per job; accessors inline.*
- **D4.4 — bodies that already write `ctx.out()`.** The ported FFN/`Down` tile cores write `H`/`Y`
  directly — that *is* writing `ctx.out()`, so static modes need no change. Confirm the cores take
  `ctx.out()` as their output pointer (they already take an explicit ptr) and that `LocalScatter`'s
  scratch target is wired only for the local-regroup op. *Lean: cores unchanged; only the regroup op
  uses the scratch+scatter path.*
