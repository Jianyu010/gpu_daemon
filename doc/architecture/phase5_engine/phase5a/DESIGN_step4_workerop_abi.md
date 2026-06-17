# Phase 5a · Step 4 — WorkerOp ABI

**Depends on:** Steps 1 (DataBlock), 3 (SOP references ops). **Status:** not started.
**First client:** the **fused 2-stage** `ExpertFFN` — two scoreboard stages `GateUpSwiGLU` (X→H) and
`Down` (H→Y) with a `RowStripe` dep; the SwiGLU fan-in is fused *inside* stage-0's body (not a
collapse to one stage). Already implemented as tile cores (`src/kernels/expert_ffn.cu`, verified vs
numpy golden, max err 1.7e-16).

## 1. Scope

Draw the **kernel-author boundary**: a worker op = a pure **body** over an opaque `TileCtx` + a
declared **descriptor** the scheduler reads. This removes the scheduler's hardcoded square-dim and
one-weight-per-expert assumptions and makes adding a kernel "author a `.cu` against the ABI," not
"edit the scheduler." Tier 1 (this step) keeps the dispatch `switch` behind the ABI; Tier 2 (later,
optional) replaces it with a device function-pointer registry.

### In scope
- `TileCtx` — opaque accessor: input(s), output, weight(s), tile bounds, runtime `K/N`, params,
  thread layout. Bodies include only `tapid_kernel.cuh`, never scheduler headers.
- `KernelDescriptor` — `n_inputs, n_weights, produces_dep, dim_rule(params, M, K_in) → (rows, cols, inner_K)`.
- Scheduler reads the descriptor for per-stage dims (kills hardcoded `EXPERT_DIM_0`/`EXPERT_DIM_1`,
  e.g. [gemm.cu:23](../../../../src/kernels/gemm.cu) `K=EXPERT_DIM_0; N=EXPERT_DIM_1`, and the square
  scoreboard col arrays) and weight count.
- Port `GateUpSwiGLU` + `Down` to the ABI as the first client; per-stage weight selection
  (`Wg‖Wu` for stage 0, `Wd` for stage 1) via `n_weights` + offset rule (B2/B4 from
  [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md)).
- Tier-1 dispatch: `switch` mapping `FuncType → body(TileCtx)`, but everything op-specific behind
  the ctx/descriptor.

### Out of scope
- Tier-2 device fn-ptr registry (note it; RDC already on so it's feasible later).
- Remote output pointers (Step 5 — `TileCtx.out()` may resolve to peer HBM there).
- Non-FFN ops (RMSNorm/Router/Attention) — 5b authors them against this ABI.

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
worker:
  ctx = BuildTileCtx(job, sb)         // resolves in/out/weight ptrs, bounds, K/N
  done = WorkerBody[op](ctx)          // Tier-1 switch → body
```

**`BuildTileCtx` placement (reviewer gap).** It runs **in the worker**, immediately before the body
call — replacing today's direct `job.input`/`job.output` reads in the worker dispatch path
(`src/workers.cu`, where `ControlDispatch`/the op is currently invoked). It resolves: input/weight
base pointers (weight base from the SOP's `weight_src` + `n_weights` offsets), output pointer (local,
or peer-mapped in Step 5), tile bounds, and runtime `K/N` (from the stage's `dim_rule`). JobIssuer
does **not** build the ctx; it only sizes the scoreboard.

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
| `src/workers.cu` | `BuildTileCtx` before the body call; per-stage weight offsets via `n_weights` |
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
