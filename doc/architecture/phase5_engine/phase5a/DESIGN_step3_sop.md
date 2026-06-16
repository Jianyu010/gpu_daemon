# Phase 5a · Step 3 — SOP (per-class procedure)

**Depends on:** Steps 1 (DataBlock class), 2 (Pipeline selects what's next). **Status:** not started.

## 1. Scope

Define the **SOP (Standard Operating Procedure)** — the per-buffer-class execution recipe that
answers **how** to run one stage: its ordered op list (scoreboard stages), tiling, inter-stage
dependencies, and weight-binding rule. JobIssuer selects `SOP(block_class)` for the claimed source
block and issues accordingly. This is the generalization of today's *single global stage list*
([buffer_types.cuh:83](../../../include/buffer_types.cuh)) into a **registry keyed by class**.

After this step, the runtime can run **two or more different stage-classes** over the same scheduler
(e.g. a NormRoute SOP and a plain-GEMM SOP), each with its own stages/deps — the precondition for a
real transformer layer.

### In scope
- `SOP` descriptor: `n_stages`, per-stage `StageDirective` (op, dep, params), tiling rule, and a
  **weight-binding rule** hook (per-stage weight selector — generalizes one-weight-per-expert).
- An **SOP registry**: `SOP* sop_for(BlockClass)` (device-resident table).
- JobIssuer: replace the global snapshot read with `SOP(class)` selection; `InitScoreboard` driven
  by the SOP's per-stage tiling.
- Confirm/keep **SOP-internal scratch** (intermediates like FFN `H`) in the scoreboard `ibuf`
  ring — scratch never enters the DataBlock pool, never triggers a round.

### Out of scope
- The op *bodies* and their dim/weight descriptors (Step 4 — WorkerOp ABI). Here a stage still
  names a `FuncType`; Step 4 makes that a registered WorkerOp with a declared `dim_rule`.
- Dispatch/gather SOP internals (Step 6).

## 2. Model

```cpp
struct SOP {
    uint16_t n_stages;
    StageDirective stage[MAX_PIPELINE_STAGES];   // op + dep + KernelParams (reuses today's struct)
    // tiling + weight binding: how output dims & per-stage weights are derived.
    // In Step 3 these may still be simple/explicit; Step 4 moves dim derivation into the
    // WorkerOp descriptor's dim_rule and weight count into n_weights.
    WeightBindKind weight_bind;   // None | PerExpertTriple | Shared | ...
};

// registry (device-resident)
__device__ const SOP* SopFor(BlockClass c);   // table lookup, not a switch on FuncType
```

Today's `PipelineDescriptor` becomes **one SOP** (the `Legacy` class's SOP). The `Pipeline` graph
(Step 2) sits above; `SopFor` sits below. Clean separation:

```
Pipeline.edge[class]  → what stage-class next        (Step 2)
SopFor(class)         → how to execute this stage     (Step 3)
WorkerOp(op)          → how to compute one tile       (Step 4)
```

## 3. JobIssuer change

```
JobIssuer:
  src = claim DataBlock (B_READY)              // class C
  sop = SopFor(C)
  InitScoreboard(sb, sop->stage[..], tiling)   // per-stage dims from the SOP (Step 4 refines)
  issue stage 0 → jq; stages ≥1 → waiting_list  // UNCHANGED machinery
  (C',L') = Pipeline(C, L); stamp sink          // Step 2
```

Only the *source of the stage list* changes (global → `SopFor(C)`). The promotion/dependency core
is untouched.

## 4. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | `SOP`, `WeightBindKind`; keep `StageDirective` |
| `include/func_registry.cuh` | SOP registry table + `SopFor` (alongside / replacing the global snapshot) |
| `src/scheduler_daemons.cu` | JobIssuer selects `SopFor(class)`; `InitScoreboard` from SOP |
| host command path | register/load SOPs (extend host command set) |
| `tests/` | two-class SOP test |

## 5. Test gate

- **Two-class test** — register SOP_A (1-stage GEMM) and SOP_B (2-stage, with a RowStripe dep);
  two DataBlocks tagged A and B flow through; assert each gets its correct stage set + deps and
  produces correct output. Proves class→SOP selection + heterogeneous SOPs on one scheduler.
- **Scratch isolation** — the 2-stage SOP's intermediate lives in `ibuf`, never claims a pool block.
- **Regression** — Legacy SOP path unchanged.

`make sop-test ARCH=sm_89 && ./build/sop_test` → PASS.

## 6. Open questions

- **D3.1 — registry representation.** Static compiled table vs host-loadable (like `Pipeline`).
  *Lean: host-loadable so models register SOPs without recompiling the scheduler (SDK boundary).*
- **D3.2 — weight binding location.** `WeightBindKind` on the SOP vs the per-stage WorkerOp
  descriptor (Step 4). *Lean: per-stage in the WorkerOp descriptor (Step 4); SOP just references it.*
- **D3.3 — how much tiling stays in SOP vs WorkerOp `dim_rule`.** *Lean: SOP holds the batch shape;
  the WorkerOp `dim_rule` derives per-stage output dims + inner-K. Finalize with Step 4.*
