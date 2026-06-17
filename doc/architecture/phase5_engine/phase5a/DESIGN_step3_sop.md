# Phase 5a · Step 3 — SOP (per-class procedure)

**Depends on:** Steps 1 (DataBlock pool + roles), 2 (Pipeline selects what's next). **Status:** not started.

## 1. Scope

Define the **SOP (Standard Operating Procedure)** — the per-buffer-class execution recipe that
answers **how** to run one stage: its ordered stage list, tiling, inter-stage dependencies, its
**scratch/pinned block needs**, its **fetch/fan-out strategy**, and its weight-source binding.
JobIssuer selects `SOP(block_class)` for the claimed source block and issues accordingly. This is the
generalization of today's single global stage list ([buffer_types.cuh:83](../../../../include/buffer_types.cuh))
into a **registry keyed by class**.

After this step the runtime can run **≥2 different stage-classes** over the same scheduler, each with
its own stages/deps/block-set — the precondition for a real transformer layer.

### In scope
- `SOP` descriptor (§2): stage list, deps, **block-set** (`n_pingpong`, `n_pinned`), **fetch/fanout
  strategy**, **weight source**.
- An **SOP registry**: `SopFor(BlockClass)` (device-resident table).
- JobIssuer: select `SOP(class)`; **all-or-nothing claim** of the SOP's block-set from the pool
  (Step 1); wire stage in/out pointers to claimed blocks (ping-pong = modulo over claimed scratch);
  `InitScoreboard` from the SOP.
- `BlockRole` wiring (SOURCE/SINK/SCRATCH/PINNED) from Step 1; **pinned = held source** (residual).
- Pool-sizing / claim-discipline note (Step 1 §3, D1.5 finalized here).

### Out of scope
- The op *bodies* + their dim/weight descriptors (Step 4). Here a stage still names a `FuncType`
  (see §4 migration note).
- The *implementation* of the Gather fetch + Dispatch fan-out strategies (Step 6); Step 3 defines the
  **enums + the uniform JobIssuer hooks**, Step 6 fills the bodies.

## 2. Model — the block-set and the strategies

```cpp
// how sources are acquired / how many sinks-or-sends are issued — data-dependent counts
// live in BATCH metadata (histogram / pool scan), NOT as fixed integers (see §3).
enum class FetchRule  : uint8_t { Single, GatherByExpertWindow };
enum class FanoutRule : uint8_t { SingleSink, DispatchByHistogram };

enum class WeightSource : uint8_t { None, RoutedExpert, SharedExpert };  // which weights; n_weights is the op's (Step 4)

struct SOP {
    uint16_t n_stages;
    StageDirective stage[MAX_PIPELINE_STAGES];   // op + dep + KernelParams (existing struct; see §4)

    // block-set (STATIC compute structure) — claimed all-or-nothing at issue
    uint8_t n_pingpong;     // transient scratch ring depth (default MAX_BARRIER_FREE_DEPTH+1)
    uint8_t n_pinned;       // long-lived intermediates (residual h1, gate weights)

    // data-dependent shape (counts come from batch metadata at issue — §3)
    FetchRule    fetch;     // Single | GatherByExpertWindow
    FanoutRule   fanout;    // SingleSink | DispatchByHistogram
    WeightSource weight_src;// which weight set the stages bind (count/offsets are Step-4 descriptor)
};

__device__ const SOP* SopFor(BlockClass c);   // table lookup, not switch(FuncType)
```

Today's `PipelineDescriptor` becomes **the `Legacy` class's SOP**. The clean separation:

```
Pipeline.edge[class]  → what stage-class next        (Step 2)
SopFor(class)         → how to execute this stage     (Step 3)
WorkerOp(op)          → how to compute one tile        (Step 4)
```

## 3. `n_in`/`n_out` are NOT fixed integers — they are strategies (reviewer/`n_in`-`n_out` gap)

Fan-in (gather) and fan-out (dispatch) counts are **data-dependent**, read from batch metadata the
*previous* step produced — like `dim_rule` derives dims. So the SOP declares a **rule**, not a number:

| SOP (class) | fetch | fanout | n_in | n_out |
|---|---|---|---|---|
| NormRoute | Single | SingleSink | 1 | 1 |
| Dispatch | Single | **DispatchByHistogram** | 1 | **N jobs** (from `BatchContext.n_tokens_per_expert`) |
| ExpertFFN (ExpertIngress) | **GatherByExpertWindow** | SingleSink | **N** (pool scan of `B_READY` + matching `expert_id`) | 1 |
| Combine | Single | SingleSink | 1 (+ static `top_k` index) | 1 |
| Legacy / plain compute | Single | SingleSink | 1 | 1 |

Disentangling that keeps JobIssuer uniform:
- **Dispatch fan-out is N independent send-jobs, not one job with N sinks.** The dispatch SOP's issue
  step loops over nonzero experts (count from the histogram), each emitting a normal 1-sink
  worker-direct-write (Step 5). The Pipeline edge stays single (`route→dispatch`).
- **Gather fan-in is the one genuinely variable count.** The ExpertIngress SOP's `GatherByExpertWindow`
  fetch claims all `B_READY` blocks matching `(class, expert_id)` within the window → a source list;
  count = the pool scan. Downstream tiling/issue is uniform.
- **Combine is not variable-claim.** Inputs = `top_k` (static, from `ModelConfig`) + shared + residual,
  accessed via the inverse-permutation / back-route index, not by claiming N whole blocks.

JobIssuer becomes one path:
```
fetch(SOP.fetch)        → claim source(s)        // Single: 1; Gather: N from pool scan
claim block-set         → n_pingpong scratch + n_pinned + sink(s)   (all-or-nothing)
tile + issue stages     → UNCHANGED machinery
fanout(SOP.fanout)      → 1 sink, or N sends from histogram
stamp successor         → Pipeline (Step 2)
```
The counting happens, but as a **declared rule executed uniformly** (scan pool / read histogram), not
per-op branchy code. Adding an op = pick a `{fetch}×{fanout}` strategy; **never edit JobIssuer's body**.

## 4. `StageDirective.func` (`FuncType`) → WorkerOp migration (reviewer gap)

`SOP.stage[]` reuses the existing `StageDirective` ([buffer_types.cuh:72](../../../../include/buffer_types.cuh)),
whose `func` field is a `FuncType`. **The field type does not change in Step 4.** Step 4 keeps
`FuncType` as the op id (the Tier-1 dispatch keys on it) and **adds a descriptor table** keyed by the
same enum. So:
- Step 3: stages name a `FuncType`; the `Legacy`/FFN ops already exist.
- Step 4: the same `FuncType` value **gains a `KernelDescriptor`** (n_inputs/n_weights/dim_rule). No
  struct migration — a parallel descriptor table, not a field rewrite.

This removes the earlier ambiguity ("Step 4 changes the meaning of the field"): the value's *meaning*
is unchanged; it just acquires an associated descriptor.

## 5. Weight binding — `WeightSource` (SOP) vs `n_weights` (op) (reviewer conflict — resolved)

Two distinct things, no overlap:
- **SOP.`weight_src`** = *which weight set* this batch binds (a routed expert id from the block's
  `expert_id`, or the shared expert, or none). Picks the **base pointer** in `local_eml`/`local_sem`.
- **Op `KernelDescriptor.n_weights`** (Step 4) = *how many matrices* a stage reads and at what offsets
  (e.g. GateUp reads `Wg@0, Wu@K*N`; Down reads `Wd@2*K*N`).

The earlier `WeightBindKind { None|PerExpertTriple|Shared }` is **removed** — it conflated the two.
`WeightSource` answers "whose weights"; the op descriptor answers "how many / where." Aligns D3.2.

## 6. Scratch / `ibuf` merge (decided 2026-06-16)

Scratch is no longer the device-global `ibuf` ring; it is DataBlocks the SOP **claims** (Step 1 merge).
- **Ping-pong (transient):** `n_pingpong` blocks, modulo-indexed `claimed_scratch[stage % n_pingpong]`
  (replaces `ibuf[stage%3]`). Default depth = `MAX_BARRIER_FREE_DEPTH+1`; an SOP may declare more
  (pool permitting) — so the old fixed ring depth is now a **default, not a hard cap** (reviewer §4).
- **Pinned (long-lived):** `n_pinned` blocks held for the SOP duration (residual `h1` = the held
  SOURCE). Never modulo-indexed.
- **Per-scoreboard isolation:** claimed scratch belongs to this batch → no cross-SOP collision (the
  global-ring collision is gone).
- **Claim discipline:** all-or-nothing at issue; local claims serialized by the single JobIssuer
  block → no hold-and-wait deadlock; pool exhaustion = backpressure. Finalizes `POOL_SIZE` (D1.5).

## 7. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | `SOP`, `FetchRule`, `FanoutRule`, `WeightSource` |
| `include/func_registry.cuh` | SOP registry table + `SopFor` |
| `src/scheduler_daemons.cu` | JobIssuer selects `SopFor(class)`; all-or-nothing block-set claim; ping-pong over claimed scratch; `fetch`/`fanout` hooks (Single/SingleSink impl now; Gather/Dispatch stubs → Step 6); `InitScoreboard` from SOP |
| host command path | register/load SOPs (extend host command set) |
| `tests/` | two-class SOP test |

## 8. Test gate

- **Two-class test** — register SOP_A (1-stage GEMM, Single/SingleSink) and SOP_B (2-stage RowStripe,
  1 ping-pong scratch); two DataBlocks tagged A and B flow; each gets its correct stage set + deps +
  block-set; correct output.
- **Scratch isolation** — SOP_B's intermediate is a *claimed* scratch block, recycled on complete;
  two concurrent SOP_B batches do not collide.
- **Pinned** — an SOP that holds its source as PINNED across stages (mini-residual); source recycled
  only after the consuming stage.
- **Regression** — Legacy SOP path unchanged.

`make sop-test ARCH=sm_89 && ./build/sop_test` → PASS.

## 9. Open questions

- **D3.1 — registry representation.** static compiled table vs host-loadable. *Lean: host-loadable
  (SDK boundary — register SOPs without recompiling the scheduler).*
- **D3.4 — fetch/fanout extensibility.** keep `{Single,Gather}×{SingleSink,Dispatch}` as enums, or
  function-pointer strategies for open extension? *Lean: enums for 5a (closed small set); revisit if
  5b needs a new fetch shape.*
- **D3.5 — Gather window owner.** the `GatherByExpertWindow` fetch inside JobIssuer's fetch step vs a
  small Aggregator helper. *Lean: in the fetch step (no new daemon); body lands Step 6.*
