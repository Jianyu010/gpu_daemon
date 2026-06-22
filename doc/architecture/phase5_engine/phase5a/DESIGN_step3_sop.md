# Phase 5a · Step 3 — SOP (per-node-kind procedure)

**Depends on:** Steps 1 (DataBlock pool + roles), 2 (Pipeline selects what's next). **Status:** not started.

## 1. Scope

Define the **SOP (Standard Operating Procedure)** — the per-node-kind execution recipe that
answers **how** to run one stage: its ordered stage list, tiling, inter-stage dependencies, its
**scratch/pinned block needs**, its **fetch/fan-out strategy**, and its weight-source binding.
JobIssuer selects `SOP(block_class)` for the claimed source block and issues accordingly. This is the
generalization of today's single global stage list ([buffer_types.cuh:83](../../../../include/buffer_types.cuh))
into a **registry keyed by node_kind**.

After this step the runtime can run **≥2 different node_kinds** over the same scheduler, each with
its own stages/deps/block-set — the precondition for a real transformer layer.

> **Bring-up note (decided 2026-06-22, DESIGN_step2 D2.16).** The pipeline substrate (Step 2) cannot be
> validated *under the final TAPID shape* against the Legacy bypass — that is a simpler path. So the **first
> implementation increment** is a minimal *durable* vertical slice: pipeline + a **1-stage identity SOP**
> (this step's first `SopFor` entry) + a **1 identity WorkerOp body** (Step 4 skeleton; MatSum-identity is
> the seed), wired through the **real** `SopFor` + WorkerOp ABI. That slice is what proves JobIssuer↔SOP↔WorkerOp
> integration and gives the §10 M1–M5 per-stage engine a *working* spine to extend rather than paper.
> **Sequencing:** Steps 3–6 are designed to satisfaction **before any further coding** — doc patches are
> cheaper than coded-path patches, and the uncharted areas surface in design. The slice is built once that
> design layer is frozen.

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
- The *implementation* of the Gather fetch + Dispatch fan-out strategies (Step 8); Step 3 defines the
  **enums + the uniform JobIssuer hooks**, Step 8 fills the bodies.

## 2. Model — the block-set and the strategies

```cpp
// how sources are acquired / how the output is routed — data-dependent shapes
// live in BATCH metadata / the routing table, NOT as fixed integers (see §3).
enum class FetchRule  : uint8_t { Single, GatherByExpertWindow };
// FanoutRule selects the wrapper out_mode (Step 4), NOT an N-job fan-out from the SOP (bulk-send/local-regroup dispatch):
//   SingleSink   → WriteLocal / WriteRemote (single dst)
//   BulkByDevice → group rows by dest device; bulk WriteRemote one reception block per device
//   LocalScatter → per-row scatter into LOCAL per-expert ExpertGrouped slabs (the regroup)
enum class FanoutRule : uint8_t { SingleSink, BulkByDevice, LocalScatter };

enum class WeightSource : uint8_t { None, RoutedExpert, SharedExpert };  // which weights; n_weights is the op's (Step 4)

struct SOP {
    uint16_t n_stages;
    StageDirective stage[MAX_PIPELINE_STAGES];   // op + dep + KernelParams (existing struct; see §4)

    // block-set (STATIC compute structure) — claimed all-or-nothing at issue
    uint8_t n_pingpong;     // transient scratch ring depth (default MAX_BARRIER_FREE_DEPTH+1)
    uint8_t n_pinned;       // long-lived intermediates (residual h1, gate weights)

    // data-dependent shape (counts come from batch metadata / routing table at issue — §3)
    FetchRule    fetch;     // Single | GatherByExpertWindow
    FanoutRule   fanout;    // SingleSink | BulkByDevice | LocalScatter → selects wrapper out_mode (Step 4)
    WeightSource weight_src;// which weight set the stages bind (count/offsets are Step-4 descriptor)
};

__device__ const SOP* SopFor(BlockClass c);   // table lookup, not switch(FuncType)
```

Today's `PipelineDescriptor` becomes **the `Legacy` node_kind's SOP**. The clean separation:

```
program[pc]           → what node_kind next (`next_pc`)  (Step 2)
SopFor(node_kind)     → how to schedule this node         (Step 3)   ┐ paired per op
WorkerOp(op)          → how to compute one tile           (Step 4)   ┘ {SOP, WorkerOp}
```

**SOP and WorkerOp are related registries, not the same keyspace (D1).** The buffer's `node_kind`
(= `program[pc].node_kind`) keys `SopFor` and selects the stage recipe; each stage inside that SOP names a
`FuncType`/op id that keys the `WorkerOp` body+descriptor (Step 4). `JobIssuer` is a thin dispatcher over
the SOP registry exactly as `PersistentCore` is a thin dispatcher over the WorkerOp registry. Adding a
stage family = register the node_kind-level SOP recipe plus the WorkerOp bodies it references; **JobIssuer's
body is never edited** (§3).

## 3. `n_in`/`n_out` are NOT fixed integers — they are strategies (reviewer/`n_in`-`n_out` gap)

Fan-in (gather) and fan-out (dispatch) counts are **data-dependent**, read from batch metadata the
*previous* step produced — like `dim_rule` derives dims. So the SOP declares a **rule**, not a number:

| SOP (node_kind) | fetch | fanout | n_in | n_out |
|---|---|---|---|---|
| Route+Dispatch | Single | **BulkByDevice** | 1 | bulk `WriteRemote`, ≤ `N_DEVICES` sends (one reception block per dest device) |
| GatherGroup (`Reception`→`ExpertGrouped`) | **GatherByExpertWindow** | **LocalScatter** | **N** reception blocks (window scan) | per-expert dense slabs (local) |
| ExpertFFN (`ExpertGrouped`) | Single | SingleSink | 1 (the dense slab) | 1 |
| Combine | Single | **BulkByDevice** | 1 (+ static `top_k` / back-route index) | bulk home, ≤ `N_DEVICES` sends |
| Legacy / plain compute | Single | SingleSink | 1 | 1 |

Disentangling that keeps JobIssuer uniform (bulk-send/local-regroup dispatch):
- **Dispatch fan-out is NOT an SOP-level N-job fan-out.** The Route+Dispatch SOP issues **normal
  tiles**; the **wrapper's `BulkByDevice` out_mode** (Step 4) groups rows by dest device and does
  ≤ `N_DEVICES` bulk sends at output time. JobIssuer never loops over experts; the fan-out is
  invisible to it. The Pipeline edge stays single (`route→ffn`). **No per-token remote atomic.**
- **The regroup is a distinct SOP** (`GatherGroup`): its `GatherByExpertWindow` fetch collects the
  window's reception blocks; its `LocalScatter` out_mode scatters each row into the right **local**
  `ExpertGrouped` slab. Then **ExpertFFN** runs `Single`/`SingleSink` on each dense slab.
- **Combine is not variable-claim.** Inputs = `top_k` (static, from `ModelConfig`) + shared + residual,
  via the back-route index; it sends home `BulkByDevice` (symmetric to dispatch).

JobIssuer becomes one path:
```
fetch(SOP.fetch)        → claim source(s)        // Single: 1; Gather: N from window scan
claim block-set         → n_pingpong scratch + n_pinned + sink(s)   (all-or-nothing)
tile + issue stages     → UNCHANGED machinery; stamp jobs with out_mode = fanout→{WriteLocal|BulkByDevice|LocalScatter}
stamp successor         → Pipeline (Step 2)
```
The variable shape happens, but as a **declared rule executed uniformly** (window scan on the fetch
side; per-row scatter in the wrapper on the output side — Step 4), not per-op branchy code in
JobIssuer. Adding an op = pick a `{fetch}×{fanout}` strategy; **never edit JobIssuer's body**.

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
- **Claim discipline (two layers):**
  - *all-or-nothing claim* at issue + single-JobIssuer serialization → stops the **concurrent-claim
    race** and the **partial-claim** hazard *within* one batch. **Insufficient alone** for
    pipeline-wide safety.
  - **admission credit** (Step 1 §3d) → stops the **pipeline-wide deadlock** (in-flight batches'
    held pinned residual + transient block-sets exhausting the pool so no sink can be claimed). A
    stage-0 source is admitted only on a free credit; a credit frees on batch-complete. This is the
    real deadlock-freedom guarantee; `K_max` finalizes `POOL_SIZE` (D1.5).

## 7. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | `SOP`, `FetchRule`, `FanoutRule`, `WeightSource` |
| `include/func_registry.cuh` | SOP registry table + `SopFor` |
| `src/scheduler_daemons.cu` | JobIssuer selects `SopFor(class)`; all-or-nothing block-set claim; ping-pong over claimed scratch; `fetch`/`fanout` hooks (Single/SingleSink impl now; Gather/Dispatch stubs → Step 8); `InitScoreboard` from SOP |
| host command path | register/load SOPs (extend host command set) |
| `tests/` | two-node-kind SOP test |

## 8. Test gate

- **Two-node-kind test** — register SOP_A (1-stage GEMM, Single/SingleSink) and SOP_B (2-stage RowStripe,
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
  small Aggregator helper. *Lean: in the fetch step (no new daemon); body lands Step 8.*

## 10. Marks — scoreboard stage-tracking (NOT yet ultra-designed)

**Why this section exists.** Per-SOP issuance means JobIssuer now issues a whole **stage list** per
batch (ExpertFFN = `GateUpSwiGLU`→`Down`, RowStripe dep), not one job per WorkerOp. Consequence: each
`ScoreBoard` must track **per-stage** progress for tile-level sync and inter-stage unblock. The struct
([buffer_types.cuh:264](../../../../include/buffer_types.cuh)) is **already stage-indexed**
(`current_stage`, `n_stages`, `stage_jobs_expected/finished[]`, `stage_row_finished[][]`,
`stage_col_finished[][]`, `stage_tile_done[][]`, `stage_snapshot[]`) — so the foundation holds; the
gaps below are **policy/ownership**, deferred to detailed design when this step is implemented. Do NOT
treat these leans as final; revisit each.

- **M1 — issue model: eager + tile-gated vs stage barrier.** Either issue *all* stages' jobs at once
  with stage-`s+1` tiles parked in the Waitlist keyed on `stage_row_finished[s][r]` (pipelines tiles —
  what the per-row/col arrays + `produces_dep` exist for), or issue stage-by-stage behind a full
  barrier (simple, but collapses RowStripe to a barrier and wastes the arrays). *Lean: eager + tile-
  gated; spell out the WaitList key granularity = (stage, row|col).*

- **M2 — flat vs per-stage counters (one source of truth).** Scoreboard carries BOTH flat
  (`n_jobs_expected/published/finished`, lines 266–268) and per-stage arrays. Pick one authority for
  **batch-complete + admission-credit release (§6 / Step 1 §3d)**: flat = Σ-over-stages stamped at
  `InitScoreboard`, or retire flat and use `current_stage == n_stages-1 && stage_jobs_finished[last]
  == stage_jobs_expected[last]`. *Lean: decide before wiring credit-free, since release timing depends
  on it.*

- **M3 — data-dependent `stage_jobs_expected` (sizing).** ExpertFFN is static (dims from `dim_rule`,
  Step 4). But Gather/Dispatch SOPs (`GatherByExpertWindow`, `BulkByDevice`) have a **runtime** stage
  job count from `BatchContext.n_tokens_per_expert`, not `dim_rule` alone. Arrays stay upper-bound-
  sized (Step 4 §3), but the **`expected` value is stamped at issue from BatchContext**, and the
  `stage_tile_done` bitmap bound (`N_MAX_TILE`) must cover worst-case expert skew. *Lean:
  `InitScoreboard` reads BatchContext for variable-extent stages.*

- **M4 — dep-satisfied predicate per dep-kind.** Only RowStripe is named today. Enumerate
  `StageDependency { None, RowStripe, ColStripe, Full }` and define the Waitlist predicate per kind
  over `stage_row/col_finished`. e.g. RowStripe row `r` ready ⟺ `stage_row_finished[s][r] ==
  stage_tile_cols[s]`. *Lean: closed enum for 5a; predicate is a small switch.*

- **M5 — unblock actor.** A worker bumps `stage_row_finished` on tile-done; who then promotes ready
  Waitlist entries → JobQueue? Extend `ScoreBoardWatcher` to scan (in-use scoreboards × stages ×
  waitlist) or add a dedicated DepDaemon. Now per-scoreboard → nested loop. OVERVIEW row 2 ("Data
  dependency (WaitList) → scoreboard") implies the watcher owns it. *Lean: extend ScoreBoardWatcher;
  measure scan cost before splitting out a daemon.*

Cross-ref: Step 4 `InitScoreboard` ([DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md) §3)
sizes per-stage extent from `dim_rule`; M3 adds the BatchContext-driven `expected` stamp on top.
