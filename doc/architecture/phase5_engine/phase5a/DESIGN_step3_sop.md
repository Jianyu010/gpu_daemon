# Phase 5a · Step 3 — SOP (per-node-kind procedure)

**Depends on:** Steps 1 (DataBlock pool + roles), 2 (Pipeline selects what's next). **Status:** not started.
**Implementation notes:** [IMPLEMENT_step3_sop.md](IMPLEMENT_step3_sop.md).
**Progress:** [PROGRESS_step3_sop.md](PROGRESS_step3_sop.md).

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
> integration and gives the §8 M1–M5 per-stage engine a *working* spine to extend rather than paper.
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
- `BlockRole` wiring (SOURCE/SINK/SCRATCH/PINNED) from Step 1; **pinned = held source**
  (residual). **No `Join` role** — D1.15 dropped the retained accumulator anchor; Recombine sums into
  an ordinary `B_FILLING` sink published `B_READY` on scoreboard completion (no `JoinMeta`/`B_RESERVED`).
- Pool-sizing / claim-discipline note (Step 1 §3, D1.5 finalized here).

### Out of scope
- The op *bodies* + their dim/weight descriptors (Step 4). Here a stage still names a `FuncType`
  (see §4 migration note).
- The *implementation* of the Gather fetch + Dispatch fan-out strategies (5b); Step 3 defines the
  **enums + the uniform JobIssuer hooks**, 5b fills the bodies.

## 2. Model — the block-set and the strategies

```cpp
// how sources are acquired / how the output is routed — data-dependent shapes
// live in BATCH metadata / the routing table, NOT as fixed integers (see §3).
// These enums name DATA-MOVEMENT TOPOLOGY, not per-model ops — a model is expressed by
// COMPOSING them (§9), so onboarding a new model adds registry rows, not scheduler code.

// FetchRule — fan-in topology (cardinality × selection), KEY-GENERIC.
//   Single            → claim 1 source block
//   GatherByKeyWindow → window-scan, claim N source blocks keyed by a generic tag
//                       (key = expert_id in MoE; seq-pos / KV-page in attention/decode — NOT "Expert"-specific)
enum class FetchRule  : uint8_t { Single, GatherByKeyWindow };

// FanoutRule — fan-out topology (locality × scatter pattern). Selects the wrapper out_mode (Step 4),
// NOT an N-job fan-out from the SOP. The SOP declares the LOCALITY CLASS only; the wrapper (WorkerOp)
// picks the TRANSPORT (P2P / RDMA / UB) from locality + runtime topology — transport is never in the
// SOP or JobIssuer (§9 fan-out tiering).
//   SingleSink   → 1 dst        (local or single-remote)                  WriteLocal / WriteRemote
//   BulkByDevice → remote: group rows by dest device; ≤ N_DEVICES bulk sends, 1 reception block / device
//   LocalScatter → local:  per-row scatter into per-key (per-expert) slabs (the regroup)
enum class FanoutRule : uint8_t { SingleSink, BulkByDevice, LocalScatter };

// Core/SDK boundary (layering). `SingleSink` resolves to the CORE out-writers WriteLocal/WriteRemote
// (transport, intra+inter-node — irreducible core; no SDK can synthesize it). `LocalScatter` /
// `BulkByDevice` are **declaration tags only**: core does NOT implement them. A regroup/dispatch
// WorkerOp realizes the pattern, calling the core MoveRow carry primitive (Step 1 §"Permutation") and
// WriteLocal/WriteRemote. The SOP *names* the topology; an SDK exemplar WorkerOp *implements* it.

// WeightSource — which weight ROLE the stages bind → (memory region, indexing).
// n_weights / offsets are the op's KernelDescriptor (Step 4). A weight role is a real distinct
// base-selection mechanism, so these stay role-named (NOT collapsed) — DenseWeight added so dense
// sublayers (every model's attention; whole non-MoE models) are first-class, not forced through SharedExpert.
//   None         → no weights (softmax, residual add, norm-without-affine)
//   RoutedExpert → ExpertWeight region, base selected by the block's key (expert_id)   [MoE routed]
//   SharedExpert → ExpertWeight region, fixed shared slot                              [MoE shared]
//   DenseWeight  → DenseWeightShard region, fixed per-layer base (shard_id reserves TP) [attn QKVO, dense MLP]
enum class WeightSource : uint8_t { None, RoutedExpert, SharedExpert, DenseWeight };

// JobHandlerMode — executor axis (D3.7). Does this node dispatch a compute worker, or is it a
// host-initiated DMA migration? Orthogonal to fetch/fanout/func — a HOST node still uses WriteRemote
// (same stamped dest); only WHO executes differs. Default WORKER (every existing SOP unchanged).
//   WORKER → generic issue path (JobQueue / WaitList / worker dispatch).
//   HOST   → JobIssuer issues NO compute job; posts a WriteRemote host-transport to the dedicated
//            JobHandling host-action queue; completion is the host B_READY/B_CLEANED status-flip
//            (Model B, no handshake), not a worker-finished count.
// RESERVED in 5a (runs WORKER only); realized 5b (scheduled KV migration). WorkerOP (Step 4) untouched.
enum class JobHandlerMode : uint8_t { WORKER, HOST };

struct SOP {
    uint16_t n_stages;
    StageDirective stage[MAX_PIPELINE_STAGES];   // op + dep + KernelParams (existing struct; see §4)

    // block-set (STATIC compute structure) — claimed all-or-nothing at issue
    uint8_t n_pingpong;     // transient scratch ring depth (default MAX_BARRIER_FREE_DEPTH+1)
    uint8_t n_pinned;       // long-lived intermediates (residual h1, gate weights)

    // data-dependent shape (counts come from batch metadata / routing table at issue — §3)
    FetchRule    fetch;     // Single | GatherByKeyWindow
    FanoutRule   fanout;    // SingleSink | BulkByDevice | LocalScatter → selects wrapper out_mode (Step 4)
    WeightSource weight_src;// which weight set the stages bind (count/offsets are Step-4 descriptor)
    JobHandlerMode handler{JobHandlerMode::WORKER}; // WORKER issue vs HOST migration (D3.7; reserved 5a)
};

__device__ const SOP* SopFor(BlockClass c);   // table lookup, not switch(FuncType)

// Recombine rule (used by Combine-like SOPs; 5b wires first clients).
// These are SOP/deployment semantics, not Pipeline or DataBlock special cases.
// Recombine = gather contributions for a key + sum into an ordinary B_FILLING accumulator,
// published B_READY on scoreboard completion. No retained anchor / reserved status (D1.15).
enum class CombineKeyRule  : uint8_t {
    SeqKey,           // contribution key is seq_id / DestRoute dest (the common case)
    TileKey           // key is output tile coordinates (TP / tiled partition joins)
};
enum class CombineOp       : uint8_t {
    Sum,
    WeightedSum,
    SliceAssembleThenSum   // place partition slices by slice metadata, then sum overlapping slices
};
enum class EmitRule        : uint8_t {
    EmitForwardBlock  // publish a B_READY output block; destination (origin=zig-zag / forward) is DestRoute addressing
};

enum class OutputPcPolicy  : uint8_t {
    DefaultNext,          // Pipeline stamps steps[src.pc].next_pc (normal advance)
    RecirculateCurrent    // Pipeline stamps src.pc on a fresh retry/regroup carrier
};

struct CombineRule {
    CombineKeyRule key_rule;      // contribution -> accumulator row/tile
    CombineOp      op;            // how contribution sums into the accumulator
    EmitRule       emit;          // publish completed result; realized by ReadyEmitSelector
                                  // (per-sequence ready rule — mechanism deferred to M3/§8, not in 5a)
    uint16_t       expected_static; // 0 means derive dynamically (BatchContext / routing metadata / TP config)
};

// Binding: implementations carry this as an optional/default SOP.combine_rule;
// non-Recombine SOPs leave it empty.
```

`expected_static` is intentionally narrow (`uint16_t`) because it seeds static branch counts such as
`tp_degree`, fixed residual/shared branches, or fixed `top_k`; dynamic values use SOP-owned runtime
metadata. `TileKey` is for tile-parallel combination (for example TP output tiles). "Return home" vs
"forward" is **destination addressing** (`DestRoute`), not a separate emit kind. The per-sequence ready
signal that gates the attention boundary is the correct firing unit but its **mechanism is deferred**
(D1.15 / D2.12); 5a's combine publishes on scoreboard completion (`finished == expected`, M3).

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
| Route+Dispatch | Single | **BulkByDevice** | 1 | bulk `WriteRemote`, ≤ `N_DEVICES` sends (one reception block per **used** dest device; unused = explicit null ref) |
| GatherGroup (`Reception`→`ExpertGrouped`) | **GatherByKeyWindow** | **LocalScatter** | **N** reception blocks (window scan) | per-expert dense slabs (local) |
| ExpertFFN (`ExpertGrouped`) | Single | SingleSink | 1 (the dense slab) | 1 |
| Recombine / Combine | Single or GatherByKeyWindow | SingleSink or **BulkByDevice** | contribution blocks selected by key | destination-side accumulate into a `B_FILLING` sink + publish on completion |
| Legacy / plain compute | Single | SingleSink | 1 | 1 |

Disentangling that keeps JobIssuer uniform (bulk-send/local-regroup dispatch):
- **Dispatch fan-out is NOT an SOP-level N-job fan-out.** The Route+Dispatch SOP issues **normal
  tiles**; `FanoutRule::BulkByDevice` tells the Step-4 WorkerOp wrapper to resolve one output
  target per used destination device and have workers write their rows directly into those destination
  tiles. JobIssuer never loops over experts; it only participates at the daemon boundary by claiming
  the used destination `DataBlock`s and stamping per-device output refs into the jobs/scoreboard. The
  Pipeline edge stays single (`route→ffn`). **No per-token remote atomic.** Workers use pointer+offset
  stores; the only remote atomics/status transitions are the daemon-level claim and publish path
  (JobIssuer CAS-claims usable remote blocks; SBW flips the used blocks to `B_READY`). Empty
  destinations must be represented by an explicit null/unused block-ref flag, not by allocating a
  scoreboard with `n_jobs_expected == n_jobs_finished == 0`; SBW must distinguish "unused destination"
  from "claimed but not issued/published yet." **Scope:** the **cross-device CAS-claim of remote destination
  blocks is a Step-5 PeerWrite/channel capability** — the Step-1 `FetchBuffer` CAS is **local-only**. In Step 3, `BulkByDevice`
  is **enum + JobIssuer-hook only (a stub)**; the actual remote claim + scatter body lands in Step-5 channel + 5b dispatch.
- **The regroup is a distinct SOP** (`GatherGroup`): its `GatherByKeyWindow` fetch collects the
  window's reception blocks; its `LocalScatter` out_mode scatters each row into the right **local**
  `ExpertGrouped` slab. Then **ExpertFFN** runs `Single`/`SingleSink` on each dense slab.
- **Combine is Recombine, not a TopK special case.** SOP declares a `CombineRule`: contribution key
  (`seq_id`/`DestRoute`, tile key), expected branches (`top_k`, `tp_degree`, shared/residual flags, or
  coverage mask), combine op (`weighted_sum`, `sum`, slice-assemble+sum), and emit rule. JobIssuer still
  claims fixed DataBlocks; it does not allocate a special arena. Contribution carriers **and the
  accumulator are ordinary DataBlocks** — there is **no retained anchor / reserved status** (D1.15). The
  accumulator is a `B_FILLING` sink (invisible to source/sink claims while filling); contributions sum into
  it over the gather window, and SBW publishes it `B_READY` on scoreboard completion (`finished ==
  expected`, M3). `ReadyEmitSelector` is the per-sequence emit hook; its **mechanism is deferred** — see §8.

JobIssuer becomes one path:
```
fetch(SOP.fetch)        → claim source(s)        // Single: 1; Gather: N from window scan
claim block-set         → n_pingpong scratch + n_pinned + sink(s)   (all-or-nothing)
tile + issue stages     → UNCHANGED machinery; stamp jobs with out_mode = fanout→{WriteLocal|BulkByDevice|LocalScatter}
stamp output pc         → Pipeline (Step 2; default next_pc, or SOP OutputPcPolicy recirculates a retry carrier)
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
- **SOP.`weight_src`** = *which weight ROLE* this batch binds → `(region, indexing)`, picking the **base
  pointer**: `RoutedExpert` (ExpertWeight region, indexed by the block's `expert_id`), `SharedExpert`
  (ExpertWeight region, fixed shared slot), **`DenseWeight`** (DenseWeightShard region, fixed per-layer
  base, `shard_id` reserves TP), or `None`.
- **Op `KernelDescriptor.n_weights`** (Step 4) = *how many matrices* a stage reads and at what offsets
  (e.g. GateUp reads `Wg@0, Wu@K*N`; Down reads `Wd@2*K*N`).

The earlier `WeightBindKind { None|PerExpertTriple|Shared }` is **removed** — it conflated the two.
`WeightSource` answers "whose weights"; the op descriptor answers "how many / where." Aligns D3.2.

### Operand resolution lives in JobDecoder (Step 3), not the worker (DECIDED 2026-06-25)

**The `JobDecoder` (this step's hook) RESOLVES and stamps every operand pointer; the WorkerOP body only
*consumes* them — it never knows weight-vs-activation.** This is what makes the worker the "lightweight"
layer the WorkerOP ABI wants (Step 4 stays a pure body + arity/dim descriptor + output-router).

- **Multi-input** (activation@activation, e.g. attention `Q@Kᵀ`, `S@V`): `JobDecoder` stamps `in[0]`,
  `in[1]` from the claimed DataBlocks (with offsets). The body just multiplies the two operand pointers
  it is handed.
- **Weight binding is PER-STAGE, resolved here:** each stage's weight role can differ (attention
  `QKV-proj = DenseWeight`; `scores`/`context = None`). So a single `SOP.weight_src` is **too coarse for a
  multi-stage SOP** — `JobDecoder` resolves the weight pointer **per stage** via `ResolveWeight(role, layer)`
  (role from the stage; `layer` from `steps[pc].layer_idx`) and stamps it. (`weight_src` remains the
  declarative *role* for single-weight-role SOPs / the MoE FFN; multi-stage SOPs resolve per stage.)
- **Governing principle (decided 2026-06-25): JobIssuer decodes EVERY knowable pointer; the worker is purely
  mechanical.** `JobDecoder` stamps **all** addressable operands — inputs, weights, **and the output TARGET
  ref** (the claimed local sink, or a peer reception block via Step-1 single-shot decode). The worker
  **decodes nothing**. The split is **address-decode (JobIssuer) vs mechanical-execute (worker)**, NOT
  input-vs-output. **The only execute-time residuals** (intrinsic, not pointer decoding): (a) `LocalScatter`'s
  **per-row destination slot** (the atomic `count` bump — data-dependent at write), and (b) the **transport
  primitive** (P2P/RDMA/UB) chosen from the locality tag `JobDecoder` stamped (§9 fan-out tiering: the Job
  carries the *where*, the wrapper picks the *how*). *(Historical note: the worker-side `FindExpertById` was a
  demo convention — left=data/JobIssuer, right=expert/worker — unified here to all-decode-in-JobIssuer.)*
- **What stays in Step 4:** the op's **arity/dim descriptor** (`n_inputs`/`n_weights`/`dim_rule` — passive
  metadata `JobDecoder` *reads* to know how many pointers to stamp + the worker reads for its arity), the
  **pure body**, and the **output-routing wrapper**. Step-4's `BuildTileCtx` no longer does input-resolve
  (that moved here) — it reads the pre-stamped input/weight pointers and resolves only the output. See
  [DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md) §1/§3.

> **`DenseWeight` added 2026-06-22.** Every model — including MoE Qwen — has **dense** sublayers:
> attention `W_{q,k,v,o}` and (in dense variants) the MLP bind a fixed per-layer base, neither routed nor
> shared-expert. Before this, dense weights had to masquerade as `SharedExpert`. The header already
> anticipated it (`WeightRef.expert_id` *"INVALID for dense tensors"*, `shard_id` reserves TP,
> `ResourceType::DenseWeightShard` — [buffer_types.cuh:267](../../../../include/buffer_types.cuh)). This makes
> dense layers first-class so a non-MoE model, or the attention half of an MoE model, needs no contortion.

## 6. Scratch / `ibuf` merge (decided 2026-06-16)

Scratch is no longer the device-global `ibuf` ring; it is DataBlocks the SOP **claims** (Step 1 merge).
- **Ping-pong (transient):** `n_pingpong` blocks, modulo-indexed `claimed_scratch[stage % n_pingpong]`
  (replaces `ibuf[stage%3]`). Default depth = `MAX_BARRIER_FREE_DEPTH+1`; an SOP may declare more
  (pool permitting) — so the old fixed ring depth is now a **default, not a hard cap** (reviewer §4).
- **Pinned (long-lived):** `n_pinned` blocks held for the SOP duration (residual `h1` = the held
  SOURCE). Never modulo-indexed.
  > **Naming clarification (added 2026-07-03).** `n_pinned` counts **work-pool blocks with SOP-duration
  > claim lifetime** (`BlockRole::PINNED`, "held source/intermediate"). It has **nothing to do with**
  > (a) terminal eligibility — a terminal-head SOP's sink is claimed from the terminal pool
  > (`N_TERMINAL`) and never counted here; `n_pinned = 0` is fine for any placement including terminal —
  > or (b) pinned **host** memory. A later cosmetic pass may rename it `n_held` to kill both collisions.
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

File-level edits, test commands, and implementation-only error behavior live in
[IMPLEMENT_step3_sop.md](IMPLEMENT_step3_sop.md).

## 7. Miscellaneous (resolved questions / decisions)

- **D3.1 — registry representation. RESOLVED 2026-06-25 → host-loadable descriptor TABLE; the *process*
    lives in compiled hooks + WorkerOPs.** *(Corrected 2026-06-25 after review pushback — an SOP is **NOT**
    pure data; that was an overstatement. Per §9 it has two halves.)*
  - **(A) Descriptor = DATA** (`{n_stages, stage[] (FuncType + dep + KernelParams), n_pingpong, n_pinned,
    fetch/fanout/weight_src enums, combine_rule}` — POD; `StageDirective` is **already** a host-command
    payload today, shipped by `SetPipeline`). This is what the `SopFor` registry stores; it is
    **host-loadable** into an HBM table over the command channel (same seqlock as `PipelineProgram`).
  - **(B) Strategy hooks = COMPILED CODE** (§9 part B): `ComputeTotalTile` / `JobDecoder` /
    `ReadyEmitSelector` — the **tiling + address math + iteration order**, plus the **WorkerOP kernels** the
    stages name. So the *process* (how tiles are enumerated/gated; fused iteration like FlashAttn) is
    **code**. In 5a these hooks are a **closed prebuilt library** (D3.4) selected by the descriptor's enums.
  - **JobIssuer is a generic DRIVER, compiled once, NEVER edited per SOP** (§9): it *invokes* the SOP's
    selected hooks; per-SOP behavior is the descriptor (data) choosing which compiled hook + WorkerOP runs.
  - **Recompile boundary, precisely:** composing an SOP from **already-compiled** hooks + WorkerOPs →
    host-load the descriptor, **no recompile**. Introducing a **new iteration/fusion mechanic or a new
    kernel** (e.g. the first attention SOP's FlashAttn WorkerOP, or a novel `JobDecoder`) → **compile + link**
    that code (5a) / register a callback (5b); the descriptor then references it by id. A *later* model
    reusing that compiled op family → **data only**.
  - **`{SOP, WorkerOP}` are co-designed** (§1/§2): registering an op family = register the SOP recipe (data)
    **and** the WorkerOP bodies it names (code).
  - **"Host-loadable" = the loading mechanism for the descriptor table** (host fills it at runtime), **NOT**
    "SOPs are pure data" and **NOT** a memory tier (table lives in HBM; pinned-vs-HBM is unrelated).
  - **Bring-up:** the slice's identity SOP may ship as a **compiled bootstrap entry** first, ABI shaped so the
    host-loadable loader drops in later (IMPLEMENT §A/C).
- **D3.4 — fetch/fanout extensibility. RESOLVED 2026-06-22 (§9).** Enums for 5a, framed as a **closed
  library of named prebuilt `JobDecoder`/`out_mode` strategies** (closed credit-bound reasoning, no
  device-side indirect calls). 5b promotes the enum to a registered **callback table** with the generic
  driver loop unchanged — the enum is the closed instantiation of the same callback contract, not its
  opposite. So no re-litigation needed if 5b adds a movement shape.
- **D3.5 — Gather window owner + issue model. RESOLVED 2026-06-25 → conditioned fetch in JobIssuer's fetch
  step; stream issuance per fetched block (no window-close issuance barrier).** The gather is a
  **conditioned, repeated fetch** in JobIssuer's existing fetch step (no new daemon/Aggregator): besides the
  **universal/highest-pc `Single` fetch**, JobIssuer offers a **`GatherByKeyWindow` conditioned fetch** =
  scan for `B_READY` blocks matching `{pc, key}` (key = `expert_id` in MoE, seq/KV-page in attention).
  - **Issue model = streaming, not batch-at-window-close:** each fetched block's scatter jobs (`LocalScatter`
    into per-`key` `ExpertGrouped` slabs via the atomic `count` cursor) are **issued immediately** — rows
    append independently, so per-block scatter is safe to stream; no barrier holds issuance.
  - **The "window" is only (1) the fetch-loop TERMINATION** (watermark: stop gathering when no more same-`pc`
    `B_READY` arrives) **and (2) the slab-fill cap** (`count == max_batch` → overflow to next-window slab) —
    **not** an issuance gate.
  - **Window-close gates only the downstream `ExpertFFN` firing** (the `ExpertGrouped` slab must know it is
    complete — via `count == max_batch` or watermark); that is the `ExpertGrouped → ExpertFFN` boundary, a
    separate concern from the gather fetch. The scatter's `expected` (M3) is knowable up front from the
    routing histogram (`BatchContext.n_tokens_per_expert`), so streaming issuance + completion tracking
    compose cleanly.
  - So JobIssuer's **only** new capability is the **conditioned fetch**; body lands in 5b.
- **D3.6 — per-sequence re-batch: substrate+capability RESERVED in 5a, running SOP in PHASE 5b.** The
  attention boundary fires **per-sequence**: a sequence may enter the next attention only when **all its
  tokens** have completed Recombine (a per-`DataBlock` "all rows `B_READY`" fire is *wrong* — a recombine
  output block holds partial/mixed sequences). The MoE returns are token-shuffled, so restoring
  per-sequence order is an **attention-layer concern**. Split by the substrate-vs-realization rule:
  - **5a prepares the substrate + SOP capability:** the per-token `ContribCount{expected, arrived}`
    sidecar plus reset/arrive/ready primitive (Step 1), and the SOP hooks `CombineRule` /
    `ReadyEmitSelector` / gather-scatter + `OutputPcPolicy {DefaultNext, RecirculateCurrent}` (this step).
    These freeze so 5b adds no core fields; 5b still sets `expected` and supplies the running client.
  - **5b writes the running Attention re-batch SOP** (regroup-recirculate; design in
    [../phase5b/DESIGN_step8_sequence_ready_rebatch.md](../phase5b/DESIGN_step8_sequence_ready_rebatch.md)).
  **5a does not run it:** the MoE layer is verified by **injecting independent post-attention token
  vectors** (raw matrices, e.g. from `transformers`) and checking the **per-token** combined output, so
  there is no sequence to reassemble. 5a's combine publishes on plain scoreboard completion
  (`finished == expected`, §8 M3) — batch-cohesive.

  **Reduction (Windowed) SOP — the substrate capability the 5b combine SOP needs (specified 2026-06-30,
  Step-2 §5.9; clarified 2026-07-01, §5.9.0).** Regular vs Reduction SOP is a **per-`node_kind` registration
  choice** (`SopFor`), not a mode the substrate infers from "this is MoE" or "this is attention" — see
  DESIGN_step2 §5.9.0. As **5b registers them**, dispatch and combine land on **different boundaries**, and
  only combine is windowed:
  - **MoE dispatch → FFN, as registered: no data dependency** (per-token FFN) → a **regular** SOP behind a cross-device
    **budget** (the `recv_blocks[]` ring depth `X`; Step-2 §5.8). This *is* the D3.5 streaming gather —
    half-filled / split-sequence slabs are fine; no window, no timeout.
  - **Attn combine → Attn, as registered: strong data dependency** (sequence reconstruct + branch sum) → a **Reduction
    SOP** behind budget `Y`, decoupling **buffer lifecycle from SOP lifecycle**. The substrate hooks are all
    **existing reserved-inert fields** (no new `DataBlock` field): retained `B_FILLING` accumulators
    (`N_WORKS` sinks, never `B_DROPPED`); **`valid`** drives real-time per-row source drain
    (`popcount==0` → CLEAN + **restore the recv-budget**); **`contrib_count`** drives sink completion;
    window-close rolls a **partial source** back via **`OutputPcPolicy::RecirculateCurrent`** while a
    **partial sink stays a retained sink** (carried into the next window — *not* rolled to a source).
    Combine is **lossless** — a token is never dropped, so the §5.6.6 `B_DROPPED` drop is illegal here.
  - **Completion predicate** (the window-close the SOP owns, previously "deferred"): *all-branches-arrived*
    **OR** *sink-full* **OR** *timeout*. The recv-budget `Y` has a **correctness floor**
    `Y ≥ max in-flight sequence-groups` (lossless + bounded sinks ⇒ deadlock below it); **FIFO/oldest-first**
    is the same-`pc` tiebreak (anti-starvation for per-expert FFN blocks; bounds combine retention). The
    combine's `M_sop` is an **accounting carve-out** on the work-pool floor (Step-2 §5.9.4). The SOP *body*
    (grouping policy, timeout value) is the developer's; the substrate provides only budget + the windowed
    lifecycle. See [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §5.8–§5.9, D2.29–D2.34.
- **D3.7 — `JobHandlerMode {WORKER, HOST}` + host-initiated-DMA migration: capability RESERVED in 5a,
  running SOP in PHASE 5b.** A *scheduled*, route-known migration (KV prefill→decode handoff, HBM↔DRAM
  turn-boundary offload/reload — **data plane**, not Coordination, OVERVIEW §1) should move by a
  **host-initiated DMA**, not by workers doing bit-by-bit remote writes: a trivial bulk copy must not burn
  compute SMs that could run other jobs. **Fully expressible as a SOP, dev-authorable via the SDK by the end
  of Step 6**, with no scheduler redesign — only the additions below (D3.4 already anticipates "a movement
  shape added in 5b").

  **The executor axis — `enum JobHandlerMode { WORKER = 0, HOST = 1 }`** (SOP field, defaults to `WORKER`
  so every existing SOP is unchanged). It answers a question no existing field does — *does this node
  dispatch a compute worker at all?* — and is **orthogonal** to the rest of the descriptor, so it is a new
  1-bit discriminator, not a fold into an existing enum:
  - **Not `FuncType`** (compute-body identity): the only way to route a host move "through" a worker is to
    dispatch a worker whose body just posts and returns — which **occupies the very SM we are saving**.
  - **Not `FanoutRule`/`out_mode`** (= *where* output goes): a `HOST` node still uses `WriteRemote` (same
    pre-stamped dest). Only the *executor* differs — `(out_mode = where) × (JobHandlerMode = who executes)`.
    Folding executor into out_mode would multiply it (`WriteRemote_worker`/`WriteRemote_host`); one
    orthogonal bit is strictly cleaner.

  **JobIssuer fork (one branch, top of node handling):**
  - `WORKER` → the existing generic issue path (JobQueue / WaitList / worker dispatch).
  - `HOST` → **issue no compute job**; read the JobDecoder-stamped `WriteRemote` dest, build a host-transport
    descriptor `{src, dst, size, gpus, dst_status, src_status}`, enqueue it in the **JobHandling host-action
    queue** (below). No JobQueue/WaitList/worker dispatch.

  **Completion is decoupled (Model B — host lands a READY block, no handshake).** The host thread does the
  DMA, then flips **dst → `B_READY`** (the consumer device's WaitList fires like any producer→consumer
  dependency) and **src → `B_CLEANED`** (the source block reclaims). JobIssuer **does not wait** — no coupled
  `done` gate, no cross-device prefill↔decode handshake; the host is "just another producer" satisfying the
  destination's normal block-status dependency. Compute-then-ship decomposes into two pipeline nodes — a
  `WORKER` compute node → a `HOST` migrate node — so the binary mode suffices (no hybrid).

  **Dedicated JobHandling host-action queue (mimics coordination, but isolated).** *Scheduled* moves must
  not share a FIFO with *negotiated* coordination work (OVERVIEW §1) — a burst of either would head-of-line
  the other. So **reuse the coordination host-action mechanism (pinned ring + per-device host thread +
  async DMA + status flip) as a second, isolated instance owned by JobHandling** — not a new mechanism, a
  new instance + its own per-device thread. Governed by the existing **Host-I/O backpressure** (OVERVIEW
  §1.5 throttle #5): queue-full → JobIssuer defers. **WorkerOP (Step 4) is untouched** — `HOST` is the
  deliberately compute-free path around it.

  **Dev consistency (JobIssuer validates, cheap asserts):** `HOST` ⇒ names **no** `FuncType`, **must** carry
  a `WriteRemote` dest, completes on the **host status-flip** (not a worker-finished count); `WORKER` ⇒ must
  name a `FuncType`. Split by the substrate-vs-realization rule:
  - **5a reserves the capability (inert):** the `JobHandlerMode` field, the JobIssuer `HOST` branch, and the
    isolated host-action queue instance are designed-in; 5a runs only `WORKER` SOPs.
  - **5b writes the running migration SOP** (PD KV handoff / offload-reload; realization in
    [../phase5b/OVERVIEW.md](../phase5b/OVERVIEW.md)).

## 8. Marks — scoreboard stage-tracking (DESIGN CLEARED 2026-06-25; wiring pending)

**Why this section exists.** Per-SOP issuance means JobIssuer now issues a whole **stage list** per
batch (ExpertFFN = `GateUpSwiGLU`→`Down`, RowStripe dep), not one job per WorkerOp. Consequence: each
`ScoreBoard` must track **per-stage** progress for tile-level sync and inter-stage unblock. The struct
([buffer_types.cuh:374](../../../../include/buffer_types.cuh)) is **already stage-indexed**
(`current_stage`, `n_stages`, `stage_jobs_expected/finished[]`, `stage_row_finished[][]`,
`stage_col_finished[][]`, `stage_tile_done[][]`, `stage_snapshot[]`) — so the foundation holds; the
gaps below are **policy/ownership**. **DESIGN CLEARED 2026-06-25** — M1–M5 are all **decided**, mechanisms
specified below; the scoreboard struct is already stage-indexed, so these are **wiring/ownership calls, not
new fields**. What remains is **implementation wiring** (tracked in
[PROGRESS_step3_sop.md](PROGRESS_step3_sop.md)), plus three items that resolve at wiring/measurement time —
**not design gaps**: (i) M2 — exact `n_pinned` capacity accounting when the pinned block *is* the held
source (the conservative count is safe — never deadlocks); (ii) M2 — whether the flat `n_jobs_*` counter is
kept as a Σ-derived cache or retired (cosmetic); (iii) M5 — measure scan cost before optionally splitting a
dedicated `DepDaemon` off `ScoreBoardWatcher` (perf escape hatch). So this section is **no longer "not yet
ultra-designed"** — it is decided.

> **Terminology (a stage = one WorkerOP).** An **SOP** is an ordered list of **stages**; **each stage is
> one WorkerOP body** (e.g. ExpertFFN = stage 0 `GateUpSwiGLU` → stage 1 `Down`). A **tile/job** is one
> worker invocation of a stage. So "per-stage" below means **per-WorkerOP-within-the-SOP**.

- **M1 — issue model: eager + tile-gated. DECIDED 2026-06-25.** Issue *all* stages' jobs at once;
  stage-`s+1` tiles park in the Waitlist keyed on the producer's per-stage progress
  (`stage_row_finished[s][r]` / `stage_col_finished[s][c]`) and promote as tiles clear. Stage-by-stage
  full-barrier issue is **rejected** (collapses RowStripe to a barrier, wastes the per-row/col arrays).
  **WaitList key granularity = (stage, row|col)** per the dep kind (M4). This is the existing code path
  (`try_enqueue_waiting` → `PromoteReadyWaitingJobs`).

- **M2 — counters + credit accounting. DECIDED 2026-06-25 (two distinct questions, per review).**
  - **(a) Completion counters — per-stage is AUTHORITATIVE.** Job-handling **needs** per-stage counters:
    tile-gated unblock (M1) is impossible without them (a stage-`s+1` tile waits on stage-`s`'s per-row/col
    progress). So `stage_jobs_finished[s]` / `stage_row_finished[s][r]` are the source of truth; the flat
    `n_jobs_*` becomes a derived convenience (Σ over stages) or is retired. **Batch-complete** (the
    credit-release trigger) = **last stage done**: `stage_jobs_finished[n_stages-1] ==
    stage_jobs_expected[n_stages-1]` (+ workers idle) — generalizing today's flat `CheckJobDone`.
  - **(b) Credit — reserve the SOP block-set up front, decrement by its size.** Aligned with the
    all-or-nothing block-set claim (§6): before issuing **any** job, JobIssuer claims the SOP's full
    block-set (`n_pingpong` scratch + `n_pinned` + sink). For a 2-stage tile-gated matmul (`H=A@B` then
    `O=H@C`) that is **2 `B_CLEANED` blocks reserved** (scratch `H` + sink `O`; the source is the consumed
    `B_READY` input), all-or-nothing, before issuance. **Subtle difference from the prior wording (resolved
    to your model):** Step-1 §3d specified the credit as a **per-batch scalar** (`credits−1`, with `K_max =
    floor((cap−reserve)/per_batch_demand)` pre-dividing by demand). **Adopted instead:** the credit is a
    **per-pool free-pipeline-block budget**; a block-set claim decrements it by the **actual set size**
    (`credits −= n_pingpong + n_pinned + n_sink`) and batch-complete returns it. This **merges**
    admission-credit and block-set-claim into one all-or-nothing reservation and — unlike a scalar `K_max`
    — handles **heterogeneous per-SOP demand** (attention vs FFN nodes) exactly, no worst-case
    over-provisioning. Load-time floor becomes "`cap−reserve ≥ the largest single SOP block-set`". (Step-2
    may wire the scalar stub as bootstrap; **Step-3 refines to this per-block budget.** Step-1 §3d carries
    the same refinement note.)
  - **Reconciled to Step-2 §5.7.1 reservation (2026-06-30).** "Decrement by block-set at the claim, return
    at batch-complete" is realized as **reserve the suffix-max peak once at `term_in` admission**, not a new
    global decrement per SOP. The budget is `free = N_WORK_SLABS − Σ reserve_peak[remaining] − Σ carve-outs`;
    a **mid-pipeline** SOP claims its block-set by **indexing the batch's pre-reserved `ReservedSet`**
    (§5.6.5), never a fresh global claim (a mid-flight global claim is hold-and-wait = the killed deadlock,
    D2.17). `reserve_peak` shrinks as the batch passes its peak node (early free); batch-complete releases
    the whole set. The load-time floor gains a **combine carve-out** term:
    `cap_work ≥ combine_M_sop + one local reserve_peak` (Step-2 §5.9.4). See
    [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §5.7, D2.28.

- **M3 — data-dependent sizing: SOP-owned hook, NOT JobIssuer logic. DECIDED 2026-06-25 (your instinct).**
  JobIssuer does **not** bake "how many jobs are coming." The count is the SOP developer's
  **`ComputeTotalTile(BatchContext) → tile_count`** strategy hook (§9) — static SOPs derive it from
  `dim_rule`; dynamic SOPs (`GatherByKeyWindow`/`BulkByDevice`) read `BatchContext.n_tokens_per_expert`.
  Workers already take **per-tile size from the `Job`** (no whole-DataBlock hardcoding), so SOP devs build
  whatever shape they want via the SDK. **The one irreducible substrate ownership:** the scoreboard still
  needs a per-stage **`expected`** to detect completion (SBW fires on `finished == expected`), so JobIssuer
  **stamps `stage_jobs_expected[s]` from the hook's return at issue**, and the arrays stay
  **upper-bound-sized** (`N_MAX_TILE` covers worst-case skew) so any dynamic count fits. So: count *logic* =
  developer's hook; count *plumbing* (stamp + upper-bound arrays) = substrate. Nothing else is baked.

- **M4 — dep predicate per kind: closed enum. DECIDED 2026-06-25.** Closed 5a enum; predicate is a small
  switch over the producer's per-row/col progress. **Live enum = `StageDependency {TileLocal, RowStripe,
  CrossStripe, FullBarrier}`** ([buffer_types.cuh:29](../../../../include/buffer_types.cuh)) — reconcile the
  earlier `{None, ColStripe, Full}` wording to these (`TileLocal`≈1:1/"None", `CrossStripe`≈row+col,
  `FullBarrier`≈"Full"). Predicates + representatives:

  | dep | consumer tile ready when… | representative |
  |---|---|---|
  | `TileLocal` | producer tile `t` done (`stage_tile_done[s][t]`) | elementwise / activation / residual-add / RoPE-in-place — consumer tile ← producer tile (1:1) |
  | `RowStripe` | producer **row-stripe** `r` done (`stage_row_finished[s][r] == stage_tile_cols[s]`) | producer consumed as the **LEFT/A** operand of the next matmul (reads full rows) — e.g. `H` in `O=H@C`; row-wise norm feeding a matmul |
  | `ColStripe` | producer **col-stripe** `c` done (`stage_col_finished[s][c] == stage_tile_rows[s]`) | producer consumed as the **RIGHT/B** operand (reads full columns) — e.g. `H` in `O=C@H` |
  | `CrossStripe` | **both** row-stripe `r` **and** col-stripe `c` done | consumer tile needs the producer as **both** operands / a 2-D-reduced tile |
  | `FullBarrier` | whole producer stage done (`stage_jobs_finished[s] == stage_jobs_expected[s]`) | **softmax** (row/global max+sum), RMSNorm/LayerNorm statistics, global-max→normalize, any produced scalar the next stage needs |

  (Code implements `TileLocal`/`RowStripe`/`CrossStripe`/`FullBarrier` in `IsWaitingJobReady`,
  [scheduler_daemons.cu:558](../../../../src/scheduler_daemons.cu); **pure `ColStripe` is not in code yet** —
  it is the col-only half of `CrossStripe`, add when a right-operand-only dep first appears.)

- **M5 — unblock actor: ScoreBoardWatcher (the daemon, NOT the queue). DECIDED 2026-06-25.** Your
  question — "`JobQueue` is a struct, how does it promote?" — is exactly right: the **queue is passive
  storage**; the **`ScoreBoardWatcher` daemon is the actor**, and this is **already in code**.
  `ScoreBoardWatcher` → `PromoteReadyWaitingJobs(sb)`
  ([scheduler_daemons.cu:587](../../../../src/scheduler_daemons.cu)) scans `sb->waiting_list` (parked
  stage-1+ jobs; `JobWaitingList = JobQueue`), tests `IsWaitingJobReady` (the M4 per-dep predicate,
  [scheduler_daemons.cu:558](../../../../src/scheduler_daemons.cu)), and on ready pushes the job into
  `d_config.pq[worker]` (the per-worker `PromotionQueue`); workers drain `pq` before `jq`. So: worker bumps
  `stage_row_finished` on tile-done → SBW's next scan promotes the now-ready waitlist entries → `pq` →
  worker. M5 = **extend this existing SBW loop** (wire the M4 predicates), not a new `DepDaemon`; measure
  scan cost (in-use scoreboards × stages × waitlist) before splitting one out.

Cross-ref: Step 4 `InitScoreboard` ([DESIGN_step4_workerop_abi.md](DESIGN_step4_workerop_abi.md) §3)
sizes per-stage extent from `dim_rule`; M3 adds the BatchContext-driven `expected` stamp on top.

## 9. What the SOP encodes vs what JobIssuer does (descriptor vs backend)

The SOP is a **descriptor that parameterizes a generic JobIssuer** — JobIssuer is a driver, **not a
tiling machine**. The current hardcoded JobIssuer *is* the `Legacy` SOP's logic inlined; Step 3 lifts
that logic out into the registry so the driver body becomes op-agnostic. SOP content splits in two:

**(A) Declarative descriptor — what the backend's INVARIANTS reason about.** Must be data (or a rule
that yields a *bound*), because TAPID's safety machinery reads it directly:

| Field | Backend invariant it feeds |
|---|---|
| block-set (`n_pingpong`, `n_pinned`, sink count) | all-or-nothing claim + **admission credit / deadlock-freedom** (§6) — must be bounded at issue |
| stage DAG + per-edge `StageDependency` | scoreboard init + the M1–M5 unblock engine (§8) |
| `weight_src` | base-pointer bind (§5) |
| `fanout` **locality class** | routing / credit accounting (fan-out tiering below) |

**(B) Strategy hooks — op-specific MECHANICS the generic driver invokes.** This is the tiling/address
math, lifted out of JobIssuer:

- `ComputeTotalTile(BatchContext) → tile_count` — static ops derive it from `dim_rule`; data-dependent
  ops (Gather/Dispatch) read `BatchContext` (M3).
- `JobDecoder(tile_idx, BatchContext, claimed_blocks) → Job` — the per-tile recipe: which source
  rows/cols, which output region, which scratch (ping-pong modulo), `out_mode` from `fanout`.
- `ReadyEmitSelector(ctx, claimed_blocks) → ready sequences + output block(s) + OutputPcPolicy` — used
  only by Recombine emit/re-gather SOPs. It selects sequences whose contributions are all in (the
  **per-sequence** ready rule) and publishes their accumulator output `B_READY`. Ready cohorts use
  `DefaultNext`; retry/regroup carriers use `RecirculateCurrent`, which Step 2 resolves into `pc_out =
  src.pc` on a fresh output block. This is the Step-3 hook Step 2 §5.4 refers to; it is not a new
  `FetchRule` enum value. **Its concrete mechanism (the per-sequence completion signal + packing policy)
  is deferred — see §8;** 5a's combine publishes on plain scoreboard completion.

The driver is then uniform for every op:
```
SopFor(node_kind)                         // load descriptor (A) + hooks (B)
claim block-set                           // from (A) sizes — all-or-nothing, on a free admission credit
InitScoreboard                            // from (A) DAG + M3 BatchContext stamp
for t in 0 .. ComputeTotalTile(ctx):      // hook (B)
    stamp JobDecoder(t, ctx, claimed)     // hook (B) — JobIssuer never knows the op's shape
stamp output pc                           // Pipeline (Step 2; default next_pc unless SOP emit recirculates)
```

**Matmul, concretely (the reference case).** `SOP(generic_matmul)` = `{ block-set: 1 sink; deps: none;
weight_src: DenseWeight; ComputeTotalTile = ⌈M/BM⌉·⌈N/BN⌉; JobDecoder: t → (A row-block, B col-block,
C out-tile); WorkerOp → GEMM }`. Pipeline node reads `generic_matmul` → driver loads this → loops the
decoder → done. Nothing op-specific lives in JobIssuer.

**Enum vs callback (resolves D3.4).** `FetchRule`/`FanoutRule` are a **closed library of named prebuilt
`JobDecoder`/`out_mode` strategies** for 5a — equivalent to "pick a decoder by id", with closed
reasoning about claim/credit bounds and no device-side indirect calls in the scheduler. The open-
extension path (5b, if a new movement topology appears) **promotes the enum to a registered callback
table**; the driver loop above is *unchanged*. So "JobIssuer's body is never edited" holds under both
regimes — the enum is the closed instantiation of the same callback contract.

**Fan-out tiering (resolves comment: who owns transport).** Three tiers, transport pushed to the edge:

| Tier | Owns | Content |
|---|---|---|
| **SOP** (declarative) | fan-out **locality class** | `FanoutRule` → `{SingleSink \| BulkByDevice \| LocalScatter}` |
| **Job** (JobDecoder output) | **resolved destination** | locality tag `{local \| intra_node \| inter_node}` + target ids (device / local slab) |
| **WorkerOp wrapper** | **transport mechanism** | P2P copy / RDMA / UB put — chosen from locality tag + runtime topology |

So the executor (worker), not JobIssuer, performs the send, exactly as proposed: the Job carries the
*where* (locality + targets), the WorkerOp picks the *how* (P2P/RDMA/UB). Transport choice is **never**
in the SOP or JobIssuer — swapping NVLink-P2P for RDMA changes only the wrapper, no scheduler edit.

**The boundary, stated once:** *declarative iff a backend invariant (claim, credit, scoreboard,
routing) must reason about it; a hook iff it is op-specific address math or transport.* Invariant-
bearing facts stay data so the backend can prove safety; mechanics are pluggable.

**Decomposition is not constrained — only declarations and mechanisms are (added 2026-07-03).** The
fused route-then-write dispatch (§3, Step-2 handoff) is the **promoted exemplar**, not a grammar rule. A
developer may legally split it into a `Router` compute SOP (`Single`/`SingleSink`, local sink carrying
`DestRoute` sidecars) followed by a `Dispatch` movement SOP (`Single`/`BulkByDevice`, trivial move body) —
the SOP axes are orthogonal, and D3.7's `HOST` executor already *mandates* exactly this two-node
compute→ship decomposition for host-DMA migration. The split pays its cost honestly (one extra local sink
in `reserve_peak`, one extra HBM roundtrip, one extra scoreboard/issue round) and requires its **own
layer-shape template id** with a matching budget derivation (Step 6 §2.6 — the body+budget pair is atomic
per id, so a split ordering can never borrow the fused shape's budgets). The substrate's invariant
machinery proves safety from the *declared* descriptors either way; it never cares which decomposition was
chosen. Hard lines are below the grammar: no dev-owned status flips, no bypassing claims, no raw
transport, no per-token remote atomics reintroduced through a custom body.

## 10. Model fit — FlashAttention mapping + Qwen

### FlashAttention is one WorkerOp, NOT one worker per layer

The fear ("FA monopolizes the GPU / SRAM, so one worker runs a whole attention layer at ~1%
efficiency") rests on a misread of FA's parallelism. Corrected:

- **FA's working set is per-CTA, not whole-GPU.** FA tiles `Q` into **row-blocks**; one CTA takes one
  query row-block and **streams** `K,V` column-blocks, keeping a running `(m_i, l_i, O_acc)` —
  per-query-row max, sum, accumulator — in **registers/SRAM**. Its resident set is `{Q block, current
  K/V block, accumulators}` — tiny, fits in one CTA's shared memory. It does **not** need all of HBM.
- **The only roundtrip FA removes is the `N×N` score matrix `S = QKᵀ`** — never materialized in HBM.
  `K,V` are still read from HBM (once per query block); the projections `W_{q,k,v}` are still separate
  GEMMs writing `Q,K,V` to HBM. FA is not "no roundtrips"; it is "no `S` roundtrip."
- **Softmax max is per query ROW, not a global HBM value with a grid sync.** Each output row owns its
  own softmax over the keys; the reduction runs **along the key dim, inside the CTA**, via the online
  rescale. There is **no grid-wide sync point** — `(batch, head, query-block)` are fully independent.
  (The mental model of "one HBM max updated by all SMs" is the misconception — that would force the
  global sync TAPID's multi-grid scar warns against; FA deliberately avoids it.)

**TAPID mapping = the standard tiled-kernel mapping.** One `Job` = one `(head, query-row-block)` output
tile; the worker runs the inner `K/V` streaming + online-softmax loop **internally**. With
`batch × heads × query-blocks` independent jobs, occupancy is full — same shape as one-job-per-GEMM-
output-tile. **Yes: each FA query-block-CTA wires to one TAPID worker, exactly the no-special-
optimization mapping.** Efficiency is not 1%.

**Attention SOP granularity** (don't fuse across node boundaries):
```
[QKV-proj GEMM(s)]  --Full-->  [FlashAttn-core (fused, RoPE in prologue)]  --RowStripe-->  [O-proj GEMM]
   weight_src=DenseWeight          weight_src=None (reads Q + streams K,V)        weight_src=DenseWeight
```
- The `proj → core` edge is `Full` (a core query-block needs its `Q` rows **and all** `K,V`) → a stage
  barrier; the **intra-core softmax reduction lives inside the worker**, invisible to the SOP. So FA
  needs **no new `StageDependency`** — the live `{TileLocal, RowStripe, CrossStripe, FullBarrier}` (M4)
  already covers it (the `proj → core` edge is `FullBarrier`).
- The all-to-all the user traced is **not** part of this node — it is the *Dispatch* SOP's fan-out, a
  separate Pipeline node downstream of the router. Each sublayer is its own SOP; Pipeline (Step 2)
  chains them. Do not fuse across the all-to-all.
- **KV-cache:** prefill → `K,V` are in-batch transient (Scratch/Pinned). Decode (**5b**) → FA-core's
  inner loop streams `K,V` from the **paged** cache; `fetch` becomes `GatherByKeyWindow(key = KV-page)`.
  Same WorkerOp shape. Substrate reserved (`kv_loc`, `ResourceType::KVBlock`, PagedHBM) — keep `Pinned`
  lifetime distinct from KV-cache lifetime so 5b slots in without reworking claim discipline.

### Qwen is MoE (and still needs `DenseWeight`)

Qwen3's flagship line is **MoE** — fine-grained routed experts + a **shared expert** + top-k routing
(the `A`-notation, e.g. total-`A`active, is exactly active-vs-total params); small **dense** variants
also ship. So "Qwen is MoE" is correct for the large models. **But every MoE Qwen layer still has a
dense attention block (`W_{q,k,v,o}`) + RMSNorm** — so `DenseWeight` (§5) is needed regardless of
MoE-ness; it is not a "dense-model-only" concession.

A Qwen MoE layer composes entirely from the existing vocabulary + `DenseWeight`:
```
AttnIn/QKV-proj (DenseWeight) → FlashAttn-core → O-proj (DenseWeight) → RMSNorm → Router
  → Dispatch (BulkByDevice) → GatherGroup (GatherByKeyWindow / LocalScatter)
  → ExpertFFN (RoutedExpert) ‖ SharedExpert → Combine (BulkByDevice) → residual
```
No new fetch/fanout/dep topology — onboarding Qwen is **registry rows + WorkerOp kernels**, zero
scheduler edits. The only thing that would force genuinely new design is a new *data-movement
topology* (transformer → diffusion), which is the line we intend to draw.
