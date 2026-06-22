# Phase 5a · Step 2 — Pipeline (flat program + `pc`)

**Depends on:** Step 1 (DataBlock carries the `pc` program counter — a flat-program index; pools + CAS + sidecars).
**Status:** DESIGN in progress on branch `phase5a_step2`. Implementation not started.
**Implementation notes:** [IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md).
**Progress:** [PROGRESS_step2_pipeline.md](PROGRESS_step2_pipeline.md).

> **Reading order.** §2 (boundary model), §5 (advancement & scheduling), and §6 (registration/update) are
> the consolidated design decisions. §3 (cross-device PC continuity) is **PROPOSED, not finalized** —
> flagged inline. The registration/update protocol in §6 is a **generalization of machinery that already
> exists in code** (seqlock + per-batch snapshot); the code facts and exact call sites live in the
> IMPLEMENT doc.

---

## 1. Scope

Introduce the **Pipeline** — the global model *program*, distinct from per-stage execution (SOP, Step 3)
and per-tile compute (WorkerOP, Step 4). It is a **flat program over steps**: given a buffer's current
**`pc`**, it yields the **successor `pc'`** (`steps[pc].next_pc`, default `pc+1`). This is what tells the
runtime **what to run next** after one SOP completes — the whole forward pass laid end-to-end,
terminating on a `TERMINAL` step (no layer-loop; repeated layers are a load-time fold, §4).

**This step is a generalization, not new infrastructure.** Today a single linear `PipelineDescriptor`
(one stage list applied to *every* buffer, [buffer_types.cuh:82](../../../../include/buffer_types.cuh))
is already registered host→device over a `HostCommandQueue`, updated under a **seqlock**, and read by
JobIssuer as a **per-batch frozen snapshot** (§6). Step 2 keeps all of that machinery and changes only
the **shape of the registered object**: from a flat stage list to a **flat `pc`-indexed program**
(`steps[]`, with foldable replay for repeated layers, §4), plus the **issue-time successor stamp**. The
per-step "how" moves to SOP (Step 3); the per-tile "how" moves to WorkerOP (Step 4).

**Overview correspondence.** OVERVIEW §1.2 / §2 name the Pipeline as "global / injected — a program over
SOP entries." This step realizes that as a flat `PipelineProgram` (`steps[]`) + a device-side
`program[pc]` lookup + the successor stamp in JobIssuer, layered on top of the existing registration
channel.

### In scope
- `PipelineProgram`: a flat `steps[]` array (each `{node_kind, layer_idx, next_pc, flags}`), loaded once
  host→device over the **existing** `HostCommandQueue` (§6); folded-replay registration unrolled at load.
- Device-side `program[pc] -> {node_kind, layer_idx, next_pc}` lookup (O(1) array index).
- JobIssuer stamps the **output** DataBlock with `pc'` at `InitOutBuffer` time (the "successor stamp");
  `steps[pc'].flags` also selects the sink's **meta-pool** (Step 1 §3c).
- Successor advance (`pc → next_pc`) + terminal handling (`TERMINAL` step → output head / done).
- Reuse the seqlock + per-batch snapshot freeze (§6) for the program object, unchanged in mechanism.
- Generalize load-time validation (§6.4): registered `node_kind`s + in-range `next_pc`, terminal
  reachability, `K_max ≥ 1` (Step 1 §3d).
- Single `next_pc` successor only (default `pc+1`); data-dependent fan-out stays **inside** SOPs (Step 8).

### Out of scope
- The SOP recipes themselves (Step 3); validated here with **dummy SOPs**.
- Fan-out / dispatch mechanics (Step 8) — `route → dispatch` is a single `next_pc` step here.
- Multi-program / speculative paths.
- Cross-device graph-swap drain (§6.6) beyond reserving the quiesce hook; 5a loads one program at
  bootstrap.

### 1.1 Abstraction boundary — what Pipeline provides vs what Step 8 instantiates (anti-hardcoding)

Step 2 builds a **model-agnostic substrate**, not an MoE layer. MoE is the *first client* (Steps 5–8),
not the abstraction. The load-bearing guarantee: **the runtime daemons (`JobIssuer`, `SBW`,
`PersistentCore`) never branch on node identity** — they are table-driven (`SopFor(node_kind)`,
`program[pc]`, `next_pc`). No MoE constant (`top_k`, gate weight, `expert_id`, `N_DEVICES`)
lives in the Pipeline/substrate; all of it lives in registered SOPs/WorkerOPs (Step 8) and the loaded
program.

| Pipeline / substrate provides (generic) | Step 8 (MoE) instantiates |
|---|---|
| flat `program[]` (`steps[]`), `program[pc]` + `next_pc`, successor stamp | the specific node_kinds `AttnIn/NormRoute/Dispatch/ExpertIngress/CombineIn/OutputHead` — **SDK-registered ids, not core control-flow** |
| `pc` program counter; two-level unblock (§5.2); modes T/L/P (§5.3) | which boundaries the MoE program has; which mode the workload picks |
| enumerability discriminator (§2.1); seqlock registration (§6); folded-replay unroll (§4) | the layer count, the repeated-block body |
| replicated-program handoff: sender stamps destination `pc'` (§3) | `Dispatch/Reception/ExpertGrouped` as the example handoff node_kinds |
| **data-dependent re-gather** (§5.4): a re-gather node whose `FetchRule` admits only rows passing a **per-row readiness predicate**; non-ready rows stay PINNED; row-parallel sidecar storage exists (Step 1) | the **predicate** (`completion == top_k`), the **state** (accumulator + counter), the accumulate op (**gate-weighted sum**), the **home** slot, `ContribBlock` transport |
| device-statefulness axis: `ResidentHome` vs `TravellingIdentity` (§5.5) | — |

So §5.4 is two things stacked: the **generic join-at-slot primitive** (Pipeline) and its **MoE
instantiation** (Step 8). Only the primitive is part of the Step-2 contract.

---

## 2. The boundary model (consolidated)

### 2.0 Where data lives — HBM round-trips are universal, not a boundary signal

Three memory tiers, and **only one of them avoids HBM**:

| Tier | Lifetime | What can hold data here |
|---|---|---|
| **Registers / shared / L1** | one WorkerOP body invocation (one job/tile) | **only intra-op fusion** — multiple math ops fused into a single body (e.g. SwiGLU's `accg/accu` inside `GateUpSwiGLUTile`) |
| **HBM (local DataBlock)** | across jobs / stages / SOPs | everything else — **forced**, because JobIssuer assigns input/output HBM addresses per job and **workers are stateless** |
| **peer HBM (P2P)** | same as HBM, remote | handoffs |

A worker reads input from HBM → computes in registers/shared → writes output to HBM, **retaining
nothing**. So **every job boundary is an HBM round-trip**, and the *only* way to keep an intermediate off
HBM is to fuse the producing and consuming ops into **one WorkerOP body** (intra-op fusion). Consequently
HBM round-trips happen at **both** SOP-internal stage boundaries (the intermediate `H` between GateUp and
Down is a claimed **scratch** DataBlock) **and** Pipeline boundaries (the **sink** DataBlock, role-flip).

> **Therefore "data returns to HBM" does NOT discriminate a Pipeline boundary from an SOP-internal stage
> boundary — both round-trip HBM.** The discriminator is §2.1.

### 2.1 The discriminator — is the next job *set* enumerable at issue time?

> **A Pipeline boundary is a `JobIssuer` re-entry point: the place where JobIssuer cannot enumerate the
> next stage's job set at the moment it issues the current SOP, so it must let the current SOP complete
> (landing the needed value/relocation in HBM) and re-enter on the stamped successor `pc'`.**

"Job set" = the *count*, the *input/output addresses*, and the *targets* of the next stage's jobs. The
test is enumerability **now**, not execution-readiness:

- **Enumerable** (count + addresses + targets are known at issue; only *execution* is data-gated) → the
  next stage stays **inside one SOP**. Execution gating is the waitlist/scoreboard, in two flavours:
  `RowStripe` (tile-wise unblock) or **`FullBarrier`** (whole-stage gate on a produced scalar). All
  stages are issued in **one JobIssuer round**; control never returns to JobIssuer between them. (This is
  exactly how the code issues all stages of the program in one loop,
  [scheduler_daemons.cu:389](../../../../src/scheduler_daemons.cu:389), then fetches the next block.)
- **Not enumerable** (the value the current stage produces *defines* the next job set — its
  count/target/address) **or a relocation** (the data is not owned here) → **Pipeline boundary** (a new
  `BlockClass`). JobIssuer cannot form those jobs now.

**Equivalently: an SOP is one JobIssuer issue round; a Pipeline boundary is a JobIssuer re-entry point.**

#### The 4-level taxonomy

| Level | HBM trip? | Gating / reason | Boundary? |
|---|---|---|---|
| **Intra-WorkerOP** (fusion) | **No** | registers/shared inside one body | not a boundary |
| **SOP stage, tile-gated** (`RowStripe`) | Yes (scratch) | enumerable; tile-wise unblock | inside SOP |
| **SOP stage, whole-gated** (`FullBarrier`) | Yes (scratch) | enumerable; gated on a produced scalar | inside SOP |
| **Pipeline boundary** | Yes (sink) | **not enumerable** (job set defined by produced value) **or** relocation | new `BlockClass` + PC advance |

Reclassifying the two canonical cases:
- **routing → dispatch** — which expert, which device, how many per expert are all *defined* by routing's
  output → **not enumerable → genuine Pipeline boundary** (and a relocation).
- **global-max → softmax-normalize** — same rows, same addresses, unchanged count; only gated on one
  scalar → **enumerable → best as an in-SOP `FullBarrier` stage**, *not* automatically a Pipeline
  boundary. (`StageDependency::FullBarrier` exists; `MAX_BARRIER_FREE_DEPTH` already caps consecutive
  non-barrier stages.)

### 2.2 A boundary is a per-cohort sync, not a barrier — and the yield is the lever

Crossing a Pipeline boundary requires: this batch's current-SOP writes landed in HBM **+** any produced
value materialized — tracked by the **scoreboard**, scoped to *this batch cohort*, **not** a device-wide
barrier. Two purposes:

1. **Correctness** — the materialized value / resident data lets the next stage's jobs be **enumerated and
   issued** correctly for *this* batch.
2. **MDMP throughput** — the boundary is a **yield point**: control returns to JobIssuer, which issues for
   *other* batches (bounded by the `K_max` admission credit, Step 1 §3d) while this batch's stragglers
   finish.

**The yield is the design lever at enumerable-but-whole-gated points.** An in-SOP `FullBarrier` does
**not** yield JobIssuer (it issued and left; SM workers stall on the barrier; the waitlist holds parked
jobs). A Pipeline boundary **does** yield. So at a sync that is *enumerable* (§2.1 — could go either way):

- **short sync** → keep it an in-SOP `FullBarrier` (cheaper; no control round-trip);
- **long sync** where overlapping other batches pays → **promote it to a Pipeline boundary** to buy the
  yield.

**Non-enumerable / relocation points have no choice — they must be Pipeline boundaries.**

### 2.3 Successor model: flat `pc`, point-to-point

The program is a dumb flat sequence: `pc → steps[pc].next_pc` (default `pc+1`). Whether a boundary exists
at all is a property of the **SOP's job-enumerability** (§2.1), not of program shape, so the program need
not encode boundary "kinds." The collective-looking parts are realized elsewhere:

- a **reduction** is a stage *inside* the producing SOP (a `FullBarrier` stage), writing the reduced value
  to a small HBM boundary buffer the next step's SOP reads;
- a **join** is the *next* SOP's **fetch/gather** (`GatherByExpertWindow` is exactly this shape) plus
  scoreboard cohort-completion tracking.

So no `BoundaryKind` step metadata, no barrier/join primitive. (Considered and rejected — D2.5.)

### 2.4 No collective communications — verified TRUE for 5a

Every 5a sync (boundary or in-SOP `FullBarrier`) is either a **local reduction** or a **P2P handoff
(scatter/gather via direct writes)** — **no collective-comm concept**:

| Pattern | 5a realization | Collective primitive? |
|---|---|---|
| MoE dispatch (all-to-all-*shaped*) | N independent per-destination **bulk P2P writes** (group by dest device → one reception block per device → bulk `WriteRemote`; OVERVIEW §6 / Step 8) | **No** — P2P, not a collective |
| AllGather | never needed — EP routes (scatter) then Combines (scatter back via `BackRoute`) | **No** — absent |
| Global-max / softmax | **device-local** reduce (5a attention is DP-style, fully local — Step 1 "ResidentHome"); realized as an in-SOP `FullBarrier` stage (enumerable, §2.1) | **No** — local reduction |
| AllReduce | only arises with **TP**; 5a has no TP (`WeightRef.shard_id = 0`, reserved). Fits the discriminator if added (5b+), realized as P2P reduce-scatter, never a collective | **No** in 5a (reserved) |

---

## 3. Cross-device PC continuity — PROPOSED (not finalized)

> **Status: under discussion.** This section captures the current proposal so it is not lost; the final
> shape may change. The key finding: **the Step-1 substrate already carries everything needed** — Step 2
> adds only an invariant + a stamp rule, both of whose *mechanics* land in Step 8 (dispatch).

**Invariant — the program is replicated identically on every device.** OVERVIEW §1.2 already says Pipeline
is "global / injected." Make it a hard invariant: the same `pc` resolves to the same `steps[pc]`
(`node_kind`, `layer_idx`, `next_pc`) on *every* device. This is what makes a handoff coherent — the
receiving device's JobIssuer, seeing a block at `pc`, resolves the same step the sender would have. **No
ownership-transfer message exists or is needed: owning a `B_READY` block in your pool *is* ownership.**

**The mechanism is generic** — a block-level `pc` stamp on **any** cross-device handoff + per-row
sidecars. The `Reception`/`ExpertGrouped`/`Combine` names below are the **illustrative first client** (MoE
dispatch/combine, Step 8), **not** a Pipeline dependency: Pipeline knows only "a block crossed a device
handoff carrying a stamped `pc`."

**PC is block-level, not per-row** (a dispatch chunk to one device is single-`pc` by construction):

| State | Lives where | Why |
|---|---|---|
| `pc` | block-level (`DataBlock.pc`; `node_kind`/`layer_idx` derived from `program[pc]`) | uniform across a chunk |
| `expert_id` | per-row in `Reception` (`BackRoute.expert_id`); block-level once regrouped to `ExpertGrouped` | mixed-expert until regroup, then uniform |
| `home` BlockRef, `batch_id` | per-row (`BackRoute`) | genuine per-token return address |
| `seq_id, pos` | resident at home slot (`TokenId`), never travels | OVERVIEW §1.1.1 |

This matches the OVERVIEW §1.1.1 travelling set exactly — `{home_device, home_row, expert_id}` on the
wire, nothing else. **Neither `layer` nor `node_kind` is on the wire** — only `pc` is stamped block-level;
the receiver derives `node_kind` + `layer_idx` from its replicated `program[pc]`, so it binds
`WeightRef{layer_idx, expert_id, role}` with no layer field in `BackRoute`.

**Handoff protocol (DeviceScatter, e.g. routing→dispatch):**
1. Sender's dispatch wrapper (`BulkByDevice` out_mode, Step 4/8) CAS-claims a peer `Reception` block and
   bulk-writes the chunk via `WriteRemote` (substrate `PeerWrite`).
2. The **same write stamps the destination block-level `pc`** (the receiver-side successor index — one
   integer; node_kind + layer derived from `program[pc]`). Per-row `BackRoute{home, expert_id, batch_id}`
   rides under the bulk write.
3. Peer SBW flips the reception block `B_READY`; peer JobIssuer reads `pc` → `program[pc]` =
   (`ExpertIngress`, L) → `GatherGroup` SOP → single-expert `ExpertGrouped` slabs (now `expert_id`
   block-level) → `ExpertFFN` → `Combine`.

**Return handoff (DeviceGather, Combine) is symmetric:** Combine bulk-sends results home via
`BackRoute.home` (peer write to the originating device's home slot). The home slot already holds resident
`(seq_id, pos)` and its own local `pc`; when it flips `B_READY` the **home device** resolves
`program[pc].next_pc` (the next-layer `AttnIn` step). The Step-1 `slot_epoch` stale-guard protects this return against the home slot
being recycled mid-flight.

**Net:** cross-device continuity is **already structurally supported by Step 1**. Step 2's only new work
is (a) the replicated-graph invariant + load path (this step), and (b) the sender-stamps-destination-PC
rule (specified here, realized in Step 8).

**Open for finalization:** see §8 (D2.6) — exact stamp ownership, and update coherence when a program swap
races an in-flight handoff (§6.6).

---

## 4. Pipeline data model — flat program + `pc`

The runtime carries a single **program counter `pc`** on each `DataBlock`; the program is a **flat,
end-to-end array of step descriptors** (one entry per pipeline-step of the whole forward pass):

```cpp
struct Step {
    BlockClass node_kind;   // SOP key (= the old BlockClass / "pipeline node kind")
    uint16_t   layer_idx;   // weight binding (WeightRef.layer_idx)
    uint32_t   next_pc;     // successor index; default pc+1; non-linear branches allowed
    uint8_t    flags;       // TERMINAL | TERMINAL_META (host-output pool) | re-gather-predicate ref | ...
};

struct PipelineProgram {
    cuda::atomic<uint32_t, cuda::thread_scope_system> version{0};   // SAME seqlock contract as PipelineDescriptor
    uint32_t n_steps;
    Step     steps[MAX_PROGRAM_STEPS];   // flat, pc-indexed; unrolled from the registration form (below)
};
```

The `DataBlock` carries **`pc`** (the advancement authority). `node_kind` + `layer_idx` are **derived**
from `steps[pc]`; JobIssuer may also stamp them onto the block as caches to avoid a program read on the
hot path — the shipped Step-1 `block_class`/`layer_idx` fields become exactly those caches (§4.1).

**Constants — two different axes.** `MAX_BLOCK_CLASS = 64` sizes the **node-kind registry** (`SopFor`
table) = the number of *distinct* node kinds. `MAX_PROGRAM_STEPS` sizes the **unrolled program** = Σ nodes
over all layers; init to cover the deepest target (`MAX_LAYERS · nodes_per_layer`, low thousands). Kinds
vs positions — do not conflate.

### Registration form — flat by default, foldable replay (CUDA-graph imitation)

The **default** is the flat `steps[]` above — fully dynamic; any step may differ from any other (dense
vs MoE layers, irregular head/tail), with **no layer-loop and no layer-band keying**. Because LLM stacks
are mostly repeated layers, the host MAY register the program **folded** — a repeated block + count +
`layer_stride` — and the **loader unrolls** it into `steps[]`:

```
RepeatBlock { Step body[period]; uint32_t count; uint16_t base_layer, layer_stride; }
   → unroll: for r in [0,count): for s in body: emit { s.node_kind, base_layer + r·layer_stride, ... }
```

This is a direct **CUDA-graph imitation** (instantiate-once / replay), but it is a **load-time
compression of identical structure**, *never* a runtime structure — the runtime only ever sees the flat
`pc`. (A folded O(1) decode `steps(pc)` that skips the unroll is a reserved optimization for very deep
models — **D2.15**; not 5a.)

Example program (MoE transformer = one repeated block × `n_layers`):
`AttnIn → NormRoute → Dispatch → ExpertIngress → CombineIn` (× `n_layers`, `layer_stride = 1`)
`→ OutputHead` (TERMINAL).

**Relationship to the existing `PipelineDescriptor`.** `PipelineProgram` generalizes today's single linear
`PipelineDescriptor` ([buffer_types.cuh:82](../../../../include/buffer_types.cuh)) (one stage list applied
to every buffer) into a **flat program of per-step node-kinds**; the per-step "how" moves to SOP (Step 3).
The legacy linear flow becomes the **`Legacy` node-kind's degenerate single-step program** (one step,
TERMINAL), so the existing single-op path keeps running unchanged until Step 3 migrates it.

### 4.1 The identity hierarchy — node_kind (kind) vs step/`pc` (position)

**Vocabulary.** A **pipeline node kind** (`node_kind`, code `BlockClass`) is a *recurring kind* = one SOP.
A **step** is a *position* in the flat program, addressed by **`pc`**; `steps[pc].node_kind` is its kind,
`steps[pc].layer_idx` its layer. The same `node_kind` (e.g. `AttnIn`) recurs at many `pc`s — once per
layer — and `pc` distinguishes the instances. A **kernel** is a **WorkerOP** = a **stage** inside a node's
SOP. (Global code rename `BlockClass → PipelineNodeKind` deferred; read `block_class` as "node-kind id.")

`layer` is the **LLM transformer layer**, carried per-step as `layer_idx` — **not** a per-node counter and
**not** a loop driver.

```
Program (flat, pc-indexed)
  └─ Step[pc] = {node_kind, layer_idx, next_pc, flags}    ← `pc` = position; node_kind = kind
       └─ Pipeline node (kind) = one SOP = one ScoreBoard
            └─ Stage = one WorkerOP (a "kernel")           ← serialized by intra-SOP waits
                 └─ Tile / job = one worker invocation     ← may fuse math ops (registers)
```

Two distinct "lengths", not to be confused:
- **stages-in-an-SOP** = `SOP.n_stages` — kernels serialized by **intra-ScoreBoard** waits
  (`RowStripe`/`FullBarrier`); **one SOP** because JobIssuer can enumerate + issue them together (§2.1).
  Kernels split into **separate steps/nodes** only when **not** enumerable — the §2.1 boundary test.
- **steps-in-the-program** = `n_steps` — the unrolled length (Σ nodes over all layers).

**Decoding `pc`, all opaque to JobIssuer:**
- **`pc` → SOP + weights.** `steps[pc].node_kind` keys `SopFor`; `steps[pc].layer_idx` selects
  `WeightRef.layer_idx` in the WorkerOP wrapper. Same node_kind ⇒ same SOP at every layer; only weights
  differ by `layer_idx`.
- **`pc` → successor.** `steps[pc].next_pc` (default `pc+1`); terminate on `flags & TERMINAL`. **No layer
  counter, no `layer_delta`.**
- **Heterogeneous layers need no special case.** Dense-FFN vs MoE layers are simply different `steps[]`
  entries (or two `RepeatBlock`s); `node_kind`/`next_pc` differ per step. **This dissolves D2.1** — no
  edge ever has to branch by layer.

---

## 5. Consultation, advancement & scheduling

### 5.1 The successor stamp

```
JobIssuer (per round):
  src = claim DataBlock (B_READY)              // carries pc
  s   = program[pc]                            // {node_kind, layer_idx, next_pc, flags}
  ... issue this step via SOP(s.node_kind) ... // SOP arrives Step 3; dummy here (weights ← s.layer_idx)
  pc' = s.next_pc                              // default pc+1
  InitOutBuffer(sink): sink.pc = pc'           // ← successor stamp (+ cache node_kind/layer_idx of step pc')
ScoreBoardWatcher:
  flip sink B_READY (UNCHANGED) → downstream JobIssuer sees pc'
```

SBW stays a one-line flip; the successor is already on the buffer. A `flags & TERMINAL` step → JobIssuer
routes the sink to the output path instead of re-queuing.

**The successor stamp also selects the sink's meta-pool (Step 1 §3c).** `steps[pc'].flags & TERMINAL_META`
tells JobIssuer the sink is host-output (→ claim from the small **pinned-DRAM** pool) vs internal (→ **HBM**
work pool). Host-visibility is decided by the same step lookup — no separate decision point; internal
steps stay HBM, only the final (host-output) step crosses to DRAM.

This generalizes today's `InitOutBuffer` ([scheduler_daemons.cu:203](../../../../src/scheduler_daemons.cu:203)),
which currently propagates `func_type`/`directive_type` flat; the successor stamp adds `pc'` (and the
cached `node_kind`/`layer_idx`) plus the meta-pool selection.

### 5.2 Two-level unblocking — the load-bearing decision

A fundamental fact: **one ScoreBoard per SOP-instance; pipeline nodes span ScoreBoards.** This forces
**two separate** unblock mechanisms — and the cross-node one is *not* the waitlist:

| Level | Spans | Unblock mechanism |
|---|---|---|
| **Intra-SOP** (within one ScoreBoard) | stages of one SOP | waitlist + per-stage scoreboard counters (`RowStripe`/`FullBarrier`) — **existing** |
| **Inter-SOP / Pipeline** (across ScoreBoards) | pipeline nodes | **`B_READY` flip + JobIssuer pull** — the stamped PC + block status *is* the cross-node dependency |

So **JobIssuer does NOT "continue" a specific buffer.** When an SOP completes, SBW flips its sink
`B_READY` carrying `pc'`; that sink is now just another candidate in the pool. JobIssuer returns to its
fetch loop and pulls **whichever `B_READY` block its fetch policy selects** (§5.3). The waitlist is
**never** used for cross-node deps. The next step is unblocked by **status visibility**, not by the
dependency mechanism.

### 5.3 Scheduling modes — `rt_cfg.sched_mode ∈ {T, L, P}`

Drain-priority is the default fetch order; the mode is a runtime enum (switchable via `UpdateConfig`):

- **Mode T (throughput, the norm)** — **anonymous drain-priority scan**: pull the **highest-`pc`
  `B_READY`** block available across all batches. Auto-adaptive: when high-`pc` work is blocked, the
  max-over-ready falls to lower `pc`, keeping the JobQueue full; when batch A stalls at a boundary, B's
  ready jobs fill the SMs. Inflight bounded only by `K_max` (Step 1 §3d). Drain-priority also frees
  pinned residuals + credits fastest. Cost: a bounded scan over the fixed-size pool to find max-`pc`
  (optimizable later with per-`pc` ready-lists).
- **Mode L (min TTFT)** — **traced single-batch follow**: JobIssuer holds the `BlockRef` of the successor
  it just stamped and **polls that specific block (blockage)**, issuing its SOP the instant it flips
  `B_READY` — zero scan, dedicated, depth-first. It admits **no other batch** until this one terminates.
  *Why a cap on Mode T won't do it:* issue-speed > compute-speed, so an anonymous scan always finds *some*
  ready job and interleaves it; only an explicit trace locks onto **this** batch's frontier. Wire: feed
  `this_buffer_out`'s ref back into the next iteration instead of `FetchBuffer`.
- **Mode P (pseudo-min-latency / pipelined)** — Mode L's trace **while the batch is on-device**, but the
  instant the traced batch **leaves the device** (a handoff / `DeviceScatter`), treat it as locally
  finished and **admit + trace a new furthest-node batch**. Returns re-enter via the drain-priority pull
  (a returning batch has high `pc` → wins the next trace selection). Concurrency = 1 on-device + the
  off-device-in-flight set — strictly less than Mode T's fill-to-`K_max`. Fills the off-device bubble that
  Mode L wastes, without Mode T's unbounded interleave. Latency cost depends on layout (§5.5).

**Mode L caveat — tracing is for linear runs only.** It is clean on linear segments (the attention
sub-graph, FFN-within-an-expert). At a **fan-out/handoff** (Dispatch) the batch becomes N peer blocks →
not one ref; there Mode L blocks on the **home re-gather join** (§5.4, counters == K), same as Mode T, and
simply admits no other batch to fill the idle gap. So **Mode L = trace-where-linear + block-on-join-at-
boundaries, one batch at a time.** Mode P is exactly the variant that *does* admit another batch into that
gap.

### 5.4 Data-dependent re-gather boundaries (generic capability) — MoE TopK is the first client

The Pipeline layer must support **one** capability beyond plain successor edges, or re-batched flows with
**heterogeneous per-row completion** deadlock: a **boundary whose next batch is gated on a data-dependent
per-row readiness predicate**, evaluated by the next node's **fetch** (a SOP `FetchRule`), instead of by
block-level all-rows-done.

**What the Pipeline layer provides (generic, zero domain content):**
- per-row readiness MAY be SOP-owned state (the substrate already carries row-parallel sidecars, Step 1);
- a **re-gather node** whose fetch admits only rows satisfying the predicate; non-ready rows stay PINNED;
- this is a Pipeline boundary by §2.1 (next batch not enumerable until the predicate holds) → it gets a
  JobIssuer re-entry + the normal `B_READY`-pull advancement.

**What the Pipeline layer must NOT know:** the predicate, the state shape, the accumulation rule —
those are SOP / WorkerOP / Step-8. (Pipeline keeps treating nodes opaquely; no `top_k`, no accumulator, no
expert concept enters the Pipeline structs or logic.)

**Why it is a Pipeline concern at all:** block-granular all-rows advancement head-of-line-blocks and can
deadlock under re-batching (a block bundling a 1-expert row with a 3-expert row waits on the slow one);
per-row predicate gating does not. So the substrate must *support* per-row readiness gating — and must not
bake in any particular predicate.

**First client — MoE TopK (realized in Step 8, NOT here):** predicate = `completion == top_k`; state =
per-home-row accumulator + counter; Combine contributes weighted expert outputs; the re-gather = the home
re-gather; works for traditional + AFD. Full mechanics, the transport (correctness-first `ContribBlock` +
home-side local accumulate), and the deadlock-freedom argument live in **Step 8 §2c / D8.2** and **D2.12**.
This section only fixes the *capability* the Pipeline layer owes its clients — the MoE specifics stay in
Step 8 (see the §7 ripple note).

### 5.5 Mode P layout sensitivity & device statefulness

Mode P's "treat-as-finished-on-leave" is correct **iff the device is stateless for the departed batch** —
i.e. it holds no **home obligation**. A device is stateful only under `ResidentHome` (the PINNED home slot
holding the residual + `TokenId`, waiting for the return — Step 1); under `TravellingIdentity` (AFD /
meshed) a departed batch leaves nothing behind. So Mode P's added latency, if any, comes only from a
*return* contending with a freshly-admitted batch:

| Layout | Data returns to same device? | Mode P latency cost |
|---|---|---|
| **Fully disaggregated / meshed** | No — **stateless** for the departed batch | **none** — admitting new is pure win |
| **Symmetric (DP-attn + EP/TP-FFN)** | "leaves," but reciprocal **inbound** work fills the bubble | **none** — Mode P ≈ Mode L (aggregate on-device work never empties) |
| **Partial disaggregation (attn-group ↔ FFN-group)** | Yes — bounces between two groups | **possible** — the returning batch contends with the newly-admitted one |

This is the scheduling-side reflection of Step 1's sidecar policies: `ResidentHome` ⇒ stateful device ⇒
Mode P pays only when a partial-disaggregation return contends; `TravellingIdentity` ⇒ stateless device ⇒
Mode P is free.

---

## 6. Registration + runtime-update protocol

**This protocol already exists in code for the linear `PipelineDescriptor` and is reused wholesale.**
Step 2 changes only the registered object's shape. Exact call sites are in the IMPLEMENT doc; the design
contract is:

### 6.1 Channel (exists, unchanged)
Host → device over `HostCommandQueue` (`hcq`, UVA ring). The device daemon `HostCommandDecoder`
([coordinate_daemons.cu:129](../../../../src/coordinate_daemons.cu:129)) consumes a slot, applies it, and
publishes a `result` via a `ready` handshake (0 empty → 1 host-posted → 2 device-consumed). A new
`SetProgram` command rides this same channel (extend `HostCommandType` / the payload union).

### 6.2 Update = a seqlock (exists, reused for the program object)
`PipelineProgram.version` carries the **same seqlock contract** as `PipelineDescriptor.version`
([coordinate_daemons.cu:33](../../../../src/coordinate_daemons.cu:33)): **odd = write in progress, even =
stable**. The writer bumps to odd, `__threadfence_system`, writes the `steps[]` array, fences, bumps to even.
**The "data-pipeline temporary blockage" is exactly the odd-version window** — readers spin (µs-scale, a
table memcpy), not a drain.

### 6.3 Per-batch snapshot freeze (exists, reused)
The reader is a seqlock load with retry-on-odd/torn (today `ReadPipelineSnapshot`,
[scheduler_daemons.cu:223](../../../../src/scheduler_daemons.cu:223)). JobIssuer takes the snapshot
**once per batch** and **freezes it into the scoreboard**
([scheduler_daemons.cu:351](../../../../src/scheduler_daemons.cu:351)), then issues every job for that
batch from the frozen copy. Consequence — the property the crude design only *aspired to* **already
holds**:

- a batch's **program identity is frozen at issue**; an in-flight batch is **immune to a concurrent
  host swap** and finishes on its captured program;
- new batches pick up the new program after the bump;
- **no torn-program hazard, no explicit drain needed** — the `pc` travels with the buffer.

For the program, "freeze the snapshot" means: JobIssuer resolves and stamps `pc'` from the program
version current *at issue*; the PC then rides the buffer independent of later bumps. Whether to snapshot
the whole `steps[]` per batch or just resolve the single needed step (`program[pc]`) under the seqlock is
an implementation choice (IMPLEMENT §D) — the *contract* (frozen-at-issue) is unchanged.

### 6.4 Load-time validation (exists, generalized)
`ApplySetPipeline` already rejects illegal programs **before** the write window (the
`MAX_BARRIER_FREE_DEPTH` run-length check, re-validated on `UpdateDirective`,
[coordinate_daemons.cu:15](../../../../src/coordinate_daemons.cu:15)). Generalize the validation set to
the program:
- every `steps[i].next_pc` is **in range** (`< n_steps`) and every `node_kind` is **registered** (has an
  SOP once Step 3 lands);
- the program is **terminal-reachable** (every reachable path hits a `TERMINAL` step);
- `K_max ≥ 1` is satisfiable for the loaded program (Step 1 §3d) — the program fits HBM, else a **config
  error at load**, not a runtime hang.

A bad program fails here with `InvalidPayload`, exactly as a bad stage list does today.

### 6.5 What Step 2 reuses vs. generalizes

| Machinery | Step 2 |
|---|---|
| `HostCommandQueue` + `HostCommandDecoder` + `ready`/`result` handshake | **reuse as-is**; add one command type |
| Seqlock version (odd/even, threadfence) | **reuse as-is** on `Pipeline.version` |
| Per-batch snapshot freeze into scoreboard | **reuse as-is**; snapshot the program instead of the stage list |
| Temporary-blockage spin (odd window) | **reuse as-is** |
| Load-time validation gate | **generalize** to node_kind/`next_pc`/terminal/`K_max` checks |
| Registered object | **new shape**: flat `pc`-program (`steps[]`, foldable replay) vs flat stage list |
| `InitOutBuffer` propagation | **add** successor stamp `pc'` + meta-pool selection |

### 6.6 Cross-device update coherence — OPEN (reserved)
For multi-device with a replicated program, a host swap must update all devices. Per-batch freeze keeps
each device's in-flight batches safe, but a row handed off mid-swap (§3) could reach a peer whose program
version differs and resolve a different successor. Resolution (D2.4 elevated): program swaps are **rare** (model
reload) and run under a **global quiesce** — stop admission, drain all in-flight (no old PCs anywhere),
swap every device, resume. **5a loads one program at bootstrap and does not exercise runtime swap**, so
the quiesce path is **specified but reserved**; the issue-fence control surface (OVERVIEW §1.4) is its
natural hook.

---

## 7. Files touched (summary; details in IMPLEMENT)

| File | Change |
|------|--------|
| `include/config.cuh` | add `MAX_BLOCK_CLASS = 64` |
| `include/buffer_types.cuh` | add `PipelineProgram`, `Step`; add `pc` field on `DataBlock` (advancement authority; `block_class`/`layer_idx` become caches of `program[pc]`); keep `PipelineDescriptor` until Step 3 migrates SOP out |
| `include/config.cuh` | also add `MAX_PROGRAM_STEPS` (unrolled program cap) |
| `include/device_config.cuh` | add `PipelineProgram* program` (HBM, versioned — D2.2) alongside existing `pipeline` |
| `src/coordinate_daemons.cu` | add `ApplySetProgram` (seqlock writer + validation + folded-replay unroll), wire into `DecodeHostCommand` |
| `src/scheduler_daemons.cu` | program snapshot reader (`program[pc]`); JobIssuer computes successor `pc'` + stamps sink in `InitOutBuffer`; terminal handling; **drain-priority fetch** (highest-`pc` `B_READY`) + **traced fetch** (Mode L) |
| `include/buffer_types.cuh` (`RuntimeConfig`) | add `sched_mode ∈ {T, L, P}` (Step 1 §3d `credits` already reserved); `ConfigField` enum entry |
| host command path | a `SetProgram` command (extend `HostCommandType` + payload; folded-replay form) + `host_scheduler` method |
| `tests/` | dummy-SOP transition test; mode-T/L advancement test |

> **Step-8 ripple (not Step-2 code, recorded so it is not lost).** The §5.4 MoE TopK join needs: a
> **per-home-row completion counter + accumulator** (Step 1 `BackRoute` lacks it), commutative-accumulate
> Combine, and a home re-gather `FetchRule`. Step 2 establishes the *advancement framework*; these land in
> Step 8 / SOP.

---

## 8. Open questions

- **D2.1 — layer-band keying — RESOLVED (dissolved by flat-`pc`, D2.15).** In the flat program every
  layer's steps are listed explicitly (or via a `RepeatBlock`), so heterogeneous layers (dense-FFN vs MoE)
  are just different `steps[]` entries — no per-layer edge override is ever needed. The question only
  existed under the old edge-graph + layer-loop model.
- **D2.2 — where the program lives.** Constant memory vs HBM `d_config`. *Lean: HBM, versioned like
  `PipelineDescriptor`, so the host can swap programs and the seqlock applies.*
- **D2.3 — terminal/output-head representation.** A real node with a terminal SOP, or a JobIssuer
  special case? *Lean: a node (`OutputHead`) so it's uniform.*
- **D2.4 — cross-program / cross-device drain.** Required only for runtime program swap with handoffs in
  flight (§6.6). *Lean: reserved for 5a (single load at bootstrap); design the quiesce when model-reload
  lands.*
- **D2.6 — cross-device PC continuity finalization** (§3). Confirm sender-stamps-destination-PC ownership
  and the block-level-vs-per-row split; reconcile with Step 8's dispatch wrapper. *Owner: user is still
  thinking; PROPOSED.*

---

## 9. Decisions log

- **D2.5 — pure successor graph, no boundary-kind metadata (decided 2026-06-20).** Whether a boundary
  exists is a property of SOP **job-enumerability** (§2.1), not program shape. Reduce = `FullBarrier`
  stage inside the producing SOP; join = next SOP's fetch/gather + scoreboard cohort completion. The
  program stays a flat `pc` sequence (`next_pc`, default `pc+1`); no `BoundaryKind`, no barrier/join primitive.
- **D2.9 — HBM round-trip is universal; the discriminator is job-enumerability-at-issue (corrected
  2026-06-20).** Workers are stateless and JobIssuer assigns per-job HBM input/output addresses, so
  **every** job boundary round-trips HBM; the *only* non-HBM scope is intra-WorkerOP fusion. Hence "data
  returns to HBM" does **not** distinguish an SOP-internal stage boundary from a Pipeline boundary (both
  do). The real discriminator: can JobIssuer **enumerate the next job set** (count + addresses + targets)
  at issue? Enumerable → in-SOP stage (`RowStripe` tile-gated or `FullBarrier` whole-gated), one issue
  round. Not enumerable, or a relocation → Pipeline boundary (JobIssuer re-entry). At *enumerable-but-
  whole-gated* sync points the choice between in-SOP `FullBarrier` and a Pipeline boundary is a **yield**
  decision (only a Pipeline boundary returns control to JobIssuer for MDMP overlap). Supersedes the
  earlier "non-decomposable dependency / forces a HBM round-trip" wording (§2.0–§2.2).
- **D2.7 — reuse the existing seqlock + per-batch snapshot (decided 2026-06-20).** Registration/update is
  a generalization of in-code machinery (`HostCommandQueue` + `HostCommandDecoder` + seqlock version +
  per-batch snapshot freeze into the scoreboard), not new infrastructure (§6). Step 2 changes only the
  registered object's shape and adds the successor stamp.
- **D2.8 — no collective communications (verified 2026-06-20).** Every 5a boundary is a local reduction
  or a P2P scatter/gather; dispatch's all-to-all *shape* is N P2P bulk writes, not a collective. AllReduce
  only with TP (out of 5a scope). The Pipeline model carries no collective concept (§2.4).
- **D2.10 — two-level unblocking (decided 2026-06-20).** One ScoreBoard per SOP-instance; pipeline nodes
  span ScoreBoards. Intra-SOP deps use the waitlist + scoreboard counters; inter-SOP (Pipeline)
  advancement uses **`B_READY` flip + JobIssuer pull** of the stamped PC. The waitlist is **never** a
  cross-node mechanism. JobIssuer is a pull-loop, not a "continue this buffer" loop (§5.2).
- **D2.11 — scheduling modes, drain-priority default (decided 2026-06-20).** `rt_cfg.sched_mode`:
  **T** = anonymous **drain-priority** scan (highest-`pc` `B_READY`), inflight ≤ `K_max`, the norm;
  **L** = **traced** single-batch follow (poll the stamped successor's `BlockRef`, no scan, admit no other
  batch). A concurrency cap alone cannot give min-TTFT (issue-speed > compute-speed); tracing is required.
  Mode L traces linear runs and blocks on the §5.4 home-join at fan-out boundaries (§5.3).
- **D2.14 — Mode P (pseudo-min-latency / pipelined) (decided 2026-06-20).** Trace like Mode L on-device,
  but on a **device-leave (handoff/`DeviceScatter`)** treat the batch as locally finished and admit + trace
  a new furthest-node batch; returns re-enter via drain-priority pull. Fills the off-device bubble Mode L
  wastes, bounded below Mode T. Correct without latency cost **iff the device is stateless for the departed
  batch** — i.e. no `ResidentHome` home obligation. Latency cost only under **partial disaggregation**
  (return contends with the new batch); none for meshed/AFD (stateless) or symmetric (inbound fills the
  bubble). Surfaces the **device-statefulness** axis: stateful only under `ResidentHome` (PINNED home
  slot), stateless under `TravellingIdentity`. (§5.3, §5.5)
- **D2.12 — Pipeline provides data-dependent per-row re-gather boundaries; MoE TopK is the first client
  (decided 2026-06-20).** Generic capability (Pipeline layer): a re-gather node whose fetch admits only
  rows satisfying a **SOP-owned per-row readiness predicate** (non-ready stay PINNED); a Pipeline boundary
  by §2.1. Pipeline carries **no** predicate/state/accumulation — those are SOP/Step-8. This is required
  because block-granular all-rows advancement deadlocks under re-batching. **First realization (Step 8,
  not Pipeline):** predicate `completion == top_k`, per-home-row accumulator + counter, commutative Combine
  contributions, the home re-gather; correctness-first `ContribBlock` transport. Needs a per-home-row
  counter Step 1 lacks (gap → Step 8 §2c / D8.2). (§5.4)
- **D2.13 — SOP keyed by `node_kind`; `pc` is the advancement authority; `layer_idx` = weights (decided
  2026-06-20; restated for flat-`pc`).** `SopFor` takes `node_kind = program[pc].node_kind` alone;
  `program[pc].layer_idx` selects `WeightRef.layer_idx` in the WorkerOP wrapper. No layer-loop, no
  `layer_delta`, no `n_layers` counter — the program is flat and `pc` advances via `next_pc`. (§4.1, D2.15.)
- **D2.15 — flat `pc` program is the default; replay is a load-time fold (decided 2026-06-22).** The
  Pipeline runtime structure is a **flat, end-to-end `steps[]` program** indexed by a single `pc`
  (`DataBlock.pc`); `steps[pc] = {node_kind, layer_idx, next_pc, flags}`. Repetition (LLM repeated layers)
  is a **registration/loader compression** — a `RepeatBlock` (body + count + layer-stride) the loader
  **unrolls** into `steps[]` (5a default), a direct **CUDA-graph imitation** (instantiate-once/replay) —
  **never** a runtime structure; the runtime only ever sees the flat `pc` (a folded O(1) decode is a
  reserved optimization for very deep models). Supersedes the `(node, layer)` two-axis PC + layer-loop +
  `PipelineEdge edge[]`; dissolves D2.1. (OVERVIEW §1.2; §4.)

---

## 10. Implementation boundary

File-level migration tables, exact call sites, code facts to preserve, and test commands live in
[IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md). This design doc should change when the Pipeline
**contract** changes; the implementation doc evolves as code facts or migration ordering change before
Step 2 coding starts.
