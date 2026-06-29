# Phase 5a · Step 2 — Pipeline (flat program + `pc`)

**Depends on:** Step 1 (DataBlock **pools + CAS + sidecars**). **Step 2 defines `DataBlock.pc`** — the flat-program index — and makes `block_class`/`layer_idx` caches of `program[pc]`.
**Status:** DESIGN in progress on branch `phase5a_step2`. Implementation not started.
**Implementation notes:** [IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md).
**Progress:** [PROGRESS_step2_pipeline.md](PROGRESS_step2_pipeline.md).

**Pipeline is data, not code:** unlike the other extension contracts it has **nothing to `REGISTER_*` and
needs no recompile** — once the SOPs/WorkerOPs it references are registered, building a model is authoring
+ host-loading a flat `steps[]` program (see IMPLEMENT "Pipeline is data, not a registered op").

> **Reading order.** §2 (boundary model), §3 (cross-device PC continuity), §5 (advancement & scheduling),
> and §6 (registration/update) are the consolidated design decisions. The registration/update protocol
> in §6 is a **generalization of machinery that already exists in code** (seqlock + per-batch snapshot);
> the code facts and exact call sites live in the
> IMPLEMENT doc.

---

## 1. Scope

Introduce the **Pipeline** — the global model *program*, distinct from per-stage execution (SOP, Step 3)
and per-tile compute (WorkerOP, Step 4). It is a **flat program over steps**: given a buffer's current
**`pc`**, it yields the **default successor `pc'`** (`steps[pc].next_pc`, default `pc+1`). This is what
tells the runtime **what to run next** after one SOP completes — the whole forward pass laid
end-to-end, terminating on a `TERMINAL` step (no layer-loop; repeated layers are a load-time fold, §4).
Most outputs use that default successor. Data-dependent regroup SOPs may use the Step-3
`OutputPcPolicy` hook to publish a **fresh retry carrier** at the current `pc` (recirculate) instead of
advancing; Pipeline still resolves and validates the stamp, and SOP only selects the policy.

**This step is a generalization, not new infrastructure.** Today a single linear `PipelineDescriptor`
(one stage list applied to *every* buffer, [buffer_types.cuh:83](../../../../include/buffer_types.cuh))
is already registered host→device over a `HostCommandQueue`, updated under a **seqlock**, and read by
JobIssuer as a **per-batch frozen snapshot** (§6). Step 2 keeps all of that machinery and changes only
the **shape of the registered object**: from a flat stage list to a **flat `pc`-indexed program**
(`steps[]`, with foldable replay for repeated layers, §4), plus the **issue-time output stamp**. The
per-step "how" moves to SOP (Step 3); the per-tile "how" moves to WorkerOP (Step 4).

**Overview correspondence.** OVERVIEW §1.2 / §2 name the Pipeline as "global / injected — a program over
SOP entries." This step realizes that as a flat `PipelineProgram` (`steps[]`) + a device-side
`program[pc]` lookup + the output stamp in JobIssuer, layered on top of the existing registration
channel.

### In scope
- `PipelineProgram`: a flat `steps[]` array (each `{node_kind, layer_idx, next_pc, flags}`), loaded once
  host→device over the **existing** `HostCommandQueue` (§6); folded-replay registration unrolled at load.
- Device-side `program[pc] -> {node_kind, layer_idx, next_pc}` lookup (O(1) array index).
- JobIssuer stamps the **output** DataBlock with an output `pc` at `InitOutBuffer` time. The default is
  the successor stamp `steps[pc].next_pc`; Step-3 SOP emit may request `RecirculateCurrent` for a retry
  carrier. The stamped output `pc` selects the sink's **meta-pool** (Step 1 §3c).
- Successor advance (`pc → next_pc`), bounded recirculation (`pc → pc` for regroup retry carriers), and
  terminal handling (`TERMINAL` step → output head / done).
- Reuse the seqlock + per-batch snapshot freeze (§6) for the program object, unchanged in mechanism.
- Generalize load-time validation (§6.4): registered `node_kind`s + in-range `next_pc`, terminal
  reachability. (The `K_max ≥ 1` check, Step 1 §3d, is a **reserved inert stub** in Step 2 — it needs the
  per-SOP block-set from Step 3 to evaluate; it returns true for now, real gate lands with Step 3.)
- Single `next_pc` default successor only (default `pc+1`); data-dependent fan-out stays **inside** SOPs
  (5b MoE dispatch/combine). The only 5a output-PC override is SOP-declared recirculation to the current `pc`.

### Out of scope
- The SOP recipes themselves (Step 3); validated here with **dummy SOPs**.
- Fan-out / dispatch mechanics (5b MoE dispatch/combine) — `route → dispatch` is a single `next_pc` step here.
- Multi-program / speculative paths.
- Cross-device graph-swap drain implementation (§6.6) beyond reserving the quiesce hook. The runtime swap
  contract is specified here, but the full stop-admission / void-queued-input / drain-device-group control
  path is implemented with the later issue-fence surface.

### 1.1 Abstraction boundary — what Pipeline provides vs what 5b instantiates (anti-hardcoding)

Step 2 builds a **model-agnostic substrate**, not an MoE layer. MoE is the first 5b client,
not the abstraction. The load-bearing guarantee: **the runtime daemons (`JobIssuer`, `SBW`,
`PersistentCore`) never branch on node identity** — they are table-driven (`SopFor(node_kind)`,
`program[pc]`, `next_pc`). No MoE constant (`top_k`, gate weight, `expert_id`, `N_DEVICES`)
lives in the Pipeline/substrate; all of it lives in registered SOPs/WorkerOPs (5b MoE dispatch/combine) and the loaded
program.

| Pipeline / substrate provides (generic) | 5b MoE client instantiates |
|---|---|
| flat `program[]` (`steps[]`), `program[pc]` + `next_pc`, output-PC stamp | the specific node_kinds `AttnIn/NormRoute/Dispatch/ExpertIngress/CombineIn/OutputHead` — **SDK-registered ids, not core control-flow** |
| `pc` program counter; two-level unblock (§5.2); modes T/L/P (§5.3) | which boundaries the MoE program has; which mode the workload picks |
| default output-PC resolution (`next_pc`) plus bounded SOP override (`RecirculateCurrent`) | Attention-ready regroup in phase 5b can emit ready cohorts to attention and retry cohorts back to the regroup `pc` |
| enumerability discriminator (§2.1); seqlock registration (§6); folded-replay unroll (§4) | the layer count, the repeated-block body |
| replicated-program handoff: sender stamps destination `pc'` (§3) | `Dispatch/Reception/ExpertGrouped` as the example handoff node_kinds |
| **data-dependent re-gather** (§5.4): an SOP-owned emit selector publishes only units passing a **readiness predicate** (per-sequence at the attention boundary — realized in **phase 5b**, D3.6); contributions are ordinary Step-1 `DataBlock`s | Recombine instances: MoE (`expected = top_k`, weighted sum, `seq_id` key), TP (`expected = tp_degree`, sum/slice assemble), contribution transport |
| device-statefulness axis: zig-zag-return vs forward program path (§5.5) | — |

So §5.4 is two things stacked: the **generic join-at-slot primitive** (Pipeline) and its **MoE
instantiation** (5b). Only the primitive is part of the Step-2 contract.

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
- a **join** is the *next* SOP's **fetch/gather or emit selector** (`GatherByKeyWindow` covers windowed
  source collection; Recombine uses `ReadyEmitSelector`) plus scoreboard/cohort-completion tracking.

So no `BoundaryKind` step metadata, no barrier/join primitive. (Considered and rejected — D2.5.)

### 2.4 No collective communications — verified TRUE for 5a

Every 5a sync (boundary or in-SOP `FullBarrier`) is either a **local reduction** or a **P2P handoff
(scatter/gather via direct writes)** — **no collective-comm concept**:

| Pattern | 5a realization | Collective primitive? |
|---|---|---|
| MoE dispatch (all-to-all-*shaped*) | N independent per-destination **bulk P2P writes** (group by dest device → one reception block per device → bulk `WriteRemote`; OVERVIEW §6 / 5b MoE dispatch/combine) | **No** — P2P, not a collective |
| AllGather | never needed — EP routes (scatter) then Combines (scatter back via `DestRoute`) | **No** — absent |
| Global-max / softmax | **device-local** reduce (5a attention is DP-style, fully local); realized as an in-SOP `FullBarrier` stage (enumerable, §2.1) | **No** — local reduction |
| AllReduce | only arises with **TP**; 5a has no TP (`WeightRef.shard_id = 0`, reserved). Fits the discriminator if added (5b+), realized as P2P reduce-scatter, never a collective | **No** in 5a (reserved) |

---

## 3. Cross-device PC continuity — decided

The cross-device rule is a direct consequence of two existing contracts: the Pipeline program is global,
and data ownership is expressed by the substrate's block state. Every device loads the same
`PipelineProgram`; therefore the same `pc` resolves to the same `steps[pc]` (`node_kind`, `layer_idx`,
and `next_pc`) on every device. At the same time, a device only executes work for blocks it currently
owns. Ownership does not require a separate transfer message: when a block in a device-local pool becomes
`B_READY`, that device's JobIssuer may fetch it, decode its stamped `pc`, and continue from that global
program position.

This distinction is what makes disaggregated layouts natural. A-devices and F-devices share the same
program table, but they need not be executing the same SOP or WorkerOP at the same time. A token may
progress through an attention interval on an A-device, cross a handoff boundary, and then progress through
an FFN interval on an F-device. The handoff only moves ownership of a block that is already stamped with
the receiver-entry `pc`. The receiver does not need to know the sender's local role; it only needs the
global `pc` and the replicated program.

Pipeline advancement is therefore normally a `pc -> steps[pc].next_pc` local act by the current owner (the
successor is an arbitrary in-range index, default `pc+1`; not necessarily contiguous). The owner reads
`program[pc]`, issues the SOP for that step, and stamps the produced block with the resolved output `pc`.
In ordinary flow that is the successor `pc'`; in regroup retry flow it may be the current `pc`. In normal
local flow the output block lives in a local pool. In cross-device flow the output block may
be a peer-owned block that the sender has claimed and filled directly. Scheduling mode T or P then chooses
among locally ready frontiers: in effect, each JobIssuer advances from the highest locally useful `pc` to
its `next_pc`, while the global program identity remains coherent across devices and tokens.

**The mechanism is generic:** any cross-device handoff carries a block-level `pc` stamp plus any per-row
sidecars needed by the receiving SOP. The `Reception`/`ExpertGrouped`/`Combine` names below are the
first MoE client, not Pipeline dependencies. Pipeline only relies on the fact that a newly owned
`B_READY` block has a valid `pc`.

**PC is block-level, not per-row** when the handoff chunk represents one program frontier. Rebatching does
not invalidate that rule: a new cohort or block created by a gather/regroup SOP receives its own
block-level `pc`, while per-row identity and return routing remain sidecar state.

| State | Lives where | Why |
|---|---|---|
| `pc` | block-level (`DataBlock.pc`; `node_kind`/`layer_idx` derived from `program[pc]`) | uniform across a chunk |
| `expert_id` | per-row in `Reception` (`DestRoute.expert_id`); block-level once regrouped to `ExpertGrouped` | mixed-expert until regroup, then uniform |
| `dest` BlockRef, `batch_id` | per-row (`DestRoute`) | genuine per-token return address |
| `seq_id, pos` | per-row `TokenId` sidecar — **travels** with the row (disaggregation: next attention runs off-home) | OVERVIEW §1.1.1 |

This matches the OVERVIEW §1.1.1 travelling set — `{home_device, home_row, expert_id}` (`DestRoute`) **plus
`{seq_id, pos}` (`TokenId`)** on the wire (identity travels for disaggregation, updated 2026-06-25), nothing
else. **Neither `layer` nor `node_kind` is on the wire** — only `pc` is stamped block-level;
the receiver derives `node_kind` + `layer_idx` from its replicated `program[pc]`, so it binds
`WeightRef{layer_idx, expert_id, role}` with no layer field in `DestRoute`.

**Stamp ownership.** The component that fills a destination block owns the destination `pc` stamp, and it
must stamp before publishing `B_READY`. For ordinary outputs that stamp is `program[src.pc].next_pc`;
for data-dependent regroup retry outputs it may be the current `src.pc`, but only through the Step-3
`OutputPcPolicy` contract. This is still a fresh output block; recirculation never means keeping a
consumed source block alive.

- **Local sink:** JobIssuer / `InitOutBuffer` stamps `sink.pc = ResolveOutputPc(src.pc, sop_policy)`;
  the default policy returns `program[src.pc].next_pc`.
- **Worker-direct remote sink:** the output wrapper stamps the peer block's receiver-entry `pc` as part
  of the same fill that writes the payload and sidecars.
- **Contribution block:** the Recombine wrapper stamps the `ContribBlock` with the destination-side
  contribution-consume `pc`, not with the sender's local compute `pc`.
- **Re-gather publish:** the destination-side Recombine SOP stamps the next `pc` only when its readiness
  predicate passes for the sequence/cohort it is publishing.

**Handoff protocol (DeviceScatter, e.g. routing -> dispatch):**
1. Sender JobIssuer creates the SOP-declared destination table, claims the used peer `Reception` blocks,
   stamps their receiver-entry `pc`, and records the refs in `ScoreBoard.recv_blocks[]`.
2. Routing workers resolve `expert -> device`, pick the stamped reception ref, and write each row to its
   static offset via the substrate `PeerWrite`. Per-row `DestRoute{dest, expert_id, batch_id}` rides with
   the row, and the writer sets the reception block's byte-per-row `valid[offset] = 1`.
3. Sender SBW performs the required system-scope completion fence and flips each used peer block to
   `B_READY` once the sender-local dispatch jobs complete. Unused destinations stay explicit null/unused
   refs, not zero-job scoreboards.
4. The receiver's JobIssuer fetches the ready local block, reads `pc`, resolves `program[pc]`, and issues
   the receiver-side SOP exactly as it would for any locally produced ready block.

**Return/combination handoff (DeviceGather / Recombine) follows the same ownership rule.** A remote
contribution does not directly advance the result unless the destination-side gather says the sequence is
complete. The remote side publishes a contribution block to the destination device/group; the
destination-side Recombine SOP owns validation, accumulation, readiness, and the final publish of the next
`pc`. The Step-1 `slot_epoch` stale guard protects every return address against a recycled slot.

**Program update coherence.** Because `pc` is only meaningful relative to the globally registered
program, runtime program swaps across devices are not allowed to race in-flight handoffs in 5a. Model
reload or program replacement must run under a global quiesce: stop admission, drain in-flight blocks and
handoffs, install the same new program on every device, then resume. Step 2 only specifies this invariant;
the quiesce mechanism is reserved with the issue-fence/control surface described in OVERVIEW §1.4.

**Net:** cross-device continuity is structurally supported by Step 1. Step 2 fixes the global-program
invariant and the stamp-ownership rule. 5b realizes the first dynamic handoff client without adding an
ownership-transfer protocol or a per-device Pipeline variant.

---

## 4. Pipeline data model — flat program + `pc`

The runtime carries a single **program counter `pc`** on each `DataBlock`; the program is a **flat,
end-to-end array of step descriptors** (one entry per pipeline-step of the whole forward pass):

```cpp
struct Step {
    BlockClass node_kind;   // SOP key (= the old BlockClass / "pipeline node kind")
    uint16_t   layer_idx;   // weight binding (WeightRef.layer_idx); uint16 ⇒ ≤65535 layers (ample for 5a, widen if ever needed)
    uint32_t   next_pc;     // successor index; default pc+1; non-linear branches allowed
    uint8_t    flags;       // bit0 TERMINAL | bit1 TERMINAL_META (host-output pool); remaining bits RESERVED
                            // (re-gather-predicate ref etc. are NOT defined in Step 2 — they land in 5b)
};

struct PipelineProgram {
    cuda::atomic<uint32_t, cuda::thread_scope_system> version{0};   // SAME seqlock contract as PipelineDescriptor
    uint32_t entry_pc;                   // feeder stamps newly admitted terminal-input blocks with this pc
    uint32_t n_steps;
    Step     steps[MAX_PROGRAM_STEPS];   // flat, pc-indexed; unrolled from the registration form (below)
};
```

The `DataBlock` carries **`pc`** (the advancement authority). **Type + default:** `pc` is a
**`uint32_t`** (matches `Step.next_pc` / `PipelineProgram.entry_pc`), added to the Step-1 `DataBlock`
(the field the Step-1 struct annotates as "Step 2 adds authoritative `pc`"). A freshly allocated /
recycled (`B_CLEANED`) block is zero-initialized to a sentinel **`INVALID_PC` (`0xFFFFFFFF`)**, never a
valid index. `pc` becomes authoritative only when it is **stamped**: the feeder writes `entry_pc` onto a
newly admitted terminal-input block, and `InitOutBuffer` writes the resolved output `pc` onto a sink —
default `steps[pc].next_pc`, or current `pc` when a Step-3 SOP emit explicitly requests
`RecirculateCurrent` — both **before** the block flips `B_READY`. So every block JobIssuer can fetch as a
pipeline source has a valid stamped `pc`; `B_CLEANED`/scratch blocks (which are never fetched as a
pipeline source — scratch is intra-SOP, §2.0) keep `INVALID_PC`, so an erroneous fetch traps on the
sentinel instead of indexing `steps[]` with garbage. `node_kind` + `layer_idx` are **derived** from
`steps[pc]`; JobIssuer may also stamp them onto the block as caches to avoid a program read on the hot
path — the shipped Step-1 `block_class`/`layer_idx` fields become exactly those caches (§4.1).

Program entry and exit are explicit, but not special runtime branches. The host feeder stamps each newly
admitted terminal-input block with `entry_pc`. The final operation is represented by a real node-kind with
a real SOP, usually an `OutputHead`-style node. `TERMINAL` means the produced block is not re-queued into
the internal program; `TERMINAL_META` means the sink is claimed from the host-visible terminal pool. A
trivial one-op program is therefore one real step whose flags mark it terminal, not a hidden special case
inside JobIssuer.

**Constants — two different axes.** `MAX_BLOCK_CLASS` sizes the **node-kind registry** (`SopFor`
table) = the number of *distinct* node kinds. Step 1 may carry a smaller compatibility placeholder
(current code: `16`); this Step-2 design raises the registry cap to `64`. `MAX_PROGRAM_STEPS` sizes the
**unrolled program** = Σ nodes over all layers; init to cover the deepest target
(`MAX_LAYERS · nodes_per_layer`, low thousands). Kinds vs positions — do not conflate.

### Registration form — flat by default, foldable replay (CUDA-graph imitation)

The **default** is the flat `steps[]` above — fully dynamic; any step may differ from any other (dense
vs MoE layers, irregular head/tail), with **no layer-loop and no layer-band keying**. Because LLM stacks
are mostly repeated layers, the host MAY register the program as a compact **section list**: each section
is either a folded repeated block or a tiny flat tail. The loader concatenates the expanded sections into
the single runtime `steps[]` array. This is the registration form behind the payload constraint in §6.1.

```
RepeatBlock { Step body[period]; uint32_t count; uint16_t base_layer, layer_stride; }
   → unroll: for r in [0,count): for s in body: emit { s.node_kind, base_layer + r·layer_stride, ... }

FlatTail { Step tail[n] }
   → append tail steps as-is
```

This is a direct **CUDA-graph imitation** (instantiate-once / replay), but it is a **load-time
compression of identical structure**, *never* a runtime structure — the runtime only ever sees the flat
`pc`. (A folded O(1) decode `steps(pc)` that skips the unroll is a reserved optimization for very deep
models — **D2.15**; not 5a.)

Example program (MoE transformer = two sections):
- Section 0, folded body: `AttnIn → NormRoute → Dispatch → ExpertIngress → CombineIn`
  (× `n_layers`, `layer_stride = 1`)
- Section 1, flat tail: `OutputHead` (`TERMINAL`, usually `TERMINAL_META`)

**Relationship to the existing `PipelineDescriptor`.** `PipelineProgram` generalizes today's single linear
`PipelineDescriptor` ([buffer_types.cuh:83](../../../../include/buffer_types.cuh)) (one stage list applied
to every buffer) into a **flat program of per-step node-kinds**; the per-step "how" moves to SOP (Step 3).
The legacy linear flow becomes the **`Legacy` node-kind's degenerate single-step program** (one step,
TERMINAL), so the existing single-op path keeps running unchanged until Step 3 migrates it.

**Transition coexistence rule (the two objects, one precedence).** During the Step-2→Step-3 window both
the old `PipelineDescriptor` (`pipeline`) and the new `PipelineProgram` (`program`) exist as device
fields, but JobIssuer selects **exactly one** by a fixed precedence, never both at once:

1. `program != nullptr && program->n_steps > 0` → **program path** (flat `pc` advancement). The
   `PipelineDescriptor` is ignored while a program is loaded.
2. else `pipeline != nullptr && n_stages > 0` → **stage-list path** (today's linear descriptor).
3. else → **Legacy single-op fallback** (the `DataBlock`'s own `func_type`/`directive_type`,
   [scheduler_daemons.cu:356](../../../../src/scheduler_daemons.cu:356)).

So loading a program **supersedes** the descriptor for issue decisions; the descriptor is kept only so an
unloaded program (case 2/3) does not break the Legacy regression path. They are never simultaneously
authoritative.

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

### 5.1 The output-PC stamp

```
JobIssuer (per round):
  src = claim DataBlock (B_READY)              // carries pc
  s   = program[pc]                            // {node_kind, layer_idx, next_pc, flags}
  ... issue this step via SOP(s.node_kind) ... // SOP arrives Step 3; dummy here (weights ← s.layer_idx)
  policy = SOP output policy                   // default: DefaultNext
  pc_out = ResolveOutputPc(pc, s, policy)       // next_pc, or current pc for regroup retry carriers
  InitOutBuffer(sink): sink.pc = pc_out         // ← output stamp (+ cache node_kind/layer_idx of pc_out)
ScoreBoardWatcher:
  flip sink B_READY (UNCHANGED) → downstream JobIssuer sees pc_out
```

SBW stays a one-line status flip — it does **not** touch `pc`. The output `pc` is already on the buffer
because **JobIssuer** stamped `pc_out` at issue time in `InitOutBuffer` (§5.1 listing), not because SBW
wrote it; SBW only flips `B_FILLING → B_READY`, at which point the downstream JobIssuer reads the
already-stamped `pc_out`. A `flags & TERMINAL` step → JobIssuer routes the sink to the output path
instead of re-queuing. A regroup retry output is the same mechanism with `pc_out == pc`: JobIssuer may
later fetch that fresh `B_READY` block and re-enter the same regroup SOP.

**The output stamp also selects the sink's meta-pool (Step 1 §3c).** `steps[pc_out].flags &
TERMINAL_META` tells JobIssuer the sink is host-output (→ claim from the small **pinned-DRAM** pool) vs
internal (→ **HBM** work pool). Host-visibility is decided by the same step lookup — no separate decision
point; internal steps stay HBM, only the final (host-output) step crosses to DRAM. Recirculate outputs
therefore use the current step's meta-pool, which is the intended retry-carrier pool.

This generalizes today's `InitOutBuffer` ([scheduler_daemons.cu:203](../../../../src/scheduler_daemons.cu:203)),
which currently propagates `func_type`/`directive_type` flat; the output stamp adds `pc_out` (and the
cached `node_kind`/`layer_idx`) plus the meta-pool selection.

### 5.2 Two-level unblocking — the load-bearing decision

A fundamental fact: **one ScoreBoard per SOP-instance; pipeline nodes span ScoreBoards.** This forces
**two separate** unblock mechanisms — and the cross-node one is *not* the waitlist:

| Level | Spans | Unblock mechanism |
|---|---|---|
| **Intra-SOP** (within one ScoreBoard) | stages of one SOP | waitlist + per-stage scoreboard counters (`RowStripe`/`FullBarrier`) — **existing** |
| **Inter-SOP / Pipeline** (across ScoreBoards) | pipeline nodes | **`B_READY` flip + JobIssuer pull** — the stamped PC + block status *is* the cross-node dependency |

So **JobIssuer does NOT "continue" a specific buffer.** When an SOP completes, SBW flips its sink
`B_READY` carrying `pc_out`; that sink is now just another candidate in the pool. JobIssuer returns to its
fetch loop and pulls **whichever `B_READY` block its fetch policy selects** (§5.3). The waitlist is
**never** used for cross-node deps. The next step is unblocked by **status visibility**, not by the
dependency mechanism.

### 5.3 Scheduling modes — `rt_cfg.sched_mode ∈ {T, L, P}`

The mode defines **which batch JobIssuer issues for next** (runtime enum, switchable via `UpdateConfig`;
**default `T`**, the throughput norm). In plain terms:

- **L (latency-priority)** — JobIssuer **sticks to one batch** until it reaches the end of the program
  before turning to a second. No matter what re-batching happens, **only tokens from one initial terminal
  batch exist in the pipeline at a time**.
- **T (throughput-priority)** — JobIssuer always seeks the **READY batch with the highest `pc`** to issue,
  potentially driving all workers at 100%.
- **P (pipelined)** — **between L and T**: it *is* L when no disaggregation exists (the batch never leaves
  the device), but unblocks issuing **as soon as the current batch is about to leave the device** — i.e.
  either no jobs are running, or **all remaining in-flight jobs sit at a device-leaving boundary** — at
  which point it seeks the READY batch with the highest `pc`.

**Admission is the shared substrate; `sched_mode` only bounds how many credits are outstanding.** The
mode and the Step-1 `credits{K_max}` admission atom (§3d) are **one mechanism, not two**: every mode
admits a stage-0 source only via `credits.fetch_sub` (>0), and SBW returns a credit on batch-complete via
`credits.fetch_add(1)`. What differs per mode is the **inflight ceiling**, not the wiring:

| Mode | Inflight admission ceiling | Selection |
|---|---|---|
| **L** | **1** batch (admit no second until the first terminates) | traced (poll the stamped successor) |
| **T** | up to **`K_max`** (Step 1 §3d) | anonymous drain-priority scan |
| **P** | **1 on-device + the off-device-in-flight set** (strictly < `K_max`) | traced + leaving-boundary trigger |

So the credit atom is the safety floor (deadlock-freedom) for all three; `sched_mode` is the liveness
policy layered on top. **This admit/release wiring is implemented in Step 2** (Step 1 §3d deferred it to
"Step 2/3"). `device_agent` initializes the atom to a nonzero bootstrap default
(`K_MAX_STUB = N_TERMINAL`) so the Legacy fallback can admit work before any program is loaded;
`ApplySetProgram` resets it to the program-specific `K_max` stub on load (same `K_MAX_STUB` until Step 3
computes the real value). The real `K_max` *value*
stays an inert ≥1 stub until Step 3 supplies the per-SOP block-set (§6.4). **Granularity is Step-3's too
(M2):** Step 3 wires the credit as a **per-pool free-block budget** decremented by the actual SOP block-set
size; Step-2's scalar `fetch_sub(1)`/`fetch_add(1)` is the **bootstrap stub** — exact for the dummy
single-sink SOPs here (a batch's block-set is one block) and unchanged by the refinement, so the Step-2
Pipeline substrate is **agnostic to credit granularity**. (See [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8 M2.)
See IMPLEMENT task F.

Drain-priority (highest-`pc` `B_READY`) is the default fetch order. Details:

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
- **Mode P (pipelined)** — Mode L's trace **while the batch is on-device**, but the moment the current
  batch is **about to leave the device** — **all its remaining in-flight jobs sit at a device-leaving
  boundary (`DeviceScatter`), or none are running** — JobIssuer **admits + traces the next furthest-`pc`
  READY batch**, overlapping the new batch's prep with the outgoing batch's departure. It does **not** wait
  for the outgoing batch's data to *physically* leave: reaching the leaving boundary is **equivalently
  sufficient**, because nothing further will be issued for that batch on this device — waiting longer only
  wastes the next batch's preparation time. Returns re-enter via drain-priority pull (a returning batch has
  high `pc` → wins the next trace selection). Concurrency = 1 on-device + the off-device-in-flight set —
  strictly less than Mode T's fill-to-`K_max`. Latency cost depends on layout (§5.5).

  **Step-2 scope — Mode P is spec-only / not testable here.** The "device-leaving boundary" is a step
  flagged `DeviceScatter`, a **5b MoE node_kind that does not exist in Step 2**. Step 2's dummy-SOP
  programs have **no** leaving boundary, so the leaving-boundary detector has nothing to fire on and Mode
  P is **not in the Step-2 test gate** (only T and L are tested; IMPLEMENT §6 test 6). Step 2 therefore
  **specifies** Mode P and **implements only Modes T and L**; the Mode-P detector + its test land with
  5b when `DeviceScatter` exists. (Modes L and T fully cover the dummy-SOP, single-device, no-handoff
  workloads Step 2 can construct.)

**Mode L caveat — tracing is for linear runs only.** It is clean on linear segments (the attention
sub-graph, FFN-within-an-expert). At a **fan-out/handoff** (Dispatch) the batch becomes N peer blocks →
not one ref; there Mode L blocks on the **home re-gather join** (§5.4, counters == K), same as Mode T, and
simply admits no other batch to fill the idle gap. So **Mode L = trace-where-linear + block-on-join-at-
boundaries, one batch at a time.** Mode P is exactly the variant that *does* admit another batch into that
gap.

### 5.4 Data-dependent re-gather boundaries (generic capability) — Recombine

The Pipeline layer must support **one** capability beyond plain successor edges, or re-batched flows with
**heterogeneous completion** deadlock: a **boundary whose next batch is gated on a data-dependent readiness
predicate**, evaluated by the next node's SOP-owned emit selector (`ReadyEmitSelector`, Step 3), instead of
by block-level all-rows-done.

**What the Pipeline layer provides (generic, zero domain content):**
- readiness MAY be SOP-owned state computed from the row sidecars the substrate already carries (Step 1);
- a **re-gather/emit node** whose owner-side SOP admits only units satisfying the predicate; non-ready
  units are simply not emitted yet (their contributions have not all arrived);
- an output-PC resolver with a default advance (`pc_out = next_pc`) and a bounded SOP override for
  retry carriers (`pc_out = pc`). This is the substrate hook the phase-5b Attention re-batch SOP needs to
  emit ready cohorts forward while recirculating not-yet-ready cohorts through the same regroup node;
- this is a Pipeline boundary by §2.1 (next batch not enumerable until the predicate holds) → it gets a
  JobIssuer re-entry + the normal `B_READY`-pull advancement.

**What the Pipeline layer must NOT know:** the predicate, the state shape, the accumulation rule —
those are SOP / WorkerOP / 5b realization code. (Pipeline keeps treating nodes opaquely; no `top_k`, TP degree,
accumulator, expert, or partition concept enters the Pipeline structs or logic.)

**What Step 2 actually delivers for this:** *no predicate or accumulation logic.* A completed
re-gather/emit result is mechanically **just a generic Pipeline boundary** (§2.1): a fresh output
DataBlock stamped with an output `pc`, `B_READY`-pull advancement, opaque `node_kind`. The default output
`pc` is `next_pc`; an SOP may request `RecirculateCurrent` for a retry/regroup carrier. Step 2 owes only
that it does **not** bake in block-granular all-rows advancement that would foreclose finer gating —
advancement rides stamped `pc` + `B_READY` (§5.2), never a "this whole block's rows are all done"
assumption. The readiness scan + emit hook is the SOP interface (**Step 3**); the contribution carriers
are ordinary Step-1 `DataBlock`s.

**Firing granularity — per sequence (the correct unit), mechanism deferred.** Recombine contributions are
**per-token** (a token's top-k expert outputs), but the attention boundary fires **per-sequence**: a
sequence enters the next attention only when **all its tokens** have completed Recombine. The fire signal
is therefore **per-sequence — NOT per-`DataBlock`, NOT per-token.** Firing a re-gather on a per-`DataBlock`
"all rows `B_READY`" signal is **wrong**: a recombine output block may hold partial or mixed sequences, so
attention would run on incomplete sequences. MoE skew + FFN re-batching already give a *partial, minimal*
sequence-level re-batching for free (short sequences complete sooner), but a **well-guaranteed per-sequence
ready signal does not yet exist**. Step 2 only guarantees the advancement model leaves room for sub-block
gating; the per-sequence ready rule (and any more aggressive ready-sequence regrouping that breaks
original-batch cohesion) is **deferred to phase 5b** (D3.6).

**Trigger and publication (no retained/reserved status).** The Recombine accumulator is an ordinary
`B_FILLING` sink (invisible to source/sink claims while filling); the owner-side Recombine SOP is triggered
by arrived contribution blocks (`B_READY`, JobIssuer-visible) or by its window/watermark policy, sums them
in, and SBW publishes the accumulator `B_READY` on scoreboard completion (`finished == expected`, Step-3
M3). No `B_RESERVED`/`JoinMeta`/retained anchor (D1.15).

**Why it is a Pipeline concern at all:** block-granular all-rows advancement head-of-line-blocks and can
deadlock under re-batching; finer predicate gating does not. So the substrate must *support* readiness
gating below whole-block granularity — and must not bake in any particular predicate.

**Recombine clients (realized in 5b, NOT here):** MoE TopK — `expected = top_k (+ shared/residual)`,
`op = weighted_sum`, `key = seq_id`/`DestRoute`; TP — `expected = tp_degree`, `branch_id = partition id`,
`op = sum`/slice-assemble+sum. Full mechanics + correctness-first contribution transport live in
**phase5b/DESIGN_moe_dispatch_combine.md §2c / D8.2** and **D2.12**. This section only fixes the *capability* the Pipeline layer owes.

### 5.5 Mode P layout sensitivity & device statefulness

Mode P's "treat-as-finished once all remaining jobs reach the device-leaving boundary" is correct **iff
the device holds no inbound obligation for the departing batch** — i.e. the batch does not return here.
Whether it returns is a **program-path** property, not a substrate mode: a **zig-zag** path (`A→FFN→A`, the
Recombine output addressed back to the origin device) returns; a **forward** path does not. So Mode P's
added latency, if any, comes only from a *return* contending with a freshly-admitted batch:

| Path / layout | Returns to same device? | Mode P latency cost |
|---|---|---|
| **Forward (meshed / layer-per-device)** | No | **none** — admitting new is pure win |
| **Symmetric (DP-attn + EP/TP-FFN), zig-zag** | "leaves," but reciprocal **inbound** work fills the bubble | **none** — Mode P ≈ Mode L (aggregate on-device work never empties) |
| **Partial disaggregation (attn-group ↔ FFN-group)** | Yes — bounces between two groups | **possible** — the returning batch contends with the newly-admitted one |

So the device-statefulness axis is just: does this batch's program path **return here (zig-zag)** or **flow
forward**? Mode P pays only when a zig-zag return contends; a forward path makes Mode P free.

**Deployment layout is load-time configuration, not mid-flight adaptation.** The loaded
`PipelineProgram`/SOP set declares, per Recombine boundary, the destination — origin device (zig-zag) or a
forward device:

| Deployment layout | Recombine destination |
|---|---|
| TP attention + EP/TP FFN | zig-zag back to the attention-owned device |
| Attn group ↔ FFN group pingpong | zig-zag back to the owning group (a load-time owner-group id) |
| Layer-per-device / meshed pipeline | forward to the next device |

The substrate does not choose a topology at runtime. It provides fixed capabilities (`BlockRef`, sidecars,
`seq_id` key, stale guards); the loaded program selects each boundary's Recombine destination. An **owner
group id** is a device-set index from the loaded deployment program — a load-time placement label, not
dynamic routing state. Hardware layout is assumed stable for the lifetime of an in-flight program and
changes only under the quiesced program-swap protocol.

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

**Payload-sizing constraint (decided).** A `HostCommand` payload must fit `CMD_PAYLOAD_BYTES` (the existing
`SetPipelinePayload` is 324 B and has a `static_assert`). The **unrolled** `steps[]` of a real model does
**not** fit. Therefore `SetProgram` ships a compact **section list**: a small `n_sections` sequence whose
sections are folded `RepeatBlock`s and/or tiny flat tails. The common transformer form is one repeated
body section plus one flat `OutputHead` tail section. The device-side `ApplySetProgram` concatenates the
expanded sections into `steps[]` in HBM at load (§4 registration form, before the seqlock write window).
The fallback for a program too large to express in the inline section list — point the command at a
host-pinned staging buffer the decoder copies from — is reserved but not needed in 5a. **Lean: folded
inline section list + device-side unroll** (IMPLEMENT §D.1).

The active device-side program lives in HBM, not host-pinned memory or constant memory. The host still
keeps a normal CPU snapshot of the last accepted logical program because the user configures the Pipeline
through host APIs, and because validation, readback, debugging, and future model-reload decisions need a
host-visible copy. The device-side HBM object is the execution authority; the host snapshot is the
control-plane mirror. `SetProgram` updates them transactionally at the API level: the host validates and
builds the program, sends it through the command queue, waits for device acknowledgement, and only then
marks the host snapshot as active for that device or device group. This is low-frequency control-plane
work, so the extra host bookkeeping does not put PCIe on the scheduling hot path.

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
batch from the frozen copy. This mechanism gives one issued batch a consistent descriptor view and
prevents torn reads while the host command decoder is publishing a new object:

- the reader never accepts odd-version or torn contents;
- a batch issued from a captured descriptor does not mix entries from two writes;
- after the even-version publish and command acknowledgement, newly admitted work can resolve the new
  program.

For the program, Step 2 resolves this as the **lean single-step read** (IMPLEMENT §D.3): JobIssuer reads
`program[pc]` under the seqlock and stamps `pc'` from that stable step. This is valid under the **runtime
swap contract in §6.6**: program replacement is a live control-plane operation, not an in-flight hot swap.
It requires global quiesce/drain before any old `pc` can be reinterpreted by the new `steps[]`.

### 6.4 Load-time validation (exists, generalized)
`ApplySetPipeline` already rejects illegal programs **before** the write window (the
`MAX_BARRIER_FREE_DEPTH` run-length check, re-validated on `UpdateDirective`,
[coordinate_daemons.cu:15](../../../../src/coordinate_daemons.cu:15)). Generalize the validation set to
the program:
- every `steps[i].next_pc` is **in range** (`< n_steps`) and every `node_kind` is **registered** (has an
  SOP once Step 3 lands);
- the program is **terminal-reachable** (every reachable path hits a `TERMINAL` step);
- **unroll bounds** (active, checked when expanding a `RepeatBlock`): the unrolled `layer_idx` fits its
  type — `base_layer + (count-1)·layer_stride ≤ 0xFFFF` (`uint16_t`) — so a deep model with a large
  `count` × `layer_stride > 1` cannot silently wrap; and total unrolled `n_steps ≤ MAX_PROGRAM_STEPS`;
- `K_max ≥ 1` satisfiable (Step 1 §3d) — **reserved inert stub in Step 2.** Evaluating it needs the
  per-SOP block-set (`per_batch_demand`), which only Step 3 supplies; in Step 2 this check **returns true
  unconditionally**. The real gate — "the program fits HBM, else a **config error at load**, not a runtime
  hang" — lands with Step 3. Listed here so the validation surface is complete, but it is **not** an active
  Step-2 gate.

The active Step-2 gates (registered `node_kind`, in-range `next_pc`, terminal-reachable, and
unroll-overflow bounds) reject a bad program with `InvalidPayload`, exactly as a bad stage list does today.

### 6.5 What Step 2 reuses vs. generalizes

| Machinery | Step 2 |
|---|---|
| `HostCommandQueue` + `HostCommandDecoder` + `ready`/`result` handshake | **reuse as-is**; add one command type |
| Seqlock version (odd/even, threadfence) | **reuse as-is** on `Pipeline.version` |
| Per-batch snapshot freeze into scoreboard | **reuse as-is**; snapshot the program instead of the stage list |
| Temporary-blockage spin (odd window) | **reuse as-is** |
| Load-time validation gate | **generalize** to node_kind/`next_pc`/terminal/unroll-overflow checks (active); `K_max≥1` is an inert stub until Step 3 (§6.4) |
| Registered object | **new shape**: flat `pc`-program (`steps[]`, foldable replay) vs flat stage list |
| `InitOutBuffer` propagation | **add** output-PC stamp (default successor `pc'`, SOP recirculation override) + meta-pool selection |
| Admission credit `DeviceConfig.credits` (device_config.cuh:101, Step-1 reserved inert) | **back + init** to a nonzero bootstrap default (`K_MAX_STUB = N_TERMINAL`) so Legacy fallback can run before any program load; `ApplySetProgram` resets it to the program-specific `K_max` stub on load (same `K_MAX_STUB` until Step 3 computes the real value); **wire** admit (`fetch_sub`) / release (`fetch_add`) per `sched_mode` (§5.3) |

### 6.6 Cross-device update coherence — decided, reserved for implementation
For multi-device with a replicated program, a host swap must update all devices. Per-batch freeze keeps
each device's in-flight batches safe, but a row handed off mid-swap (§3) could reach a peer whose program
version differs and resolve a different successor. The answer is the same mono-program rule as D2.1 and
D2.6: at any running instant there is one active Pipeline program for the device group, and all devices
must agree on it. A model or Pipeline replacement is therefore a group operation, not a per-device hot
patch.

Program swaps are rare (model reload / user-selected Pipeline replacement) and run under a **global
quiesce**. "Runtime swap" in 5a means **no recompile and no TAPID service restart**: a user can request a
new `PipelineProgram` from a running terminal, notebook, or service client. It does **not** mean old and
new programs overlap in flight. The required boundary is:

1. stop admitting new terminal inputs immediately;
2. void or reject inputs that are queued but not yet admitted, so the service never secretly resumes user
   data under a different program;
3. drain all in-flight blocks and cross-device handoffs until no old-program `pc` remains anywhere in the
   device group;
4. install the same new program on every device through `SetProgram`;
5. update the host-side active snapshot only after all target devices acknowledge success;
6. resume admission, at which point user-submitted data runs only on the new program.

So the seqlock is the torn-read guard for the install window; the quiesce/drain is the semantic guard that
keeps inference results unambiguous. Step 2 specifies this hard boundary and reserves the issue-fence /
control surface (OVERVIEW §1.4) as its natural hook; no in-flight hot-swap mode is part of Step 2.

---

## 7. Files touched (summary; details in IMPLEMENT)

| File | Change |
|------|--------|
| `include/config.cuh` | raise `MAX_BLOCK_CLASS` from the Step-1 placeholder (`16`) to the Step-2 registry cap (`64`) |
| `include/buffer_types.cuh` | add `PipelineProgram`, `Step`; add **`uint32_t pc`** field on `DataBlock` (advancement authority; default `INVALID_PC` sentinel; `block_class`/`layer_idx` become caches of `program[pc]`); keep `PipelineDescriptor` until Step 3 migrates SOP out (coexistence precedence §4) |
| `include/config.cuh` | also add `MAX_PROGRAM_STEPS` (unrolled program cap) and `INVALID_PC = 0xFFFFFFFF` |
| `include/device_config.cuh` | add `PipelineProgram* program` (HBM, versioned — D2.2) alongside existing `pipeline` |
| `src/coordinate_daemons.cu` | add `ApplySetProgram` (seqlock writer + active validation + folded-replay unroll; `K_max≥1` is an inert stub §6.4), wire into `DecodeHostCommand` |
| `src/scheduler_daemons.cu` | program snapshot reader (`program[pc]`); JobIssuer computes the default successor `pc'`, applies any SOP output-PC policy, and stamps the sink in `InitOutBuffer`; terminal handling; **drain-priority fetch** (Mode T, highest-`pc` `B_READY`) + **traced fetch** (Mode L); **credits admit/release wiring** (`fetch_sub` on stage-0 admit / `fetch_add` on batch-complete, §5.3). Mode P = spec-only (deferred to 5b, §5.3) |
| `include/buffer_types.cuh` (`RuntimeConfig`) | add `sched_mode ∈ {T, L, P}`, **default `T`** (the norm, D2.11; runtime-switchable via `UpdateConfig`); `ConfigField` enum entry |
| `include/device_config.cuh` (`DeviceConfig`) + `src/device_agent.cu` | back + init the **already-declared** `DeviceConfig.credits` atom ([device_config.cuh:101](../../../../include/device_config.cuh), device-scope, Step-1-reserved inert) to a nonzero bootstrap default (`K_MAX_STUB = N_TERMINAL`) so Legacy fallback can run before `SetProgram`; `ApplySetProgram` resets it to the program-specific `K_max` stub at program load (same `K_MAX_STUB` until Step 3 computes the real value); admit/release wired in `scheduler_daemons.cu` |
| host command path | a `SetProgram` command (extend `HostCommandType` + payload; folded section-list form, fits `CMD_PAYLOAD_BYTES` §6.1) + `host_scheduler` method |
| `tests/` | dummy-SOP transition test; meta-pool selection test; mode-T/L advancement test (Mode P deferred) |

> **5b ripple (not Step-2 code, recorded so it is not lost).** The §5.4 Recombine client needs:
> ordinary contribution `DataBlock`s (no retained anchor — D1.15), a `B_FILLING` accumulator whose
> scoreboard `expected` = the key's contribution count, commutative contribution accumulation, the
> `ReadyEmitSelector` emit hook, `OutputPcPolicy` for default-advance vs retry-recirculate outputs, and
> the **per-sequence** ready rule (realized in phase 5b, D3.6).
> Step 2 establishes the *advancement framework*; these land in 5b SOPs.

---

## 8. Open questions

None. D2.1-D2.15 are captured in the decisions log below; implementation details remain in the
IMPLEMENT file.

---

## 9. Decisions log

- **D2.1 — layer-band keying removed by flat `pc` (decided 2026-06-22).** In the flat program every
  layer's steps are listed explicitly, or generated from a load-time `RepeatBlock` before execution. A
  heterogeneous stack therefore needs no per-layer edge override: dense-FFN layers, MoE layers, irregular
  head/tail nodes, and model-specific exceptions are all ordinary `steps[]` entries with their own
  `node_kind`, `layer_idx`, and `next_pc`. The question only existed under the older edge-graph plus
  layer-loop model. The flat `pc` model dissolves it.
- **D2.2 — PipelineProgram lives in HBM with a host-side accepted snapshot (decided 2026-06-22).** The
  device-side `PipelineProgram` is HBM-resident and versioned with the same seqlock pattern as the current
  `PipelineDescriptor`. JobIssuer reads it on device, so no PCIe round trip sits on the scheduling path.
  The host keeps a CPU snapshot of the last accepted logical program because the user configures the
  Pipeline through host APIs and because validation/readback/debugging need a host-visible copy. The HBM
  object is the execution authority; the host snapshot is the control-plane mirror. A `SetProgram` API
  call validates and builds the program on the host, uploads through `HostCommandQueue`, waits for device
  acknowledgement, and only then marks the host snapshot active for that device group.
- **D2.3 — terminal/output-head is a real node; entry is explicit program metadata (decided
  2026-06-22).** Runtime terminal handling is uniform: the final program step is a real `node_kind`
  (for example `OutputHead`) with a real SOP, and `flags & TERMINAL` tells JobIssuer that its result is
  not re-queued. `flags & TERMINAL_META` selects the host-visible terminal pool for the sink. The
  beginning is not a JobIssuer special case either: the host feeder stamps newly admitted terminal input
  blocks with `PipelineProgram.entry_pc`. Host-side Pipeline builders may offer PyTorch-like ergonomics, such as taking a
  chain of ops and wrapping the first and last positions automatically, but the runtime receives explicit
  `entry_pc`, real terminal node(s), and validated terminal reachability. Trivial single-op programs are
  represented as one real step with `TERMINAL`/`TERMINAL_META`, not as a hidden branch in JobIssuer.
- **D2.4 — program swap uses global quiesce/drain (decided 2026-06-22; clarified 2026-06-22).** Runtime
  model or Pipeline replacement is a group-level operation because all devices share one active flat `pc`
  program. "Runtime" means no recompile and no TAPID service restart; a running client can request
  `SetProgram`. It does **not** mean in-flight hot swap. The host stops admission, voids or rejects
  queued/not-yet-admitted inputs, drains all in-flight blocks and cross-device handoffs so no old `pc`
  remains, uploads the same new program to every device, updates the host-side active snapshot after all
  devices acknowledge, then resumes. New user data must be submitted after the swap succeeds; TAPID must
  not secretly resume pre-swap queued data under the new program. The quiesce implementation should use
  the issue-fence/control surface already reserved for cross-wheel control.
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
  registered object's shape and adds the output-PC stamp.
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
- **D2.14 — Mode P (pipelined) (decided 2026-06-20; trigger refined 2026-06-22).** Trace like Mode L
  on-device, but admit + trace the next furthest-`pc` batch **the moment the current batch is *about to
  leave* the device** — all its remaining in-flight jobs sit at a device-leaving boundary (`DeviceScatter`)
  or none are running. **Not** when its data has physically left (that is too slow and wastes the next
  batch's prep): reaching the leaving boundary is equivalently sufficient since nothing more will be issued
  for it on this device. Returns re-enter via drain-priority pull. Fills the off-device bubble Mode L
  wastes, bounded below Mode T. Correct without latency cost **iff the batch's program path does not return
  to this device** — a **forward** path leaves nothing behind; a **zig-zag** path (`A→FFN→A`) returns.
  Latency cost only under **partial disaggregation** (return contends with the new batch); none for forward
  meshed paths or symmetric (inbound fills the bubble). Surfaces the **device-statefulness** axis:
  zig-zag-return vs forward program path. P = **Pipelined** (software-pipelining batches across the leaving
  boundary). (§5.3, §5.5)
- **D2.12 — Pipeline provides data-dependent re-gather boundaries; Recombine is the first client family
  (decided 2026-06-20; generalized 2026-06-23; retained-anchor substrate dropped 2026-06-25).** Generic
  capability (Pipeline layer): a re-gather/emit node whose SOP-owned selector publishes only units
  satisfying a **readiness predicate**; a Pipeline boundary by §2.1. Pipeline supplies the default
  default successor stamp and permits a bounded `RecirculateCurrent` output-PC policy for retry carriers, but
  carries **no** predicate/state/accumulation — those are SOP/5b realization code. Required because block-granular
  all-rows advancement deadlocks under re-batching. **First realizations (5b, not Pipeline):** MoE (`expected = top_k +
  optional shared/residual`, weighted sum, `seq_id` key) and TP (`expected = tp_degree` or coverage mask,
  sum/slice assemble) via **ordinary contribution `DataBlock`s + a `B_FILLING` accumulator** (no retained
  anchor — D1.15) and correctness-first `ContribBlock` transport. The attention fire signal is
  **per-sequence**; its mechanism (Attention re-batch SOP) is **phase 5b**, not 5a — 5a verifies MoE with
  injected independent post-attention vectors. (§5.4, ../phase5b/DESIGN_moe_dispatch_combine.md §2c / D8.2, ../phase5b/README.md)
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
- **D2.6 — cross-device PC continuity (decided 2026-06-22).** All devices load the same
  `PipelineProgram`; `pc` is a global program position, while execution remains device-local and
  ownership-driven. A device only issues work for blocks it owns (`B_READY` in a local pool). Any producer
  that fills a destination block, local or remote, owns the destination `pc` stamp and must publish it
  before `B_READY`. Handoffs therefore move stamped blocks, not ownership messages or per-device pipeline
  variants. Rebatching creates new cohorts/blocks with their own block-level `pc`; per-row identity and
  return routing stay in sidecars. Runtime program swaps across devices require global quiesce/drain in
  5a so the same `pc` never means different steps on different devices. (§3, §6.6.)
- **D2.16 — what Step 2 validates, the dummy-SOP form, and the bring-up vertical slice (decided
  2026-06-22).** Step 2's contract is the **JobIssuer progression loop** (fetch-by-mode → admit-by-credit
  → resolve `program[pc]` → stamp output `pc` → flip `B_READY`); a **dummy SOP** is just a **value-preserving op**
  (identity / MatSum-identity / copy-out), issued through the existing single-op path driven by the
  program — **no `SopFor`, no SOP registry in Step 2** (that is Step 3), so the Step-2→3 boundary is clean
  and Step 2 owes the SOP layer nothing. Value-preservation is the **correctness oracle**: per-token
  output == input, and labeled `seq_id`/`pos` must land at the right home/output slot (trace accuracy).
  The Step-2 test gate asserts **three distinct classes**, only one value-based: (1) correctness/trace
  (value identity + label match), (2) block-conflict (CAS claim exclusivity — no two rounds hold the same
  `dblock_id` in `B_FILLING`), (3) Mode L/T accuracy via the **issue/admission trace, NOT wall-clock**
  (identity ops are ~instant) — needs a per-issue-round trace record. **Intrinsic limits:** with 1-job
  identity batches the `credits` **release timing is degenerate** (real batch-complete timing depends on
  Step-3 M2 counter-authority), and Mode P is untestable (no `DeviceScatter`) — both are validated later,
  not patched here.

  **Bring-up vertical slice (implementation-time, not Step-2-alone).** Testing the pipeline *under the
  final TAPID shape* (JobIssuer↔`SopFor`↔WorkerOp-ABI) cannot be done against the **Legacy bypass** — that
  is a different, simpler path. So the first implementation increment is a **minimal *durable* vertical
  slice**: pipeline + a **1-stage identity SOP** (the Step-3 skeleton's first entry) + a **1 identity
  WorkerOp body** (the Step-4 skeleton; MatSum-identity is the seed), wired through the **real** `SopFor`
  and WorkerOp ABI — *not* the Legacy bypass. Small, throws nothing away, surfaces integration/grid-class
  bugs early, and gives M1–M5 (Step 3) a *working* spine to extend rather than paper. **Sequencing:** Steps
  3–6 are designed to satisfaction *before any further coding* (doc patches are cheaper than coded-path
  patches); the slice is the first thing built once that design layer is frozen. (See DESIGN_step3 §1
  bring-up note.)

---

## 10. Implementation boundary

File-level migration tables, exact call sites, code facts to preserve, and test commands live in
[IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md). This design doc should change when the Pipeline
**contract** changes; the implementation doc evolves as code facts or migration ordering change before
Step 2 coding starts.
