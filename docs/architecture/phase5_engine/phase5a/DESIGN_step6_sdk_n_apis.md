# Phase 5a · Step 6 — SDKs and APIs

**Depends on:** Steps 1-5. **Status:** not started.
**Implementation notes:** [IMPLEMENT_step6_sdk_n_apis.md](IMPLEMENT_step6_sdk_n_apis.md).
**Progress:** [PROGRESS_step6_sdk_n_apis.md](PROGRESS_step6_sdk_n_apis.md).

Step 6 is the exposed-surface contract for TAPID core. Steps 1-5 define the substrate and the three runtime
wheels; this step names what leaves those cores and becomes usable by developers and runtime users.

There are two surfaces:

- **SDKs** are compile/link-time extension points. A developer adds SOPs, WorkerOPs, RequestOPs, GrantOPs,
  CoordTriggers, and compile-time capacity choices without editing daemon bodies or private core headers.
- **APIs** are runtime control points. A user or service loads a model, loads/swaps a Pipeline program,
  enables coordination, updates runtime configuration, feeds inputs, and gathers outputs without knowing the
  TAPID internals below.

The split is intentional. SDKs extend the vocabulary TAPID can run; APIs select and operate one running
instance from that vocabulary.

## 1. Scope

### In scope

- Carve public headers under `include/tapid/` for the Steps 3-5 registration contracts (SOP / WorkerOP /
  coordination); the Step-2 Pipeline gets a runtime-data-construction helper header (`tapid/pipeline.cuh`),
  consumed by layer-shape templates and test gates, not a per-model public API surface (**clarified
  2026-07-01**, §2.6, §3.1, §3.2).
- Define one shared registry mechanism for all compile-time registered leaves, including layer-shape
  templates (§2.6).
- Define the runtime API families that use already-compiled leaves.
- Name the central compile-time configuration surface and distinguish it from runtime `UpdateConfig`.
- Dogfood in-tree SOPs, WorkerOPs, coordination protocols, and layer-shape templates through the same
  public surfaces.

### Out of scope

- Authoring new model ops such as RMSNorm, Router, Attention, or full MoE dispatch/combine clients. Those are
  5b users of this surface.
- Runtime loading of new device code. `__device__` function pointers must be linked into the binary, so
  adding a new op requires a recompile.
- Replacing the four Step-5 coordination daemon loops. Step 6 only populates their leaf tables through SDK
  registration.
- Full host API language bindings. This document names the native C++/CUDA-facing control surface; Python or
  service bindings can wrap it later.

## 2. SDKs

SDKs make "develop around TAPID, not inside it" concrete. A developer includes only `tapid/*.cuh`, writes
typed leaves against opaque contexts and descriptors, registers them with one macro per leaf, recompiles,
and never edits `JobIssuer`, `PersistentCore`, coordination daemons, queue internals, scoreboard internals,
or pool internals.

The SDK set is:

```
Job Handling SDK:    REGISTER_SOP
Computation SDK:     REGISTER_WORKER_OP ; TileCtx / KernelDescriptor helpers
Coordination SDK:    REGISTER_COORD_TRIGGER ; REGISTER_REQUEST_OP ; REGISTER_GRANT_OP ; REGISTER_COORD_PROTOCOL ;
                     REGISTER_HOST_SIGNAL (§2.4, added 2026-07-06) ; CoordUserView<T> typed payload views
Layer-shape SDK:     REGISTER_LAYER_SHAPE (§2.6) -- host-side only, no device symbol required
Config SDK surface:  compile-time capacity constants and namespace caps
Shared plumbing:     hook macros -> device fn symbol + host registrar; protocol/config metadata -> descriptor registrar
```

### 2.1 Shared registry mechanism

**Designed for.** The registry mechanism replaces per-op daemon switches and hand-populated tables with a
drop-in table fill. It serves SOPs, WorkerOPs, RequestOPs, GrantOPs, CoordTriggers, and CoordProtocol
metadata with one registrar/upload pattern.

**Why this shape.** Device code cannot call a function that was not linked into the binary, so the realistic
extension floor is "author a new translation unit and recompile." The SDK removes core edits, not rebuilds.
Static host registrars also avoid a central manifest file that every op author must edit.

**Core wiring.** Each macro creates a device-visible function pointer symbol and a host-side registrar. At
startup, host bootstrap calls `InitRegistries()` after pool/weight allocation and before daemon launch. It
resolves device function addresses with `cudaMemcpyFromSymbol`, fills device registry globals, uploads
descriptor mirrors, and validates required ids.

Mock shape:

```cpp
// author's TU
__device__ bool MyWorkerBody(TileCtx& ctx) { return true; }

REGISTER_WORKER_OP(MyWorker, MyWorkerBody, MY_WORKER_DESC);
```

Conceptual expansion:

```cpp
__device__ WorkerFn _tapid_fn_MyWorker = MyWorkerBody;
static TapidRegistrar _tapid_reg_MyWorker{
    Plane::WorkerOp,
    OpId::MyWorker,
    "_tapid_fn_MyWorker",
    &MY_WORKER_DESC
};
```

Startup:

```cpp
InitRegistries():
  for registrar in host_registrars:
    dev_fn = cudaMemcpyFromSymbol(registrar.symbol)
    table = table_for(registrar.plane)
    table[registrar.id] = {dev_fn, registrar.descriptor}
  upload g_worker_ops, g_sops, g_coord_triggers, g_request_ops, g_grant_ops, g_coord_proto
```

**How to use.** Op authors add a `.cu` file, include the public header for the plane they are extending, and
register the leaf. Build integration must link the TU into the TAPID binary with RDC/device-link enabled.

### 2.2 SOP SDK

**Designed for.** `REGISTER_SOP` adds a node-kind issuing policy. SOPs describe how Job Handling issues one
Pipeline step: stage list, dependencies, block-set demand, fetch/fanout rule, weight-source role, output-PC
policy, and optional combine/emit behavior.

**Why this shape.** Pipeline answers "what node_kind runs next"; SOP answers "how this node_kind issues."
Keeping SOPs registered leaves `JobIssuer` as a thin dispatcher over node kinds instead of a model-specific
scheduler.

**Core wiring.** `JobIssuer` reads `program[pc].node_kind`, calls `SopFor(node_kind)`, claims the SOP's
block-set all-or-nothing from the Step-1 pools, initializes scoreboards from SOP/stage descriptors, stamps
output refs, and enqueues jobs that name WorkerOP ids.

Mock usage:

```cpp
#include "tapid/sop.cuh"

static constexpr SOP ROUTE_DISPATCH_SOP{
    .n_stages = 1,
    .stage = {StageDirective{.op = OpId::Router, .dep = StageDependency::FullBarrier}},
    .n_pingpong = 1,
    .n_pinned = 0,
    .fetch = FetchRule::Single,
    .fanout = FanoutRule::BulkByDevice,
    .weight_src = WeightSource::DenseWeight,
    .handler = JobHandlerMode::WORKER,
};

REGISTER_SOP(BlockClass::RouteDispatch, ROUTE_DISPATCH_SOP);
```

**How to use.** Register one SOP per logical node kind. Pair it with the WorkerOP bodies it references, then
load a Pipeline program whose `steps[]` use that node kind. Missing SOP is a Job Handling error, not a
fallback.

### 2.3 WorkerOP SDK

**Designed for.** `REGISTER_WORKER_OP` adds a compute or movement body callable by `PersistentCore`.
WorkerOPs expose a pure `WorkerBody(TileCtx&) -> done` plus `KernelDescriptor`.

**Why this shape.** Compute bodies should not know where data came from or where results land. `JobDecoder`
and the wrapper resolve inputs, weights, and output targets; the body reads `TileCtx` and computes. This
keeps kernel authors away from scheduler, routing, and transport internals.

**Core wiring.** SOP stages name WorkerOP ids. `JobDecoder` stamps resolved pointers/refs into each job.
`PersistentCore` builds `TileCtx`, calls `g_worker_ops[op_id].body(ctx)`, and executes mechanical output
publishing through `WriteLocal`, `WriteRemote`, or SDK movement helpers such as local scatter.

Mock usage:

```cpp
#include "tapid/worker_op.cuh"

__device__ bool BiasAddBody(TileCtx& ctx) {
    for (uint32_t r = ctx.row_beg; r < ctx.row_end; ++r) {
        for (uint32_t c = ctx.col_beg; c < ctx.col_end; ++c) {
            ctx.out()[r * ctx.N + c] = ctx.in(0)[r * ctx.K + c] + ctx.weight(0)[c];
        }
    }
    return true;
}

static constexpr KernelDescriptor BIAS_ADD_DESC{
    .n_inputs = 1,
    .n_weights = 1,
    .produces_dep = StageDependency::RowStripe,
    .dim_rule = BiasAddDimRule,
};

REGISTER_WORKER_OP(OpId::BiasAdd, BiasAddBody, BIAS_ADD_DESC);
```

**Naming decision.** Step 6 uses `REGISTER_WORKER_OP`. Step-4 docs are reconciled to this name.

**TileCtx emission/sidecar ABI (added 2026-07-03).** The one compute→movement contract a kernel author
touches is the named TileCtx helper set: `ctx.out()`, `ctx.emit_row(dst_ref, row, DestRoute)`,
`ctx.out_ref_for_device(dev)`, `ctx.set_route(row, DestRoute)` / `ctx.route(in_idx, row)` — core-inline
entry points invoked *in-body* for row-scatter fanouts (spec in DESIGN_step4 §3, "Wrapper = resolve +
publish"). Porting an existing kernel library = re-skin indexing to TileCtx tile coords + read pre-stamped
operands; a router-like kernel additionally emits the `DestRoute`/`TokenId` sidecars and the
`BatchContext.n_tokens_per_expert` histogram through these helpers. The author never decodes refs, never
picks transport, never flips status.

### 2.4 Coordination SDK

**Designed for.** Coordination is split into three registered leaf families plus a protocol-metadata
registration:

- `REGISTER_COORD_TRIGGER`: when to ask; maps a condition to a raised `CoordType`.
- `REGISTER_REQUEST_OP`: requester-side payload and interpretation hooks.
- `REGISTER_GRANT_OP`: provider-side eligibility, claim, transport-intent, finalize, and drain hooks.

`REGISTER_COORD_PROTOCOL` registers the `CoordProtocol` metadata (lifecycle + segment policy) for the
paired RequestOP/GrantOP — metadata, not a hook leaf.

**Why this shape.** Coordination changes cross-device resource ownership, so the runtime must own the
`CR_*`/`CG_*` state machines, readiness, reclaim, fairness, and transport execution. User code supplies
state-aware policy leaves but cannot choose arbitrary next states or perform unmanaged transport.

**Core wiring.** The Trigger daemon scans enabled trigger-control entries and evaluates registered
CoordTriggers. Request and Grant daemons drive runtime-owned records through legal transitions. Provider
daemons seek and claim peer requests. Hook results feed the runtime executor; they do not replace it.

Mock usage:

```cpp
#include "tapid/coordination.cuh"

__device__ bool HotExpertCondition(const RequesterCooldownState& state,
                                   CoordTriggerEvent& out) {
    if (state.hot_score < state.params.hotspot_threshold) return false;
    out.coord_type = CoordType::ExpertShare;
    out.resource = ResourceKey::Expert(state.layer, state.expert);
    return true;
}

__device__ void BuildExpertShareRequest(CoordRequest& out,
                                        const CoordTriggerEvent& ev) {
    out.type = CoordType::ExpertShare;
    out.resource = ev.resource;
}

__device__ bool CanServeExpert(const CoordRequest& req) {
    return LocalExpertMap::has_ready(req.resource);
}

__device__ void ProposeExpertShareTransport(const CoordGrant& grant,
                                            TransportIntent& out) {
    out = DirectWriteIntent::expert_weight(grant.resource, grant.dst_slot);
}

REGISTER_COORD_TRIGGER(ConditionType::HotExpert, CoordType::ExpertShare,
                       HotExpertCondition);
REGISTER_REQUEST_OP(CoordType::ExpertShare, BuildExpertShareRequest,
                    ExpertShareShouldRetract, nullptr);
REGISTER_GRANT_OP(CoordType::ExpertShare, CanServeExpert, ClaimExpertSlot,
                  ProposeExpertShareTransport, PublishExpertRoute,
                  DrainExpertShare);
REGISTER_COORD_PROTOCOL(CoordType::ExpertShare, CoordProtocol{
    .lifecycle = CoordLifecycle::Persistent,
    // Milestone = target record state (DESIGN_step5 §2, amended 2026-07-06):
    .establish = CoordSegmentPolicy::BurstTo(/*cr=*/CR_FULFILLED, /*cg=*/CG_ACTIVE,
                                             /*max_steps=*/64, /*timeout_ns=*/2'000'000),
    .steady_or_retract = CoordSegmentPolicy::OneStep(/*budget=*/4),
});
```

**How to use.** Register a trigger only for conditions the runtime may enable. Register request/grant leaves
for each `CoordType` the trigger can raise. Runtime users still must enable the coordination API before any
trigger is evaluated.

**Host-signal SDK (added 2026-07-06, DESIGN_step5 §5A / D5.13).** A protocol that needs the host to
perform work the device cannot — bulk-chunk DMA via `cudaMemcpyPeerAsync`, an RDMA post, escalation —
registers a **host signal** instead of editing the host monitor thread. The substrate owns the signal-cell
pool, flag-byte assignment, the `0→1→2→0` publish/done discipline, dispatch, and the batched
stream-sync; the developer owns the emit site, the handler body (plain host C++), and the completion-mode
choice:

```cpp
// Host handler TU (host-compiled; no device symbol):
void KvBulkDmaHandler(const HostSignalCell& cell, cudaStream_t coord_stream) {
    const auto& x = HostSignalView<CoordXferBlock>(cell);
    CUDA_CHECK(cudaMemcpyPeerAsync(x.dst, x.dst_dev, x.src, x.src_dev, x.bytes, coord_stream));
}
REGISTER_HOST_SIGNAL(SignalId::KvBulkDma, KvBulkDmaHandler, HostSignalCompletion::StreamOrdered);

// Device side, inside a daemon leaf:
HostSignalRef ref = EmitHostSignal(SignalId::KvBulkDma, payload);
// ... later steps poll HostSignalDone(ref) under the segment policy.
```

Handlers never touch `CR_*`/`CG_*` state or ready bits; the done flag is external input readiness the
emitting daemon polls (DESIGN_step5 D5.11 amendment).

**Typed payload views (added 2026-07-06, DESIGN_step5 §5B / D5.14).** Protocol-specific fields ride the
wildcard word region of `CoordRequest`/`CoordGrant`/`CoordTriggerEvent`/host-signal cells; the SDK exposes
`CoordUserView<T>` / `HostSignalView<T>` (a `static_assert`-bounded reinterpret) plus shipped views for the
known families (`KvEvictEvent`, `ExpertHotspotEvent`, `FaultEvent`). The substrate never interprets these
words; adding a protocol never edits `buffer_types.cuh`.

### 2.5 Compile-time config SDK surface

**Designed for.** Compile-time config centralizes capacity and namespace constants whose values affect
struct layout, kernel launch shape, table sizes, pool sizes, and static validation. Examples include
`N_TERMINAL`, `N_WORK_SLABS`, `TOKEN_COL_CAP`, `MAX_BLOCK_CLASS`, `MAX_PROGRAM_STEPS`,
`MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `MAX_ENABLED_COORDS`, and `COORD_URGENCY_LEVELS`.

**Why this shape.** These constants are not runtime knobs. Changing them changes binary layout assumptions
or memory sizing and requires a full rebuild. Keeping them in one visible surface prevents model bring-up
from becoming a hunt through private core headers.

**Core wiring.** Core structs and registry globals size themselves from the compile-time config. Host
bootstrap uses the same constants to allocate pools, command payload bounds, registry tables, enabled
coordination tables, and urgency indexes.

Mock usage:

```cpp
// include/tapid/config.cuh, or the existing include/config.cuh until carved.
static constexpr size_t MAX_BLOCK_CLASS = 64;
static constexpr size_t MAX_PROGRAM_STEPS = 4096;
static constexpr size_t MAX_ENABLED_COORDS = 16;
static constexpr size_t COORD_URGENCY_LEVELS = 3;
```

**How to use.** Developers change this surface before building a binary for a target model/profile. Runtime
users use `UpdateConfig` only for live tunables such as scheduling mode or trigger thresholds; they cannot
change table capacities or pool sizes in a running binary.

### 2.6 Layer-shape template SDK (added 2026-07-01)

**Designed for.** A layer-shape template is registered composition logic: given structural hyperparameters
and a placement/deployment plan, it emits the node-kind sequence for one repeated layer body **and**
derives that sequence's boundary budgets (recv-ring depths, `reserve_peak`, carve-outs, §5.7-§5.9 of
DESIGN_step2). Examples: `DenseDecoderLayer`, `MoeEpDecoderLayer`, `MoeTpDecoderLayer`.

> **Budget-derivation split (decided 2026-07-03, D6.10).** The template returns **per-fragment demand**
> (each node's declared block-set + its boundary ring depths); **`load_model` computes the global
> `reserve_peak` suffix-max** after concatenating all fragments into the whole program — one cheap pass
> over `steps[]`, since every SOP's block-set (`n_pingpong`/`n_pinned`/sinks) is declared data. A fragment
> cannot compute the suffix-max itself because the reservation at `term_in` spans the *remaining full
> program* (DESIGN_step2 §5.7.1), which crosses fragment boundaries.

**Why this shape.** §5.9.0 of DESIGN_step2 established that Regular vs Reduction SOP is a per-`node_kind`
registration choice, not something the substrate infers. That leaves open who decides the **order** and
**budget sizing** of a multi-node boundary-bound sequence (dispatch → regroup → FFN → combine) — that
composition knowledge cannot be inferred from "these SOPs exist in the registry" (knowing `RouteDispatch`,
`ExpertFFN`, and `Combine` are registered does not tell you their valid order or how to size `X`/`Y`/
`reserve_peak` for a given `{n_experts, top_k, placement}`). It has to be authored and reviewed once, the
same way an SOP's stage list is authored once. A layer-shape template is that authored unit, scoped at the
**topology-class** level (dense layer, MoE-EP layer, MoE-TP layer), not per named model — two different
model families sharing the same topology class share one template.

**Core wiring.** `load_model` (§3.1) resolves each `LayerShapeRef` in the manifest to a registered template,
calls it with `{hyperparams, placement}`, and concatenates the returned per-layer `steps[]` fragment via the
existing `tapid/pipeline.cuh` `PipelineProgramBuilder` (§3.2) — the template is the only caller of that
builder for production models. The template's budget-derivation output feeds the same `DeviceConfig`
admission-counter constants §5.7.1/§5.9.4 of DESIGN_step2 describe (`free`, `reserve_peak[]`, carve-outs);
per D6.10 the template supplies per-fragment demand and `load_model` computes the whole-program
`reserve_peak` suffix-max after concatenation.

Mock shape:

```cpp
#include "tapid/layer_shape.cuh"

Steps MoeEpDecoderLayerBody(const MoeEpLayerParams& p, const Placement& placement) {
    // returns {AttnIn, NormRoute, Dispatch, ExpertIngress, CombineIn} wired for p.n_experts / p.top_k
}

BoundaryBudget MoeEpDecoderLayerBudget(const MoeEpLayerParams& p, const Placement& placement) {
    // derives X (dispatch recv-ring depth), Y (combine recv-ring depth), reserve_peak, carve-outs
}

REGISTER_LAYER_SHAPE(LayerShapeId::MoeEpDecoderLayer, MoeEpDecoderLayerBody, MoeEpDecoderLayerBudget);
```

**How to use.** Register one template per topology class. A model manifest names the template id plus its
own hyperparameters (§3.1) — it does not author or reorder node kinds itself. A genuinely new topology
(not covered by any registered template) needs a new template authored and reviewed; a model that reuses an
existing topology needs zero new code, only manifest data — matching how weight loading already works for a
"slightly different" checkpoint of the same architecture.

**Granularity note.** This registry is deliberately **coarser** than the model/weight-tensor-naming adapter
(§3.1): tensor naming varies per checkpoint export format even within one architecture, while layer topology
is shared across many model families. `load_model` calls both registries, but they are separate lookups at
separate granularities, not one combined "model adapter."

### 2.7 Shipped movement vocabulary (added 2026-07-03)

**Designed for.** Model developers are **consumers** of data movement, not authors. The communication
surface a compute-kernel author meets has two tiers, neither of which they implement:

- **Sender side is not a node — it is the out-writer wrapper family.** `SOP.fanout` selects a core-owned
  output path around the author's pure body (`WriteLocal` / `WriteRemote`-`PeerWrite` / `LocalScatter`
  helpers; DESIGN_step4 §3). The promoted MoE dispatch is *fused route-then-write*: the Router body picks
  per-row destinations via `ctx.emit_row` against JobIssuer-pre-claimed `recv_blocks[]`; there is no
  standalone sender-side "dispatch node" in the promoted shape.
- **Receiver side is two shipped exemplar SOPs**: `GatherGroup` (`GatherByKeyWindow` + `LocalScatter`
  regroup via core `MoveRow`) and `Combine` (destination-side Reduction SOP under budget `Y`). These ship
  **in-tree, registered through the same public macros** (descriptors 5a-frozen, bodies 5b) and are the
  dogfood proof that movement patterns are SDK compositions over core primitives, not core writers.

A developer authors a movement WorkerOp only for a genuinely new movement topology — and even then
composes `MoveRow`/`WriteLocal`/`WriteRemote`, never raw transport (P2P/RDMA/UB stays behind the wrapper's
locality-tag dispatch).

**First dogfood client moved up (2026-07-04).** The **Step 4.5 movement slice**
([DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md) §2.4) builds trivial predictable
versions of exactly this vocabulary — fused route-then-write sender (`RouteByRule` via `ctx.emit_row`
against pre-claimed `recv_blocks[]`), receiver `LocalScatter` regroup (`RegroupLocal` via `MoveRow`),
and a combine-by-key (`SumCombineBySeq`) — through the same public macros, before Step 5/6. So the
"movement patterns are SDK compositions over core primitives" proof lands at Step 4.5 with trivial
bodies; 5b replaces the bodies with real router/combine math against an already-verified protocol.

**Decomposition freedom.** The fused dispatch is promoted, not mandated: TAPID constrains *declarations
and mechanisms, not decompositions* (DESIGN_step3 §9, 2026-07-03 note). A split
Router→Dispatch two-node variant is a legal SDK composition that declares its extra sink honestly and
registers its own layer-shape template id.

## 3. APIs

APIs are the runtime-facing controls for a compiled TAPID instance. They do not add new device code. They
load a model (deriving its Pipeline program in the same call, §3.1), arm coordination policies, tune live
runtime fields, and move data through terminal pools. There is no separate per-model `set_program` entry
point (**revised 2026-07-01** — see §3.2): Pipeline construction is an internal mechanism `load_model` and
registered layer-shape templates use, not something a model author calls directly.

The runtime API set is:

```
load_model(manifest)
enable_coord(entry) / disable_coord(slot) / update_coord_params(slot, params)
update_config(field, value)
feed(input_batch) / gather(output_handle)
dump_config()                              // read-only introspection (§3.6, added 2026-07-06)
```

### 3.1 Model loading API (revised 2026-07-01 — folds in Pipeline derivation)

**Designed for.** Model loading turns a checkpoint/manifest into TAPID runtime metadata: weight allocation,
`WeightRef -> TensorDesc` mapping, per-device placement, compatibility validation against registered
SOPs/WorkerOPs and compile-time capacity, **and** the Pipeline program itself. A user does not separately
hand-assemble a Pipeline for a model — `load_model` derives it, the same way it already derives weight
mapping, so that a "slightly different" checkpoint of an already-supported architecture needs a new manifest,
not new code.

**Why this shape.** TAPID core should not know checkpoint tensor names or a specific model's layer order any
more than it should know its tensor names. Two registries do the interpretation, at two different
granularities: a **tensor-naming adapter** (per checkpoint export format, owns naming/layout) and a
**layer-shape template** (§2.6, per topology class, owns node-kind sequencing and boundary-budget sizing).
`load_model` consumes both; TAPID core still only ever sees typed refs, descriptors, and `steps[]`.

**Core wiring.** Host bootstrap allocates `WeightPool`, loads tensors, fills `TensorDesc` tables via the
tensor-naming adapter, resolves each `LayerShapeRef` in the manifest to a registered layer-shape template,
calls it with `{hyperparams, placement}` to get a `steps[]` fragment + boundary-budget derivation, assembles
the full program via `tapid/pipeline.cuh`'s `PipelineProgramBuilder` (§3.2, now an internal mechanism only),
installs it through the existing `SetProgram` host-command path, and validates that required WorkerOPs and
SOPs exist against compile-time capacity.

Mock usage:

```cpp
TapidRuntime rt;
ModelHandle model = rt.load_model(ModelManifest{
    .checkpoint = "/models/qwen3-moe-a",
    .tensor_map = "qwen3_moe_tapid_manifest.json",
    .layer_shapes = {
        LayerShapeRef{.shape = LayerShapeId::MoeEpDecoderLayer, .count = 32,
                      .params = MoeEpLayerParams{.n_experts = 64, .top_k = 8, .hidden = 4096}},
    },
    .placement = Placement::from_file("placement.json"),
});
```

A model that differs only in `count`/`n_experts`/`top_k`/`hidden` (or any other template parameter) is a new
manifest, zero new code. A model with a genuinely new per-layer topology needs a new registered layer-shape
template (§2.6) — the same cost as needing a new SOP, and no cheaper, because composition/budget-sizing
knowledge cannot be inferred from the SOP registry's contents alone.

**Deployment layout.** Layout is declared in `placement`, consumed by the layer-shape template's
budget-derivation call. It is not auto-detected and not mid-flight adaptive; the template stamps owner-group
ids and Recombine destinations, runtime uses those stamps instead of inferring placement from traffic.

### 3.2 Pipeline program construction (revised 2026-07-01 — internal mechanism, not a public API)

**Designed for.** `tapid/pipeline.cuh`'s `PipelineProgramBuilder` and the `SetProgram` host-command path
build and install the flat `PipelineProgram` that defines what the runtime runs. This remains pure runtime
data — no device code, no recompile — but it is **no longer a per-model public entry point**. Its callers
are (a) registered layer-shape templates (§2.6, via `load_model`, §3.1) and (b) Step 2/3 test gates that
need hand-built dummy programs. A user authoring a new model does not call this builder directly; they write
a manifest (§3.1) or, for a new topology, a new layer-shape template (§2.6).

**Why this shape.** Boundary-bound node kinds (non-default `fetch`/`fanout`, or a registered Reduction SOP)
carry budget contracts — recv-ring depth, `reserve_peak`, carve-outs — that only make sense for one specific
ordering and sizing (DESIGN_step2 §5.7-§5.9). Exposing freehand `.step()` composition as public API let a
caller assemble an order the budget math was never derived for. Moving that composition into reviewed,
registered layer-shape templates removes the failure mode entirely: every production program a user can load
came from a template whose budget derivation matches its node-kind sequence by construction.

**Core wiring (unchanged at the mechanism level).** The builder emits `PipelineProgram` / `SetProgramPayload`
section-list data. The host sends `SetProgram` over the existing `HostCommandQueue`. Device-side command
handling validates node kinds, `next_pc`, terminal reachability, unroll limits, and the K-capacity floor,
then uploads the new HBM-resident program under the seqlock discipline. A group swap stops admission,
rejects not-yet-admitted inputs, drains old-program work and handoffs, installs the same program on all
devices, then resumes. None of this changes; only who is allowed to call the builder changes.

### 3.3 Coordination control API

**Designed for.** Coordination control lets a user decide which compiled coordinations this running instance
evaluates. Registered triggers and protocols are available mechanism; they do not run merely because they
exist.

**Why this shape.** Triggering is mutable policy, like `SetProgram`; protocol mechanics are compiled leaves.
Keeping enablement separate lets operators pause migration, retune thresholds, or inject a typed debug
request without giving the host ownership of `CR_*` / `CG_*` transitions.

**Core wiring.** Host commands write a bounded device-resident trigger-control table. The Trigger daemon
scans enabled entries by urgency layer, evaluates registered conditions using current parameters, and posts
ordinary `CoordRequest` records when conditions fire.

Mock usage:

```cpp
CoordSlot hot_expert = rt.enable_coord(EnabledCoordEntry{
    .condition = ConditionType::HotExpert,
    .raises = CoordType::ExpertShare,
    .urgency_layer = 1,
    .params = HotExpertParams{.hotspot_threshold = 3, .cooldown_iters = 1024},
});

rt.update_coord_params(hot_expert, HotExpertParams{.hotspot_threshold = 5});
rt.disable_coord(hot_expert);
```

One-off typed request injection remains a debug/operator escape hatch, not the normal API for running TAPID
coordinations.

### 3.4 Runtime config API

**Designed for.** `UpdateConfig` changes live tunables that do not alter binary layout: scheduling mode,
polling thresholds, hotspot thresholds, and similar runtime fields.

**Why this shape.** Some behavior should be adjustable while the service runs, but must not be confused with
compile-time capacity. `RuntimeConfig` is a live device-visible state block; compile-time config is a build
surface.

**Core wiring.** Host command decode writes validated fields through the existing ready/result handshake.
Daemons read the config during their normal loops. Stale reads are acceptable for tunables: the new value
takes effect on the next observation.

Mock usage:

```cpp
rt.update_config(ConfigField::SchedMode, SchedMode::DrainPriority);
rt.update_config(ConfigField::HotspotScoreboardThreshold, 4);
```

### 3.5 Data feeding and result gather APIs

**Designed for.** Feed/gather is the simple user I/O path: put input rows into TAPID terminal blocks and
read final outputs in logical order.

**Why this shape.** Users should not know about block pools, `pc`, SOPs, or coordination. The feeder stamps
the entry `pc` and travelling `TokenId`; final output uses travelled `(seq_id, pos)` to reassemble results.

**Core wiring.** Feeder threads claim terminal input blocks, copy host input, stamp `entry_pc`, `TokenId`,
and sidecars, then publish `B_READY`. Job Handling advances through the Pipeline. Terminal output-head SOPs
publish host-visible terminal blocks; drain threads claim them, copy results back, and recycle blocks.

Mock usage:

```cpp
RequestHandle h = rt.feed(InputBatch{
    .seq_ids = seq_ids,
    .positions = positions,
    .tokens_or_embeddings = input,
});

OutputBatch y = rt.gather(h);
```

### 3.6 Introspection API (added 2026-07-06)

**Designed for.** `dump_config` answers "what is this binary + what is it running" in one call: the
discovery half of the coordination-control and runtime-config surfaces (DESIGN_step5 §5 "Inspect" axis /
D5.15).

**Why this shape.** A user cannot retune what they cannot see. Enabled slots, live parameter values, and
compile-time capacities otherwise require reading source at the matching commit.

**Core wiring.** Registrars carry a host-side name string (free — host registrar structs already exist).
The dump reads host-side registry mirrors, the accepted host snapshot of the enabled-coordination table
(plus a device readback for generations/live params), and `RuntimeConfig`; it never touches device state
machines.

Mock usage:

```cpp
TapidConfigDump d = rt.dump_config();
// d.compile_time: MAX_ENABLED_COORDS, COORD_URGENCY_LEVELS, COORD_USER_WORDS,
//                 HOST_SIGNAL_PAYLOAD_WORDS, payload byte budgets, arch, version/commit stamp
// d.registered:   SOPs, WorkerOPs, CoordTypes, ConditionTypes, host signals — by name + id
// d.enabled:      live enabled-coordination slots {condition, raises, layer, generation, params}
// d.runtime:      current RuntimeConfig field values
```

## 4. Boundary rules

- Public SDK headers expose opaque contexts, descriptors, enums, and registration macros only.
- Developer translation units must not include private core headers such as scheduler, coordination daemon,
  queue, scoreboard, or pool internals.
- Runtime APIs may select registered vocabulary but cannot create new device leaves.
- Coordination hooks are state-aware policy leaves; runtime owns state machines, readiness, transport, and
  record cleanup.
- Pipeline is data, not a registered op. It can be runtime-loaded because it references compiled SOPs.
- Compile-time config changes require rebuild; `UpdateConfig` changes live tunables only.
- **TAPID constrains declarations and mechanisms, not decompositions (added 2026-07-03).** Any node
  decomposition composed from the SOP axes is legal if its descriptors declare true bounds; promoted
  exemplars (fused dispatch) are performance guidance, not grammar. Composition freedom lives at the SDK
  tier (author SOPs + a matching layer-shape template, reviewed once); API users select registered
  vocabulary only.
- **Pipeline construction is not a public per-model API (added 2026-07-01).** `PipelineProgramBuilder` /
  `SetProgram` are called only by registered layer-shape templates (§2.6, via `load_model`) and by test
  gates. A model author never hand-assembles or reorders node kinds; they select a layer-shape template by
  id and supply hyperparameters through the model manifest (§3.1).

## 5. Test gate

- **Drop-in SOP:** a new `.cu` includes only `tapid/sop.cuh`, registers a node kind, and a Pipeline step can
  resolve it without editing `JobIssuer`.
- **Drop-in WorkerOP:** a new `.cu` includes only `tapid/worker_op.cuh`, registers a body/descriptor, links,
  and runs through `PersistentCore`.
- **Drop-in coordination:** new trigger + RequestOP + GrantOP + protocol register through public headers;
  `enable_coord` activates the trigger; request/grant lifecycle reaches the expected published effect. The
  gate uses the Step-5 named cases: `testecho-persistent-lifecycle`, `oneshot-echo-reclaim`,
  `layer-arbitration`, `same-type-contention`, `mixed-runtime-control`, and
  `segment-stop-and-unready-rearm`.
- **Drop-in host signal (added 2026-07-06):** a protocol TU registers a host signal through
  `REGISTER_HOST_SIGNAL` only; a device emit reaches the registered handler and the done flag flips without
  editing the host monitor thread; both completion modes exercised by `host-signal-and-aba`, with
  `ExpertShare` DMA covered again by the full-house regression.
- **Config surface:** Step-2/5 capacity constants live in the chosen config surface and are not duplicated in
  private daemon headers.
- **Drop-in layer-shape template (added 2026-07-01):** a new `.cu` includes only `tapid/layer_shape.cuh`,
  registers a topology class via `REGISTER_LAYER_SHAPE`, and a manifest referencing it by id produces a
  correctly-ordered, correctly-budgeted `steps[]` fragment without editing `load_model`.
  `PipelineProgramBuilder`/`SetProgram` are exercised only as the template's and the test gate's internal
  mechanism, never called directly from model-authoring code in this test.
- **Runtime APIs:** `load_model` (including derived-program installation), `enable_coord`/
  `disable_coord`/`update_coord_params`, `update_config`, `dump_config`, `feed`, and `gather` each have
  host-side smoke coverage.
- **Boundary lint:** a developer TU including private core headers fails CI.
- **Dogfood regression:** in-tree identity SOP, FFN WorkerOPs, `expertshare-full-house`, and at least one
  layer-shape template use the public macros and pass their Step-3/4/5/6 gates.

## 6. Decisions log

- **D6.1 — SDK/API split.** Closed: SDKs are compile/link-time extension surfaces; APIs are runtime control
  surfaces. Step 6 documents both because both are exposed TAPID surfaces.
- **D6.2 — coordination split.** Closed: no single `CoordOp` SDK. Coordination exposes
  `CoordTrigger`, `RequestOP`, `GrantOP`, and `CoordProtocol`.
- **D6.3 — WorkerOP macro name.** Closed for Step 6: use `REGISTER_WORKER_OP`. Step-4 docs are reconciled
  to this vocabulary.
- **D6.4 — deployment layout.** Closed: layout is load-time declared in Pipeline/SOP/deployment metadata, not
  auto-detected and not a separate adaptive runtime API.
- **D6.5 — config surface.** Closed architecturally: compile-time constants are a first-class exposed surface.
  Implementation may start from existing `include/config.cuh` and later carve `include/tapid/config.cuh`.
- **D6.6 — id allocation.** Closed for 5a: shared enum/id spaces are accepted as vocabulary changes, not core
  logic changes. String/hash ids can be revisited after the registry path is proven.
- **D6.7 — drop freehand per-model Pipeline authoring as public API (decided 2026-07-01).** The original
  §3.2 mock let a caller assemble `steps[]` node-by-node via `PipelineProgramBuilder.step()`, including
  boundary-bound node kinds (dispatch/combine). Rejected: those node kinds carry budget contracts (recv-ring
  depth, `reserve_peak`, DESIGN_step2 §5.7-§5.9) valid only for one specific order and sizing; free
  reordering can silently violate them. `PipelineProgramBuilder`/`SetProgram` become internal mechanism only
  (§3.2); 5a is a substrate for an inference engine, not a general op-composition surface — that flexibility
  is unneeded complexity for the 5a/5b goal.
- **D6.8 — layer-shape templates, keyed by topology class not model name (decided 2026-07-01).** Rejected
  both extremes: (a) pure JIT assembly from SOP-registry contents alone — composition order and budget
  sizing cannot be inferred from which SOPs merely exist; (b) one hardcoded template per named model (e.g.
  `"qwen3_moe"`) — wrong granularity, forces redundant templates for models sharing a topology. Landed on:
  register a small vocabulary of layer-shape templates (§2.6) at the **topology-class** level
  (`DenseDecoderLayer`, `MoeEpDecoderLayer`, `MoeTpDecoderLayer`, ...); a model manifest names a template id
  + hyperparameters, not a full node-kind sequence.
- **D6.9 — tensor-naming adapter and layer-shape template are separate registries (decided 2026-07-01).**
  Rejected folding both into one "model adapter": tensor naming varies per checkpoint export format even
  within one architecture (finer-grained), while layer topology is shared across model families
  (coarser-grained). `load_model` (§3.1) calls both, but they resolve independently.
- **D6.10 — `reserve_peak` suffix-max is computed by `load_model`, not the template (decided 2026-07-03).**
  Templates return per-fragment demand (declared block-sets + boundary ring depths); `load_model` computes
  the whole-program suffix-max in one pass after concatenation. Rationale: the `term_in` reservation spans
  the remaining *full* program (DESIGN_step2 §5.7.1), which crosses fragment boundaries; and the pass is
  trivially cheap since every SOP's demand is declared data. See §2.6.
- **D6.11 — decompositions are not constrained (decided 2026-07-03).** The substrate proves safety from
  declared descriptors, never from a blessed node decomposition. Promoted exemplars (fused route-then-write
  dispatch) are performance guidance; split variants are legal SDK compositions paying their declared cost
  under their own template id (body+budget pair atomic per id makes invalid pairings inexpressible). See
  §2.7, §4, DESIGN_step3 §9.
- **D6.12 — `REGISTER_HOST_SIGNAL` joins the Coordination SDK (decided 2026-07-06).** Host-signal handlers
  are host-compiled plain C++ functions — the same registrar list as other planes but with no device
  symbol to resolve (like `REGISTER_LAYER_SHAPE`); the device side only needs the id→cell-pool mapping.
  Two completion modes (`Immediate`, `StreamOrdered`) are part of the registration, not the emit. Substrate
  scope, boundary, and rationale live in DESIGN_step5 §5A / D5.13; Step 6 owns only the macro + header
  surface.
- **D6.13 — introspection API (decided 2026-07-06).** Add `dump_config` (§3.6) as a runtime API; registrar
  entries carry a host-side name string so registered vocabulary dumps human-readable. Read-only: reads
  host mirrors + accepted snapshots + a device readback of the enabled table; never a control path. Design
  motivation in DESIGN_step5 §5 ("Inspect") / D5.15.
