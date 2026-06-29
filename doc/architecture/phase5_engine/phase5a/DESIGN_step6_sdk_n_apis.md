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
  coordination); the Step-2 Pipeline gets a runtime-API helper header (`tapid/pipeline.cuh`), not an SDK surface.
- Define one shared registry mechanism for all compile-time registered leaves.
- Define the runtime API families that use already-compiled leaves.
- Name the central compile-time configuration surface and distinguish it from runtime `UpdateConfig`.
- Dogfood in-tree SOPs, WorkerOPs, and coordination protocols through the same public surfaces.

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
Coordination SDK:    REGISTER_COORD_TRIGGER ; REGISTER_REQUEST_OP ; REGISTER_GRANT_OP ; REGISTER_COORD_PROTOCOL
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

### 2.4 Coordination SDK

**Designed for.** Coordination is split into three registered leaf families plus a protocol-metadata
registration:

- `REGISTER_COORD_TRIGGER`: when to ask; maps a condition to a raised `CoordType`.
- `REGISTER_REQUEST_OP`: requester-side payload and interpretation hooks.
- `REGISTER_GRANT_OP`: provider-side eligibility, claim, transport-intent, finalize, and drain hooks.

`REGISTER_COORD_PROTOCOL` registers the `CoordProtocol` metadata (lifecycle + urgency segments) for the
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
    .establish = CoordSegmentPolicy::HighBurstTo(CoordMilestone::HelpInPlace),
    .steady_or_retract = CoordSegmentPolicy::LowOneReadyStep(),
});
```

**How to use.** Register a trigger only for conditions the runtime may enable. Register request/grant leaves
for each `CoordType` the trigger can raise. Runtime users still must enable the coordination API before any
trigger is evaluated.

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

## 3. APIs

APIs are the runtime-facing controls for a compiled TAPID instance. They do not add new device code. They
load model metadata, choose a Pipeline program, arm coordination policies, tune live runtime fields, and move
data through terminal pools.

The runtime API set is:

```
load_model(manifest)
set_program(program)
enable_coord(entry) / disable_coord(slot) / update_coord_params(slot, params)
update_config(field, value)
feed(input_batch) / gather(output_handle)
```

### 3.1 Model loading API

**Designed for.** Model loading turns a checkpoint/manifest into TAPID runtime metadata: weight allocation,
`WeightRef -> TensorDesc` mapping, per-device placement, and compatibility validation against registered
SOPs/WorkerOPs and compile-time capacity.

**Why this shape.** TAPID core should not know checkpoint tensor names or Qwen-specific layout. Model
adapters own naming and layout interpretation; TAPID consumes typed refs and descriptors.

**Core wiring.** Host bootstrap allocates `WeightPool`, loads tensors, fills `TensorDesc` tables, validates
that required WorkerOPs and SOPs exist, and checks descriptor shapes/dtypes. Daemons and WorkerOP wrappers
receive only `WeightRef` / `TensorDesc`.

Mock usage:

```cpp
TapidRuntime rt;
ModelHandle model = rt.load_model(ModelManifest{
    .checkpoint = "/models/qwen",
    .tensor_map = "qwen_tapid_manifest.json",
    .placement = Placement::from_file("placement.json"),
});
```

### 3.2 Pipeline program API

**Designed for.** `SetProgram` loads or swaps the flat `PipelineProgram` that defines what the runtime runs
for new user data. Host-side builder helpers may construct this program, but they build runtime data; they
do not register new device code.

**Why this shape.** Pipeline is pure data. Loading a new program should not require recompiling TAPID, but
it must be semantically clean across devices. "Runtime adjustable" means no service restart and no recompile;
it does not mean old and new programs overlap in flight.

**Core wiring.** The host builder emits `PipelineProgram` / `SetProgramPayload` section-list data. The host
sends `SetProgram` over the existing `HostCommandQueue`. Device-side command handling validates node kinds,
`next_pc`, terminal reachability, unroll limits, and K-capacity floor, then uploads the new HBM-resident
program under the seqlock discipline. A group swap stops admission, rejects not-yet-admitted inputs, drains
old-program work and handoffs, installs the same program on all devices, then resumes.

Mock usage:

```cpp
#include "tapid/pipeline.cuh"

PipelineProgramBuilder b;
b.entry(BlockClass::ModelInput);
b.repeat_layers(/*base_layer=*/0, /*count=*/32, [&](LayerBuilder& l) {
    l.step(BlockClass::Attention);
    l.step(BlockClass::RouteDispatch);
    l.step(BlockClass::GatherGroup);
    l.step(BlockClass::ExpertFFN);
    l.step(BlockClass::Combine);
});
b.terminal(BlockClass::OutputHead);
b.deployment(DeploymentLayout{
    .attention_group = {0, 1},
    .ffn_group = {2, 3},
    .recombine_path = RecombinePath::ZigZagToOwnerGroup,
});

rt.set_program(b.build());
```

**Deployment layout.** Layout is declared at load time. It is not auto-detected and not mid-flight adaptive.
The loaded program/SOP deployment metadata declares owner-group ids and Recombine destinations; runtime uses
those stamps instead of inferring placement from traffic.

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

## 4. Boundary rules

- Public SDK headers expose opaque contexts, descriptors, enums, and registration macros only.
- Developer translation units must not include private core headers such as scheduler, coordination daemon,
  queue, scoreboard, or pool internals.
- Runtime APIs may select registered vocabulary but cannot create new device leaves.
- Coordination hooks are state-aware policy leaves; runtime owns state machines, readiness, transport, and
  record cleanup.
- Pipeline is data, not a registered op. It can be runtime-loaded because it references compiled SOPs.
- Compile-time config changes require rebuild; `UpdateConfig` changes live tunables only.

## 5. Test gate

- **Drop-in SOP:** a new `.cu` includes only `tapid/sop.cuh`, registers a node kind, and a Pipeline step can
  resolve it without editing `JobIssuer`.
- **Drop-in WorkerOP:** a new `.cu` includes only `tapid/worker_op.cuh`, registers a body/descriptor, links,
  and runs through `PersistentCore`.
- **Drop-in coordination:** new trigger + RequestOP + GrantOP + protocol register through public headers;
  `enable_coord` activates the trigger; request/grant lifecycle reaches the expected published effect.
- **Config surface:** Step-2/5 capacity constants live in the chosen config surface and are not duplicated in
  private daemon headers.
- **Runtime APIs:** `load_model`, `set_program`, `enable_coord`/`disable_coord`/`update_coord_params`,
  `update_config`, `feed`, and `gather` each have host-side smoke coverage.
- **Boundary lint:** a developer TU including private core headers fails CI.
- **Dogfood regression:** in-tree identity SOP, FFN WorkerOPs, and `ExpertShare` coordination use the public
  macros and pass their Step-3/4/5 gates.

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
