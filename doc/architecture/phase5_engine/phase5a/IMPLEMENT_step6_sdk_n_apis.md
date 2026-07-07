# Phase 5a · Step 6 — SDKs and APIs implementation notes

**Design:** [DESIGN_step6_sdk_n_apis.md](DESIGN_step6_sdk_n_apis.md).
**Progress:** [PROGRESS_step6_sdk_n_apis.md](PROGRESS_step6_sdk_n_apis.md).

Step 6 turns the Step-3/4/5 Tier-1 tables and host-command surfaces into public TAPID SDK/API boundaries.
This document is intentionally mutable: it names files, migration order, tests, and current-code cleanup.

> **Status (2026-07-06): registrar/header slice + Step-4 Computation SDK slice + Step-5 coordination
> SDK/control slice source-landed and L20X-4 verified in their companion scopes; full Step 6 not started.**
> Step 1 provides the terminal/work-pool substrate and the host feeder/drain path that future
> `feed`/`gather` wrappers will hide. Step 2 pulled forward runtime API/helper substrate:
> `include/tapid/pipeline.cuh` `PipelineBuilder`, `SetProgramPayload`, `HostScheduler::set_program`,
> IPC `SetProgram`, `RuntimeConfig` / `UpdateConfig`, and feeder `entry_pc` stamping. Step 3 then pulled
> forward only the registration slice needed by SOP/WorkerOP dogfood:
> `include/tapid/registry.cuh`, `include/tapid/sop.cuh`, `include/tapid/worker_op.cuh`, `src/registries.cu`,
> `REGISTER_SOP`, `REGISTER_WORKER_OP`, and per-device `InitRegistries()` upload. Step 5 then pulled
> forward `include/tapid/coordination.cuh`, coordination registration macros, `REGISTER_HOST_SIGNAL`,
> coordination registrar planes, and host coord-control APIs needed by its tests. Layer-shape templates,
> `load_model`, public `feed`/`gather`, `dump_config`, and `sdk-test` remain Step-6 work.
>
> **Step-4 companion scope (2026-07-04):** Step 4 pulled forward the Step-6 **Computation SDK** pieces needed
> to finish WorkerOP: public `tapid/worker_op.cuh`, real `REGISTER_WORKER_OP` dogfood by FFN bodies,
> WorkerOP author-boundary lint, and a focused WorkerOP SDK test. These passed Docker compile/source gates
> and L20X-4 GPU verification through Step 4. This does **not** complete full Step 6: model loading,
> layer-shape templates, public runtime API facade, `dump_config`, and `sdk-test` remain unchecked.
>
> **Step 4.5 inserted before this step (2026-07-04):** the two-wheel E2E harness + 5b gate-zero movement
> slice ([DESIGN_step4p5_two_wheel_e2e.md](DESIGN_step4p5_two_wheel_e2e.md)) runs between Step 4 and
> Steps 5/6. Consequences for Step 6: (a) it dogfoods the SDK authoring surface
> (`REGISTER_SOP`/`REGISTER_WORKER_OP`/`PipelineBuilder`, nothing hardcoded) and the §2.7 movement
> vocabulary with trivial bodies, so Step 6 inherits working SDK-pure clients rather than authoring the
> first ones; (b) its harness drives `SubmitToken`/`FetchResult` with multi-sequence variable-size
> batches — the exact substrate the public `feed`/`gather` facade wraps — giving Step 6 a ready E2E
> baseline to regress the facade against.

## 0. Current code-backed surface inventory

Already landed before Step 6:
- **Pipeline runtime helper/API (Step 2):** `include/tapid/pipeline.cuh` exists and builds
  `SetProgramPayload`; `HostScheduler::set_program` host-validates, quiesces admission, installs the program
  on all devices, publishes feeder `entry_pc` only after all-device acknowledgement, then resumes admission.
- **Runtime config API substrate (Phase 4 + Step 2):** `RuntimeConfig`, `ConfigField`, `UpdateConfigPayload`,
  `HostScheduler::update_config`, `ApplyUpdateConfig`, and IPC `UpdateConfig` exist; Step 2 added
  `SchedMode` and fixed zero-valued mode validation.
- **IPC runtime control (Step 2):** `IpcRequestType::SetProgram` and the server forwarding path to
  `HostScheduler::set_program` exist.
- **Feed/gather substrate (Step 1/2):** `HostScheduler::SubmitToken`/`FetchResult`,
  `DeviceAgent::DrainTokenQueue`, terminal-pool CAS claim, `token_id` stamping, `pc=ActiveProgramEntryPc()`
  stamping, and `MonitorAndMoveDataToHost`/`ResultStore` exist. A public `feed`/`gather` wrapper that hides
  `HostScheduler`/IPC details is still Step-6 work.
- **Compile-time config surface pieces (Steps 1/2):** `MAX_BLOCK_CLASS`, `MAX_PROGRAM_STEPS`, `INVALID_PC`,
  `MAX_SECTION_STEPS`, `MAX_PROGRAM_SECTIONS`, and `K_MAX_STUB` exist in `include/config.cuh`.
- **Current caveat:** `include/tapid/pipeline.cuh` still has an older comment saying "Building a model =
  author the program + load it via set_program." The code is still usable as an internal builder, but the
  public contract is now DESIGN §3.2/D6.7: production model loading goes through `load_model` +
  layer-shape templates, not freehand model-author program assembly.

Not landed yet:
- Full `dump_config` introspection API (2026-07-06, DESIGN §3.6/D6.13) and complete host accepted-table
  snapshot/readback.
- Full shared registrar completeness validation, `sdk-test`, and public runtime API facade headers. The
  current slice covers SOP/WorkerOP plus Step-5 coordination planes and lives in `src/registries.cu` rather
  than a final `src/tapid/registry.cu` location.
- `include/tapid/layer_shape.cuh`, `REGISTER_LAYER_SHAPE`, host `g_layer_shapes[]`, tensor-naming adapter
  registry, `TapidRuntime`, `load_model`, `feed`/`gather` facade, and `runtime_api_test`.
- Root `examples/` contains non-runnable Qwen MoE placement mocks for the intended SDK/API ecosystem. These
  are design guidance only; they do not count as implemented SDK/API substrate.

## 1. Implementation shape

### Public headers

| File | Responsibility |
|---|---|
| `include/tapid/registry.cuh` (exists; Step-3 slice) | `Registrar`, `Plane`, registrar list hooks, macro internals, `InitRegistries()` declaration for SOP/WorkerOP planes. Full Step 6 may rename/widen this to `TapidRegistrar`. |
| `src/registries.cu` (exists; Step-3 slice) | Host registry collection, `cudaMemcpyFromSymbol`, SOP host mirror, descriptor upload, and per-device table upload for SOP/WorkerOP planes. Full Step 6 may move this to `src/tapid/registry.cu` and add coord/layer-shape planes. |
| `include/tapid/sop.cuh` (exists; pulled forward by Step 3) | Public SOP descriptor types, `REGISTER_SOP`. Step 3 owns the minimal dogfood subset; Step 6 completes shared registrar integration. |
| `include/tapid/worker_op.cuh` (exists; Step-4 skeleton pulled forward by Step 3) | `TileCtx`, `KernelDescriptor`, `WorkerBody`, `REGISTER_WORKER_OP`. |
| `include/tapid/coordination.cuh` (new) | `CoordTrigger`, `RequestOP`, `GrantOP`, `CoordProtocol`, registration macros incl. `REGISTER_HOST_SIGNAL` (host handler + completion mode, no device symbol — DESIGN_step5 §5A) and `CoordUserView<T>`/`HostSignalView<T>` typed payload views + shipped family views (`KvEvictEvent`, `ExpertHotspotEvent`, `FaultEvent`) (DESIGN_step5 §5B). |
| `include/tapid/pipeline.cuh` (exists, Step 2 minimal) | Runtime-data-construction helper: host-side `PipelineBuilder`, folded-section helpers, `SetProgram` payload builders. **Not a public per-model API surface (2026-07-01, DESIGN §3.2/D6.7)** — called only by layer-shape templates and test gates. |
| `include/tapid/layer_shape.cuh` (new, 2026-07-01) | `REGISTER_LAYER_SHAPE`, `LayerShapeId`, per-template body/budget function signatures (DESIGN §2.6). Host-side only; templates call `tapid/pipeline.cuh` internally. |
| `include/tapid/runtime_api.cuh` (new or host header) | Native host API declarations: model load (derives Pipeline via layer-shape templates), coordination control, config update, feed/gather. No standalone `set_program` entry point. |
| `include/tapid/config.cuh` (optional carve) | Public compile-time constants; may initially forward to existing `include/config.cuh`. |

Keep private headers private: `scheduler_daemons.cuh`, `coordinate_daemons.cuh`, queue internals, scoreboard
internals, and pool internals should not be included by developer op TUs.

### Existing files to modify

| File | Change |
|---|---|
| `include/config.cuh` | Step-2 caps already include `MAX_PROGRAM_STEPS`, `INVALID_PC`, section-list caps, `K_MAX_STUB`, and `MAX_BLOCK_CLASS=64`; Step-5 caps such as `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `MAX_ENABLED_COORDS`, `COORD_URGENCY_LEVELS` still need centralization. |
| `include/func_registry.cuh` | Replace or wrap Tier-1 WorkerOP/SOP switches with registry table lookup; expose unavailable-entry errors. |
| `include/buffer_types.cuh` | Ensure public ABI structs are carved or re-exported without leaking private scheduler fields. |
| `src/scheduler_daemons.cu` | Use `SopFor(node_kind)` registry table and `DescriptorFor(op)`/WorkerOP table; report missing SOP. |
| `src/workers.cu` | Invoke WorkerOP table through `TileCtx`; report missing WorkerOP. |
| `src/coordinate_daemons.cu` | Replace fixed coordination dispatch with `g_coord_triggers`, `g_request_ops`, `g_grant_ops`, `g_coord_proto`; add host commands for enable/disable/update/inject if not already present. |
| `src/device_agent.cu` / bootstrap path | Call `InitRegistries()` after pool/weight allocation and before daemon launch. |
| `src/io_interface.cu` / host runtime wrapper | Terminal feeder/drain substrate exists; add public feed/gather wrappers that route through it without exposing `DataBlock`. |
| `Makefile` | Add `sdk-test` target and compile new `src/tapid/*.cu`; keep RDC/device-link enabled. |

## 2. Migration order

### M1 — Naming and header carve

- Use `REGISTER_WORKER_OP` as the public WorkerOP macro vocabulary.
- Update code comments and examples so the Step-4/6 docs name `worker_op` end-to-end.
- Create empty public header shells first, then move only stable types into them.

### M2 — Shared registry plumbing

Implement `TapidRegistrar` with explicit planes:

```cpp
enum class Plane : uint8_t {
    Sop,
    WorkerOp,
    CoordTrigger,
    RequestOp,
    GrantOp,
    CoordProtocol,
};

struct TapidRegistrar {
    Plane plane;
    uint32_t id;
    const char* device_symbol;
    const void* host_descriptor;
};
```

Device tables:

```cpp
__device__ WorkerOpEntry g_worker_ops[MAX_WORKER_OP];
__device__ const SOP* g_sops[MAX_BLOCK_CLASS];
__device__ CoordTrigger g_coord_triggers[MAX_CONDITION_TYPE];
__device__ RequestOP g_request_ops[MAX_COORD_TYPE];
__device__ GrantOP g_grant_ops[MAX_COORD_TYPE];
__device__ CoordProtocol g_coord_proto[MAX_COORD_TYPE];
```

Host init:

```cpp
bool InitRegistries(int device) {
    cudaSetDevice(device);
    for (const TapidRegistrar& r : AllTapidRegistrars()) {
        void* dev_fn = nullptr;
        if (r.device_symbol) {
            cudaMemcpyFromSymbol(&dev_fn, r.device_symbol, sizeof(dev_fn));
        }
        InstallRegistrarEntry(r, dev_fn);
    }
    return ValidateRegistryCompleteness();
}
```

### M3 — Data-plane SDK dogfood

- Convert the identity/test SOPs to public `REGISTER_SOP` macros in Step 3; Step 6 verifies they survive the
  shared registrar conversion.
- [done in Step 4] Convert the first Step-4 WorkerOP bodies (`GateUpSwiGLU`, `Down`) to public
  `REGISTER_WORKER_OP` macros in a
  developer-style TU that includes only `tapid/worker_op.cuh` plus stable public kernel/core-math headers.
- [done in Step 4] Add a focused Step-4 source-contract gate (`tests/phase5a_step4_source_contracts.sh`) that proves the
  Computation SDK slice is public-header-only and that FFN WorkerOP bodies are dogfooded through
  `REGISTER_WORKER_OP`.
- `JobIssuer` must treat missing SOP as an implementation error through daemon/status surfaces.
- Worker path must treat missing WorkerOP as an implementation error through worker/status surfaces.
- Keep the legacy path only as a controlled coexistence branch until Step 3/4 fully replace it.

### M4 — Coordination SDK dogfood

- Split old `CoordOp` naming into:
  - `CoordTrigger` for condition evaluation and raised `CoordType`;
  - `RequestOP` for requester payload/retract/finalize hooks;
  - `GrantOP` for provider can-take/claim/transport/finalize/drain hooks;
  - `CoordProtocol` for lifecycle and segment policy.
- Populate `ExpertShare` through those public macros, including its DMA host signal through
  `REGISTER_HOST_SIGNAL` (the Step-5 internal registration re-expressed via the public macro).
- Populate the synthetic coordination test OPs through the same public macros: `TestEcho` (`Persistent`),
  `OneShotEcho` (`OneShot`), and layer/scheduler echo protocols used by the Step-5 `layer-arbitration`,
  `same-type-contention`, and `segment-stop-and-unready-rearm` cases.
- Keep four daemons: Trigger, Request, Provider, Grant. Do not add per-protocol daemons.
- Validate that registered protocol existence does not imply enablement; only `enable_coord` arms a trigger.
- Protocol-private payload fields ride typed views over the wildcard `user[]` words (DESIGN_step5 §5B);
  a protocol TU that edits `buffer_types.cuh` fails the boundary lint.
- `sdk_dropin_coord_test.cu` should call into the same named coordination test cases as Step 5 where
  practical, but compiled from public TAPID headers only. The key SDK assertions are: no daemon edit for new
  types, public macro registration creates the host-side registry names used by `dump_config`, and
  `enable_coord` / `disable_coord` / `update_coord_params` can operate on the registered vocabulary.

### M5 — Runtime APIs

Native host API wrappers may be thin at first:

```cpp
class TapidRuntime {
public:
    ModelHandle load_model(const ModelManifest&);   // derives + installs the Pipeline program internally
    CoordSlot enable_coord(const EnabledCoordEntry&);
    Status disable_coord(CoordSlot);
    Status update_coord_params(CoordSlot, CoordParamPayload);
    Status update_config(ConfigField, ConfigValue);
    TapidConfigDump dump_config() const;   // read-only introspection (DESIGN §3.6, 2026-07-06)
    RequestHandle feed(const InputBatch&);
    OutputBatch gather(RequestHandle);
};
```

**No standalone `set_program` method (2026-07-01, DESIGN D6.7).** The earlier draft exposed
`set_program(const PipelineProgram&)` for a caller-supplied program. That let a caller assemble
boundary-bound node kinds in an order their budget derivation never covered. `load_model` is now the only
path that installs a Pipeline program for a model.

Implementation routing:

- `load_model` resolves the tensor-naming adapter for `manifest.tensor_map`, fills `WeightPool` +
  `TensorDesc`; separately resolves each `manifest.layer_shapes[i].shape` against the layer-shape template
  registry (§M2.5), calls the template with `{params, placement}` to get a `steps[]` fragment + **per-fragment
  demand**; concatenates the full program via `tapid/pipeline.cuh`'s `PipelineProgramBuilder`; computes the
  global `reserve_peak[]` suffix-max over the concatenated whole program; builds `SetProgramPayload`; uses
  the host command path; waits for acknowledgement; and updates the host-side accepted snapshot only after
  success.
- `enable_coord` / `disable_coord` / `update_coord_params` write the enabled-coordination control table
  through host commands.
- `update_config` reuses the existing `UpdateConfig` command and validates fields.
- `dump_config` reads host-side registry mirrors + name strings, the accepted enabled-table snapshot (plus
  a device readback for generations/live params), and `RuntimeConfig`; it issues no control command.
- `feed` and `gather` wrap terminal-pool feeder/drain logic without exposing `DataBlock`.

### M2.5 — Layer-shape template registry (added 2026-07-01)

Same registrar shape as M2, one more `Plane`:

```cpp
enum class Plane : uint8_t { Sop, WorkerOp, CoordTrigger, RequestOp, GrantOp, CoordProtocol, LayerShape };

struct LayerShapeEntry {
    Steps (*body)(const void* params, const Placement&);
    BoundaryBudget (*budget)(const void* params, const Placement&); // returns per-fragment demand
};

__host__ LayerShapeEntry g_layer_shapes[MAX_LAYER_SHAPE];   // host-resident; templates run on the host
```

No device symbol is required — a layer-shape template is pure host logic producing `steps[]` plus local
boundary-demand data, consistent with "Pipeline is data, not code." `InitRegistries()` (M2) also validates
`g_layer_shapes` completeness for any `LayerShapeId` a loaded manifest references.

Budget ownership from DESIGN §2.6/D6.10:
- Template owns per-fragment demand: each emitted node's declared block-set, cross-boundary recv-ring
  depths, and carve-out hints.
- `load_model` owns global suffix-max: after all fragments/tails are concatenated, compute `reserve_peak[pc]`
  over the whole `steps[]` array. A fragment cannot know this because the entry reservation spans the full
  remaining program across fragment boundaries.
- The body+budget pair is atomic by `LayerShapeId`: a split `Router -> Dispatch` decomposition must have its
  own template/demand derivation and cannot borrow a fused route-then-write template's budget.

### M6 — Compile-time config surface

Start with existing `include/config.cuh` as the single source. Add Step-2/5 constants there and avoid local
duplicates in daemon files:

```cpp
static const size_t MAX_PROGRAM_STEPS = 4096;
static const uint32_t INVALID_PC = 0xFFFFFFFFu;
static const size_t MAX_COORD_TYPE = 32;
static const size_t MAX_CONDITION_TYPE = 32;
static const size_t MAX_ENABLED_COORDS = 16;
static const size_t COORD_URGENCY_LEVELS = 3;
```

If `include/tapid/config.cuh` is carved, it should forward/include the canonical constants, not fork values.

## 3. Validation gates

### Build targets

- `make sdk-test ARCH=sm_89`
- `./build/sdk_test`

### Unit / smoke tests

| Test | Requirement |
|---|---|
| `tests/sdk_dropin_workerop_test.cu` | New WorkerOP TU includes only `tapid/worker_op.cuh`; runs through registry table. |
| `tests/workerop_test.cu` / `tests/phase5a_step4_source_contracts.sh` | Step-4 companion gates: FFN bodies dogfood `REGISTER_WORKER_OP`, run through `TileCtx`, and stay off private core headers. Landed in Step 4 as the focused Computation SDK slice before full `sdk-test`. |
| `tests/sdk_dropin_sop_test.cu` | New SOP TU includes only `tapid/sop.cuh`; Pipeline step resolves without `JobIssuer` edit. |
| `tests/sdk_dropin_coord_test.cu` | Trigger + RequestOP + GrantOP + protocol register; enablement drives request/grant lifecycle; a protocol-registered host signal reaches its handler and flips done (both completion modes) without host-monitor edits; payload fields ride `CoordUserView<T>` only. |
| `tests/sdk_dropin_layer_shape_test.cu` | New layer-shape template TU includes only `tapid/layer_shape.cuh`; a manifest referencing it by id produces a valid `steps[]` fragment + per-fragment demand. |
| `tests/sdk_boundary_lint.sh` | Developer TU including private core headers fails. |
| `tests/runtime_api_test.cu` | `load_model` (including derived whole-program suffix-max + program install), `update_config`, enable/disable coord, `dump_config` (compile-time caps + registered names + enabled slots + runtime values present and current), feed/gather smoke. No standalone `set_program` call. |
| Existing Step-3/4/5 tests | In-tree dogfood keeps behavior unchanged after registry conversion. |

### Manual/node checks

- Verify per-device `cudaMemcpyFromSymbol` resolution on a multi-GPU node.
- Measure Tier-2 indirect-call overhead against Tier-1 dispatch for a small WorkerOP and record results.
- Verify a bad model/program fails at load with an explicit error rather than hanging at runtime:
  - missing SOP;
  - missing WorkerOP;
  - unregistered coordination condition/type;
  - missing layer-shape template;
  - layer-shape fragment whose demand cannot produce a legal whole-program `reserve_peak`;
  - `MAX_ENABLED_COORDS` overflow;
  - `K_max < 1` once Step 3 computes real block-set demand.

## 4. Open implementation choices

- **Descriptor mirror storage.** Prefer host-readable descriptor mirrors in registrars, then upload to device
  tables beside function pointers. Copying device-const descriptors back through symbols is possible but
  less convenient for validation.
- **Registrar collection.** Use ordinary C++ static registration on host if reliable under the build. If
  static init order becomes fragile, use linker-set style collection or an explicit generated list as a
  temporary implementation detail.
- **Config carve timing.** It is acceptable for Step 6 to expose existing `include/config.cuh` first. Carving
  `include/tapid/config.cuh` is useful only if it reduces public/private header leakage.
- **Host API class location.** If the repo already has a host scheduler/runtime wrapper, add methods there
  first instead of inventing a parallel runtime object.
