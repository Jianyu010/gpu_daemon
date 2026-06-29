# Phase 5a · Step 6 — SDKs and APIs implementation notes

**Design:** [DESIGN_step6_sdk_n_apis.md](DESIGN_step6_sdk_n_apis.md).
**Progress:** [PROGRESS_step6_sdk_n_apis.md](PROGRESS_step6_sdk_n_apis.md).

Step 6 turns the Step-3/4/5 Tier-1 tables and host-command surfaces into public TAPID SDK/API boundaries.
This document is intentionally mutable: it names files, migration order, tests, and current-code cleanup.

## 1. Implementation shape

### Public headers

| File | Responsibility |
|---|---|
| `include/tapid/registry.cuh` (new) | `TapidRegistrar`, `Plane`, registrar list hooks, macro internals, `InitRegistries()` declaration. |
| `src/tapid/registry.cu` (new) | Host registry collection, `cudaMemcpyFromSymbol`, descriptor mirror upload, multi-device init loop. |
| `include/tapid/sop.cuh` (new) | Public SOP descriptor types, `IssueCtx`/helpers as needed, `REGISTER_SOP`. |
| `include/tapid/worker_op.cuh` (new) | `TileCtx`, `KernelDescriptor`, `WorkerBody`, `REGISTER_WORKER_OP`. |
| `include/tapid/coordination.cuh` (new) | `CoordTrigger`, `RequestOP`, `GrantOP`, `CoordProtocol`, registration macros. |
| `include/tapid/pipeline.cuh` (new) | Runtime API helper header: host-side `PipelineProgramBuilder`, folded-section helpers, `SetProgram` payload builders. Not a registry SDK surface. |
| `include/tapid/runtime_api.cuh` (new or host header) | Native host API declarations: model load, set program, coordination control, config update, feed/gather. |
| `include/tapid/config.cuh` (optional carve) | Public compile-time constants; may initially forward to existing `include/config.cuh`. |

Keep private headers private: `scheduler_daemons.cuh`, `coordinate_daemons.cuh`, queue internals, scoreboard
internals, and pool internals should not be included by developer op TUs.

### Existing files to modify

| File | Change |
|---|---|
| `include/config.cuh` | Add Step-2/5 caps: `MAX_PROGRAM_STEPS`, `INVALID_PC`, `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `MAX_ENABLED_COORDS`, `COORD_URGENCY_LEVELS`; raise `MAX_BLOCK_CLASS` per Step 2. |
| `include/func_registry.cuh` | Replace or wrap Tier-1 WorkerOP/SOP switches with registry table lookup; expose unavailable-entry errors. |
| `include/buffer_types.cuh` | Ensure public ABI structs are carved or re-exported without leaking private scheduler fields. |
| `src/scheduler_daemons.cu` | Use `SopFor(node_kind)` registry table and `DescriptorFor(op)`/WorkerOP table; report missing SOP. |
| `src/workers.cu` | Invoke WorkerOP table through `TileCtx`; report missing WorkerOP. |
| `src/coordinate_daemons.cu` | Replace fixed coordination dispatch with `g_coord_triggers`, `g_request_ops`, `g_grant_ops`, `g_coord_proto`; add host commands for enable/disable/update/inject if not already present. |
| `src/device_agent.cu` / bootstrap path | Call `InitRegistries()` after pool/weight allocation and before daemon launch. |
| `src/io_interface.cu` / host runtime wrapper | Route feed/gather through terminal-pool API wrappers. |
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

- Convert the identity SOP and first Step-4 WorkerOP bodies to public macros.
- `JobIssuer` must treat missing SOP as an implementation error through daemon/status surfaces.
- Worker path must treat missing WorkerOP as an implementation error through worker/status surfaces.
- Keep the legacy path only as a controlled coexistence branch until Step 3/4 fully replace it.

### M4 — Coordination SDK dogfood

- Split old `CoordOp` naming into:
  - `CoordTrigger` for condition evaluation and raised `CoordType`;
  - `RequestOP` for requester payload/retract/finalize hooks;
  - `GrantOP` for provider can-take/claim/transport/finalize/drain hooks;
  - `CoordProtocol` for lifecycle and urgency policy.
- Populate `ExpertShare` through those public macros.
- Keep four daemons: Trigger, Request, Provider, Grant. Do not add per-protocol daemons.
- Validate that registered protocol existence does not imply enablement; only `enable_coord` arms a trigger.

### M5 — Runtime APIs

Native host API wrappers may be thin at first:

```cpp
class TapidRuntime {
public:
    ModelHandle load_model(const ModelManifest&);
    Status set_program(const PipelineProgram&);
    CoordSlot enable_coord(const EnabledCoordEntry&);
    Status disable_coord(CoordSlot);
    Status update_coord_params(CoordSlot, CoordParamPayload);
    Status update_config(ConfigField, ConfigValue);
    RequestHandle feed(const InputBatch&);
    OutputBatch gather(RequestHandle);
};
```

Implementation routing:

- `load_model` uses the model adapter/manifest and fills `WeightPool` + `TensorDesc` tables.
- `set_program` uses a caller-provided `PipelineProgram` or `tapid/pipeline.cuh` builder output, builds
  `SetProgramPayload`, uses the host command path, waits for acknowledgement, and updates the host-side
  accepted snapshot only after success.
- `enable_coord` / `disable_coord` / `update_coord_params` write the enabled-coordination control table
  through host commands.
- `update_config` reuses the existing `UpdateConfig` command and validates fields.
- `feed` and `gather` wrap terminal-pool feeder/drain logic without exposing `DataBlock`.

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
| `tests/sdk_dropin_sop_test.cu` | New SOP TU includes only `tapid/sop.cuh`; Pipeline step resolves without `JobIssuer` edit. |
| `tests/sdk_dropin_coord_test.cu` | Trigger + RequestOP + GrantOP + protocol register; enablement drives request/grant lifecycle. |
| `tests/sdk_boundary_lint.sh` | Developer TU including private core headers fails. |
| `tests/runtime_api_test.cu` | `set_program`, `update_config`, enable/disable coord, feed/gather smoke. |
| Existing Step-3/4/5 tests | In-tree dogfood keeps behavior unchanged after registry conversion. |

### Manual/node checks

- Verify per-device `cudaMemcpyFromSymbol` resolution on a multi-GPU node.
- Measure Tier-2 indirect-call overhead against Tier-1 dispatch for a small WorkerOP and record results.
- Verify a bad model/program fails at load with an explicit error rather than hanging at runtime:
  - missing SOP;
  - missing WorkerOP;
  - unregistered coordination condition/type;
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
