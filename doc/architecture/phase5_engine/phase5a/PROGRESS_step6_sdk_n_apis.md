# Phase 5a · Step 6 — SDKs and APIs progress

**Status (2026-07-08): SOURCE-LANDED IN CURRENT CHECKOUT; FULL GPU EXERCISE MOVES TO STEP 6.5.**
Design: [DESIGN_step6_sdk_n_apis.md](DESIGN_step6_sdk_n_apis.md).
Implementation notes: [IMPLEMENT_step6_sdk_n_apis.md](IMPLEMENT_step6_sdk_n_apis.md).

Step 6 now has the public SDK/API surfaces required by the Phase-5a runtime slice:
SOP, WorkerOP, coordination, layer-shape templates, `TapidRuntime`, `load_model`,
`dump_config`, `feed`/`gather`, and the `sdk-test` build target. This doc is a
source-status mirror, not a claim that the whole stack has already been exercised
as a model-inference workflow. Step 6.5 owns that thorough GPU procedure.

Still outside this 5a slice:
- Production checkpoint parsing and tensor-name-to-weight mapping remain Phase 5.2.
  `ModelManifest::checkpoint` and `tensor_map` are accepted by the API but unused
  by the current source-landed implementation.
- Step 6.5 is the first planned GPU exercise of the Step-6 facade as a chained
  SDK-authored pipeline with user-style `load_model` / `feed` / `gather`.
- Official TAPID developer/user documentation is now recorded as a post-Step-6.5
  TODO so it can be based on the firsthand workflow discovered during that test.

Current code-backed state:
- `include/tapid/registry.cuh`, `include/tapid/sop.cuh`, `include/tapid/worker_op.cuh`,
  and `include/tapid/coordination.cuh` expose the landed public registration SDKs.
- `include/tapid/layer_shape.cuh` and `src/tapid/tapid_layer_shape.cu` expose the
  host-only `REGISTER_LAYER_SHAPE` table, `LayerShapeId`, `Placement`, and
  `BoundaryBudget`.
- `include/tapid/runtime_api.cuh` and `src/tapid/tapid_runtime.cu` expose and
  implement `TapidRuntime::load_model`, coordination controls, `update_config`,
  `dump_config`, `feed`, and `gather`. There is intentionally no public
  `set_program` method.
- `load_model` resolves registered layer-shape templates, concatenates fragments,
  appends the terminal tail, and installs the derived program through the existing
  `HostScheduler::set_program` path. Global `reserve_peak[]` suffix-max remains
  owned by `ValidateAndUnrollProgram` during that install pass.
- `tests/sdk_dropin_layer_shape_test.cu`, `tests/sdk_dropin_workerop_test.cu`,
  `tests/sdk_dropin_sop_test.cu`, `tests/sdk_dropin_coord_test.cu`,
  `tests/runtime_api_test.cu`, `tests/sdk_boundary_lint.sh`, and `Makefile sdk-test`
  are present in source.
- Root `examples/` still contains non-runnable Qwen MoE SDK/API mocks for
  DP-attn+EP-MoE vs AFD deployment. These examples document the target authoring
  model; they are not executable Step-6 verification.

## Task checklist

### A. Public SDK header carve-out

- [x] `include/tapid/registry.cuh` - `Registrar`, `Plane`, macro internals,
  `InitRegistries()`.
- [x] `include/tapid/sop.cuh` - public SOP descriptor helpers and `REGISTER_SOP`.
- [x] `include/tapid/worker_op.cuh` - `TileCtx`, `KernelDescriptor`,
  `WorkerBody`, `REGISTER_WORKER_OP`.
- [x] `include/tapid/coordination.cuh` - `CoordTrigger`, `RequestOP`, `GrantOP`,
  `CoordProtocol`, `REGISTER_COORD_TRIGGER`, `REGISTER_REQUEST_OP`,
  `REGISTER_GRANT_OP`, `REGISTER_COORD_PROTOCOL`, `REGISTER_HOST_SIGNAL`,
  `CoordUserView<T>`, `HostSignalView<T>`, and shipped family views.
- [x] `include/tapid/pipeline.cuh` - internal runtime-data construction helper
  for `SetProgram` payloads. It is not a public per-model API surface.
- [x] `include/tapid/layer_shape.cuh` - `REGISTER_LAYER_SHAPE`, `LayerShapeId`,
  template body/budget function signatures, `Placement`, and `BoundaryBudget`.
- [x] `include/tapid/runtime_api.cuh` - host runtime API facade for model load,
  coordination control, live config update, introspection, feed, and gather.

### B. Shared registry plumbing

- [x] `src/registries.cu` collects host registrars and resolves device function
  symbols for SOP/WorkerOP/coordination planes.
- [x] Coordination tables (`g_coord_triggers`, `g_request_ops`, `g_grant_ops`,
  `g_coord_proto`) are populated through public macros and used by host-control
  validation.
- [x] Descriptor host mirror exists for SOPs and feeds load-time
  `SopWorkDemand()`.
- [x] Multi-GPU per-device symbol upload/resolution exists through
  `HostScheduler::Initialize()` calling `tapid::InitRegistries()` per device.
- [x] Layer-shape templates have a host-only registry in
  `src/tapid/tapid_layer_shape.cu`.
- [ ] Registry completeness validation reports missing SOP/WorkerOP/coord leaves
  before launch where possible. Existing missing-SOP/WorkerOP paths still report
  runtime errors for unresolved leaves.

### C. Data-plane SDK dogfood

- [x] Public macro vocabulary is `REGISTER_WORKER_OP`.
- [x] In-tree SOPs are registered through `REGISTER_SOP`.
- [x] In-tree WorkerOP descriptors and real FFN bodies are registered through
  `REGISTER_WORKER_OP`.
- [x] Step-4 source gates prove WorkerOP author TUs include public
  `tapid/worker_op.cuh` and avoid private core headers.
- [x] `JobIssuer` resolves SOPs through table lookup and reports unavailable
  SOPs on missing entries.
- [x] Worker path resolves Tier-2 WorkerOP bodies through table lookup; missing
  bodies return failure through the existing worker error path.

### D. Coordination SDK dogfood

- [x] Public coordination model is `CoordTrigger` + `RequestOP` + `GrantOP` +
  `CoordProtocol`, not a stale single-`CoordOp` abstraction.
- [x] `ExpertShare` and test protocols register trigger/request/grant/protocol
  leaves through public macros, including host signals via `REGISTER_HOST_SIGNAL`.
- [x] Four daemons remain Trigger / Request / Provider / Grant; no per-protocol
  daemon was added.
- [x] Registered coordination leaves are inert until `enable_coord` arms a
  trigger-control entry.
- [x] Boundary guard rejects unregistered condition/type pairs and invalid
  protocol metadata.
- [x] Protocol-private payload fields use `CoordUserView<T>` over wildcard
  `user[]` words, and host signals use `HostSignalView<T>`.
- [x] `tests/sdk_dropin_coord_test.cu` covers public-header-only coordination
  registration.

### E. Compile-time config surface

- [ ] Centralize all exposed caps in `include/config.cuh` or a forwarding
  `include/tapid/config.cuh`.
- [~] Exposed constants exist for the current slice:
  `MAX_PROGRAM_STEPS`, `INVALID_PC`, section-list caps, `K_MAX_STUB`,
  `MAX_BLOCK_CLASS`, Step-5 coordination caps, `COORD_USER_WORDS`, and
  `HOST_SIGNAL_PAYLOAD_WORDS`. Some ownership cleanup remains.
- [x] `MAX_BLOCK_CLASS` was raised before SOP table implementation depended on it.
- [ ] Remove duplicate local definitions of exposed capacity constants from
  daemon implementation files.

### F. Runtime APIs

- [x] `load_model(manifest)` resolves `manifest.layer_shapes[]` against the
  layer-shape registry, derives the Pipeline program, appends terminal output,
  and installs it through the internal `SetProgram` path.
- [x] `load_model` relies on the whole-program `ValidateAndUnrollProgram` pass
  for global `reserve_peak[]` suffix-max after fragment concatenation.
- [ ] Production checkpoint/tensor descriptor/dtype/shape validation and
  `WeightPool` loading are deferred to Phase 5.2.
- [x] `SetProgram` remains an internal device command with group
  quiesce/drain semantics through `HostScheduler::set_program`.
- [x] Pipeline builder helpers construct `SetProgramPayload` as runtime data,
  not SDK registration.
- [x] Layer-shape template registry (`REGISTER_LAYER_SHAPE`, host-only) exists.
- [~] Split-decomposition guard is documented in the layer-shape SDK contract;
  Step 6.5 should exercise a rich split template rather than only the minimal
  `TestLinearLayer` smoke.
- [x] Deployment layout is load-time declared in manifest placement/template
  metadata, not auto-detected.
- [x] `TapidRuntime` exposes `enable_coord`, `disable_coord`, and
  `update_coord_params` over `HostScheduler` coordination controls.
- [x] `TapidRuntime::update_config` remains distinct from compile-time config
  and updates live `RuntimeConfig` fields.
- [x] `TapidRuntime::dump_config` returns compile-time caps, registered
  vocabulary, layer-shape template names, live runtime config, and enabled
  coordination snapshot.
- [x] `TapidRuntime::feed` and `gather` wrap terminal-pool feeder/drain behavior
  without exposing `DataBlock`.
- [x] No public `TapidRuntime::set_program` method exists.

### G. Boundary discipline

- [x] Step-3/4/5/6 source gates reject developer drop-in TUs that include private
  core headers.
- [x] SDK headers expose opaque contexts, descriptors, enums, helpers, and macros
  for SOP, WorkerOP, coordination, and layer-shape registration.
- [x] Runtime API header forward-declares `HostScheduler` and does not include
  private scheduler/daemon headers.
- [x] Runtime APIs cannot create new device leaves; they can only select
  compiled/registered vocabulary.

### H. Tests

- [x] `tests/sdk_dropin_workerop_test.cu` - brand-new WorkerOP TU includes only
  `tapid/worker_op.cuh` and registers through the SDK path.
- [x] Step-4 companion gates (`tests/workerop_test.cu` and
  `tests/phase5a_step4_source_contracts.sh`) prove FFN WorkerOP SDK dogfood.
- [x] `tests/sdk_dropin_sop_test.cu` - brand-new SOP TU includes only
  `tapid/sop.cuh`.
- [x] `tests/sdk_dropin_coord_test.cu` - trigger/request/grant/protocol/host
  signal registration through public SDK headers.
- [x] `tests/sdk_dropin_layer_shape_test.cu` - brand-new layer-shape template TU
  includes only `tapid/layer_shape.cuh`.
- [x] `tests/sdk_boundary_lint.sh` - private core header includes fail for
  drop-in TUs and the runtime facade is checked for no public `set_program`.
- [x] `tests/runtime_api_test.cu` - GPU smoke covers `load_model`,
  `update_config`, coordination enable/disable/retune, `dump_config`, feed, and
  gather. It deliberately uses a narrow repeated-`TestA` layer-shape oracle.
- [ ] Negative load tests fail explicitly for missing layer-shape template and
  illegal derived budget.
- [~] Dogfood regression exists per slice; a single SDK-authored inference
  pipeline chaining identity SOP, FFN/movement WorkerOPs, coordination, and a
  layer-shape template is Step 6.5.
- [x] `Makefile` target `sdk-test`.

### I. Verify on node

- [x] Registrar/header slice verified through Step-3 L20X-4 gate:
  `./build/sop_test 0 1 2` -> `19 passed, 0 failed`.
- [x] Step-4 companion Computation SDK slice verified on L20X-4:
  `workerop_test` -> `4 passed, 0 failed`; `expert_ffn_test` -> PASS;
  `sop_test 0 1 2` -> `27 passed, 0 failed`.
- [x] Step-5 coordination SDK/control slice verified on L20X-4:
  `coord_registry_test --all` -> `10/10`.
- [ ] `make sdk-test ARCH=sm_89 && ./build/runtime_api_test 0 1 2` -> PASS
  recorded against the current Step-6 source-landed checkout.
- [ ] Multi-GPU registry init resolves symbols per device in the Step-6 facade
  test path.
- [ ] Tier-2 indirect-call overhead measured vs Tier-1 dispatch; result recorded
  with node/commit.
- [ ] Negative load tests fail explicitly: missing layer-shape, missing SOP,
  missing WorkerOP, unregistered coordination, enabled table overflow, and bad
  Pipeline program.

## Decisions log

- D6.1 **decided: SDK/API split** - SDKs extend compiled vocabulary; APIs
  operate a runtime instance.
- D6.2 **decided: coordination split** - no single `CoordOp`; use
  `CoordTrigger`, `RequestOP`, `GrantOP`, and `CoordProtocol`.
- D6.3 **decided for Step 6: `REGISTER_WORKER_OP` naming** - Step-4 docs
  reconciled to this vocabulary.
- D6.4 **decided: deployment layout is load-time declared** - not auto-detected,
  not mid-flight adaptive.
- D6.5 **decided: compile-time config is exposed surface** - runtime
  `UpdateConfig` is separate.
- D6.6 **decided for 5a: shared enum/id spaces are acceptable vocabulary edits**
  - not daemon-core edits.
- D6.7 **decided: no freehand per-model Pipeline authoring as public API** -
  `PipelineProgramBuilder` / `SetProgram` are internal mechanisms
  (layer-shape templates + test gates only).
- D6.8 **decided: layer-shape templates keyed by topology class, not model
  name** - registered vocabulary (`DenseDecoderLayer`, `MoeEpDecoderLayer`,
  ...), not one entry per named model.
- D6.9 **decided: tensor-naming adapter and layer-shape template are separate
  registries** - different granularities; both are invoked from production
  `load_model` once Phase 5.2 adds weight loading.
- D6.10 **decided: layer-shape template returns per-fragment demand; load owns
  whole-program reservation** - current source lets `ValidateAndUnrollProgram`
  compute global `reserve_peak[]` over the concatenated program.
- D6.12 **decided 2026-07-06: `REGISTER_HOST_SIGNAL` joins the Coordination SDK**
  - host-compiled plain C++ handlers, no device symbol; completion mode is part
  of registration.
- D6.13 **decided 2026-07-06: `dump_config` introspection API** - reads host
  mirrors/snapshots and registered vocabulary; read-only, never a control path.
- D6.14 **recorded 2026-07-08: Step 6 source has landed, Step 6.5 owns the
  thorough workflow test** - this progress doc now treats `TapidRuntime`,
  layer-shape loading, drop-in SDK tests, runtime facade smoke, and `sdk-test`
  as source-present, while leaving production checkpoint loading and integrated
  accelerator-like inference validation to later scoped work.
