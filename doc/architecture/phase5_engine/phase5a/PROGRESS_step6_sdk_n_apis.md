# Phase 5a · Step 6 — SDKs and APIs progress

**Status (2026-07-06): REGISTRAR/HEADER SLICE + STEP-4 COMPUTATION SDK SLICE + STEP-5 COORD-CONTROL SDK/API SLICE SOURCE-LANDED AND L20X-4 VERIFIED IN SCOPE; FULL STEP 6 NOT STARTED.**
Design: [DESIGN_step6_sdk_n_apis.md](DESIGN_step6_sdk_n_apis.md).
Implementation notes: [IMPLEMENT_step6_sdk_n_apis.md](IMPLEMENT_step6_sdk_n_apis.md).
**Blocked on for full completion:** Step 4 full WorkerOP migration, Step 5 RequestOP/GrantOP/CoordTrigger,
layer-shape templates, model loading, and public runtime facade work.

Current code-backed partials:
- Step 2 pulled forward `include/tapid/pipeline.cuh` `PipelineBuilder`, `SetProgramPayload`,
  `HostScheduler::set_program`, IPC `SetProgram`, and feeder `entry_pc` stamping. These are runtime API
  pieces, not SDK registration.
- Runtime `UpdateConfig` exists and Step 2 added `SchedMode` validation.
- Step 1/2 provide terminal-pool feed/gather substrate (`SubmitToken`/`FetchResult`, feeder/drain,
  terminal CAS claim, `token_id`/`pc` stamping), but no public `feed`/`gather` facade yet.
- `REGISTER_SOP`, `REGISTER_WORKER_OP`, and shared registrar plumbing are source-landed as the minimal
  Step-3 slice (`include/tapid/registry.cuh`, `include/tapid/sop.cuh`, `include/tapid/worker_op.cuh`,
  `src/registries.cu`).
- Step 5 landed AND dogfooded the coordination SDK/control slice (2026-07-06): `include/tapid/coordination.cuh`,
  `REGISTER_COORD_TRIGGER`, `REGISTER_REQUEST_OP`, `REGISTER_GRANT_OP`, `REGISTER_COORD_PROTOCOL`,
  `REGISTER_HOST_SIGNAL`, typed payload views, coordination planes in `src/registries.cu`,
  `HostScheduler::{enable_coord,disable_coord,update_coord_params}`, and host-signal handler dispatch. The
  macros are the **live registration path** — ExpertShare + the test protocols register through them with no
  daemon fallbacks (the macro fetch was fixed to capture a whole `__device__` descriptor struct). Full
  `sdk-test`, `dump_config`, layer-shape templates, model loading, and feed/gather remain Step 6.
- `include/tapid/pipeline.cuh` still carries an older comment that describes model building as authoring a
  program and calling `set_program`; implementation must treat that as stale wording. Current DESIGN:
  production model loading goes through `load_model` + registered layer-shape templates; the builder and
  `SetProgram` are internal mechanisms and test-gate tools.
- `REGISTER_LAYER_SHAPE`, tensor-naming adapter registry, `TapidRuntime`, `load_model`, public
  `feed`/`gather`, and `runtime_api_test` are not implemented.
- Root `examples/` now contains non-runnable Qwen MoE SDK/API mocks for DP-attn+EP-MoE vs AFD deployment.
  These examples document the target authoring model; they are not executable Step-6 implementation.

Step-4 companion scope:
- Step 4 completed the Step-6 **Computation SDK** slice needed by WorkerOP: finalized `tapid/worker_op.cuh`,
  real FFN `REGISTER_WORKER_OP` dogfood, WorkerOP boundary lint, and `workerop-test`.
- The Step-4 companion slice passed Docker compile/source gates and L20X-4 GPU verification:
  `workerop_test` → `4 passed, 0 failed` (adds BuildTileCtx/emission-ABI probes + dim-rule table),
  `expert_ffn_test` → PASS, and `sop_test 0 1 2` → `27 passed, 0 failed` (adds Gate F, the
  daemon-level kind-6 FFN SOP with differing per-stage extents).
- The coordination SDK is **no longer a Step-6 blocker**: Step 5 landed and dogfooded it end-to-end
  (2026-07-06) — ExpertShare + the test protocols register their leaves + descriptor through
  `REGISTER_REQUEST_OP`/`GRANT_OP`/`COORD_PROTOCOL`/`COORD_TRIGGER`/`HOST_SIGNAL` with no daemon fallbacks
  (`coord_registry_test --all` 10/10 on L20X-4). Full Step 6 remains blocked on layer-shape templates,
  `load_model`, public `feed`/`gather`, the runtime facade, `dump_config`, and `sdk-test`.

## Task checklist

### A. Public SDK header carve-out

- [x] `include/tapid/registry.cuh` — `Registrar`, `Plane`, macro internals, `InitRegistries()`.
- [x] `include/tapid/sop.cuh` — public SOP descriptor helpers and `REGISTER_SOP` (minimal subset pulled
  into Step 3; full shared registrar integration remains Step 6).
- [x] `include/tapid/worker_op.cuh` — `TileCtx`, `KernelDescriptor`, `WorkerBody`, `REGISTER_WORKER_OP`.
- [x] `include/tapid/coordination.cuh` — `CoordTrigger`, `RequestOP`, `GrantOP`, `CoordProtocol`,
  `REGISTER_COORD_TRIGGER`, `REGISTER_REQUEST_OP`, `REGISTER_GRANT_OP`, `REGISTER_COORD_PROTOCOL`;
  `REGISTER_HOST_SIGNAL` (2026-07-06, DESIGN_step5 §5A/D5.13 — host handler + completion mode, no device
  symbol) and `CoordUserView<T>`/`HostSignalView<T>` typed payload views + shipped family views
  (`KvEvictEvent`, `ExpertHotspotEvent`, `FaultEvent`) (§5B/D5.14).
- [x] `include/tapid/pipeline.cuh` — minimal runtime-data-construction helper for Pipeline builder /
  folded-section helpers for `SetProgram` payloads. **Not a public per-model API surface (2026-07-01,
  DESIGN D6.7)** — called only by layer-shape templates and test gates.
- [ ] `include/tapid/layer_shape.cuh` (new, 2026-07-01) — `REGISTER_LAYER_SHAPE`, `LayerShapeId`, template
  body/budget function signatures (DESIGN §2.6). Template budget callback returns per-fragment demand;
  `load_model` computes whole-program `reserve_peak[]`.
- [ ] Host runtime API header — model load (derives Pipeline via layer-shape templates), coordination
  control, config update, feed/gather. No standalone `set_program` entry point.

### B. Shared registry plumbing

- [x] `src/registries.cu` — collect host registrars and resolve device function symbols with
  `cudaMemcpyFromSymbol` for the Step-3 SOP/WorkerOP planes. Full Step 6 may move this under
  `src/tapid/registry.cu`.
- [x] Upload/populate Step-5 coordination tables (`g_coord_triggers`, `g_request_ops`, `g_grant_ops`,
  `g_coord_proto`) enough for built-in coordination vocabulary and host-control validation; full macro
  dogfood remains Step 5/6.
- [x] Descriptor host mirror exists for SOPs and feeds load-time `SopWorkDemand()`.
- [x] Multi-GPU per-device symbol upload/resolution exists for the SOP/WorkerOP slice via
      `HostScheduler::Initialize()` calling `tapid::InitRegistries()` per device.
- [ ] Registry completeness validation reports missing SOP/WorkerOP/coord leaves before launch where possible.

### C. Data-plane SDK dogfood

- [x] Rename public macro vocabulary in code to `REGISTER_WORKER_OP` (Step-4 docs already reconciled).
- [x] Convert the first in-tree SOP(s) to `REGISTER_SOP` (Step 3 dogfoods this first; Step 6 keeps it under
  the shared registrar).
- [x] Convert first in-tree WorkerOP descriptor registrations to `REGISTER_WORKER_OP`; full body migration
      remains Step 4.
- [x] Convert first real WorkerOP bodies (`GateUpSwiGLU`, `Down`) to public `REGISTER_WORKER_OP` dogfood as
      part of Step 4 full WorkerOP ABI.
- [x] Add focused Step-4 Computation SDK source gate proving WorkerOP author TUs include public
      `tapid/worker_op.cuh` and avoid private core headers.
- [x] `JobIssuer` resolves SOPs through table lookup and reports "SOP not available" on missing entries.
- [x] Worker path resolves Tier-2 WorkerOP bodies through table lookup; missing bodies return failure through
  existing worker error status. Dedicated "WorkerOP not available" status remains full Step 4.

### D. Coordination SDK dogfood

- [x] Replace stale single-`CoordOp` model with `CoordTrigger` + `RequestOP` + `GrantOP` + `CoordProtocol`
  in public header/ABI/registrar planes.
- [x] Register `ExpertShare` trigger/request/grant/protocol through public macros, including its DMA host
  signal via `REGISTER_HOST_SIGNAL`. **Landed in Step 5 (2026-07-06):** ExpertShare + the test protocols
  register through `REGISTER_REQUEST_OP`/`GRANT_OP`/`COORD_PROTOCOL`/`COORD_TRIGGER`/`HOST_SIGNAL`; the
  `grant.type ==` fallbacks and `upload_builtin_coord` are gone.
- [x] Four daemons remain Trigger / Request / Provider / Grant; no per-protocol daemon added. **(Step 5.)**
- [x] Registered coordination leaves are inert until `enable_coord` arms a trigger-control entry. **(Step 5,
  verified by `mixed-runtime-control`.)**
- [x] Boundary guard rejects unregistered condition/type pairs and invalid protocol metadata. **(Step 5
  `ApplyEnableCoord`, verified by `mixed-runtime-control`.)**
- [ ] *(remaining Step-6 SDK surface)* Protocol-private payload fields ride `CoordUserView<T>` over wildcard
  `user[]` words; editing `buffer_types.cuh` from a protocol TU fails the boundary lint (§5B). The raw
  `user[COORD_USER_WORDS]` ABI + `CoordXferBlock` landed in Step 5; the typed SDK view + boundary lint +
  `sdk_dropin_coord_test` are the outstanding work here.

### E. Compile-time config surface

- [ ] Centralize Step-2/5 caps in `include/config.cuh` or a forwarding `include/tapid/config.cuh`.
- [~] Add/confirm exposed constants: `MAX_PROGRAM_STEPS`, `INVALID_PC`, section-list caps, `K_MAX_STUB`,
  and `MAX_BLOCK_CLASS=64` are in `include/config.cuh`; Step-5 coordination caps
  `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`, `MAX_ENABLED_COORDS`, and `COORD_URGENCY_LEVELS` remain.
- [x] Raise `MAX_BLOCK_CLASS` to the Step-2 registry cap before SOP table implementation depends on it.
- [ ] Remove duplicate local definitions of exposed capacity constants from daemon implementation files.

### F. Runtime APIs

- [ ] `load_model(manifest)` validates registered SOPs/WorkerOPs, tensor descriptors, dtype/shape, and
      `WeightPool` capacity, **and** resolves `manifest.layer_shapes[]` against the layer-shape template
      registry to derive + install the Pipeline program (2026-07-01, DESIGN §3.1/D6.7-D6.9).
- [ ] `load_model` concatenates all layer-shape fragments/tails and computes the global `reserve_peak[]`
      suffix-max over the whole program (2026-07-03, D6.10). Layer-shape templates provide per-fragment
      demand only.
- [x] `SetProgram` (device command) loads runtime Pipeline data with group quiesce/drain semantics through
      `HostScheduler::set_program`. **Superseded as a public per-model facade (2026-07-01):** no
  `set_program(program)` method ships on `TapidRuntime`; it is called only from `load_model`'s layer-shape
  template resolution and from test gates.
- [x] Pipeline builder helpers construct `SetProgramPayload` as runtime data, not SDK registration; now an
  internal mechanism only (DESIGN §3.2).
- [ ] Layer-shape template registry (`REGISTER_LAYER_SHAPE`, host-only, IMPLEMENT §M2.5) — not started.
- [ ] Split-decomposition guard: a split `Router -> Dispatch` layer-shape template has its own
      body+demand pair; it cannot reuse a fused route-then-write template budget.
- [ ] Deployment layout is load-time declared in program/SOP/deployment metadata, not auto-detected.
- [x] `HostScheduler::enable_coord`, `disable_coord`, and `update_coord_params` update the
  enabled-coordination table as the Step-5 control slice. The public `TapidRuntime` facade that exposes this
  to users remains Step-6 work.
- [x] `update_config` remains distinct from compile-time config and updates live `RuntimeConfig` fields.
- [ ] `dump_config` read-only introspection (2026-07-06, DESIGN §3.6/D6.13): compile-time caps + registered
  vocabulary by name + live enabled slots/params/generations + `RuntimeConfig` values + version stamp.
- [~] `feed` and `gather` wrap terminal-pool feeder/drain behavior without exposing `DataBlock`: substrate and
  `HostScheduler::SubmitToken`/`FetchResult` exist; public runtime facade remains.

### G. Boundary discipline

- [x] Step-3 source gate rejects the new developer SOP TUs if they include private core headers
  (`scheduler_daemons.cuh`,
  `coordinate_daemons.cuh`, queue/scoreboard/pool internals).
- [x] SDK headers expose opaque contexts, descriptors, enums, helpers, and macros for the landed
      registration slices (`tapid/sop.cuh`, `tapid/worker_op.cuh`, `tapid/coordination.cuh`). Layer-shape
      headers and the public runtime API facade remain Step 6.
- [ ] Runtime APIs cannot create new device leaves; they can only select compiled vocabulary.

### H. Tests

- [ ] `tests/sdk_dropin_workerop_test.cu` — brand-new WorkerOP TU includes only `tapid/worker_op.cuh` and
  runs through registry dispatch.
- [x] Step-4 companion gates before full `sdk-test`: `tests/workerop_test.cu` and
  `tests/phase5a_step4_source_contracts.sh` prove FFN WorkerOP SDK dogfood through `REGISTER_WORKER_OP`.
- [ ] `tests/sdk_dropin_sop_test.cu` — brand-new SOP TU includes only `tapid/sop.cuh`; Pipeline step resolves
  without `JobIssuer` edits.
- [ ] `tests/sdk_dropin_coord_test.cu` — trigger + RequestOP + GrantOP + protocol register through SDK
  headers; covers `TestEcho`, `OneShotEcho`, layer/scheduler echo protocols, and `ExpertShare` dogfood
  through public macros; `enable_coord` drives expected request/grant lifecycles; registered host signals
  reach handlers and flip done (both completion modes) without host-monitor edits (2026-07-06).
- [ ] `tests/sdk_dropin_layer_shape_test.cu` (new, 2026-07-01) — brand-new layer-shape template TU includes
  only `tapid/layer_shape.cuh`; a manifest naming it by id produces a valid `steps[]` fragment + budget
  derivation without editing `load_model`.
- [ ] `tests/sdk_dropin_layer_shape_test.cu` also asserts `load_model` computes whole-program suffix-max
      after concatenation, not inside a fragment callback.
- [ ] `tests/sdk_boundary_lint.sh` — private core header include fails.
- [ ] Runtime API smoke test covers `load_model` (including derived program install), `update_config`,
  coordination enable/disable/retune, `dump_config`, feed, and gather. No standalone `set_program` call.
- [ ] Negative load tests fail explicitly for missing layer-shape template and illegal derived budget.
- [ ] Dogfood regression: identity SOP, FFN WorkerOPs, `ExpertShare`, and at least one layer-shape template
  pass Step-3/4/5/6 gates through the SDK path.
- [ ] `Makefile` target `sdk-test`.

### I. Verify on node

- [x] Registrar/header slice verified through Step-3 L20X-4 gate:
      `./build/sop_test 0 1 2` → `19 passed, 0 failed`. Covered public `REGISTER_SOP`,
      public `REGISTER_WORKER_OP`, per-device `InitRegistries()`, SOP host mirror, device `SopFor`,
      device WorkerOP descriptor/body lookup, and developer TU boundary lint in the Step-3 source contract.
- [x] Step-4 companion Computation SDK slice verified on L20X-4:
      `workerop_test` → `4 passed, 0 failed`; `expert_ffn_test` → PASS; `sop_test 0 1 2` →
      `27 passed, 0 failed` on four NVIDIA L20X GPUs.
- [ ] `make sdk-test ARCH=sm_89 && ./build/sdk_test` -> PASS.
- [ ] Multi-GPU registry init resolves symbols per device.
- [ ] Tier-2 indirect-call overhead measured vs Tier-1 dispatch; result recorded with node/commit.
- [ ] Negative load tests fail explicitly: missing SOP, missing WorkerOP, unregistered coordination, enabled
  table overflow, bad Pipeline program.

## Decisions log

- D6.1 **decided: SDK/API split** — SDKs extend compiled vocabulary; APIs operate a runtime instance.
- D6.2 **decided: coordination split** — no single `CoordOp`; use `CoordTrigger`, `RequestOP`, `GrantOP`,
  and `CoordProtocol`.
- D6.3 **decided for Step 6: `REGISTER_WORKER_OP` naming** — Step-4 docs reconciled to this vocabulary.
- D6.4 **decided: deployment layout is load-time declared** — not auto-detected, not mid-flight adaptive.
- D6.5 **decided: compile-time config is exposed surface** — runtime `UpdateConfig` is separate.
- D6.6 **decided for 5a: shared enum/id spaces are acceptable vocabulary edits** — not daemon-core edits.
- D6.7 **decided: no freehand per-model Pipeline authoring as public API** — `PipelineProgramBuilder`/
  `SetProgram` are internal mechanism (layer-shape templates + test gates only).
- D6.8 **decided: layer-shape templates keyed by topology class, not model name** — registered vocabulary
  (`DenseDecoderLayer`, `MoeEpDecoderLayer`, ...), not one entry per named model.
- D6.9 **decided: tensor-naming adapter and layer-shape template are separate registries** — different
  granularities, both invoked from `load_model`.
- D6.10 **decided: layer-shape template returns per-fragment demand; `load_model` owns global
  `reserve_peak[]` suffix-max** — fragments cannot compute suffix-max because entry reservation spans the
  remaining full program across fragment boundaries.
- D6.12 **decided 2026-07-06: `REGISTER_HOST_SIGNAL` joins the Coordination SDK** — host-compiled plain
  C++ handlers, no device symbol (the `REGISTER_LAYER_SHAPE` pattern); completion mode
  (`Immediate|StreamOrdered`) part of registration. Substrate scope in DESIGN_step5 §5A/D5.13.
- D6.13 **decided 2026-07-06: `dump_config` introspection API** — registrar name strings; reads host
  mirrors/snapshots + device readback of the enabled table; read-only, never a control path.
