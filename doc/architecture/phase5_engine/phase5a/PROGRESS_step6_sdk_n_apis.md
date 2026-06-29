# Phase 5a · Step 6 — SDKs and APIs progress

**Status: NOT STARTED.**
Design: [DESIGN_step6_sdk_n_apis.md](DESIGN_step6_sdk_n_apis.md).
Implementation notes: [IMPLEMENT_step6_sdk_n_apis.md](IMPLEMENT_step6_sdk_n_apis.md).
**Blocked on:** Steps 3 (SOP), 4 (WorkerOP), and 5 (RequestOP/GrantOP/CoordTrigger) Tier-1 surfaces.

## Task checklist

### A. Public SDK header carve-out

- [ ] `include/tapid/registry.cuh` — `TapidRegistrar`, `Plane`, macro internals, `InitRegistries()`.
- [ ] `include/tapid/sop.cuh` — public SOP descriptor helpers and `REGISTER_SOP`.
- [ ] `include/tapid/worker_op.cuh` — `TileCtx`, `KernelDescriptor`, `WorkerBody`, `REGISTER_WORKER_OP`.
- [ ] `include/tapid/coordination.cuh` — `CoordTrigger`, `RequestOP`, `GrantOP`, `CoordProtocol`,
  `REGISTER_COORD_TRIGGER`, `REGISTER_REQUEST_OP`, `REGISTER_GRANT_OP`, `REGISTER_COORD_PROTOCOL`.
- [ ] `include/tapid/pipeline.cuh` — runtime API helper header for Pipeline builder / folded-section helpers
  for `SetProgram` payloads; not a registry SDK surface.
- [ ] Host runtime API header — model load, set program, coordination control, config update, feed/gather.

### B. Shared registry plumbing

- [ ] `src/tapid/registry.cu` — collect host registrars and resolve device function symbols with
  `cudaMemcpyFromSymbol`.
- [ ] Upload/populate `g_worker_ops`, `g_sops`, `g_coord_triggers`, `g_request_ops`, `g_grant_ops`,
  and `g_coord_proto`.
- [ ] Descriptor host-mirror upload (D6 implementation choice).
- [ ] Multi-GPU per-device symbol resolution across the device group.
- [ ] Registry completeness validation reports missing SOP/WorkerOP/coord leaves before launch where possible.

### C. Data-plane SDK dogfood

- [ ] Rename public macro vocabulary in code to `REGISTER_WORKER_OP` (Step-4 docs already reconciled).
- [ ] Convert the first in-tree SOP(s) to `REGISTER_SOP`.
- [ ] Convert first in-tree WorkerOP(s) to `REGISTER_WORKER_OP`.
- [ ] `JobIssuer` resolves SOPs through table lookup and reports "SOP not available" on missing entries.
- [ ] Worker path resolves WorkerOPs through table lookup and reports "WorkerOP not available" on missing
  entries.

### D. Coordination SDK dogfood

- [ ] Replace stale single-`CoordOp` model with `CoordTrigger` + `RequestOP` + `GrantOP` + `CoordProtocol`.
- [ ] Register `ExpertShare` trigger/request/grant/protocol through public macros.
- [ ] Four daemons remain Trigger / Request / Provider / Grant; no per-protocol daemon added.
- [ ] Registered coordination leaves are inert until `enable_coord` arms a trigger-control entry.
- [ ] Boundary guard rejects unregistered condition/type pairs and invalid protocol metadata.

### E. Compile-time config surface

- [ ] Centralize Step-2/5 caps in `include/config.cuh` or a forwarding `include/tapid/config.cuh`.
- [ ] Add/confirm `MAX_PROGRAM_STEPS`, `INVALID_PC`, `MAX_COORD_TYPE`, `MAX_CONDITION_TYPE`,
  `MAX_ENABLED_COORDS`, and `COORD_URGENCY_LEVELS`.
- [ ] Raise `MAX_BLOCK_CLASS` to the Step-2 registry cap before SOP table implementation depends on it.
- [ ] Remove duplicate local definitions of exposed capacity constants from daemon implementation files.

### F. Runtime APIs

- [ ] `load_model(manifest)` validates registered SOPs/WorkerOPs, tensor descriptors, dtype/shape, and
  `WeightPool` capacity.
- [ ] `set_program(program)` / `SetProgram` loads runtime Pipeline data with group quiesce/drain semantics.
- [ ] Pipeline builder helpers construct `PipelineProgram` / `SetProgramPayload` as runtime data, not SDK
  registration.
- [ ] Deployment layout is load-time declared in program/SOP/deployment metadata, not auto-detected.
- [ ] `enable_coord`, `disable_coord`, and `update_coord_params` update the enabled-coordination table.
- [ ] `update_config` remains distinct from compile-time config and updates live `RuntimeConfig` fields.
- [ ] `feed` and `gather` wrap terminal-pool feeder/drain behavior without exposing `DataBlock`.

### G. Boundary discipline

- [ ] CI/lint rejects developer TUs that include private core headers (`scheduler_daemons.cuh`,
  `coordinate_daemons.cuh`, queue/scoreboard/pool internals).
- [ ] SDK headers expose opaque contexts, descriptors, enums, helpers, and macros only.
- [ ] Runtime APIs cannot create new device leaves; they can only select compiled vocabulary.

### H. Tests

- [ ] `tests/sdk_dropin_workerop_test.cu` — brand-new WorkerOP TU includes only `tapid/worker_op.cuh` and
  runs through registry dispatch.
- [ ] `tests/sdk_dropin_sop_test.cu` — brand-new SOP TU includes only `tapid/sop.cuh`; Pipeline step resolves
  without `JobIssuer` edits.
- [ ] `tests/sdk_dropin_coord_test.cu` — trigger + RequestOP + GrantOP + protocol register through SDK headers;
  `enable_coord` drives the expected request/grant lifecycle.
- [ ] `tests/sdk_boundary_lint.sh` — private core header include fails.
- [ ] Runtime API smoke test covers `set_program`, `update_config`, coordination enable/disable/retune,
  feed, and gather.
- [ ] Dogfood regression: identity SOP, FFN WorkerOPs, and `ExpertShare` pass Step-3/4/5 gates through the
  SDK path.
- [ ] `Makefile` target `sdk-test`.

### I. Verify on node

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
