# Phase 5a · Step 6.5 — Thorough SDK + Runtime Test Procedure progress

**Status (2026-07-08): DESIGN/IMPLEMENTATION DOCS CREATED; IMPLEMENTATION NOT STARTED.**
Design: [DESIGN_step6p5_thorough_tests.md](DESIGN_step6p5_thorough_tests.md).
Implementation notes: [IMPLEMENT_step6p5_thorough_tests.md](IMPLEMENT_step6p5_thorough_tests.md).

Step 6.5 is the Phase-5a thorough-test close-out. It is deliberately broader than Step 4.5: it tests
TAPID as both a kernel-developer SDK and a runtime-user facade.

## Current Coverage Baseline

### Already covered by existing Phase-5a gates

- **Step 4.5 JobHandling + Computation E2E:** `wheel_e2e_test` and `movement_e2e_test` cover
  multi-stage SOPs, ragged batches, TokenId witnesses, cross-device boundary movement, dispatch/regroup,
  per-sequence ReadyEmit, and local/remote combine.
- **Step 5 coordination:** `coord_registry_test` covers coordination registration, lifecycle, host signal,
  runtime enable/disable/update controls, and ExpertShare/test protocols.
- **Step 6 SDK/API slices in source:** current checkout contains public headers for SOP, WorkerOP,
  coordination, layer-shape, and runtime API surfaces; `sdk_dropin_*_test.cu`, `runtime_api_test.cu`,
  `sdk_boundary_lint.sh`, and Makefile target `sdk-test` exist.

### Not yet covered as one end-to-end procedure

- A dedicated SDK-only kernel directory authored as a kernel developer would author it.
- A single layer-shape-loaded pipeline chaining local, multi-stage, cross-device, dispatch, gather,
  coordination, and terminal output.
- A user-style runtime flow that loads deterministic arbitrary weights, streams requests through
  `feed`/`gather`, and compares against a CPU oracle.
- Persona-boundary discipline for the runtime-user flow: scheduler owner may launch `HostScheduler`, model
  operator stays on `TapidRuntime`, and trace/coordination-event readbacks remain harness-only.
- A performance guard showing correct outputs are not produced by host serialization or per-request model
  reloads.
- A consolidated coverage report that says which Phase-5a capabilities are actually tested by which gate.

## Task Checklist

### A. Documentation

- [x] Create `DESIGN_step6p5_thorough_tests.md`.
- [x] Create `IMPLEMENT_step6p5_thorough_tests.md`.
- [x] Create `PROGRESS_step6p5_thorough_tests.md`.
- [x] Reconcile review gaps A-H in DESIGN/IMPLEMENT: persona boundary, weight-loader exemption, runtime
      negative-case semantics, lint reuse, PINNED seam, DirectWriteIntent seam, and harness-only diagnostics.
- [x] Reconcile `PROGRESS_step6_sdk_n_apis.md` — refreshed 2026-07-08 to treat the Step-6 facade,
      layer-shape SDK, drop-in SDK tests, runtime API smoke, and `sdk-test` as source-landed while leaving
      the thorough GPU workflow exercise to Step 6.5.
- [x] Update parent `doc/architecture/phase5_engine/PROGRESS.md` — refreshed 2026-07-08 (Steps 1-6 marked
      landed, Step 6.5 row added, "no step is coded yet" removed, Next action rewritten to point at Step 6.5).

### B. Developer SDK directory

- [ ] Create `tests/phase5a_step6p5_kernels/README.md`.
- [ ] Create SDK-only WorkerOP TU for exact affine, weighted transform, route, tag, and combine bodies.
- [ ] Create SDK-only SOP TU for straight, multi-stage, PINNED multi-firing, dispatch, regroup, weighted,
      combine, and terminal SOPs.
- [ ] Create SDK-only coordination TU for one persistent DirectWriteIntent-capable protocol and one one-shot
      protocol/host signal.
- [ ] Create SDK-only layer-shape TU that emits the full test pipeline fragment.
- [ ] Extend `tests/sdk_boundary_lint.sh` to accept `--extra-dropin-dir <dir>` (additive; not a TAPID core
      edit) so the Step-6.5 directory inherits the same `PRIVATE_CORE` reject surface.
- [ ] Add `tests/phase5a_step6p5_source_contracts.sh`.
- [ ] Add Makefile source-contract target.

### C. Runtime-user harness

- [ ] Create `tests/phase5a_step6p5_harness.cuh`.
- [ ] Add deterministic arbitrary weight bundle and CPU oracle.
- [ ] Record the 5a test-path exemption for deterministic weights because the production checkpoint loader is
      Phase 5.2.
- [ ] Add ragged stream generator and fixed-seed shuffled admission.
- [ ] Add output comparator for payload plus `TokenId` witnesses.
- [ ] Add harness-only trace/path checks for boundary and coordination events.
- [ ] Add performance counter and threshold recording.

### D. Integrated GPU binary

- [ ] Create `tests/phase5a_step6p5_full_procedure_test.cu`.
- [ ] Add Makefile target `phase5a-step6p5-test`.
- [ ] T0 source/build contracts pass.
- [ ] T1 developer registration visibility passes.
- [ ] T2 runtime `load_model` passes with layer-shape-derived chain.
- [ ] T3 local model inference passes against CPU oracle.
- [ ] T4 cross-device model inference passes against CPU oracle and harness trace path.
- [ ] T5 coordination plus inference passes.
- [ ] T6 streaming and performance guard passes.

### E. Official TAPID docs/tutorial backlog

- [x] Record that official TAPID documentation/tutorial consolidation is a post-Step-6.5 TODO, not a
      current deliverable.
- [ ] During Step 6.5, capture firsthand developer workflow notes for WorkerOP, SOP, coordination, and
      layer-shape authoring.
- [ ] During Step 6.5, capture firsthand user workflow notes for model/runtime loading, feed/gather, service
      operation, and troubleshooting.
- [ ] After Step 6.5, create the official `docs/tapid/` tutorial/reference set from verified workflows.
- [ ] After Step 6.5, link root `README.md` to the official TAPID docs.

### F. Existing regression bundle

- [ ] `bash tests/phase5a_step3_source_contracts.sh`.
- [ ] `bash tests/phase5a_step4_source_contracts.sh`.
- [ ] `bash tests/phase5a_step4p5_source_contracts.sh`.
- [ ] `bash tests/phase5a_step5_source_contracts.sh`.
- [ ] `bash tests/sdk_boundary_lint.sh`.
- [ ] `make sdk-test ARCH=sm_89`.
- [ ] `timeout 120s ./build/runtime_api_test 0 1 2`.
- [ ] `timeout 300s ./build/wheel_e2e_test 0 1 2`.
- [ ] `timeout 300s ./build/movement_e2e_test 0 1 2`.
- [ ] `timeout 300s ./build/coord_registry_test 0 1 2 --all`.

## Coverage Matrix

| Area | Existing gate | Step 6.5 target | Status |
|---|---|---|---|
| SOP registration | `sop_test`, `sdk_dropin_sop_test` | dedicated SDK directory + full pipeline chain | Planned |
| WorkerOP registration | `workerop_test`, `sdk_dropin_workerop_test` | exact + weighted + movement WorkerOPs in one model | Planned |
| Multi-stage SOP | `sop_test`, `wheel_e2e_test` | layer-shape-loaded model fragment | Planned |
| Cross-device movement | `movement_e2e_test` | user `load_model`/`feed`/`gather` flow | Planned |
| Dispatch/gather | `wheel_e2e_test`, `movement_e2e_test` | CPU-oracled model flow with arbitrary weights | Planned |
| Coordination SDK | `coord_registry_test`, `sdk_dropin_coord_test` | linked beside inference and controlled through runtime facade | Planned |
| Layer-shape loading | `sdk_dropin_layer_shape_test`, `runtime_api_test` | rich multi-SOP chain, not minimal repeated `TestA` | Planned |
| Runtime facade | `runtime_api_test` | continuous stream + weights + perf guard | Planned |
| PINNED held-source lease | `sop_test` | `SOP_PINNED_MULTI_FIRING` in Step 6.5 pipeline, or explicit deferral with cited coverage | Planned |
| DirectWriteIntent transport | `coord_registry_test` | persistent coordination protocol proposes `DirectWriteIntent` beside inference | Planned |
| Performance | ad hoc timing in prior gates | recorded throughput/latency envelope | Planned |

## Verification Record

No Step-6.5 commands have been run yet. This doc pass is source inspection and planning only.

When implementation starts, record exact outputs here in this format:

```text
Date:
Commit:
Node:
GPU ids:
Command:
Result:
Notes:
```

## Decisions Log

- 2026-07-08: Step 6.5 is test-only and follows Step 6. It does not add new TAPID runtime semantics.
- 2026-07-08: Step 6.5 uses two personas: kernel developer and runtime user.
- 2026-07-08: Developer-authored kernels/protocols/templates live in
  `tests/phase5a_step6p5_kernels/`.
- 2026-07-08: User runtime flow must go through `TapidRuntime::load_model`, `feed`, and `gather`, not
  direct `PipelineBuilder` / `set_program`.
- 2026-07-08: Arbitrary deterministic test weights are sufficient for Phase 5a. A production checkpoint
  parser remains outside this Step-6.5 test scope unless already available when implementation begins.
- 2026-07-08: Official TAPID documentation/tutorial consolidation is a post-Step-6.5 TODO. Step 6.5 should
  collect verified examples, failure cases, commands, and ergonomic lessons so that later docs teach the
  intended complete TAPID workflow after Step 6.5 lands.
- 2026-07-08: Review gap reconciliation chose the no-new-core-API path. User-facing Step 6.5 assertions stay
  on `TapidRuntime` payload/identity/control surfaces; trace and coordination-event assertions are
  harness-only diagnostics through existing `HostScheduler` test hooks.
- 2026-07-08: Deterministic weight installation is a scheduler-owner harness exemption because
  `ModelManifest::checkpoint` / `tensor_map` and production checkpoint loading remain Phase 5.2.
- 2026-07-08: Missing SOP/WorkerOP availability negative tests expect runtime errors, not load-time errors,
  preserving the Step-2/3 Gate-D contract.
- 2026-07-08: Step 6.5 extends `tests/sdk_boundary_lint.sh` additively to accept `--extra-dropin-dir <dir>`
  rather than restating the `PRIVATE_CORE` regex in a new script. This is a gate-script edit, not a TAPID
  core edit.
- 2026-07-08: Model-operator persona surface explicitly includes `update_config` (runtime config such as
  `SchedMode`), not just `load_model`/`feed`/`gather`/`dump_config`/coordination control. It is an existing
  public facade method.
