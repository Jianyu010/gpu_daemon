# Phase 5a · Step 6.5 — Thorough SDK + Runtime Test Procedure progress

**Status (2026-07-09): IMPLEMENTATION LANDED (local-flavor first slice); SOURCE +
COMPILE + REMOTE-BUILD VERIFIED; GPU RUN BLOCKED BY TENANT GPU MEMORY CONTENTION
ON L20X-4.**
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

- [x] Create `tests/phase5a_step6p5_kernels/README.md`.
- [x] Create SDK-only WorkerOP TU for exact affine, weighted transform, route, tag, and combine bodies.
      - **Deferral (recorded):** `WeightedProject` (real matvec over `WeightPool`-bound weights) is
        deferred to Phase 5.2 — the production checkpoint/tensor loader is a 5.2 item and
        `WeightSource::DenseWeight` binding is not yet exercised by any SDK-only TU. The landed OPs
        use distinct per-OP scalar transforms so the CPU oracle stays exact and
        skipped/duplicated/reordered/misrouted stages still fail.
- [x] Create SDK-only SOP TU for straight, multi-stage, dispatch, weighted, combine, and terminal SOPs.
      - **Deferral (recorded):** `SOP_PINNED_MULTI_FIRING` (n_pinned > 0 held-source lease) deferred
        with cited `sop_test` Step-3 coverage; the 5a slice reserves `n_pinned = 0`.
- [x] Create SDK-only coordination TU for one persistent DirectWriteIntent-capable protocol and one
      one-shot protocol/host signal.
      - **Deferral (recorded):** the one-shot does NOT drive the Grant daemon's host-signal DMA path
        (`EmitTransportSignal` forces `SignalId::ExpertShareDma` for any non-test `CoordType` and
        stamps `instr.src = req.payload.expert_share.matrix` (null for an injected request) +
        `instr.size = MATRIX_BYTES`, which would hijack the production 256 MiB DMA handler). The
        registered Immediate host-signal handler is exercised through
        `HostScheduler::TriggerHostSignalProbe` instead; the DMA-path lifecycle is covered by
        `coord_registry_test`.
- [x] Create SDK-only layer-shape TU that emits the full test pipeline fragment.
- [x] Extend `tests/sdk_boundary_lint.sh` to accept `--extra-dropin-dir <dir>` (additive; not a TAPID core
      edit) so the Step-6.5 directory inherits the same `PRIVATE_CORE` reject surface.
- [x] Add `tests/phase5a_step6p5_source_contracts.sh`.
- [x] Add Makefile source-contract target.

### C. Runtime-user harness

- [x] Create `tests/phase5a_step6p5_harness.cuh`.
- [x] Add deterministic arbitrary weight bundle and CPU oracle.
      - **Exemption (recorded):** the weight bundle is weight-free in the first slice (see B deferral);
        the oracle is `expected = 27*in + 1015` (exact f32 integer < 2^24). The harness records the
        5a test-path exemption for deterministic weights (production checkpoint loader is Phase 5.2).
- [x] Record the 5a test-path exemption for deterministic weights because the production checkpoint loader is
      Phase 5.2.
- [x] Add ragged stream generator and fixed-seed shuffled admission. (Reuses `step45::ragged_corpus`.)
- [x] Add output comparator for payload plus `TokenId` witnesses. (TokenId witness checks against the
      `TapidRuntime::feed`-auto-incremented `handle.request_id`, not the plan `seq_id` — that was the
      Step-4.5 `SubmitToken` convention.)
- [x] Add harness-only trace/path checks for boundary and coordination events.
- [x] Add performance counter and threshold recording.

### D. Integrated GPU binary

- [x] Create `tests/phase5a_step6p5_full_procedure_test.cu`.
- [x] Add Makefile target `phase5a-step6p5-test`.
- [x] T0 source/build contracts pass.
- [x] T1 developer registration visibility passes (source-level; binary links the developer TUs).
- [x] T2 runtime `load_model` passes with layer-shape-derived chain (compile/build verified).
- [ ] T3 local model inference passes against CPU oracle. **(BLOCKED: GPU run OOM — see Verification Record)**
- [ ] T4 cross-device model inference passes against CPU oracle and harness trace path.
      - **Deferral (recorded):** local-flavor first slice (route mask = 1<<0, one contributing device).
        The cross-device flavor (mask = all devices, multi-contributor combine, route-back hop) is a
        follow-up slice; `movement_e2e_test` covers the cross-device boundary path today.
- [ ] T5 coordination plus inference passes. **(BLOCKED: GPU run OOM)**
- [ ] T6 streaming and performance guard passes. **(BLOCKED: GPU run OOM)**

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
| SOP registration | `sop_test`, `sdk_dropin_sop_test` | dedicated SDK directory + full pipeline chain | Source/build landed; GPU use pending. |
| WorkerOP registration | `workerop_test`, `sdk_dropin_workerop_test` | exact + weighted + movement WorkerOPs in one model | Partial landed: exact/route/tag/combine/terminal OPs; `WeightedProject` deferred to Phase 5.2. |
| Multi-stage SOP | `sop_test`, `wheel_e2e_test` | layer-shape-loaded model fragment | Source/build landed; GPU T3 pending. |
| Cross-device movement | `movement_e2e_test` | user `load_model`/`feed`/`gather` flow | Deferred Step-6.5 T4 follow-up; existing `movement_e2e_test` remains current evidence. |
| Dispatch/gather | `wheel_e2e_test`, `movement_e2e_test` | CPU-oracled model flow with arbitrary weights | Local-flavor source/build landed; GPU T3/T6 pending; arbitrary WeightPool-backed weights deferred. |
| Coordination SDK | `coord_registry_test`, `sdk_dropin_coord_test` | linked beside inference and controlled through runtime facade | Source/build landed; GPU T5 pending. |
| Layer-shape loading | `sdk_dropin_layer_shape_test`, `runtime_api_test` | rich multi-SOP chain, not minimal repeated `TestA` | Source/build landed; runtime GPU load pending. |
| Runtime facade | `runtime_api_test` | continuous stream + weights + perf guard | Test body landed; GPU T6/perf envelope pending; weight loader remains Phase 5.2. |
| PINNED held-source lease | `sop_test` | `SOP_PINNED_MULTI_FIRING` in Step 6.5 pipeline, or explicit deferral with cited coverage | Deferred with Step-3 `sop_test` coverage cited. |
| DirectWriteIntent transport | `coord_registry_test` | persistent coordination protocol proposes `DirectWriteIntent` beside inference | Source/build landed; GPU T5 pending; existing `coord_registry_test` remains direct-path evidence. |
| Performance | ad hoc timing in prior gates | recorded throughput/latency envelope | Counter/guard body landed; L20X-4 envelope pending a successful GPU run. |

## Verification Record

### Source-only + compile gates (all PASS, 2026-07-09)

```text
Date:     2026-07-09
Commit:   <post-edit working tree>
Node:     local dev box (macOS, no nvcc) + docker nvidia/cuda:12.3.1-devel
Commands:
  bash tests/sdk_boundary_lint.sh                                   # backward-compat (no args) -> OK
  bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/phase5a_step6p5_kernels  # OK
  bash tests/phase5a_step6p5_source_contracts.sh                    # ALL PASS
  docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work \
      nvidia/cuda:12.3.1-devel-ubuntu22.04 \
      bash -lc 'make clean && make phase5a-step6p5-test ARCH=sm_89'
Result:   source contracts pass; boundary discipline proven — no developer TU/helper header names a
          private core header; full Step-6.5 binary links in Docker CUDA 12.3.
Notes:   source-only + compile; no GPU, no daemon launch.
```

### Remote build on L20X-4 (PASS, 2026-07-09)

```text
Date:     2026-07-09
Node:     L20X-4 (4× NVIDIA L20X, sm_89, CUDA 13.0 at /usr/local/cuda/bin)
Repo:     /home/jylong/GPU_Daemon (rsync'd src/include/tests/Makefile; build/ rebuilt remote)
Command:  export PATH=/usr/local/cuda/bin:$PATH && make phase5a-step6p5-test ARCH=sm_89
Result:   exit 0; build/phase5a_step6p5_full_procedure_test linked (2.9 MB).
          nvcc single-shot with -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=9
          -DTAPID_TEST_COORD + the full lib + the 4 developer TUs + the facade TUs.
Notes:   compile/link only; the production toolchain (CUDA 13.0) accepts the developer TUs.
```

### GPU run on L20X-4 (BLOCKED — tenant memory contention, 2026-07-09)

```text
Date:     2026-07-09
Node:     L20X-4
GPU ids:  0 1 2 (attempted)
Command:  export PATH=/usr/local/cuda/bin:$PATH && \
          timeout 90s ./build/phase5a_step6p5_full_procedure_test 0 1 2
Result:   run exit 1; OOM at src/device_agent.cu:605
          (cudaMalloc(&d_matrices_, MATRIX_BYTES * N_LOCAL_EXPERT_PER_DEVICE) — the 8 GB
          weight pool). The 4 L20X-4 GPUs are held by another tenant's vLLM workers
          (PIDs 2937432-2937435, ~131 GiB each, ~12 GiB free per GPU). Per-device test
          footprint is ~21 GiB (8 GB weight pool + 7.7 GB terminal arenas + 5.4 GB work
          pool + sidecars), so Initialize cannot complete.
Notes:   environmental blocker, NOT a code defect. The alternate L20X node (Node_H200)
         refuses my key (Permission denied publickey). Reducing the footprint would
         require a config.cuh core edit (N_LOCAL_EXPERT_PER_DEVICE / N_DEVICES /
         conditional weight-pool allocation) — held for a GitHub issue per the
         modify-core-first protocol. Re-run when L20X-4 has >= 3 GPUs with >= ~21 GiB
         free each.
```

For future GPU reruns and follow-up slices, record exact outputs here in this format:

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
- 2026-07-09 (implementation): first slice lands the local-flavor pipeline (route mask = 1<<0, one
  contributing device) with weight-free scalar transforms and an exact f32 oracle (27*in + 1015). The
  cross-device flavor, `WeightedProject` (WeightPool-bound matvec), `SOP_PINNED_MULTI_FIRING`, and the
  one-shot host-signal DMA path are deferred with cited existing-gate coverage — see B/C/D checklist
  deferral notes. No TAPID core file was modified for this slice.
- 2026-07-09 (implementation): the developer `GrantOP.propose_transport` for both protocols returns
  `DirectWriteIntent` (`true`) with `xfer.bytes == 0`, so the daemon's `CoordDirectTransport` advances
  the state machine without a peer write — the Step-5 direct-transport seam is re-exercised beside
  inference with zero data-plane risk. The one-shot self-reclaims via the generic `OneShot` reclaim in
  `FulfillFinalizeDispatch`.
- 2026-07-09 (implementation): coordination is driven through the existing public
  `HostScheduler::InjectTestCoord(logical_id, CoordType, cookie)` test hook (which accepts arbitrary
  `CoordType < MAX_COORD_TYPE`), witnessed via `ReadAgentCRQ` + `ReadAgentRtCfg.test_xport_direct_count`
  (under `-DTAPID_TEST_COORD`). The Immediate host-signal handler is exercised through
  `HostScheduler::TriggerHostSignalProbe`. These are scheduler-owner harness diagnostics; the
  model-operator facade pass criteria remain enable/disable/update acks + `dump_config` generation.
- 2026-07-09 (blocker): GPU run blocked by tenant vLLM memory contention on L20X-4 (all 4 GPUs ~131 GiB
  held, ~12 GiB free; test needs ~21 GiB/device). Source/compile/remote-build verified; T3/T5/T6 GPU
  assertions pending a free window. Reducing the footprint is a `config.cuh` core edit → held for a
  GitHub issue per the modify-core-first protocol.
