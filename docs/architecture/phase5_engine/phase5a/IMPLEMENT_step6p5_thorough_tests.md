# Phase 5a · Step 6.5 — Thorough SDK + Runtime Test Procedure implementation notes

**Design:** [DESIGN_step6p5_thorough_tests.md](DESIGN_step6p5_thorough_tests.md).
**Progress:** [PROGRESS_step6p5_thorough_tests.md](PROGRESS_step6p5_thorough_tests.md).

This document is the mutable implementation plan. It starts from current source facts, then defines the
new test files, build targets, run order, and coverage analysis needed to close Step 6.5.

## 0. Current Checkout Inventory

### Already present and reusable

The current checkout already has a large part of the surface Step 6.5 needs:

- Step 4.5 E2E foundations:
  - `tests/tapid_e2e_harness.cuh`;
  - `tests/wheel_e2e_sops.cu`;
  - `tests/wheel_e2e_test.cu`;
  - `tests/movement_e2e_test.cu`;
  - `tests/phase5a_step4p5_source_contracts.sh`;
  - Makefile targets `wheel-e2e-test`, `movement-e2e-test`, and
    `test-phase5a-step4p5-source-contracts`.
- Step 5 coordination foundations:
  - `include/tapid/coordination.cuh`;
  - `tests/coord_registry_test.cu`;
  - `tests/coord_registry_runner.cu`;
  - `tests/phase5a_step5_source_contracts.sh`;
  - Makefile target `coord-registry-test`.
- Step 6 SDK/API foundations:
  - `include/tapid/sop.cuh`;
  - `include/tapid/worker_op.cuh`;
  - `include/tapid/layer_shape.cuh`;
  - `include/tapid/runtime_api.cuh`;
  - `src/tapid/tapid_layer_shape.cu`;
  - `src/tapid/tapid_runtime.cu`;
  - drop-in tests `tests/sdk_dropin_*_test.cu`;
  - `tests/runtime_api_test.cu`;
  - `tests/sdk_boundary_lint.sh`;
  - Makefile target `sdk-test`.
- Current runtime facade symbols:
  - `tapid::TapidRuntime`;
  - `load_model`;
  - `feed`;
  - `gather`;
  - `dump_config`;
  - `update_config`;
  - coordination control wrappers.

### Current gap Step 6.5 closes

The existing tests are strong but still split by surface:

| Existing gate | What it proves | What it does not yet prove |
|---|---|---|
| `wheel_e2e_test` | JobHandling + Computation local E2E, ragged corpus, stage order, TokenId witness | Full runtime-user facade, model-like layer-shape loading, arbitrary weights |
| `movement_e2e_test` | cross-device boundary, dispatch/regroup/combine, ReadyEmit, Mode L/P | Same path behind `load_model`/`feed`/`gather` |
| `coord_registry_test` | coordination registry, lifecycle, host signal, ExpertShare path | Coordination leaves linked with a model-like runtime pipeline |
| `sdk_dropin_*_test` | public-header-only registration smoke | Chained developer leaves running together |
| `runtime_api_test` | facade smoke with layer-shape and repeated `TestA` chain | Rich multi-SOP/movement/coordination pipeline and deterministic weights |

Step 6.5 should reuse those gates, then add one larger integrated binary instead of duplicating every
subtest.

### Landed first-slice status (2026-07-09)

The current implementation is a local-flavor first slice, not the final Step-6.5 closure. It landed the
developer SDK directory, the integrated `phase5a_step6p5_full_procedure_test` binary, the Makefile/source
targets, and the `TapidRuntime` operator path for `load_model` / `feed` / `gather` / coordination control.
Source contracts, Docker CUDA 12.3 full-binary compilation, the remote L20X-4 CUDA 13.0 build, and the
L20X-4 3-GPU run pass. The GPU run reports 30 passed, 0 failed for the local-flavor slice.

This slice intentionally records these gaps instead of weakening DESIGN:

- `WeightedProject` / `WeightSource::DenseWeight` is deferred to Phase 5.2 with checkpoint/tensor loading.
- `SOP_PINNED_MULTI_FIRING` is deferred with existing Step-3 `sop_test` coverage cited.
- Cross-device Step-6.5 T4 remains a follow-up flavor; the landed flavor uses route mask `1<<0`, one
  contributing device, and `UNARY_ROW` local combine while existing `movement_e2e_test` remains the current
  cross-device evidence.
- The one-shot host-signal DMA path is not driven by this slice; the registered Immediate handler is probed
  through `HostScheduler::TriggerHostSignalProbe`, while `coord_registry_test` remains the DMA-path evidence.

## 1. Files

### New files

| File | Responsibility |
|---|---|
| `tests/phase5a_step6p5_kernels/README.md` | Short developer-facing map: what each SDK-only TU provides and which public headers are legal. |
| `tests/phase5a_step6p5_kernels/step6p5_workerops.cu` | SDK-only WorkerOPs: landed local-flavor `AffineExact`, `RouteBySeq`, `DeviceWeightedTag`, `CombineBySeq`, and `TerminalPass`; `WeightedProject` is deferred to Phase 5.2. |
| `tests/phase5a_step6p5_kernels/step6p5_sops.cu` | SDK-only SOP descriptors: straight affine, multi-stage affine, route/dispatch, regroup, weighted device work, combine, terminal. |
| `tests/phase5a_step6p5_kernels/step6p5_coord.cu` | SDK-only coordination leaves: one persistent protocol and one one-shot protocol, plus optional host signal. |
| `tests/phase5a_step6p5_kernels/step6p5_layer_shape.cu` | SDK-only layer-shape template that emits the full test pipeline fragment. |
| `tests/phase5a_step6p5_harness.cuh` | Host harness for deterministic weights, CPU oracle, stream driver, performance counters, and artifact dump. |
| `tests/phase5a_step6p5_full_procedure_test.cu` | GPU E2E binary: developer suite + runtime-user suite. |
| `tests/phase5a_step6p5_source_contracts.sh` | Boundary lint for the dedicated developer directory and Makefile targets. |

### Existing files to modify

| File | Change |
|---|---|
| `Makefile` | Add `phase5a-step6p5-test` and `test-phase5a-step6p5-source-contracts`; link the new developer TUs into the integrated binary. |
| `docs/architecture/phase5_engine/phase5a/PROGRESS_step6p5_thorough_tests.md` | Record implementation and verification output. |

No daemon source file should be modified for a new Step-6.5 kernel/protocol. If a core bug appears, fix it
in the relevant core file and record the failure class first. If implementation appears to require a new
runtime facade method or observation hook, open a GitHub issue first, link it from PROGRESS, and decide
whether the work is 5a or 5.2 before editing core.

## 2. Developer SDK Suite

### D1. Dedicated directory and lint

`tests/phase5a_step6p5_source_contracts.sh` should extend the existing Step-6 lint rather than restating a
weaker regex. The current `tests/sdk_boundary_lint.sh` hardcodes its `DROPIN_TUS` array and `PRIVATE_CORE`
regex (lines 33-44) with no flag parsing, so Step 6.5 extends it additively to accept
`--extra-dropin-dir <dir>`: the flag appends `<dir>/*.cu` and `<dir>/*.cuh` to the reject-scanned set and
applies the same `PRIVATE_CORE` reject plus the `tapid/runtime_api.cuh|tapid/pipeline.cuh` reject to those
files. This is a small additive change to the Step-6 gate script, not a TAPID core edit. The current Step-6
reject surface includes private scheduler/coordination/device-agent headers, registry-storage internals,
`tapid/runtime_api.cuh`, `tapid/pipeline.cuh`, IPC/result-store/control headers, `auxiliary.cuh`, and
`kernels/`.

Conceptual checks:

```bash
sdk_dir=tests/phase5a_step6p5_kernels
rg -q 'REGISTER_WORKER_OP' "$sdk_dir"
rg -q 'REGISTER_SOP' "$sdk_dir"
rg -q 'REGISTER_LAYER_SHAPE' "$sdk_dir"
rg -q 'REGISTER_COORD_' "$sdk_dir"
bash tests/sdk_boundary_lint.sh --extra-dropin-dir "$sdk_dir"
```

Layer-shape templates may produce `Step[]` fragments through the public layer-shape API; freehand
`PipelineBuilder` remains a runtime mechanism, not developer SDK authoring.

### D2. WorkerOP set

Use exact arithmetic where possible:

- `AffineExact`: `out = 3 * in + stage_tag`. Catches skipped, duplicated, or reordered stages.
- `WeightedProject`: small matrix/vector transform with deterministic test weights. Use bounded integer
  values so the CPU oracle is exact or near-exact. **Current status:** deferred to Phase 5.2 because
  `WeightSource::DenseWeight` binding and production checkpoint/tensor loading are not yet part of the 5a
  source-landed slice.
- `RouteBySeq`: emits route sidecars by `(seq_id % n_devices)` and/or an explicit manifest route table.
- `DeviceWeightedTag`: applies per-device weight and tag so misrouting changes the payload.
- `CombineBySeq`: combines k copies by sequence and restores terminal row order.

### D3. SOP set

Provide at least:

1. `SOP_STRAIGHT_AFFINE`: one stage, `SingleSink`.
2. `SOP_MULTI_STAGE_AFFINE`: two stages, one `RowStripe`, one `FullBarrier`.
3. `SOP_PINNED_MULTI_FIRING`: holds one source block across two firings (`n_pinned > 0`) to re-exercise
   the Step-3/5a PINNED held-source lease seam through the Step-6.5 pipeline. If this proves too invasive
   during implementation, mark it explicitly deferred in PROGRESS and cite the existing Step-3 `sop_test`
   coverage instead of silently omitting it.
4. `SOP_ROUTE_DISPATCH`: route rows to devices using `BulkByDevice` style demand.
5. `SOP_DEVICE_WEIGHTED`: per-device computation after landing.
6. `SOP_COMBINE_SEQ`: gather by sequence using a combine/emit rule compatible with the landed
   `ReadyEmit` substrate.
7. `SOP_TERMINAL`: final terminal output.

The layer-shape template chains these SOPs into one program. The landed first slice is local-only. The
cross-device flavor remains a follow-up, and when it lands it must be emitted by `load_model`, not by direct
`set_program`.

### D4. Coordination set

Implement one tiny persistent protocol and one one-shot protocol:

- Persistent: a synthetic "scale profile" or "expert share" style condition that can be enabled,
  retuned, disabled, and observed in `dump_config`. Its `GrantOP.propose_transport` must return a
  `DirectWriteIntent` in at least one test mode so Step 6.5 re-exercises the Step-5 direct-transport seam
  (`FencedPeerStore`) beside inference.
- One-shot: a test event that emits a host signal and self-reclaims.

Step 6.5 does not need model-quality coordination. It needs proof that new coordination vocabulary can live
beside a model pipeline and be controlled by the runtime facade. Event-level lifecycle assertions are
harness-only and may use existing `HostScheduler` test hooks; the model-operator facade only proves
enable/disable/update acknowledgements and `dump_config` generation/state changes.

### D5. Layer-shape template

The template emits a model-like fragment:

```
input -> affine -> multi_stage_affine -> route_dispatch -> device_weighted -> combine_seq -> terminal
```

Rules:

- The template returns per-fragment demand only.
- `load_model` owns whole-program validation and suffix-max budget.
- A manifest can repeat the fragment for several layers.
- A quiesced subtest may load a second shape to prove model reload does not leak program state.

## 3. Runtime-User Suite

### U1. Deterministic arbitrary weights

The harness creates a small weight bundle:

```cpp
struct Step6p5Weights {
    std::vector<float> affine_bias;
    std::vector<float> project_matrix;
    std::vector<float> per_device_scale;
    uint32_t rows;
    uint32_t cols;
};
```

The values must be arbitrary but deterministic:

```cpp
weight(i, j) = ((13 * i + 7 * j + seed) % 31 - 15) / 16.0f;
```

The current production `ModelManifest::checkpoint` / `tensor_map` fields are 5a-unused and the production
weight loader belongs to Phase 5.2. Therefore Step 6.5 uses an explicit persona-boundary exemption: the
scheduler-owner harness may place weights through existing internal test plumbing, but the model operator
still uses only `TapidRuntime` for `load_model`, coordination control, `dump_config`, `feed`, and `gather`.
PROGRESS must record this exemption. The behavior being tested is "runtime operates with non-constant
loaded weights," not "checkpoint parser exists."

### U2. Input stream

Use a ragged stream:

- singleton sequence;
- `tile - 1`;
- `tile`;
- `tile + 1`;
- multi-tile sequence;
- fixed-seed shuffled admission;
- at least two batches in flight before the first gather when budget allows.

Each `feed` returns a request handle. Each `gather` fetches payload and `TokenId` sidecars.

### U2.5 Runtime bootstrap boundary

The integrated test owns scheduler bootstrap explicitly:

```cpp
HostScheduler scheduler;                 // scheduler-owner sub-persona
scheduler.Initialize(gpu_ids);
scheduler.LaunchAll();
tapid::TapidRuntime rt(scheduler);        // model-operator facade starts here
```

The scheduler owner may include `host_scheduler.cuh`. The model operator portion of the test must not call
`HostScheduler` methods directly except through explicitly labeled harness-only diagnostics. This reflects
the current `TapidRuntime(HostScheduler&)` API without pretending the facade can launch TAPID by itself.

### U3. CPU oracle

The oracle takes the manifest, placement, routing rule, weights, and input rows, then simulates:

1. affine stage;
2. multi-stage affine;
3. route by sequence/device rule;
4. device weighted stage;
5. combine by sequence;
6. terminal order restoration.

It compares:

- payload exactness for integer-coded stages;
- tolerance-bounded values for weighted floating stages;
- `TokenId.seq_id` and row counts;
- output cardinality per request;
- no duplicate/missing rows.

Trace/path checks are not model-operator assertions. They belong to the harness diagnostics section and use
the same existing `HostScheduler::ReadAgentTrace` path as Step 4.5.

### U4. Performance guard

Record:

- commit hash;
- GPU ids;
- `cudaDeviceProp.name`;
- P2P matrix summary;
- number of requests;
- rows/tokens per request;
- total wall time;
- p50/p95 gather latency if easy;
- rows/sec or tokens/sec.

Reject:

- per-request `load_model`;
- per-request registry upload;
- single-request-only stream if multiple in-flight requests are expected;
- wall time above a generous fixed threshold for the tiny model;
- output correct only after serializing all feed/gather pairs in a way the test did not ask for.

The first landed threshold should be loose and evidence-based. Record the initial L20X-4 envelope in
PROGRESS after real execution.

## 4. Integrated Test Cases

### T0. Source and build contracts

Commands:

```bash
bash tests/phase5a_step6p5_source_contracts.sh
make phase5a-step6p5-test ARCH=sm_89
```

Expected:

- source contract reports all passes;
- binary links all developer SDK TUs;
- no private headers in developer directory;
- no daemon source touched by adding new kernels.

### T1. Developer registration visibility

Inside `phase5a_step6p5_full_procedure_test`:

- `dump_config` or `RegistryList` sees the new SOPs, WorkerOPs, coordination protocol, host signal, and
  layer-shape template by name/id.
- Missing SOP/WorkerOP availability is not expected to fail `load_model` if the node kind is vocabulary-valid:
  the Step-2/3 validator deliberately allows some SOP-absent programs and runtime `SopFor` remains the
  availability authority. The negative subcase should therefore expect explicit runtime failure such as
  `D_SOP_NOT_AVAILABLE`, not load-time failure. Do not tighten `load_model` availability checks in Step 6.5
  without a GitHub issue because that would break the existing Gate-D contract.

### T2. Runtime load

Call `TapidRuntime::load_model(manifest)`.

Assert:

- model handle valid;
- no public `set_program` call in test source;
- program installs with the layer-shape-derived chain;
- `dump_config` shows registered vocabulary and runtime config snapshot.

### T3. Local model inference

Use a local-only route flavor.

Assert:

- continuous feed/gather works;
- payload matches CPU oracle;
- terminal `TokenId` sidecars match request identity;
- budgets restore after drain.

### T4. Cross-device model inference

Use cross-device route flavor.

Current status: deferred from the landed local-flavor first slice. The follow-up should switch the
Step-6.5 route mask to all devices, require multi-contributor combine / route-back behavior, and keep the
operator path on `load_model` / `feed` / `gather`. Until then, `movement_e2e_test` remains the current
cross-device boundary evidence.

Assert:

- model-operator assertions: `feed`/`gather` completes and payload + `TokenId` match the CPU oracle;
- harness-only diagnostics: boundary leave/arrive path is trace-visible through existing
  `HostScheduler` test hooks;
- dispatch and gather cross at least one device boundary;
- output matches CPU oracle with per-device tags/weights;
- P2P branch or staged-DMA branch is recorded.

### T5. Coordination plus inference

Enable the persistent protocol, run inference, retune or disable it, then run inference again. Optionally
exercise `update_config` (e.g. `SchedMode`) mid-stream to confirm the runtime-config facade path works
beside coordination control.

Assert:

- control commands ack successfully;
- `dump_config` generation changes as expected;
- `update_config` ack succeeds and the runtime-config snapshot in `dump_config` reflects it (if exercised);
- inference still completes and remains correct;
- harness-only diagnostics show request/grant and one-shot host-signal lifecycle completion without daemon
  edits.

### T6. Stream and performance guard

Submit a small continuous stream.

Assert:

- at least two requests can be outstanding when budget allows;
- no timeout;
- throughput/latency envelope recorded;
- no per-request model reload appears in facade counters or harness trace/log counters.

## 5. Run Order

Fast local/source gates first:

```bash
bash tests/phase5a_step3_source_contracts.sh
bash tests/phase5a_step4_source_contracts.sh
bash tests/phase5a_step4p5_source_contracts.sh
bash tests/phase5a_step5_source_contracts.sh
bash tests/sdk_boundary_lint.sh
bash tests/phase5a_step6p5_source_contracts.sh
```

Build and existing regression gates:

```bash
make sdk-test ARCH=sm_89
make wheel-e2e-test ARCH=sm_89
make movement-e2e-test ARCH=sm_89
make coord-registry-test ARCH=sm_89
make phase5a-step6p5-test ARCH=sm_89
```

GPU run order on L20X-4:

```bash
./build/sdk_dropin_layer_shape_test
./build/sdk_dropin_workerop_test
./build/sdk_dropin_sop_test
./build/sdk_dropin_coord_test
timeout 120s ./build/runtime_api_test 0 1 2
timeout 300s ./build/wheel_e2e_test 0 1 2
timeout 300s ./build/movement_e2e_test 0 1 2
timeout 300s ./build/coord_registry_test 0 1 2 --all
timeout 300s ./build/phase5a_step6p5_full_procedure_test 0 1 2 --all
```

If local macOS lacks CUDA/nvcc, run the GPU commands in the verified remote workspace and record that path
in PROGRESS.

## 6. Failure Reporting

Every failed Step-6.5 case should print one of:

- `SDK_BOUNDARY_FAIL`
- `RUNTIME_FACADE_FAIL`
- `TAPID_CORE_FAIL`
- `KERNEL_ORACLE_FAIL`
- `PERF_GUARD_FAIL`

The artifact bundle should include:

- manifest summary;
- registered vocabulary summary;
- weight seed and dimensions;
- input batch plan;
- CPU expected output;
- actual payload;
- terminal `TokenId` sidecars;
- trace slice for boundary/coordination events when harness-only diagnostics are enabled;
- performance counters.

## 7. Documentation Updates During Implementation

Update [PROGRESS_step6p5_thorough_tests.md](PROGRESS_step6p5_thorough_tests.md) after each landed slice:

- mark only verified gates complete;
- paste exact command and result;
- state whether verification is local source-only or real GPU;
- keep existing Step 4.5/5/6 coverage separate from Step 6.5 additions;
- list beyond-Phase-5a residue explicitly instead of implying it is covered.

## 8. Official TAPID Docs/Tutorial Backlog

Do not write the final official tutorial set before Step 6.5 has been implemented and run. The point of
Step 6.5 is to generate firsthand evidence about the real developer and user workflows. During Step 6.5
implementation, capture the material that the later tutorial consolidation needs:

| Artifact to capture | Why it matters for the future docs |
|---|---|
| Minimal SDK-only WorkerOP example | First developer tutorial section: write a compute OP correctly. |
| Minimal SDK-only SOP example | Show how Job Handling consumes a developer-authored issuing policy. |
| Movement/dispatch example | Explain where `TileCtx.emit_row`, routes, sidecars, and placement meet. |
| Coordination example | Explain what policy leaves own vs what runtime state machines own. |
| Layer-shape example | Show how developer-authored vocabulary becomes a loadable model fragment. |
| Runtime-user script/test | Show `load_model`, `feed`, `gather`, `dump_config`, and service operation. |
| Failure artifacts | Populate troubleshooting with real missing-SOP, missing-WorkerOP, bad manifest, timeout, and wrong-output examples. |
| Performance envelope | Give users a sanity check for "accelerator-like" progress instead of host serialization. |

After Step 6.5 passes, create a separate docs consolidation task for:

```text
docs/tapid/README.md
docs/tapid/concepts.md
docs/tapid/developer_tutorial.md
docs/tapid/user_tutorial.md
docs/tapid/troubleshooting.md
docs/tapid/reference/
```

The consolidation should use the Step-6.5 integrated test as the canonical runnable tutorial path. Any
example in the final docs should either be runnable or explicitly marked as a sketch. This is a follow-on
documentation product, not a Step-6.5 completion gate.
