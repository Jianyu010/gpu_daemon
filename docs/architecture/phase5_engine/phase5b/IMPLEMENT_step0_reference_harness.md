# Phase 5b Step 0 IMPLEMENT - Preflight Contracts

Created 2026-07-10 alongside the Step 1 gap analysis. Revised after the
launch-device-pool decision froze `MAX_DEVICES` as compile-time capacity and
`active_device_count` as launch-time realized topology. Step 0 now has two
parallel prerequisites: the reference harness and core issue #63.

## 1. Reference-Harness Code Facts

Landed:

- `python/tapid/phase5b/reference_harness.py`: `REQUIRED_DUMP_NAMES` frozen
  from OVERVIEW §4, `HookSpec`, `collect_reference_dumps` (generic PyTorch
  forward-hook capture to CPU tensors, tuple/list output selection for router
  logits / top-k ids / top-k weights), `required_dump_names_for_layers`,
  `validate_dump_schema`.
- `python/tests/test_phase5b_reference_harness.py`: schema stability, hook
  capture, tuple-output capture, dtype preservation, missing-dump errors.

Open:

- No Qwen3.6 hook map: nothing binds real Transformers module names
  (e.g. `model.language_model.layers.N.*`) to the frozen dump names.
- No real golden vectors captured; no artifact persistence; no tolerance
  records.

## 2. Reference-Harness Scope Clarification (2026-07-10)

The Phase 5b engine is tokenizer-free. The reference harness therefore:

- feeds **token IDs directly** (`input_ids` tensors authored in the fixture,
  no tokenizer dependency) into the HF model forward;
- captures `embed_out` so TAPID's embedding endpoint (Step 2) and any
  post-embedding test entry (Step 3) both have a golden anchor;
- captures `head_logits` so the output endpoint is verifiable without any
  detokenization.

This makes Step 0 the correctness contract for both endpoint policies in
IMPLEMENT_step1 §6: whichever feed variant TAPID exposes, the comparison
anchors already exist.

## 3. Reference-Harness Work Items

| ID | Item | Detail |
| --- | --- | --- |
| S0.1 | Qwen3.6 hook-map builder | `build_qwen36_hook_specs(model, n_layers)` mapping real Transformers module names to `REQUIRED_DUMP_NAMES`. Must introspect the loaded model's module tree (names differ across Transformers versions) and fail loudly on unmatched names rather than guessing. Router top-k ids/weights may need output-index or auxiliary-hook handling depending on the Qwen3.6 MoE block implementation. |
| S0.2 | Golden capture run | Small prompt set of authored token-ID batches; capture `embed_out`, all `layer.N.*`, `final_norm_out`, `head_logits` with fp32 accumulation where the framework uses it. Runs on the dev node (model too large for laptop) or against a truncated-layer variant for CI-sized artifacts. |
| S0.3 | Artifact persistence | `save_reference_dumps(dir)` / `load_reference_dumps(dir)`: one file per dump (`.pt` or `.npy`) plus `metadata.json` (model id/revision, dtype policy, input token ids, layer count, capture date, Transformers version). Steps 3-9 consume these without rerunning PyTorch. |
| S0.4 | Tolerance records | Per-layer and cumulative N-layer tolerance defaults stored beside artifacts in `metadata.json` (bf16 kernel vs fp32 reference). Every later step cites these instead of inventing ad-hoc atol/rtol. |
| S0.5 | Truncated-model fixture | A 2-4 layer randomly-initialized Qwen3.6-config model for host-side tests, so schema/hook-map tests never require the 35B checkpoint. |

## 4. Reference-Harness Tests

- Hook-map builder over the truncated fixture: every `REQUIRED_DUMP_NAMES`
  entry binds to exactly one module; unmatched name raises.
- Round-trip persistence: save + load + `validate_dump_schema` passes;
  metadata fields present.
- Tolerance metadata: defaults present, cumulative >= per-layer.
- Full-capture smoke stays a dev-node script (not CI): asserts all dump names
  captured for the configured layer count.

## 5. Device-Pool ABI Decision (issue #63)

Current code uses `include/config.cuh::N_DEVICES = 3` as both array capacity
and realized device count. Physical GPU ids are launch arguments already, but
`src/tapid_main.cu::CmdStart` requires exactly `N_DEVICES` ids. The constant
also appears in host ownership arrays, `DeviceConfig` peer tables, reception
tables, WorkerOP output tables, shared arrays, and host/device loops.

Frozen replacement:

```text
compile time: MAX_DEVICES          fixed ABI/storage capacity
launch time:  active_device_count  1..MAX_DEVICES
logical ids:  [0, active_device_count)
inactive:     [active_device_count, MAX_DEVICES), zero/null and unusable
```

The active pool is immutable for the service lifetime. Model load/reload may
resolve DP/EP or AFD roles only over this pool.

## 6. Exact Core Coding Plan for #63

| ID | Files / symbols | Required coding |
| --- | --- | --- |
| D0.1 | `include/config.cuh` | Rename `N_DEVICES` to `MAX_DEVICES`. Rename derived capacity constants rather than treating them as runtime counts: for example `MAX_RECV_SLABS = MAX_DEVICES * N_RECV_RING_DEPTH`; retain full-rebuild semantics when the cap changes. Do not silently change the current numeric cap in the rename PR. |
| D0.2 | `include/host_scheduler.cuh`, `src/host_scheduler.cu` | Change `HostScheduler::Initialize(const int*)` to accept ids plus count; store `active_device_count_`; validate `1..MAX_DEVICES`, uniqueness, CUDA range, and dense logical mapping. Host arrays may remain `[MAX_DEVICES]`, but create, command, stop, join, and destroy only the active prefix. Inactive agents and streams remain null. |
| D0.3 | `src/tapid_main.cu::CmdStart`, legacy `src/main.cu`, test launch parsers | Accept 1..`MAX_DEVICES` physical GPU ids. Their count defines the service cardinality. Update usage text and reject zero, excess, duplicate, or invalid ids explicitly. |
| D0.4 | `include/device_config.cuh::DeviceConfig`, `HostScheduler::WireUpCrossDevicePointers` | Add `active_device_count`; resize fixed peer arrays with `MAX_DEVICES`; zero-initialize the whole struct, populate only active-prefix peer ids/pointers, and leave the tail null/zero before upload. |
| D0.5 | `include/device_agent.cuh`, `src/device_agent.cu` allocation path | Pass realized active count into each active `DeviceAgent`. Derive `active_recv_slabs = active_device_count * N_RECV_RING_DEPTH` and runtime `work_pool_size = N_WORK_SLABS + active_recv_slabs`. Keep fixed pointer-table capacity at `MAX_RECV_SLABS`, but do not allocate HBM reception slabs for inactive peers. |
| D0.6 | `src/host_scheduler.cu`, `src/io_interface.cu`, runtime facade/readbacks | Convert semantic host loops and fan-out from the capacity to `active_device_count_`. Capacity-wide loops are allowed only for clearing or validation. Command broadcasts, feed routing, dump/readback, and shutdown touch active agents only. |
| D0.7 | `src/scheduler_daemons.cu`, `src/coordinate_daemons.cu`, `include/data_substrate.cuh`, `include/tapid/worker_op.cuh`, registries | Keep device/shared arrays sized by `MAX_DEVICES`, but convert device semantic loops and bounds checks to `d_config.active_device_count`. Reject routes, refs, masks, and output targets outside the active prefix even when they are below `MAX_DEVICES`. |
| D0.8 | `include/buffer_types.cuh` device-indexed tables | Replace layout extents with `MAX_DEVICES`. Keep inactive tail cells inert. Split any field that currently assumes capacity equals runtime population; do not infer deployed experts from `MAX_DEVICES`. |
| D0.9 | `include/tapid/runtime_api.cuh::TapidConfigDump`, `src/tapid/tapid_runtime.cu::dump_config` | Report `max_devices`, `active_device_count`, and active logical-to-physical mapping separately. Placement input must not override these launch facts. |
| D0.10 | tests and source contracts | Add host validation for launch args; active-count 1 and multi-GPU runtime gates under one binary; inactive-tail null/zero assertions; out-of-active-range route rejection; active-only command/shutdown checks; P2P movement over an active subset; and a source-contract check preventing semantic `MAX_DEVICES` loops. |

### 6.1 Mechanical conversion rule

Each current `N_DEVICES` use must be classified, not globally replaced:

- **capacity/layout** -> `MAX_DEVICES`;
- **realized topology loop or bound** -> host `active_device_count_` or device
  `d_config.active_device_count`;
- **active allocation size** -> a runtime-derived count;
- **model/deployment population** -> model config or resolved placement, never
  either device-capacity constant.

### 6.2 Failure atomicity

Launch validation happens before any `DeviceAgent` is created. If a later
active-device initialization fails, tear down only the successfully created
active prefix and do not start daemons or IPC. No partially initialized pool is
published.

## 7. Device-Pool Tests

- compile once with a fixed `MAX_DEVICES`, then launch with one device and with
  a smaller multi-device subset;
- assert `dump_config.max_devices` stays fixed while
  `dump_config.active_device_count` matches launch;
- assert inactive host slots and uploaded peer-table tails remain null/zero;
- assert no peer-access call, receive-ring allocation, command broadcast, or
  shutdown join targets an inactive slot;
- assert routing to `device_id >= active_device_count` fails explicitly;
- retain existing multi-device program, movement, coordination, feed/gather,
  and shutdown gates over the active prefix.

## 8. Interface With Later Steps

- Step 1 (B3): the first loaded `embed_tokens`/`lm_head` tensors are compared
  byte/value-wise against the checkpoint via the harness metadata.
- Steps 3-5: per-layer `mixer_out` / `router_*` / `expert_out` /
  `recombine_out` comparisons at the recorded tolerances. Per-row recombine
  comparison additionally requires issue #30 (emit_row WriteLocal) on the
  TAPID side — golden data is ready before the core lands.
- Step 9: cumulative tolerance over the N-layer loop + `head_logits`.
- Steps 1-2: placement and pipeline binding consume the immutable launch-time
  device pool; user manifests may express policy and overrides but may not
  select or activate devices.
