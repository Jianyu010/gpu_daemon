# Expert weight pool: 3rd-party bridge, synthetic generation off the hot path

Date: 2026-08-09
Branch: `dummy_components_removal`
Status: approved, implementing

## Problem

`DeviceAgent::CreateExperts()` runs inside device-memory allocation on **every**
boot path, including `tapid start`. Per GPU it costs:

- `new float[64 * 8192 * 8192]` — **16 GiB of host RAM**
- `cudaMalloc` of the same — **16 GiB HBM**
- one **16 GiB H2D copy**

all to fill each expert matrix with the constant `float(expert_id)`. On three
cards that is 48 GiB of host RAM the daemon never needs, and the values are
synthetic. This is the last dummy component on the production path.

Real deployments get weights from an upstream owner — vLLM, a user PyTorch
script, an HF loader. That owner allocates the HBM. TAPID must accept a
*pointer* plus addressing metadata, not synthesize the contents itself.

## Substrate verification

Checked before designing; the substrate already supports late binding.

- `SOP` (`buffer_types.cuh:222`) carries `WeightSource weight_src` — an enum
  naming which pool, never an address.
- `Step` (12 B, `buffer_types.cuh:147`) carries `layer_idx`, a binding **key**
  (`WeightRef.layer_idx`), never an address.
- JobDecoder calls `ResolveExpertWeightById()` (`scheduler_daemons.cu:145`) on
  **every job**, reading `d_config.local_eml` live from global memory, and
  stamps `Job.wt[]` (`scheduler_daemons.cu:2587`). Workers only consume.
- `ExpertMapLocal` is already the bridge struct:
  `{ float* matrices; uint32 ids[64]; uint32 offsets[64] /*ELEMENTS*/; DType dtype; }`,
  published with one `cudaMemcpy` (`device_agent.cu:626`).

So rebinding the pool after launch is a single ~300-byte `cudaMemcpy` into
device global memory. No pipeline rebuild, no kernel relaunch, no quiesce of
the persistent kernels themselves.

Gaps found that this work closes:

1. The pool is **owned** — the destructor `cudaFree`s `d_matrices_`
   (`device_agent.cu:114`). Handed a PyTorch pointer, TAPID would free memory it
   does not own.
2. No host API sets the pool post-launch.
3. `ExpertMapLocal.ids[]` is zero-init, so an unbound map **matches
   `expert_id == 0`** and hands back a garbage head.

Gaps found that this work does **not** close (named, deferred):

4. `ResolveWeight(WeightRef)` — the generic/dense resolver — is a hard stub
   returning a zeroed desc (`data_substrate.cuh:386`). Only the MoE-shaped
   `ExpertMapLocal` path resolves. The dense-27B target has no weight
   resolution at all yet.
5. TCP portal. UDS + in-process only.

## Correction to the assumed idle behavior

An empty pipeline does **not** make JobIssuer inert. At
`scheduler_daemons.cu:2184`, when neither a program nor a pipeline is loaded,
the legacy path forces `pipeline_snapshot.n_stages = 1` and issues a
single-stage job using the block's own stamped `func_type`.
`ReadPipelineSnapshot` returning false is a *fallback trigger*, not a stop.

What actually keeps the daemon idle is the absence of a `B_READY` datablock.
An armed, unfed TAPID spins because no data has arrived — not because the
pipeline is empty.

## Design

### 1. Bridge API

`DeviceAgent::BindExpertPool(void* base, const uint32_t* ids,
const uint32_t* offsets_elems, uint32_t n, DType dtype, bool take_ownership)`

Writes an `ExpertMapLocal` and `cudaMemcpy`s it to `d_expMapLocal_`. Records
`owns_matrices_`; the destructor frees only when it owns. Callable before or
after `LaunchAll()`.

`HostScheduler::BindExpertPool(logical_id, ...)` and `BindExpertPoolAll(...)`
wrap it, quiescing first via the existing `BlockInputAdmission` +
`WaitAcceptedInputDrained` + `UnblockInputAdmission` helpers — the same
discipline `set_program` already uses — so no in-flight job reads a
half-swapped map.

At `DeviceMemAlloc` the map is published **unbound**: `matrices = nullptr`,
every `ids[i] = EXPERT_ID_UNBOUND (0xFFFFFFFF)`. `ResolveExpertWeightById`
then matches nothing and returns `nullptr`, which the existing JobDecoder
already treats as a stamp failure. Closes gap 3.

### 2. Synthetic pool extracted as a client-side producer

New `SyntheticExpertPool` (`include/synthetic_expert_pool.cuh`,
`src/synthetic_expert_pool.cu`): allocates its own device buffer, fills each
expert with `float(expert_id)` **using a device kernel**, and exposes
`{ base, ids, offsets, count, dtype }`. It owns and frees its own memory.

It reaches TAPID only through `BindExpertPool` — the same door vLLM will use.
The test path therefore exercises the real bridge instead of a private
backdoor.

Values are bit-identical to the old host loop
(`expert_id = logical_id * N_LOCAL_EXPERT_PER_DEVICE + i`), so every existing
oracle (`TEST_INPUT_VALUE + expert_value`) still holds. Filling on device
removes the 16 GiB host allocation and the 16 GiB H2D copy even when synthetic
mode is on, so test startup gets faster.

`DeviceAgent::CreateExperts()` and the `h_matrices_` member are deleted.

### 3. Wiring

`HostScheduler::Initialize(gpu_ids, n_devices, bool synthetic_experts = false)`
— **default off**. Env `TAPID_SYNTHETIC_EXPERTS=0|1` overrides the argument
when set, so a GPU smoke run needs no rebuild.

- `src/tapid_main.cu` (`tapid start`) — default, off. Armed with an unbound
  pool.
- `src/main.cu` (`tapid_test`) — passes `true`, keeps `StartSelfTest()`. It
  remains an honest end-to-end self-test binary and now drives the real bridge.
- 11 test call sites pass `/*synthetic_experts=*/true`.

### 4. Unbound diagnostics

One clear line at boot when the pool is unbound, and a bind-state check so an
early token produces a single message rather than per-job
`expert %u not found` spam. Warn, do not reject — the daemon stays runnable
without a model.

## Out of scope

- TCP portal (deferred by decision).
- The dense `ResolveWeight(WeightRef)` resolver (gap 4) — the real blocker for
  the dense-27B target, tracked separately.
- Any change to `StartSelfTest` semantics or to the `tapid` CLI surface.

## Test strategy

No new GPU gate. The bar is: every existing test keeps passing with unchanged
oracles, and the production entrypoint no longer synthesizes weights.

- Compilation verified in Docker across all targets and flag sets.
- The 11 harnesses opt into synthetic mode explicitly, so their expected
  values are unchanged by construction.
- GPU acceptance is the user's `./build/tapid_test 0 1 2` run plus the standard
  gate binaries.
