# Phase 5b Step 1 IMPLEMENT - Weight Loading and Placement

Revised 2026-07-10 after the first Step 0/1 implementation slice exposed the
missing surface. This document now records the full gap analysis, the
frontend-versus-core split, and the coding order. The controlling scope
decision: Phase 5b builds a **minimal inference engine without a tokenizer**.
`load_model` must therefore do two jobs in one call: (a) load and place real
weights, and (b) derive and install the pipeline program — both driven by data
files, not by caller-authored C++ structures.

## 1. Current Code Facts (post first slice)

Landed (client-side adapter, merged through `1fb07d9` / PR #66):

- `include/tapid/model_format_hf_qwen.cuh` + `src/tapid/model_format_hf_qwen.cu`:
  `ModelFormat`, `ModelLoadStatus`/`ModelFormatError` typed errors,
  `QwenTextConfig` parsing (`model_type=qwen3_5_moe`, nested `text_config`,
  bf16, `layer_types[]` linear/full pattern), `QwenTensorKind` classification,
  `model.safetensors.index.json` parsing, safetensors header parsing, tensor
  coverage validation, untied `lm_head` enforcement, and
  `ValidatePlacementCapacity` over `PlacementProfile{DpAttentionEpFfn, Afd}`.
- `tests/phase5b_step1_model_format_test.cu` host gate over the above.

Still true (unchanged core):

- `src/tapid/tapid_runtime.cu::load_model` builds the program purely from
  `manifest.layer_shapes[]`; `checkpoint` and `tensor_map` are ignored. Errors
  are `fprintf(stderr)` + invalid `ModelHandle` — the adapter's typed errors
  never reach the caller through the runtime API.
- `include/buffer_types.cuh` defines `WeightRef{layer_idx, WeightRole,
  expert_id, shard_id}`, `TensorDesc`, `WeightPool{base, capacity, used}`,
  `ResourceSlot`, `ExpertLocationMap` — ABI only. Nothing allocates or fills a
  `WeightPool`; no per-device ownership table exists.
- `include/data_substrate.cuh::ResolveWeight(WeightRef)` returns a zeroed
  `TensorDesc`.
- `WeightRole` (11 values) cannot express `embed_tokens`, `lm_head`,
  shared-expert gate/up/down/gate-score, linear-attention auxiliaries, or
  q/k norms. The adapter's `QwenTensorKind` (20 values) can, but it is
  loader-local and has no bridge to `WeightRef`.
- `src/device_agent.cu` still fabricates synthetic expert matrices through the
  old test path.
- `dump_config` reports caps, vocabulary, runtime config, and coord snapshot —
  nothing about a loaded model.
- `HostScheduler::set_program` owns the quiesce boundary (drain admission,
  install on all devices, publish entry_pc, resume). Weight/descriptor install
  has no relationship to it yet.
- Issue #30: `TileCtx::emit_row` is sidecar-mark only; no payload row is ever
  written. Per-row recombine (Step 5) and dispatch reception fill (Step 3)
  are blocked on it.

## 2. Target Shape: `load_model` Driven by Data Files

```text
model deployment file (JSON)          HF checkpoint dir
  format, checkpoint path,              config.json
  pipeline sections, dims,              model.safetensors.index.json
  placement policy + overrides,          model-*.safetensors
  endpoint policy
        |                                    |
        v                                    v
  frontend: manifest-file parser  +  HF Qwen format adapter
        |
        |  ModelManifest (format tag + typed params)
        |  tensor-name map: HF name -> WeightRef
        |  placement plan: WeightRef -> owner device
        |  per-device copy lists + descriptor entries
        v
  core: TapidRuntime::load_model  (ONE quiesced install transaction)
        1. validate vocabulary: every referenced SOP / WorkerOP /
           layer-shape template is registered, else typed error
        2. assign ranges inside startup-allocated per-device WeightPools
           (load_model never grows the device pool)
        3. stream H2D payloads into unpublished physical-storage ranges
        4. upload inactive physical descriptors + logical WeightRef views
        5. derive + install program (existing layer-shape path)
        6. atomically publish catalog epoch + program entry
        7. dump_config reflects the committed model generation
```

The pipeline file and the checkpoint are both **inputs to the same call**.
Reload (Step 9 runtime switch) replays the same transaction under the same
quiesce boundary.

## 3. Pipeline / Model Deployment File Schema (frontend-owned)

One JSON document (`*.tapid_model.json`). Draft schema:

```jsonc
{
  "format": "hf_qwen36_moe",              // ModelFormat tag; unknown => UnsupportedModelFormat
  "checkpoint": "/path/to/hf/snapshot",   // dir containing config.json + index + shards
  "pipeline": {
    // Either a registered layer-shape template (preferred for Qwen)...
    "sections": [
      { "template": "qwen36_text_prefill_layer",
        "count": "from_config",           // or an integer; from_config => num_hidden_layers
        "params": { "hidden": "from_config", "moe_topk": "from_config" } },
      // ...or an explicit SOP sequence (generic escape hatch):
      { "steps": ["norm_sop", "mixer_sop", "dispatch_sop"],
        "repeat": 4,
        "dims": { "rows": 128, "hidden": 2048 } }
    ],
    "layer_pattern": "from_config"        // layer_types[] drives linear/full mixer choice
  },
  "placement": {
    "profile": "dp_attn_ep_ffn",          // or "afd"
    // Policy and optional overrides are resolved only over the immutable
    // launch-time DevicePool. Exact fields are frozen in the deployment-intent
    // design discussion; this document does not pre-empt that schema.
    "policy": "automatic",
    "overrides": []
  },
  "endpoints": {
    "input": "token_ids_to_embedding",    // or "post_embedding_rows" (test mode)
    "output": "final_norm_head_logits"
  }
}
```

Rules:

- Every `template` name must resolve against `g_layer_shapes[]`; every `steps`
  entry must resolve against the registered SOP/WorkerOP vocabulary
  (the same registry `dump_config` lists). Unknown name => typed
  `UnknownSop` / `UnknownTemplate` error naming the offending string. The
  frontend only reads the doc and reports; it never invents fallbacks.
- `from_config` values are resolved from the parsed `QwenTextConfig`, so the
  file cannot contradict the checkpoint (a literal that disagrees with
  config.json is a `ShapeMismatch`-class error, reported with both values).
- `layer_pattern` must be emitted from the actual `layer_types[]` array
  (DESIGN_step2 rule: no assumed periodicity).
- The manifest never supplies allowed devices or HBM capacities. Those are
  launch/discovery facts from the Step 0 `DevicePool`; placement may only
  express policy and explicit role/owner overrides within its active prefix.
- The parser is frontend code (`src/tapid/model_manifest_file.cu` or an
  extension of `model_format_hf_qwen.cu`) reusing the existing minimal JSON
  helpers. No third-party JSON dependency.

Ownership note: the schema and parser are Step 1 deliverables because
`load_model` needs them for weights+placement; the **template that converts
sections into flat TAPID steps** stays Step 2 (`REGISTER_LAYER_SHAPE` for the
Qwen text-prefill body). Step 1 may land the explicit-`steps` escape hatch
first to unblock testing with existing dummy SOPs.

## 4. Gap Analysis and Split: Frontend vs TAPID Core

Frontend = Phase 5b client code under `src/tapid/model_*`/`python/tapid/phase5b`
using only public SDK surfaces. Core = TAPID substrate/runtime edits, which per
the entry rules go issue -> branch -> PR before the client step consumes them.

### 4.1 Frontend work items

| ID | Item | Detail |
| --- | --- | --- |
| F1 | Model deployment file schema + parser | §3. Produces `ModelManifest` + typed params; typed errors for malformed doc, unknown format, unknown SOP/template names, config contradictions. |
| F2 | Complete tensor-name map | Bridge `QwenTensorKind -> WeightRef` once the role-key decision (§5) lands. Covers dense, stacked expert gate/up + down, shared expert, norms, `embed_tokens`, `lm_head`, linear-attn auxiliaries. Missing/extra tensors reported as a typed list. |
| F3 | Shape validation | Config-derived expected shapes vs safetensors header shapes, per tensor kind (currently unchecked). |
| F4 | Placement plan builder | DP-attn+EP-FFN and AFD as **data**: resolve policy + overrides against the Step 0 launch `DevicePool`; emit per-device ownership table `WeightRef -> device`, expert-owner assignment, replicated dense set, endpoint tensor owner, and per-device byte totals checked against discovered/allocated capacity. Full-checkpoint capacity (35B) is part of the gate, not just fixtures. |
| F5 | Host weight staging | Read shard files, slice per-device copy lists (tensor bytes + target `WeightRef`), hand to core install API (B2). Streaming/chunked reads; never materialize the whole checkpoint in host RAM at once. |
| F6 | Structured error surfacing | Frontend loader wrapper returns `ModelLoadReport` (status + detail list) to callers/tests; stderr text becomes secondary. Needs B5 for the runtime-API leg. |
| F7 | Synthetic-weight quarantine | Keep `device_agent.cu` synthetic experts behind a test-only flag surfaced in `dump_config` as `weights: synthetic`. |
| F8 | Endpoint policy plumbing | Parse `endpoints` block; `token_ids_to_embedding` requires the token-ID feed decision (§6). |

### 4.2 Core work items (each needs its own issue + PR)

| ID | Item | Detail |
| --- | --- | --- |
| B1 | `load_model` consumes checkpoint/tensor_map | Extend `ModelManifest` with a `ModelFormat format` tag and typed params pointer (builder-validated); `tapid_runtime.cu` calls the adapter outputs instead of ignoring them. Keep the existing pure-program path working for 5a tests (format = `Unsupported`/none => program-only load). |
| B2 | WeightPool realization | Per-device `WeightPool` allocated once at startup from launch/runtime capacity; `load_model` assigns aligned physical-storage ranges inside it and never calls `cudaMalloc` for model tensors. Add a host-side free-span/generation allocator, H2D copy primitives, and ownership mirror for `dump_config`. |
| B3 | Two-tier catalog + real `ResolveWeight` | Device-readable physical-storage descriptors plus logical `WeightRef -> WeightViewDesc` bindings, with double-buffered catalog roots and `desc_epoch`. Direct dense/expert tables make lookup O(1). Replace the zero-desc stub with typed resolution returning pointer, dtype, logical shape/stride, and layout. |
| B4 | Role-key ABI implementation | The decision is frozen in §5: 28 logical roles, including separate expert gate/up views over one physical stacked gate-up tensor. Add explicit no-layer/no-expert sentinels and caps. |
| B5 | Typed error surface on runtime API | `load_model` gains a structured out-report (status enum + detail strings) covering missing tensor, unsupported dtype/format/feature, capacity, unknown SOP/template. Invalid handle + stderr alone is not acceptable. |
| B6 | `dump_config` model state | Add: loaded format, checkpoint path/index, placement profile, layer pattern summary, per-device WeightPool capacity/used, descriptor count, synthetic-vs-real flag, model handle id. |
| B7 | Prepared/commit model transaction | Prepare unpublished storage and an inactive execution slot bundling program + catalog under one epoch. Reuse `set_program`'s drain/publish/resume mechanics, but do not overwrite the only `d_program_`: a partial multi-device install must be rollback-safe. Reload preserves the old slot on failure; insufficient shadow space is a typed rejection. |
| B8 | Issue #30 `emit_row` transport port | WriteLocal materialization + WriteRemote inline/staged branches. Owned by Step 3 in the issue map, but it is the prerequisite for per-row recombine (Step 5) and dispatch reception fill; schedule the core fix in parallel with Step 1/2 client work so Step 3 is not gate-blocked. Not a Step 1 exit criterion. |
| B9 | Typed Job/TileCtx weight operands | Replace real-model reliance on `const float* Job.wt[]` with `WeightOperand{data,dtype,shape,stride,layout,epoch}`. Keep a narrow FP32 compatibility accessor for old synthetic tests. SOP/job stamping resolves explicit `WeightRef`s; it must not infer fixed strides from an expert base pointer. |
| B10 | Synthetic compatibility store | Keep `CreateExperts`, `ExpertMapLocal`, uniform `MATRIX_BYTES`, and legacy migration tests behind an explicit synthetic/test mode during conversion. Production Qwen paths never consult `ExpertMapLocal`; `dump_config` names the active store. |
| B11 | Checkpoint-native layout contract | Store Qwen BF16 bytes without eager FP32 conversion or global transpose. Logical views record PyTorch output-major and stacked-expert layouts. Real WorkerOPs consume these typed layouts or use a separately budgeted kernel-local packing workspace. |

### 4.3 Ordering

1. B4 ABI roles/caps plus the two-tier descriptor structs from B3.
2. B2 startup pool allocation and a one-storage/one-view GPU smoke, while the
   synthetic path remains the default for old tests.
3. F2 complete name-to-role/view mapping + F3 exact shape/layout validation.
4. F4 placement plan + generic per-device `WeightInstallPlan` (host only).
5. F5 safetensors streaming + checkpoint-native BF16 copies into unpublished
   pool ranges.
6. B3 catalog upload/resolution + B9 typed Job/TileCtx operands; prove one
   loaded-weight WorkerOP before attempting the full checkpoint.
7. B1+B5+B6 runtime API/report/dump wiring.
8. B7 prepared/commit transaction and reload failure-atomicity.
9. B10 quarantine the old generator as an explicit synthetic fixture path;
   migrate tests one family at a time, then delete it only when no production
   or coordination reader remains.
10. B8 (#30) proceeds independently on its own core branch.

## 5. Weight Identity and Descriptor Design - Frozen

Three approaches were considered:

1. **Retrofit `ExpertMapLocal` into a general store.** Small initial diff, but
   it preserves the false assumptions that every weight is one FP32 square
   matrix and that `expert_id` alone identifies it. Rejected.
2. **Repack every checkpoint tensor into independent kernel-native FP32
   matrices.** Simplifies old kernels but approximately doubles BF16 weight
   bytes, duplicates stacked expert storage, lengthens load time, and bakes one
   kernel layout into the loader. Rejected.
3. **Parallel heterogeneous `WeightPool`, physical storage plus logical views.**
   Reuses the existing per-device lifecycle and contiguous HBM idea, preserves
   checkpoint-native BF16 storage, and supplies explicit metadata to kernels.
   **Selected.**

The selected catalog has two levels:

- `TensorStorageDesc`: one entry per physical tensor copy resident on a device;
- `WeightViewDesc`: one logical kernel-consumable view, keyed by `WeightRef`,
  pointing into a physical storage entry.

This distinction is load-bearing. The inspected checkpoint has 693 physical
text tensors, but separate logical gate/up/down expert operands produce 31,333
logical bindings:

```text
40 layers * 256 experts * 3 routed-expert roles = 30,720
30 linear layers * (7 common + 9 linear roles) =    480
10 full layers   * (7 common + 6 full roles)   =    130
embed + final norm + lm_head                   =      3
                                                    ------
                                                    31,333
```

The gate and up bindings share bytes inside the same physical
`mlp.experts.gate_up_proj` tensor; logical expansion must never duplicate HBM
storage.

### 5.1 Logical key

Keep the generic four-axis key and define its sentinels:

```cpp
static constexpr uint16_t WEIGHT_NO_LAYER  = 0xFFFFu;
static constexpr uint16_t WEIGHT_NO_EXPERT = 0xFFFFu;

struct WeightRef {
    uint16_t   layer_idx;  // WEIGHT_NO_LAYER for embed/final-norm/head
    WeightRole role;
    uint16_t   expert_id;  // WEIGHT_NO_EXPERT for non-routed weights
    uint16_t   shard_id;   // 0 for unsharded Qwen3.6 v1
};
```

Freeze 28 logical `WeightRole` values:

```text
Endpoints (3):
  EmbedTokens, FinalNorm, LmHead

Per-layer common (7):
  InputNorm, PostAttentionNorm, RouterGate,
  SharedExpertGate, SharedExpertUp, SharedExpertDown,
  SharedExpertGateScore

Full-attention-only (6):
  FullQ, FullK, FullV, FullO, FullQNorm, FullKNorm

Linear-attention-only (9):
  LinearAlog, LinearConv1d, LinearDtBias,
  LinearInProjA, LinearInProjB, LinearInProjQkv,
  LinearInProjZ, LinearNorm, LinearOutProj

Routed-expert logical views (3):
  ExpertGate, ExpertUp, ExpertDown
```

There are 27 physical tensor-role shapes but 28 logical roles because the one
physical stacked gate-up tensor supplies two views. `QwenTensorKind` remains a
format-adapter classification. The bridge may map one kind to multiple roles;
it is not a one-to-one enum cast.

Caps for the first ABI:

```cpp
MAX_WEIGHT_ROLES    = 32;
MAX_WEIGHT_STORAGES = 2048;   // Qwen text needs 693 physical entries
MAX_WEIGHT_BINDINGS = 32768;  // Qwen text needs 31,333 logical entries
MAX_WEIGHT_SHARDS   = 4;      // v1 uses shard 0; reserves later TP
```

All builders fail explicitly if the realized catalog exceeds a cap. They do
not truncate or silently fall back to the synthetic map.

### 5.2 Physical storage and logical view metadata

Extend the ABI around the following shape; exact padding is frozen with
`static_assert`s when coded:

```cpp
enum class TensorLayout : uint16_t {
    Vector,
    LinearOutIn,          // PyTorch linear [out, in]
    StackedExpertOutIn,   // [expert, out, in]
    Conv1dChannelKernel,  // Qwen linear-attention conv layout
};

struct TensorStorageDesc {
    uint64_t     offset_bytes;       // from this device's WeightPool base
    uint64_t     nbytes;
    DType        dtype;
    TensorLayout layout;
    Shape        storage_shape;
    Stride       storage_stride;     // byte strides, not element strides
    uint32_t     owner_device;       // logical active-device id
    uint32_t     source_tensor_id;   // host catalog id for diagnostics
    uint32_t     desc_epoch;
};

struct WeightViewDesc {
    uint32_t     storage_index;
    uint32_t     desc_epoch;
    uint64_t     view_offset_bytes;
    uint64_t     view_nbytes;
    Shape        logical_shape;
    Stride       logical_stride;     // byte strides
    TensorLayout layout;
};

struct ResolvedWeight {
    const void*  data;
    DType        dtype;
    Shape        shape;
    Stride       stride;
    TensorLayout layout;
    uint32_t     desc_epoch;
};
```

`TensorDesc` may be renamed to `TensorStorageDesc` or retained as its physical
form, but a second logical-view type is mandatory. Overloading one descriptor
with both storage and sliced-view meanings is forbidden.

For Qwen routed experts:

```text
physical gate_up storage: [256, 1024, 2048] BF16
  expert e base = e * 1024 * 2048 * 2 bytes
  ExpertGate view = [512, 2048] at base
  ExpertUp   view = [512, 2048] at base + 512*2048*2

physical down storage: [256, 2048, 512] BF16
  ExpertDown view e = [2048, 512]
                    at e * 2048 * 512 * 2 bytes
```

The loader validates every derived view range against its physical tensor
range before producing an install plan.

### 5.3 O(1) device lookup

Do not binary-search 31K bindings per tile. The device catalog holds direct
index tables whose cells contain a `WeightViewDesc` index or
`INVALID_WEIGHT_VIEW`:

```text
endpoint_by_role[role]
dense_by_layer_role_shard[layer][role][shard]
expert_by_layer_expert_role[layer][expert][ExpertGate|ExpertUp|ExpertDown]
```

```cpp
static constexpr uint32_t INVALID_WEIGHT_VIEW = 0xFFFFFFFFu;

struct DeviceWeightCatalog {
    WeightPool             pool;
    TensorStorageDesc*     storages;       // MAX_WEIGHT_STORAGES entries
    WeightViewDesc*        views;          // MAX_WEIGHT_BINDINGS entries
    uint32_t*              endpoint_index; // MAX_WEIGHT_ROLES entries
    uint32_t*              dense_index;    // MAX_LAYERS*MAX_WEIGHT_ROLES*MAX_WEIGHT_SHARDS
    uint32_t*              expert_index;   // MAX_LAYERS*MAX_EXPERTS_PER_LAYER*3
    uint32_t               n_storages;
    uint32_t               n_views;
    uint32_t               desc_epoch;
};
```

The index arrays contain view indices, not raw pointers. That permits inactive
catalog upload and validation before publication and keeps pointer formation in
one resolver.

Shared experts, router, norms, and mixer projections use the dense table with
`WEIGHT_NO_EXPERT`. Only the three routed roles use the expert table. The
catalog root and each view carry the same `desc_epoch`; a mismatch resolves as
failure rather than reading stale storage.

The device interface becomes:

```cpp
__device__ bool ResolveWeight(WeightRef ref, ResolvedWeight* out);
```

It resolves only local ownership. A SOP that needs a remote weight must first
route work to the owner or realize an explicit replicated/migrated local
storage entry; `ResolveWeight` never returns an arbitrary peer pointer as an
implicit fallback.

## 6. WeightPool Lifetime and Allocation

### 6.1 Startup owns HBM allocation

Reuse `DeviceAgent`'s CUDA-device selection, initialization ordering,
destructor, and contiguous-allocation pattern. Replace production reliance on
`d_matrices_` with these per-device members:

```text
WeightPool device_weight_pool_          // device base + fixed capacity
HostWeightPoolState host_weight_pool_   // free spans + generations + mirror
PipelineProgram program_[2]             // inactive/active model program
DeviceWeightCatalog catalog_[2]         // matching inactive/active catalog
ModelExecutionRoot execution_root       // active slot + epoch
```

`DeviceAgent::Initialize` allocates `WEIGHT_POOL_CAP_BYTES` once, after launch
device discovery and before daemon start. The actual chosen capacity is
validated against discovered HBM minus DataBlock/ring/workspace/runtime
reserves. `load_model` never calls `cudaMalloc` for a tensor and never changes
pool capacity.

Do not allocate a full host mirror such as `new float[pool_size]`. Staging uses
one bounded pinned buffer per copy stream.

### 6.2 Host allocator

`WeightPool.used_bytes` is insufficient for reload. Add host-only state:

```cpp
struct WeightSpan {
    uint64_t offset_bytes;
    uint64_t nbytes;
};

struct ResidentStorageKey {
    CheckpointIdentity checkpoint;
    uint32_t source_tensor_id;
    uint32_t owner_device;
    TensorLayout layout;
};

struct HostWeightPoolState {
    uint64_t capacity_bytes;
    std::vector<WeightSpan> free_spans;
    std::vector<ResidentStorage> resident;
    uint32_t committed_epoch;
};
```

The host-only identity/residency types are:

```cpp
struct CheckpointIdentity {
    std::string canonical_snapshot_path;
    uint64_t    index_size;
    uint64_t    index_mtime_ns;
};

struct ResidentStorage {
    ResidentStorageKey key;
    WeightSpan         span;
    uint32_t           source_tensor_id;
    uint32_t           reference_count;
    uint32_t           committed_epoch;
};
```

If the canonical path, index size, or nanosecond mtime changes, the loader does
not reuse bytes. This identity is a same-process cache key, not a security hash;
the safetensors bounds/shape checks remain mandatory on every preparation.

All physical starts are at least 256-byte aligned. The allocator is host-only:
device code never allocates, frees, or compacts weights. Identical storage on
the same device may be reused across model generations when checkpoint
identity, tensor source, layout, dtype, and byte range all match. Replication
on another GPU is a distinct physical storage entry.

No in-place overwrite of a storage range referenced by the committed catalog
is permitted. If an inactive generation cannot be prepared from reusable plus
free spans, fail with `ReloadNeedsCapacity` before admission is blocked.

Fragmentation is reported separately from total-capacity exhaustion. Pool
compaction is not a Step 1 exit requirement; Step 9 may add a quiesced compactor
if real placement-switch traces show it is necessary.

## 7. Frontend Weight-Plan Construction

Introduce generic host plan types. These are model-format-independent core
inputs; no Qwen name appears below the adapter boundary:

```cpp
struct TensorSource {
    uint32_t     source_tensor_id;
    std::string  tensor_name;
    std::string  shard_path;
    uint64_t     payload_file_offset;
    uint64_t     nbytes;
    DType        dtype;
    Shape        shape;
    Stride       stride;
    TensorLayout layout;
};

struct StorageAssignment {
    uint32_t source_tensor_id;
    uint32_t owner_device;
    uint64_t pool_offset_bytes;
};

struct WeightBindingPlan {
    WeightRef ref;
    uint32_t  source_tensor_id;
    uint64_t  view_offset_bytes;
    uint64_t  view_nbytes;
    Shape     logical_shape;
    Stride    logical_stride;
    TensorLayout layout;
};

struct DeviceWeightInstallPlan {
    uint32_t owner_device;
    uint64_t required_new_bytes;
    std::vector<StorageAssignment> storages;
    std::vector<WeightBindingPlan> bindings;
};

struct WeightInstallPlan {
    uint32_t next_epoch;
    std::vector<TensorSource> sources;
    DeviceWeightInstallPlan devices[MAX_DEVICES];
};
```

The exact preparation order is:

1. Parse deployment JSON and select the explicit format adapter.
2. Parse `config.json` and reject vision/decode/MTP/unsupported dtype features.
3. Parse the safetensors index and each referenced shard header.
4. Classify every in-scope tensor; report unknown, missing, and extra tensors
   as typed lists.
5. Validate expected dtype and exact physical shape for all 27 physical roles.
6. Expand physical tensors into 31,333 logical bindings; validate view bounds.
7. Resolve policy plus overrides over `[0, active_device_count)` into explicit
   owners. No device is inferred from `MAX_DEVICES`.
8. Deduplicate physical copies per owner, calculate aligned byte totals, and
   reserve unpublished pool spans.
9. Build the pipeline data and verify all referenced registered OP names.
10. Only after all host validation succeeds, begin staging bytes.

### 7.1 Safetensors payload reader

Split payload I/O from JSON classification into
`include/tapid/safetensors_reader.cuh` and
`src/tapid/safetensors_reader.cu`.

For each shard:

```text
read uint64 header_len from bytes [0,8)
read exactly header_len JSON bytes
data_section_base = 8 + header_len
absolute tensor offset = data_section_base + data_offsets[0]
```

Validate:

- header length and every addition/multiplication for overflow;
- shard file exists and is a regular readable file;
- `dtype_size * product(shape) == data_offsets[1]-data_offsets[0]`;
- absolute tensor end does not exceed file size;
- indexed tensor name exists in the named shard header;
- tensor ranges in one shard do not overlap;
- requested physical storage is copied exactly once per owner.

Use a bounded pinned staging buffer (initial default 64 MiB) and
`pread`/equivalent chunked reads followed by `cudaMemcpyAsync`. Never read a
64.56 GiB checkpoint into host RAM. A tensor larger than the staging buffer is
copied in ordered chunks; a tensor smaller than it may share the buffer only
after the previous CUDA event completes.

The source bytes remain checkpoint-native BF16. The loader does not globally
transpose, dequantize, or cast them. Any later packing operation is an explicit
placement/storage transform with its own `TensorLayout`, byte budget, and
source identity.

## 8. Execution Binding: SOP to Typed Worker Operand

Loading bytes is not sufficient while jobs carry only `const float*`.

Extend `Job` and `TileCtx` with:

```cpp
struct WeightOperand {
    const void*  data;
    DType        dtype;
    Shape        shape;
    Stride       stride;
    TensorLayout layout;
    uint32_t     desc_epoch;
};

WeightOperand wt[MAX_JOB_WEIGHTS];
```

The registered SOP or its job-decoder data must declare the exact role for
each WorkerOP operand. Job stamping constructs:

```text
WeightRef{
  layer_idx = current Step.layer_idx,
  role      = declared operand role,
  expert_id = routed expert or WEIGHT_NO_EXPERT,
  shard_id  = placement-selected shard
}
```

and resolves it through the active catalog. Delete production use of:

- `ResolveExpertWeightById(expert_id)`;
- `WorkerWeightStrideElements()` to manufacture multiple pointers from one
  assumed base;
- `expert_head + wi * stride`;
- `float*` as an implicit dtype/layout contract.

For compatibility, old synthetic WorkerOPs may use a checked helper such as
`legacy_f32_weight(i)` that succeeds only for `DType::F32` and expected legacy
layout. New Qwen WorkerOPs use the typed operand and reject unexpected dtype,
rank, shape, or layout before enqueue or in a host-side registration validator.

Checkpoint-native `LinearOutIn` means GEMM kernels compute against PyTorch
`[out,in]` storage directly (or select a registered kernel variant that does).
The loader must not silently transpose weights merely to satisfy the current
FP32 `[K,N]` test kernel.

## 9. Prepared/Commit Transaction and Reload Semantics

The model load has two phases.

### 9.1 Prepare - old model may continue running

1. Validate config, tensors, shapes, placement, catalog caps, program, and pool
   capacity on the host.
2. Reserve only free/unpublished spans; reuse identical committed storages by
   reference without modifying them.
3. Stream new tensor bytes into unpublished ranges.
4. Record and wait for all copy-stream events.
5. Upload the inactive storage/view arrays and direct-index tables.
6. Read back a small catalog header/canary and verify the inactive epoch.

Any failure here releases reserved spans and leaves the active catalog/program
untouched. File and most H2D time therefore do not extend the admission pause.

### 9.2 Commit - one quiesced publication

The current single `d_program_` path is not sufficient: if device 0 accepts a
new `SetProgram` and device 1 fails, leaving the feeder entry unchanged does
not restore device 0's overwritten program bytes. Add two execution slots:

```cpp
struct ModelExecutionRoot {
    cuda::atomic<uint32_t, cuda::thread_scope_system> active_slot;
    cuda::atomic<uint32_t, cuda::thread_scope_system> epoch;
};

struct ModelExecutionSlot {
    PipelineProgram*     program;
    DeviceWeightCatalog* weights;
    uint32_t             epoch;
};
```

The slot object is conceptual; the implementation may use fixed arrays plus an
active index. The invariant is that program and catalog are selected by the
same slot/epoch. There is no independently visible "new program, old catalog"
state.

Refactor `HostScheduler::set_program` into reusable prepare/commit helpers or
add `HostScheduler::commit_model`:

```text
BlockInputAdmission
WaitAcceptedInputDrained
verify prepared-copy events complete on every device
install/ack inactive program + catalog slot on every device
publish active execution slot + epoch on every device
publish feeder entry_pc and host model snapshot
UnblockInputAdmission
```

Execution-slot publication must occur before `entry_pc` publication. Both
occur only after every device acknowledges its inactive slot. If publication
itself fails partway across devices, admission remains blocked and the host
rolls already-flipped devices back to the old slot/epoch before returning an
error. Only after either all-new or all-old roots are acknowledged may
admission resume.

Program-only `set_program` uses the same slot machinery with
`WeightStoreKind::None`/the existing catalog. This avoids maintaining one safe
transaction path for model loads and a second partial-update path for tests.

After a successful commit, old-only physical spans become reclaimable once no
old generation can run; the completed drain supplies that proof. Reused spans
remain referenced by the new generation.

Initial load is the same path with no previous generation. Program-only 5a
tests use an explicit `WeightStoreKind::SyntheticLegacy` or `None`; they do not pass
through the real checkpoint adapter accidentally.

```cpp
enum class WeightStoreKind : uint16_t {
    None,
    SyntheticLegacy,
    Manifest,
};
```

### 9.3 Typed failure surface

Extend `ModelLoadStatus` at minimum with:

```text
ManifestFileInvalid, UnknownSop, UnknownTemplate,
UnknownTensor, MissingTensor, ExtraTensor,
ShapeMismatch, UnsupportedDType, UnsupportedLayout,
InvalidPlacement, CapacityExceeded, FragmentedCapacity,
ReloadNeedsCapacity, FileReadFailed, DeviceCopyFailed,
CatalogCapacityExceeded, CatalogUploadFailed,
ProgramInstallFailed, CommitTimeout
```

Each `ModelLoadIssue` carries the relevant tensor name, logical device,
required/available bytes, expected/actual shape and dtype, or OP name. The
runtime returns a `ModelLoadReport`; stderr is diagnostic only.

```cpp
struct ModelLoadIssue {
    ModelLoadStatus status;
    std::string     detail;
    std::string     tensor_name;
    int32_t         logical_device;   // -1 when not device-specific
    uint64_t        required_bytes;
    uint64_t        available_bytes;
};

struct ModelLoadReport {
    ModelLoadStatus            status;
    std::vector<ModelLoadIssue> issues;
    ModelHandle                committed_model;
    uint32_t                   committed_epoch;
};
```

`dump_config` reports only committed state:

```text
model id and catalog epoch
format/checkpoint identity
placement profile and endpoint owners
active device count
per-device pool capacity / resident / free / largest-free-span bytes
physical storage count and logical binding count
synthetic vs real store
pipeline section/layer summary
last failed load status without presenting it as active
```

## 10. Synthetic Path Migration

Do not replace `CreateExperts()` in-place. Isolate it:

```text
WeightStoreKind::SyntheticLegacy
  CreateExperts + d_matrices_ + ExpertMapLocal
  constant expert-id values
  existing pipeline/SOP/coordination regression tests

WeightStoreKind::Manifest
  startup WeightPool
  physical storage/view catalogs
  real load_model path
```

Required migration sequence:

1. Add the manifest store without changing old test defaults.
2. Add a tiny synthetic safetensors fixture that loads through the manifest
   store and proves the new resolver.
3. Convert loaded-weight GEMM/FFN tests to typed operands.
4. Convert Qwen SOPs and WorkerOPs; production paths must no longer read
   `ExpertMapLocal`.
5. Adapt expert migration later to transfer a `ResourceSlot`/storage descriptor
   identified by full `WeightRef`, not one uniform matrix by `expert_id`.
6. Delete the old generator only after `rg` finds no non-test production reader
   of `d_matrices_`, `ExpertMapLocal`, fixed `MATRIX_BYTES`, or
   `ResolveExpertWeightById`.

Until step 6, startup must avoid allocating both a huge legacy synthetic arena
and a 96 GiB production pool in normal service. The launch/test mode chooses
one store; tests that require both must use deliberately tiny fixture caps.

## 11. File-Level Coding Map

### Generic core ABI

- `include/config.cuh`
  - add catalog/role/shard caps;
  - keep pool capacity separate from legacy `MATRIX_BYTES`;
  - add compile-time size/cap assertions.
- `include/buffer_types.cuh`
  - freeze 28 `WeightRole`s and sentinels;
  - add layout, physical storage, logical view, resolved/operand types;
  - stop treating `float*` as the generic weight ABI.
- `include/device_config.cuh`
  - add fixed execution-slot pointers plus active slot/epoch root;
  - bind each slot's `PipelineProgram` and weight catalog together;
  - leave legacy expert pointers present only for synthetic mode.
- `include/data_substrate.cuh`
  - implement O(1), epoch-checked local `ResolveWeight`.
- `include/tapid/worker_op.cuh`
  - expose typed `WeightOperand` through `TileCtx`.

### Per-device ownership and installation

- `include/device_agent.cuh`, `src/device_agent.cu`
  - allocate/free the fixed WeightPool and two program/catalog slots;
  - add bounded H2D copy and inactive-catalog upload methods;
  - isolate `CreateExperts` under synthetic mode;
  - never create a whole-pool host mirror.
- `include/host_scheduler.cuh`, `src/host_scheduler.cu`
  - expose device-pool capacity facts to the planner;
  - add prepare bookkeeping and one `commit_model` quiesce boundary;
  - roll back a partially published active slot before admission resumes.
- `src/scheduler_daemons.cu`
  - stamp explicit `WeightRef` operands and remove fixed expert-base arithmetic
    from manifest-mode jobs.

### Runtime/frontend

- `include/tapid/runtime_api.cuh`, `src/tapid/tapid_runtime.cu`
  - add model format/store kind and structured `ModelLoadReport`;
  - orchestrate prepare then commit;
  - extend committed-model `dump_config` state.
- `include/tapid/model_format_hf_qwen.cuh`,
  `src/tapid/model_format_hf_qwen.cu`
  - add the seven missing physical kinds;
  - add exact shape/layout derivation and one-to-many logical view mapping.
- `include/tapid/model_weight_plan.cuh`,
  `src/tapid/model_weight_plan.cu` (new)
  - generic source/placement/storage/binding plan types and validation.
- `include/tapid/safetensors_reader.cuh`,
  `src/tapid/safetensors_reader.cu` (new)
  - bounded header and payload reads; no model-specific naming.
- `include/tapid/model_manifest_file.cuh`,
  `src/tapid/model_manifest_file.cu` (new)
  - deployment JSON parsing and registered vocabulary validation.

### Tests

- extend `tests/phase5b_step1_model_format_test.cu` for 27 physical roles,
  exact shapes, and 31,333 logical binding count;
- add `tests/phase5b_step1_weight_plan_test.cu` for placement, deduplication,
  view offsets, caps, and capacity failures;
- add `tests/phase5b_step1_safetensors_reader_test.cu` for offset math,
  truncation, overflow, overlap, and chunk boundaries;
- add `tests/phase5b_step1_weightpool_test.cu` for one real BF16 storage/view,
  epoch resolution, and copy/readback;
- add `tests/phase5b_step1_model_transaction_test.cu` for prepare failure,
  commit success, reload, and insufficient-shadow-capacity preservation;
- update `tests/expert_ffn_test.cu` with one checkpoint-native BF16
  expert-gate/up/down operand test against a CPU reference;
- preserve existing synthetic pipeline/SOP/coordination gates until their
  consumers are deliberately migrated.

## 12. Test-Driven Delivery Slices

Each slice is independently reviewable and must keep existing gates green.

### Slice 1 - role/view ABI, host only

1. RED: assert all 27 physical kinds classify and expand to the exact 28-role
   vocabulary / 31,333 bindings.
2. Implement B4 roles, sentinels, layout, storage/view structs, and mapper.
3. GREEN: host adapter tests plus ABI `static_assert`s.

### Slice 2 - tiny WeightPool and resolver

1. RED: load an 8x4 BF16 fixture tensor and observe the zero resolver.
2. Add startup pool/catalog allocation using a test-size capacity override.
3. Upload one physical descriptor and one logical view.
4. GREEN: kernel resolves pointer/dtype/shape/stride/layout and readback matches.

### Slice 3 - safetensors streaming

1. RED: fixture tensor larger than the staging chunk and truncated-shard cases.
2. Implement bounded header/payload reader and async per-device copy list.
3. GREEN: exact byte witness, chunk-boundary cases, no whole-file allocation.

### Slice 4 - placement plan

1. RED: DP/EP and AFD fixtures with explicit expected owners/bytes plus an
   override outside the active device prefix.
2. Implement policy+override resolution, deduplication, and span reservation.
3. GREEN: per-device ownership and capacity tables, including real-index
   metadata for the full checkpoint.

### Slice 5 - typed WorkerOP operand

1. RED: BF16 output-major expert view cannot pass through the legacy `float*`
   contract.
2. Add `WeightOperand`, explicit SOP role declaration, and catalog resolution.
3. Adapt one FFN WorkerOP without global loader transpose.
4. GREEN: GPU tile matches CPU reference within Step 0 tolerance.

### Slice 6 - runtime prepare/commit

1. RED: failed second load currently clears/partially changes active state.
2. Add report types, inactive catalog upload, and scheduler commit boundary.
3. GREEN: successful reload advances epoch; injected prepare/copy/capacity
   failures leave old handle/catalog/program observable and executable.

### Slice 7 - full checkpoint residency

1. Build the complete Qwen plan from the real snapshot.
2. Load all in-scope text tensors on L20X-4 under DP/EP placement.
3. Verify per-device used bytes against the precomputed inventory and sample
   bytes from every physical role family.
4. Reload an AFD placement or reject it before quiesce with exact capacity
   details; no crash, silent fallback, or partial publication.

## 13. Verification Matrix and Exit Gate

Host gates:

- deployment-file positive/negative parsing;
- exact config-derived tensor shapes for all 40 layers;
- zero unknown and zero missing in-scope tensor names;
- exact 693 physical storage sources and 31,333 logical bindings;
- expert gate/up/down view offsets and non-overlap;
- DP/EP and AFD owner/capacity math over the active device pool;
- invalid device, duplicate owner, uncovered expert, cap overflow, malformed
  shard, dtype mismatch, and view-out-of-range failures.

GPU gates:

- one fixture physical tensor copied into a real startup WeightPool;
- device `ResolveWeight` reports the expected pointer metadata and epoch;
- one checkpoint-native BF16 WorkerOP tile matches CPU/Hugging Face reference;
- full text checkpoint residency on L20X-4 has expected per-device byte totals;
- reload advances catalog/model epoch and cannot expose mixed generations;
- insufficient shadow/free span fails before admission pause and leaves the old
  model runnable.

Regression gates:

- current synthetic pipeline, SOP, WorkerOP, coordination, runtime API, and
  shutdown tests remain green in synthetic mode;
- source-contract check forbids production manifest-mode calls to
  `ResolveExpertWeightById` and fixed `MATRIX_BYTES` stride derivation;
- `git diff --check` and the Step 0 golden/reference checks pass.

Step 1 is complete only when a real checkpoint tensor is executed through the
typed resolver and the complete text checkpoint can reside under a validated
placement. Merely parsing metadata, allocating an empty 96 GiB pool, or
copying bytes that no WorkerOP can address does not satisfy the gate.

## 14. Input/Output Endpoint Decision (F8) - Still Step 2-Owned

For Step 1, keep float-row/post-embedding test input. Step 2 adds token-ID feed
and makes embedding the program entry. This does not alter Step 1 storage:
`EmbedTokens`, `FinalNorm`, and `LmHead` are loaded and resolvable now so Step 2
can consume them without reopening the weight ABI.

## 15. Core-Issue Checklist

Before coding, open narrow core issues/PRs for:

1. B4+B3 ABI structs and catalog caps;
2. B2 startup WeightPool + tiny resolver smoke;
3. B9 typed Job/TileCtx weight operands;
4. B1+B5+B6 runtime API/report/dump wiring;
5. B7 prepared/commit transaction;
6. B10 synthetic-store isolation.

Frontend F2-F5 may share a client branch but should land as the host mapper,
shape validator, placement planner, and safetensors reader in reviewable
commits. B8 remains issue #30 and is not a Step 1 exit gate.
