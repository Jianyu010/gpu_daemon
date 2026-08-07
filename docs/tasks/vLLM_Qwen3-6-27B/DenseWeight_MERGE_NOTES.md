# DenseWeight v1 — Core Changes Report (TAPID)

> **Author:** Intern B · **Branch:** fork `BESTTOOLBOX/gpu_daemon` `vllm_qwen3-6-27B_dev`
> **Context:** Qwen3.6-27B week-1 dense layer port. This document explains the
> `DenseWeight v1` vertical slice merged into the fork branch on 2026-08-07, and
> describes, file by file, what each core-header change does.
>
> Companion documents: [`TASK_TRACKER.md`](TASK_TRACKER.md) (B2 status),
> [`RMSNorm_README.md`](RMSNorm_README.md) (B1).

---

## 1. Why DenseWeight

### 1.1 The gap: TAPID had a weight path for MoE, not for dense models

Before this merge, the only real weight path in TAPID was the **expert-routed
MoE** machinery:

- `WeightSource::RoutedExpert` → `ExpertMapLocal` → per-expert matrix blocks →
  `ResolveExpertWeightById(expert, &swap_slot)` at job-issue time.
- `load_model` accepted a `ModelManifest` (layer shapes + placement + terminal
  kind), but `checkpoint` / `tensor_map` were documented as *"accepted but
  unused — weight loading is not yet wired"*. `ResolveWeight()` was a stub that
  returned a zeroed `TensorDesc`.

**Qwen3.6-27B is a dense model** (`model_type: qwen3_5`, no router, no experts).
Its per-layer tensors (RMSNorm scales, `w_gate`/`w_up`/`w_down`) are fixed,
named tensors in the checkpoint. There was no mechanism to get any of them onto
the device and into a job's `wt[]` slots. The moment one of our kernels asks for
real weight data, the stub collapses.

### 1.2 The trigger: B1 (RMSNorm) is the first kernel that needs a real tensor

The week-1 milestone's first deliverable (B1) is the RMSNorm WorkerOP. Its math
is `y = x · rsqrt(mean(x²) + eps) · scale` — it needs a **scale vector** as
`ctx.weight(0)` ([rmsnorm_workerop.cu](../../../tests/qwen27b_ops/rmsnorm_workerop.cu#L55)).
A hard-coded stub cannot feed a real checkpoint scale. So:

> **DenseWeight v1 exists because B1's RMSNorm body — and every later dense
> kernel (B3 `DenseGemm`, B4 SwiGLU, B5 `DownAccum`) — needs real tensor data on
> the device, and the codebase had no path to put it there.**

### 1.3 Design stance

- **Host adapters own checkpoint names; the device never sees tensor names.**
  The device sees only a fixed logical-role table.
- **Cold-load only** (a model is loaded once per scheduler lifetime; reloading
  requires a restart — CODEX-P1-003).
- **F32 only in v1** (week-1 discipline); the ABI leaves room for dtypes.

---

## 2. When is DenseWeight used?

Three moments in the system's life:

| # | Moment | Side | What happens |
| --- | --- | --- | --- |
| 1 | **`load_model` (cold load)** | Host | The adapter resolves checkpoint names into a `DenseWeightSet` of `(WeightRef, host tensor)` pairs. Core validates and plans the pack, uploads every tensor to a dedicated HBM arena, publishes the device-side slot table + `WeightPool`, then publishes the program. |
| 2 | **Job issue (every batch)** | Device | `JobIssuer` decodes the stage's weight role, resolves it through the slot table to a `TensorDesc`, and stamps `j.wt[0] = pool.base + offset`. |
| 3 | **Kernel execution** | Device | The worker body reads `ctx.weight(0)` (or the stamped raw pointer) directly — no lookup at kernel time. |

There is **no per-forward-path upload**: tensors are uploaded once at cold load
and referenced by pointer for the scheduler's lifetime.

---

## 3. Relationship to RMSNorm (B1 × B2)

The two tasks are linked by data flow, not just by ownership:

```
B1 (RMSNorm body)                B2 (DenseWeight v1)
─────────────────────            ─────────────────────────────
y = x * rsqrt(mean(x²)+eps)      provides the *scale* tensor that
    * scale            ───────►  B1's ctx.weight(0) points at.
scale = ctx.weight(0)            role = InputNorm /
(descriptor: {1,1,RowStripe,     PostAttentionNorm / FinalNorm
 Identity})                      (or per-position norm roles)
```

Concrete couplings:

1. **The weight role.** The five new `WeightRole` values
   (`InputNorm`, `PostAttentionNorm`, `QueryNorm`, `KeyNorm`, `FinalNorm`)
   are exactly the positions where Qwen3.6-27B puts RMSNorm. The client
   builds the SOPs per position
   ([rmsnorm_sops.cu](../../../clients/qwen36/rmsnorm_sops.cu#L31-L33)):
   `MakeRmsNormSop(WeightRole::InputNorm)` etc. Each SOP's stage encodes its
   role in `KernelParams::norm.reserved0` (ABI, §6).
2. **`NormLike` dimension rule.** RMSNorm's output width is the *norm vector
   width*, carried in `NormParams.vector_width`, not the GEMM tile K. The new
   `KernelDimRule::NormLike` makes `ApplyDimRule` produce
   `rows = M, cols = width, inner_K = width`
   ([worker_op.cuh](../../../include/tapid/worker_op.cuh#L266-L277)) so tile
   planning sizes the row as one complete norm vector.
3. **`RowStripe1D` tiling.** A row statistic (mean of squares) cannot be
   computed from a partial column tile. The new `DirectiveType::RowStripe1D`
   makes one job own the complete logical row width
   ([scheduler_daemons.cuh](../../../include/scheduler_daemons.cuh#L19-L31)),
   and the B1 body *refuses* partial-column jobs rather than computing a wrong
   statistic ([rmsnorm_workerop.cu](../../../tests/qwen27b_ops/rmsnorm_workerop.cu#L43-L48)).
4. **Shape check at issue time.** For `NormLike` stages, job issue verifies the
   resolved tensor is rank-1 with `dim[0] == vector_width` — a wrong-shaped
   scale is a hard job failure with a printed diagnostic, not silent garbage
   ([scheduler_daemons.cu](../../../src/scheduler_daemons.cu#L2636-L2640)).

In one sentence: **B2 is the data path that makes B1's `ctx.weight(0)` real.**

---

## 4. End-to-end flow

```mermaid
flowchart LR
    subgraph HOST["Host side (load_model, cold load)"]
        A["Adapter: checkpoint names →<br/>DenseWeightSet<br/>(WeightRef + host tensor + device_mask)"] --> B
        B["BuildDenseWeightPlan()<br/>F32 / rank[1,4] / nbytes==shape<br/>slot-conflict check<br/>256B-aligned offsets<br/>stride computation"] --> C
        C["HostScheduler::TryBeginModelLoad()<br/>CAS gate + DenseLoadState check<br/>(Idle required; Poisoned → restart)"] --> D
        D["HostScheduler::InstallDenseWeights()<br/>per-device projection validation"] --> E
        E["DeviceAgent::InstallDenseWeights()<br/>on dedicated non-blocking stream:<br/>cudaMallocAsync arena →<br/>H2D copies of every tensor"] --> F
        F["Publish DenseWeightTable + WeightPool<br/>on the same stream → cudaEventRecord"] --> G
        G["TapidRuntime waits on the event,<br/>then set_program publishes the program<br/>(success → Installed; failure → Poisoned)"] --> H
    end
    subgraph DEV["Device side (per batch)"]
        H["JobIssuer: stage with<br/>WeightSource::DenseWeight"] --> I
        I["role = (WeightRole)sd.params.norm.reserved0<br/>build WeightRef (layer from frontier,<br/>FinalNorm → WEIGHT_LAYER_GLOBAL)"] --> J
        J["DenseWeightSlotIndex(ref) — O(1) slot"] --> K
        K["ResolveWeight(ref):<br/>d_config.dense_weights->slots[slot] → TensorDesc"] --> L
        L["bounds / F32 / NormLike-shape checks<br/>pass → j.wt[0] = pool.base + offset_bytes"] --> M
        M["Worker body reads ctx.weight(0)<br/>directly — no lookup at kernel time"]
    end
```

---

## 5. Per-file changes — detail

### 5.1 `include/tapid/weights.cuh` — NEW FILE, public host-side loading surface

The only new public header. Four structs + one planner:

| Symbol | Purpose |
| --- | --- |
| `DenseWeightHostTensor` | One tensor to upload: `WeightRef ref` (logical identity), `data`/`nbytes` (host memory), `dtype`/`shape`, and `device_mask` (a 64-bit bitmask; default `~0ull` replicates everywhere, TP adapters may select a subset). |
| `DenseWeightSet` | The bundle; this is the type of `ModelManifest::dense_weights`. |
| `DenseWeightPlannedTensor` | Planning result for one tensor: `source` pointer, resolved `slot`, `offset_bytes` in the arena, precomputed row-major `Stride`. |
| `DenseWeightPlan` | All planned tensors + `total_bytes`. |
| `BuildDenseWeightPlan()` | The validator/planner. |
| `AlignDenseWeightOffset()` | 256-byte upward alignment (`DENSE_WEIGHT_ALIGNMENT`). |

`BuildDenseWeightPlan(set, logical_device, out, error)` validations (every
failure returns `false` + a message string, and resets `out`):

1. `logical_device < 64` (device-mask width).
2. Non-empty set ⇒ non-null tensor array.
3. Tensor participates in this device (mask bit) before any further work.
4. `data != nullptr`; **`dtype == F32`** (v1 restriction, commented).
5. `rank ∈ [1,4]`, no zero dims, element count overflow-checked.
6. **`nbytes == elements × sizeof(float)`** — shape and byte count must agree
   (catches adapter bugs early).
7. `DenseWeightSlotIndex(ref) != INVALID` and **slot-conflict detection**
   (`occupied[slot]` — two tensors mapping to the same slot is a hard error).
8. Cumulative 256B-aligned cursor never exceeds `WEIGHT_POOL_CAP_BYTES`
   (96 GiB, `config.cuh`).

Output: for each accepted tensor — slot, aligned offset, and precomputed
row-major stride (innermost dim first), plus the aligned `total_bytes`.

Why the host planner computes strides: the device-side `TensorDesc.stride` is
consumed by kernel launch metadata; recomputing it on device would duplicate
logic that can only drift.

### 5.2 `include/config.cuh` — capacity constants (pure additions)

```cpp
MAX_DENSE_WEIGHT_ROLES     = 32          // roles per layer
DENSE_WEIGHT_LAYER_SLOTS   = MAX_LAYERS + 1   // 64 layers + 1 model-global layer slot
MAX_DENSE_WEIGHT_SLOTS     = 65 × 32 = 2080
DENSE_WEIGHT_ALIGNMENT     = 256
```

The **`+1` layer slot** exists because `WEIGHT_LAYER_GLOBAL` (see 5.3) must
address tensors that belong to no layer — e.g. the final RMSNorm scale — by
mapping them to virtual layer `MAX_LAYERS`.

Also here: `MAX_WORKER_OP = 256` (see 5.13).

### 5.3 `include/buffer_types.cuh` — the type foundation (pure additions)

Four blocks:

**(a) `DirectiveType::RowStripe1D`** (new enum value):

```cpp
enum class DirectiveType : uint8_t {
    Standard2D,   // existing: row×col tiling
    SplitK,       // reserved
    RowStripe1D,  // NEW: one job owns the complete logical row width
};
```

Necessity: reduction kernels (RMSNorm, later softmax) need the whole row to
compute a statistic. `Standard2D` gives each column tile only a slice of the
row.

**(b) `WeightRole` +5 values + a static_assert:**

```cpp
enum class WeightRole : uint8_t {
    ExpertGate, ExpertUp, ExpertDown, NormScale,   // existing
    InputNorm, PostAttentionNorm, QueryNorm, KeyNorm, FinalNorm,  // NEW
};
static_assert((uint16_t)WeightRole::FinalNorm <= 0xFFu,
    "KernelParams::norm.reserved0 must encode every dense weight role");
```

These are the RMSNorm positions in Qwen3.6. The static_assert pins the ABI
contract that the role fits the `reserved0` byte (§6).

**(c) Sentinel constants + the slot table:**

```cpp
WEIGHT_LAYER_GLOBAL     = 0xFFFF   // layer_idx sentinel: model-global tensors
WEIGHT_EXPERT_NONE      = 0xFFFF   // dense tensors carry no expert dimension
DENSE_WEIGHT_SLOT_INVALID = 0xFFFFFFFF

struct DenseWeightSlot { TensorDesc desc; uint8_t valid; uint8_t _pad[3]; };
struct DenseWeightTable { DenseWeightSlot slots[MAX_DENSE_WEIGHT_SLOTS]; };
```

The table is **HBM-resident, direct-indexed, host-published** — the loader
writes it before program install; device resolution never sees tensor names.

**(d) The two inline functions:**

```cpp
__host__ __device__ inline uint32_t DenseWeightSlotIndex(WeightRef ref) {
    // role ≥ MAX_DENSE_WEIGHT_ROLES || expert != NONE || shard != 0  → INVALID
    // layer = (ref.layer_idx == WEIGHT_LAYER_GLOBAL) ? MAX_LAYERS : ref.layer_idx
    // layer > MAX_LAYERS → INVALID
    // return layer * MAX_DENSE_WEIGHT_ROLES + role;
}
__host__ __device__ inline bool WeightRoleIsModelGlobal(WeightRole role) {
    return role == WeightRole::FinalNorm;
}
```

O(1) direct indexing (`layer × 32 + role`), shared by the host planner and the
device resolver — one definition, no drift. `WeightRef` itself
(`layer_idx/role/expert_id/shard_id`, 8 bytes) was **already present**; it is
now given a dense meaning.

### 5.4 `include/device_config.cuh` — two pointers

```cpp
WeightPool*       weight_pool;     // arena base + capacity (d_config)
DenseWeightTable* dense_weights;   // slot table
```

`d_config` is the single authoritative per-device config every kernel reads.
This is the resolution entry for `ResolveWeight`. Lifecycle note (from the
comment): both pointers are stable for the daemon lifetime; `load_model`
transactionally replaces the arena contents through the upload stream.

### 5.5 `include/data_substrate.cuh` — `ResolveWeight` from stub to real

Before (upstream):
```cpp
__device__ inline TensorDesc ResolveWeight(WeightRef) {
    TensorDesc d{}; return d;   // "Phase 5b: manifest-backed resolution"
}
```
After:
```cpp
__device__ inline TensorDesc ResolveWeight(WeightRef ref) {
    TensorDesc missing{};
    if (d_config.dense_weights == nullptr) return missing;   // ← no load: old stub behavior
    const uint32_t slot = DenseWeightSlotIndex(ref);
    if (slot == DENSE_WEIGHT_SLOT_INVALID) return missing;
    const DenseWeightSlot& entry = d_config.dense_weights->slots[slot];
    return entry.valid != 0u ? entry.desc : missing;
}
```
**Compatibility key:** when no dense bundle is installed the function still
returns a zeroed desc — byte-for-byte the old stub behavior — so the legacy
expert path is untouched.

### 5.6 `include/device_agent.cuh` + `src/device_agent.cu` — the upload engine

New surface:

```cpp
WeightPool*       GetDeviceWeightPool();
DenseWeightTable* GetDeviceDenseWeights();
bool InstallDenseWeights(const tapid::DenseWeightSet& set, std::string& error);
cudaStream_t GetDenseWeightUploadStream();
cudaEvent_t  GetDenseWeightUploadDoneEvent();
```

New private members: `d_weight_pool_`, `d_dense_weights_`,
`d_dense_weight_arena_` (the arena being replaced transactionally),
`dense_weight_epoch_` (monotonic install counter, stamped into every
`TensorDesc.desc_epoch` so stale jobs can detect an arena swap),
`dense_weight_upload_stream_` / `dense_weight_upload_done_` (created in
`Initialize` with non-blocking flags, destroyed in `Shutdown`).

`InstallDenseWeights` ([device_agent.cu](../../../src/device_agent.cu#L1000))
in order:

1. `BuildDenseWeightPlan` (host validation; failure → `false`, no device change).
2. `cudaSetDevice`.
3. **`cudaMallocAsync`** for `plan.total_bytes` on the upload stream — never
   `cudaMalloc`: that is an implicit device-wide sync against the resident
   daemon kernels (CODEX-P1-001). Stream-ordered allocation is visible only to
   the upload stream.
4. `cudaMemcpyAsync` per tensor (H2D, upload stream) — CODEX-P1-002. While the
   copies run, the host fills the local `host_table` in parallel.
5. Publish `DenseWeightTable` + `WeightPool` to `d_dense_weights_` /
   `d_weight_pool_` on the **same stream** (stream-ordered after the DMAs).
6. `cudaEventRecord(dense_weight_upload_done_)` — the completion proof. **No
   `cudaDeviceSynchronize`**; the caller (runtime) waits on the event before
   `set_program`.
7. Host state update after the stream work is queued: swap
   `d_dense_weight_arena_` to the new arena, bump the epoch, and free the **old
   arena with `cudaFreeAsync` on the same stream** (cannot race the in-flight
   copies that may still read it).

Failure hygiene (LONG_RUN_2 §12.3.3): every failure path issues the cleanup
`cudaFreeAsync` and **appends** the cleanup result to the error string
("...; cleanup cudaFreeAsync also failed: ..."). The host-side state machine
transitions to `Poisoned` on any device mutation failure.

### 5.7 `include/host_scheduler.cuh` + `src/host_scheduler.cu` — the cold-load state machine

Why the state lives here and not on the facade: `TapidRuntime` is a facade
anyone can re-construct. A per-facade flag would let a new facade bypass the
"cold-load once" guarantee. `HostScheduler` is the shared object, so all
facades observe the same state.

```cpp
enum class DenseLoadState : uint8_t { Idle = 0, Loading = 1, Installed = 2, Poisoned = 3 };
```

| API | Semantics |
| --- | --- |
| `TryBeginModelLoad(err)` | CAS on `model_load_in_progress_` (concurrent loads rejected). After winning the gate, checks persistent state: `Idle` → allow; `Installed` / `Poisoned` / `Loading` → reject with a "restart the scheduler" message. **Empty manifests use the same gate** — otherwise a program-only load could race an in-flight dense load. |
| `EndModelLoad()` | Releases the transient gate. |
| `InstallDenseWeights(set, err)` | Requires the gate held. Host-only validation failure leaves state **Idle** (retryable). Once device mutation starts, any failure → **Poisoned** (restart required). Success → **Installed** (gate still held until `set_program`). |
| `MarkDenseLoadPoisoned()` | Called by the runtime when `set_program` fails *after* dense device mutation. |
| `IsDenseLoadInstalled()` / `IsDenseLoadPoisoned()` | Read-only queries. |

Orchestration in [`tapid_runtime.cu`](../../../src/tapid/tapid_runtime.cu#L214-L248):

```
TryBeginModelLoad → host validation → InstallDenseWeights
  → (if device mutated and set_program fails) MarkDenseLoadPoisoned
  → EndModelLoad
```

### 5.8 `include/tapid/runtime_api.cuh` — the manifest grows a weight bundle

```cpp
struct ModelManifest {
    const char*    checkpoint;   // adapter-owned source path (core never parses tensor names)
    const char*    tensor_map;   // adapter identity / mapping path
    LayerShapeRef* layer_shapes;
    uint32_t       n_layer_shapes;
    Placement      placement;
    BlockClass     terminal_kind;
    DenseWeightSet dense_weights{};   // NEW: prepared host tensors, installed before program publish
};
```

`dense_weights` is the first real loader boundary: adapters resolve names →
logical `WeightRef`s; core validates and packs them into `WeightPool`. The
facade also documents (comments) that the cold-load state is on
`HostScheduler`, not the facade.

### 5.9 `include/scheduler_daemons.cuh` — **the one breaking change**

**(a) New tile-dimension helpers (pure additions):**

```cpp
__host__ __device__ inline uint32_t DirectiveTileColDim(DirectiveType d, uint32_t n_col) {
    return (d == DirectiveType::RowStripe1D && n_col != 0u)
               ? n_col                        // whole logical width in one tile
               : (uint32_t)COL_DIM_PER_BLOCK; // legacy behavior
}
__host__ __device__ inline uint32_t DirectiveTileColCount(DirectiveType d, uint32_t n_col) {
    if (n_col == 0u) return 0u;
    return (n_col + DirectiveTileColDim(d, n_col) - 1u) / DirectiveTileColDim(d, n_col);
}
```

**(b) `SopComputeTotalTile` / `SopJobDecoder` signatures grow a
`DirectiveType directive` parameter** (upstream took only `n_row, n_col`).
This is the **only signature change against upstream core code** and it is
unavoidable: the tile count and the job decoder must know the directive to
produce the RowStripe1D whole-row tiling. Implementations call
`DirectiveTileColDim` first, then the existing hooks unchanged —
`TileHookId::Single2D` etc. still behave identically for `Standard2D`.

Call sites in `JobIssuer` ([scheduler_daemons.cu](../../../src/scheduler_daemons.cu#L2237-L2242)
and `#L2468-L2476`) pass the stage directive through.

### 5.10 `src/scheduler_daemons.cu` — job weight-pointer stamping

New branch in `JobIssuer` for `WeightSource::DenseWeight`
([scheduler_daemons.cu](../../../src/scheduler_daemons.cu#L2600-L2650)):

```cpp
const StageDirective& sd = pipeline_snapshot.stages[stage];
const WeightRole role = (WeightRole)sd.params.norm.reserved0;   // ← ABI (§6)
WeightRef ref{};
ref.layer_idx = WeightRoleIsModelGlobal(role) ? WEIGHT_LAYER_GLOBAL
                                              : frontier.step.layer_idx;
ref.role = role;  ref.expert_id = WEIGHT_EXPERT_NONE;  ref.shard_id = 0u;
const TensorDesc td = ResolveWeight(ref);              // slot-table lookup
// checks: nbytes != 0, pool.base != nullptr,
//         offset ≤ capacity, nbytes ≤ capacity - offset,
//         dtype == F32,
//         (if NormLike) td.shape.rank == 1 && td.shape.dim[0] == vector_width
j.wt[0] = reinterpret_cast<const float*>(
    reinterpret_cast<const char*>(pool.base) + td.offset_bytes);   // stamp
```

Constraints in v1: one logical role per dense stage (multi-weight fused stages
are future work and need stage metadata, not guessed offsets). Every failure
prints `[gpu%u] DenseWeight miss/incompatible: layer=%u role=%u op=%u ...` and
fails the job — loud, not silent.

### 5.11 `include/tapid/worker_op.cuh` — `KernelDimRule::NormLike`

```cpp
enum class KernelDimRule : uint8_t {
    Identity = 1, GemmLike = 2,
    NormLike = 3,   // NEW: row-preserving normalization
};
```
and in `ApplyDimRule`:
```cpp
case KernelDimRule::NormLike: {
    const uint32_t width = (p.norm.vector_width != 0u) ? p.norm.vector_width : K_in;
    e.rows = M; e.cols = width; e.inner_K = width;
    break;
}
```

The width comes from `NormParams` rather than aliasing the GEMM fields. This is
a **pure addition** — `TileCtx` itself is untouched (PR #75's `void*`/DType
version is kept verbatim; the B1 body's guarded accessors worked with zero
changes).

### 5.12 `include/sop_registry.cuh` — `MAX_WORKER_OP` moves out

Upstream defines `MAX_WORKER_OP` in this header (value 256, "the entire
uint8_t keyspace"). The slice **moved the definition to `config.cuh`** so SDK
client TUs (e.g. `clients/qwen36/qwen36_ids.cuh`) can `static_assert` their
frozen id block without including the private core header — the boundary-lint
forbids clients from including `sop_registry.cuh`. The header now explains the
move and keeps the distinction from `MAX_BLOCK_CLASS` (SOP vs WorkerOP keyspaces).

### 5.13 `MAX_WORKER_OP` value: 128 → 256 (aligned with upstream)

The merge initially carried the slice's value **128** ("leave half the wire
space for growth"). Reviewed on 2026-08-07 and **changed to 256 to match
upstream**: the tables are indexed by id (never scanned), so the larger cap is
costless (≈3.3 KB of `__device__` globals, same as upstream), and the contract's
client range (ids 64..75 + 127) fits with room. `static_assert`s in
`qwen36_ids.cuh` and `sdk_dropin_workerop_test.cu` still hold; python ABI tests
pass 7/7.

### 5.14 `python/tapid/protocol.py` — unchanged wire format (verified)

The wire protocol did **not** change: byte 4 of `StageDirective` remains the
PR #75 `dtype_code`; the dense weight role is carried in
`KernelParams::norm.reserved0` (host→device shared header, not wire). Python
packing is untouched.

### 5.15 Five files re-synced from upstream (not merge content)

Local-only drift found on 2026-08-07 — the workspace sync had covered the 23
modified files but missed 5 that are clean in the merge. These are now
byte-identical to the fork branch (= upstream):

| File | What was missing | Origin |
| --- | --- | --- |
| `include/func_registry.cuh` | #71 tier-1 dtype guard (non-F32 jobs refused, not reinterpreted) | PR #75 |
| `include/ipc_protocol.h` | `SubmitTokenTyped 0x09` + 24-byte typed frame | PR #75 |
| `include/kernels/expert_ffn.cuh` | BF16 storage adapters + templated `GateUpSwiGLUTileT`/`DownTileT` | PR #75 |
| `include/coordinate_daemons.cuh` | #63 `active_device_count` (comment/constant) | #63 |
| `include/tapid/layer_shape.cuh` | #63 `N_DEVICES` (comment/constant) | #63 |

---

## 6. ABI: `dtype_code` vs `reserved0` — why they do not collide

PR #75 assigned `StageDirective` byte 4 as **`dtype_code`** (wire protocol,
packed as `_reserved` in Python, sent 0 = F32). DenseWeight also needed a role
byte in stage metadata — the same physical byte was the only candidate.

Resolution (pinned by the static_assert in 5.3b):

- **Byte 4 stays `dtype_code`** — wire format untouched, old senders keep working.
- The dense weight role rides in **`KernelParams::norm.reserved0`**, a field of
  the `KernelParams` union that `NormLike` stages own anyway (the whole point
  of the union is that norm stages have no GEMM fields).
- `static_assert((uint16_t)WeightRole::FinalNorm <= 0xFFu)` guarantees the role
  always fits the byte.

`sizeof(StageDirective)` remains 20; SOP/D8 size asserts and the UDS wire format
are unchanged. `python/tests/test_protocol_abi.py` (7/7) locks this.

---

## 7. Verification status

| Level | Means | Status |
| --- | --- | --- |
| Python ABI | `test_protocol_abi.py` | ✅ 7/7 (StageDirective layout incl. byte-4 dtype_code) |
| Source contracts | `test_qwen36_source_contracts.py` + `test_qwen36_profile.py` | ✅ 20/20 |
| C++ compile | ⛔ no nvcc locally | **BLOCKED locally** — goes to the L20X node |
| CPU gate (B2) | `make qwen36-client-test && ./build/qwen36_client_test` | ✅ green locally (registration + DenseWeight plan; never launches CUDA) |
| GPU golden (B1/B4) | `./scripts/kdev.sh rmsnorm` / `gateup_swiglu` | ⏳ pending on server (`root@10.90.67.82`, ARCH=sm_89) |

Everything in the C++ layer is compile-verified only on the server; the merge
kept both sides' code complete (no structural refactor) so server compile
errors, if any, are isolated to the few new call sites (§5.9/§5.10).

---

## 7b. Kernel-first strategy (2026-08-07)

Intern B's PR plan: **the kernels (B1 → B3 → B4 → B5) are PRed to upstream
`Jianyu010/gpu_daemon` first, without any core-header change.** Verified: the
kernel TUs compile on the **upstream core only** — `tests/qwen27b_ops/*.cu`
include exactly `tapid/worker_op.cuh` + `models/qwen27b_contract.cuh`, both
present upstream, and they use only PR #75's public surface (TileCtx guarded
accessors, `REGISTER_WORKER_OP`). They never reference `NormLike`,
`RowStripe1D`, or any DenseWeight symbol. The golden harness
(`tests/qwen27b_kernel_test.cu` + `scripts/kdev.sh` + golden files) rides with
the kernel PRs; it bypasses the scheduler entirely, so B2's GPU path is not
exercised there. **The core DenseWeight modifications stay on the fork and are
PRed separately, only after all kernels land** — keeping kernel PRs free of
ABI/dependency churn for reviewers, and deferring B2's GPU validation to ride
with B6 (the first scheduler-integrated path that exercises the upload stream /
slot table / job stamp).

## 8. Known limits of v1 (honest boundary)

1. **F32 only** — `BuildDenseWeightPlan` rejects any non-F32 tensor with an
   explicit message. BF16 dense weights are future work (the ABI already has
   `DType` tags). This is the real integration point for a vLLM backend
   (vLLM defaults to BF16 weights).
2. **One logical role per dense stage** — a fused stage needing multiple dense
   weights would need stage metadata, not the current
   `needed_weights == 1` rule.
3. **Cold-load only** — `TryBeginModelLoad` rejects a second model load on an
   `Installed` scheduler with "restart required" (CODEX-P1-003). Hot-swap of
   models is explicitly out of scope.
4. **Single device slice** — `device_mask` exists and is validated, but the
   v1 deployment is one GPU; TP sharding (`WeightRef.shard_id`) is future work.
5. **96 GiB pool cap** — `WEIGHT_POOL_CAP_BYTES` bounds the arena; a bigger
   model needs the constant raised.

## 9. Backend view (vLLM)

TAPID is the **backend**, not a model parser. In the vLLM-as-backend scenario:

- **vLLM** parses safetensors (its own job) and ends up with **in-memory
  tensors**. It also knows each tensor's name, so a thin adapter maps
  `"model.layers.0.input_layernorm.weight"` → `WeightRef{layer=0, role=InputNorm}`
  using the frozen contract in `models/qwen27b_contract.cuh`.
- **TAPID's input is pure binary + logical roles**: `DenseWeightHostTensor`
  carries `data`/`nbytes`/`dtype`/`shape` + a `WeightRef` label — **no names,
  no paths, no format parsing** ever reaches core. Checkpoint name→role
  translation is the adapter's job and happens before `load_model`.
- **`load_model` is the atomic install transaction**: it unrolls the layer
  templates into the pc-program, validates, uploads the weight arena, publishes
  the slot table, and publishes the program — one gate (CODEX-P1-003) covers
  all of it, so a program-only or empty-weight manifest cannot race an in-flight
  dense load. This is why TAPID has `load_model` at all: it is a daemon that
  installs a model, not a library that accepts tensors.
- **Post-load, per-inference cost is zero**: job issue resolves the weight via
  the O(1) slot table and stamps `j.wt[0] = pool.base + offset`; no lookup at
  kernel time.

So: name/format parsing is vLLM's, name→role mapping is the adapter's,
validate+stage+install is DenseWeight's, and runtime addressing is the slot
table's — TAPID stays a binary-in, logical-role backend.

---

*End of report. For the tracker view see [TASK_TRACKER.md](TASK_TRACKER.md) —
B2 is 🟧 (dev-done-untested: CPU gate green, GPU upload path unverified).*
