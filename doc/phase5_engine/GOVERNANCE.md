# Phase 5 — Engine Building: Governance Plan

**Goal:** Turn TAPID from a dispatch infrastructure into a minimal single-node LLM inference
engine. One transformer layer, one forward pass, real weights, stable output contract.

---

## Guiding Principles

**Prototype scope.** Target: one transformer layer end-to-end, single forward pass, real
weights, stable output contract. Full correctness harness, numerical tolerance tracking, and
competitive benchmarking are moved to Phase 5.6 so Phase 5 can focus on the runtime substrate.
Multi-layer, KV cache, decode loop, tokenizer, quantization are explicitly deferred.

**Architecture-neutral core.** TAPID should not encode LLaMA, DeepSeek, or any other model
family into core structs or dispatch logic. Core concepts are generic: model dimensions,
tensor descriptors, weight roles, dtype, stage bindings, and scheduling metadata. Model-specific
checkpoint names and graph quirks live in adapters/manifests.

**Concrete testbed.** The first testbed is DeepSeek-v2-lite because it is local, lightweight
enough for iteration, and MoE-shaped enough to exercise TAPID's expert-parallel coordination.
The DeepSeek adapter is allowed to know DeepSeek tensor names and routing details; the runtime
is not.

**No massive refactors later.** Several architectural decisions — if made wrong at prototype
stage — require touching every kernel, every job creation site, or every buffer allocation
when production features are added. These decisions are identified below as **HIGH refactor
risk** and must be made correctly now even though their full benefit appears only later.

**Production-extensible.** Deferred items (KV cache, layer loop, residuals, decode loop)
must be designable on top of the prototype substrate without redesigning the substrate.
Each deferred item includes an **Architecture note** specifying what the prototype must
leave open to avoid closing the door.

---

## Sub-Phase Map

```
5.0  Structural Foundations      — architectural safety changes; no functional output
5.1  Func Registry Expansion     — new kernels: norm, activation, positional encoding, embed
5.2  Weight System               — heterogeneous pool + safetensors loader
5.3  Attention (FlashAttn)       — the only real prototype blocker
5.4  End-to-End Integration      — single-layer prototype + minimal Python API
5.5  Production Extensions       — deferred; design now so adding later is not a refactor
5.6  Correctness + Benchmarks    — reference comparisons and performance evidence
```

Dependency order: `5.0 → 5.1 → 5.2 → 5.3 → 5.4`. Phase 5.5 items are independent of each
other but all depend on 5.0–5.4 being stable.

---

## Phase 5.0 — Structural Foundations

No new kernels. No new functionality. Just getting the architecture right before any
transformer code is written. All items in this group carry **HIGH refactor risk** if
deferred.

### Memory model (read this first)

TAPID allocates all HBM at `tapid start`, sized by compile-time constants in `config.cuh`
(`EXPERT_DIM_0`, `N_LOCAL_EXPERT_PER_DEVICE`, `N_ROWS_BUFFER`, etc.). These constants are
capacity upper bounds — they determine cudaMalloc sizes, struct layouts, and shared-memory
tiling. They do not change at runtime and do not change per-model.

ModelConfig (5.0-A) is a **partition map**: given the fixed pre-allocated HBM, this is how
to interpret it for the currently loaded model. `d_model=4096` means "the first 4096 floats
of each buffer row are live data, even though the buffer has EXPERT_DIM_0=8192 floats per row."

WeightPool (5.0-D) is the concrete partition of the weight HBM region: a bump allocator that
carves slots of varying shape out of the fixed weight buffer and records their `{offset, rows, cols}`.

TensorDesc / activation arena (5.0-E) and WeightId / WeightRole (5.0-F) are the naming and
description layers on top of those partitions. Together, A + D + E + F form one unified
concept: **the model memory layout descriptor**. They are presented as separate items because
they land in different structs and files, but they should be designed as a unit (5.0-A first,
D/E/F immediately after).

Kernels (5.0-B) consume ModelConfig dimensions as `KernelParams` fields. They stride through
the fixed-size buffer using runtime dims, never exceeding the compile-time capacity.

5.0-I is a separate scheduling concern (not part of the memory layout descriptor): how producer
tiles are *ordered* to unblock the next GEMM soonest, and how a two-input op depends on *two*
producer stages. It carries HIGH refactor risk for the dependency-model half (5.0-I.2) and is
listed last because it builds on the existing stripe scoreboard rather than the new descriptor structs.

---

### 5.0-A: ModelConfig

**What:** New struct `ModelConfig` carrying all per-model dimension constants:
`d_model`, `n_heads`, `d_head`, `d_ffn`, `n_layers`, `vocab_size`, `seq_len_max`, `norm_eps`.

**What for:** Single source of truth for how the fixed HBM allocation is partitioned for
the loaded model. Currently `EXPERT_DIM_0 = EXPERT_DIM_1 = 8192` is hardcoded as both
capacity bound and stride in `config.cuh`. Different models (LLaMA-7B: d_model=4096
d_ffn=11008, LLaMA-65B: d_model=8192) need different strides at runtime. ModelConfig
separates "capacity" (compile-time, unchanged) from "active shape" (runtime, per-model).

**How:**
- New file `include/model_config.h` (plain C++ struct, no CUDA headers needed).
- Host populates from checkpoint metadata at model load time.
- Device receives via `DeviceConfig` pointer (pinned-mapped, written once at model load,
  read-only during inference; updated on model swap).
- `config.cuh` compile-time constants (`EXPERT_DIM_0`, `EXPERT_DIM_1`) stay as HBM capacity
  caps and maximum buffer sizing. ModelConfig carries the actual live dimensions.
- Invariant: `model_config.d_model <= EXPERT_DIM_0` must hold or model load is rejected.

```cpp
struct ModelConfig {
    uint32_t d_model;       // hidden dimension (e.g. 4096, 8192)
    uint32_t n_heads;       // number of attention heads
    uint32_t d_head;        // head dimension = d_model / n_heads
    uint32_t d_ffn;         // FFN intermediate dimension (e.g. 11008 for LLaMA-7B)
    uint32_t n_layers;      // transformer depth
    uint32_t vocab_size;    // embedding table rows
    uint32_t seq_len_max;   // maximum sequence length (caps buffer allocation)
    float    norm_eps;      // RMSNorm / LayerNorm epsilon
};
```

**Why:** Everything downstream (kernels, buffer allocation, weight loading) depends on these
dimensions. Defining them here first prevents ad-hoc constants scattered across files.

---

### 5.0-B: Runtime Kernel Dimensions

**What:** Replace the hardcoded `EXPERT_DIM_0` / `EXPERT_DIM_1` references inside kernel
implementations with runtime parameters passed through `KernelParams`.

**What for:** Currently `gemm.cu` has `const uint32_t K = EXPERT_DIM_0; N = EXPERT_DIM_1`
and `softmax.cu` loops `for c in EXPERT_DIM_1`. This means recompiling changes the model
dimension — no runtime flexibility. Fix makes all kernels model-agnostic.

**How:**
- `GemmParams` already has 4 × uint32_t slots (`tile_m, tile_n, tile_k, split_k`). Add
  `k_dim` and `n_dim` fields (repurpose `split_k` or expand the union — `KernelParams.raw[4]`
  has room).
- Softmax: add `col_dim` to `NormParams.vector_width` (field already exists and is unused
  in production; clarify naming).
- Tiling constants (`ROW_DIM_PER_BLOCK = 128`, `COL_DIM_PER_BLOCK = 128`, `BK = 16`) stay
  compile-time — they determine shared memory layout and cannot be runtime-variable without
  dynamic shared memory (acceptable trade-off; these are performance constants not model
  constants).
- All kernel call sites that build `StageDirective` must populate `k_dim` / `n_dim` from
  `ModelConfig`.

**Concrete GemmParams layout (proposed):**
```cpp
struct GemmParams {
    uint32_t tile_m;    // output tile height (rows)
    uint32_t tile_n;    // output tile width  (cols)
    uint32_t k_dim;     // inner dimension K  (was hardcoded EXPERT_DIM_0)
    uint32_t n_dim;     // output width N     (was hardcoded EXPERT_DIM_1)
};
```

**Why high refactor risk:** Every kernel reads these constants. Every `StageDirective`
creation site sets them. If changed later: every kernel file + every test + every E2E case
needs touching simultaneously. Cost of doing it now: one pass through kernels + one pass
through StageDirective construction. Cost of doing it at layer 3 of a transformer debug
session: catastrophic.

---

### 5.0-C: Job Secondary Input

**What:** Add `const float* secondary_input` field to `Job` struct, defaulting to `nullptr`.

**What for:** Several transformer operations require two input tensors:
- Residual add: `out = sublayer_out + residual` — two inputs
- SwiGLU: `out = SiLU(gate) * up` — gate and up are separate tensors
- LayerNorm: gamma/beta scale+shift are weight vectors (secondary)
- Attention mask (future): bias added to attention scores before softmax

**How:**
```cpp
struct Job {
    // ... existing fields ...
    const float* input;             // primary input (existing)
    float*       output;            // output (existing)
    const float* secondary_input;   // NEW — nullptr if unused
    // ... rest unchanged ...
};
```
Kernels that don't use `secondary_input` ignore it (zero runtime cost). Kernels that need it
check `job->secondary_input != nullptr` before reading. No change to existing kernel dispatch
paths.

**Why high refactor risk:** `Job` is the core dispatch primitive. Every worker kernel receives
it, every `JobIssuer` enqueue writes it, every test constructs it. Adding a field after the
fact = changing all of these simultaneously across CUDA and host code. Adding it now with a
harmless nullptr default = zero-cost forward compatibility.

---

### 5.0-D: Heterogeneous Weight Pool

**Design note:** 5.0-D is the concrete implementation of how 5.0-A partitions the fixed
weight HBM. Design them together: ModelConfig defines the dimensions; WeightPool applies
those dimensions to carve the pre-allocated weight buffer into named slots. Neither is
useful without the other.

**Impact on JobIssuer and Worker loading:** This is a mechanical but mandatory update.
- **JobIssuer currently:** sets `job->expert = expert_id`; workers do
  `ExpertMapLocal[expert_id] → weight_ptr (always MATRIX_BYTES stride)`.
- **JobIssuer after 5.0-D:** sets `job->weight_slot_id = slot_id`; workers do
  `weight_slot_table[slot_id] → {base + byte_offset, rows, cols}`. The `rows`/`cols` are
  passed to the kernel via `GemmParams` (5.0-B). No change to the dispatch or scheduling
  machinery — only the pointer lookup changes.
- MoE routed experts continue to use `job->expert` for EP coordination identity; they
  additionally carry a `weight_slot_id` for the actual weight pointer. These two concepts
  are now distinct: routing identity vs. memory placement.

**What:** Replace `ExpertMapLocal`'s homogeneous allocation (`MATRIX_BYTES × N_LOCAL_EXPERT_PER_DEVICE`)
with a bump-allocator `WeightPool` + per-slot `{byte_offset, rows, cols}` metadata.

**What for:** Current allocation assumes every weight matrix is `EXPERT_DIM_0 × EXPERT_DIM_1`
(8192 × 8192 = 268 MB per "slot"). The compile-time `MATRIX_BYTES` constant sets the
stride; kernels assume it. Transformer weight matrices have varying shapes and the
pre-allocated weight region must be sliced at runtime to fit them:

| Weight | Shape (LLaMA-7B) | Size |
|--------|-----------------|------|
| Q/K/V projection | [4096, 128 × n_heads] | varies |
| FFN up / gate | [4096, 11008] | 176 MB |
| FFN down | [11008, 4096] | 176 MB |
| Embedding | [32000, 4096] | 512 MB |
| RMSNorm gamma | [4096] | 16 KB |

The current allocator cannot represent these shapes. Kernels receive only a base pointer and
assume `EXPERT_DIM_0 × EXPERT_DIM_1` strides — wrong for any non-square weight.

**How:**

```cpp
// Host-side (device_agent.cu)
struct WeightPool {
    float*  base;       // one cudaMalloc covering all model weights
    size_t  capacity;   // total bytes allocated
    size_t  cursor;     // bump pointer, advances on each Alloc
};

struct WeightSlot {
    size_t   byte_offset; // from pool.base
    uint32_t rows;
    uint32_t cols;
    // name/id table maintained on host; device receives base + slot lookup table
};

// Allocation:
size_t WeightPool::Alloc(uint32_t rows, uint32_t cols) {
    size_t off = cursor;
    cursor += rows * cols * sizeof(float);
    cursor = (cursor + 127) & ~127;  // 128-byte align for coalescing
    return off;
}

// Kernel receives:
float* weight_ptr = (float*)((uint8_t*)pool.base + slot.byte_offset);
// + slot.rows, slot.cols passed via GemmParams (5.0-B)
```

No deallocation during inference — bump allocator is correct because weights are static.
Cursor reset only on model unload.

**Architecture note for KV cache (Phase 5.5):** KV cache requires dynamic alloc/free.
Do NOT use the weight bump allocator for KV. KV cache gets a separate VMM-paged allocator
(see Phase 5.5-A). The WeightPool is static-only by design.

**Why high refactor risk:** `ExpertMapLocal` allocation, `device_agent.cu` init, the swap
region (`d_swapBuf_`), and all expert-lookup paths in `coordinate_daemons.cu` all assume
uniform `MATRIX_BYTES`. Changing this later = touching all of these. Changing it now as part
of the weight-loading infrastructure = natural evolution.

---

### 5.0-E: TensorDesc and Activation Arena

**Grouping note (5.0-A / 5.0-E / 5.0-F):** These three items are facets of the same
concept — the model memory layout descriptor. 5.0-A names the scalar dimensions; 5.0-E
describes the named intermediate activation tensors that live in the activation arena;
5.0-F describes the named weight tensors that live in the WeightPool. Together they form
the complete picture of what data exists, where it lives, and what shape it has. The split
into three items reflects that they land in different files, not that they are independent
design problems.

**What:** Add a minimal tensor descriptor layer for activation and intermediate buffers:
`{slot, dtype, rows, cols, stride, role}` plus a static activation arena allocated at model
load time. The arena itself is a fixed HBM region (sized by compile-time constants);
TensorDesc describes how to interpret a named slice of that arena for the current model.

**What for:** The current runtime mostly models "one matrix flowing through stages." A
transformer graph has multiple named tensors: token IDs, embeddings, norm outputs, Q/K/V,
attention output, FFN gate/up/down, logits, and later residual/KV tensors. Without descriptors,
every new operation must smuggle meaning through buffer order and implicit shape conventions.

**How:**
- Keep allocation simple: one activation arena per device, fixed capacity, no `cudaMalloc`
  during inference.
- Use descriptors to describe live slices of the arena.
- Keep the first graph static and small. This is not a general dynamic graph runtime.
- Compile-time constants remain capacity limits; runtime descriptors carry actual shape.

```cpp
enum class TensorRole : uint16_t {
    TokenIds,
    Hidden,
    Norm,
    Q,
    K,
    V,
    AttentionOut,
    FfnGate,
    FfnUp,
    FfnOut,
    Logits,
};

struct TensorDesc {
    uint32_t slot;
    DType    dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t stride;
    TensorRole role;
};
```

**Why high refactor risk:** If the prototype hardcodes the old linear buffer flow, adding
SwiGLU, residuals, logits, KV cache, or batching later becomes a rewrite of the graph plumbing.
A small descriptor layer now keeps those additions local.

---

### 5.0-F: Weight Identity and Stage Binding

**What:** Separate model weight identity from the old `expert` id. Add generic `WeightRole`
metadata and bind pipeline stages to weight slots through an explicit table.

**What for:** LLM weights are not just experts. A model has token embeddings, Q/K/V/O
projections, FFN gate/up/down projections, norm vectors, output heads, router weights, and
MoE expert weights. The existing `expert` field is useful for EP coordination, but it is too
narrow to represent the full model.

**How:**
- Host owns a `WeightId -> WeightSlot` table.
- Each `WeightId` carries `{role, layer_idx, expert_id_or_none, shape, dtype, placement}`.
- `StageDirective` or job construction uses an explicit weight reference instead of relying
  on `job->expert` for every operation.
- MoE expert weights may still map into the expert coordination path; dense weights do not.

```cpp
enum class WeightRole : uint16_t {
    TokEmbed,
    QProj,
    KProj,
    VProj,
    OProj,
    Router,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    DenseGate,
    DenseUp,
    DenseDown,
    RmsNorm,
    LmHead,
};

struct WeightMeta {
    WeightRole role;
    uint32_t layer_idx;
    uint32_t expert_id;      // UINT32_MAX for non-expert weights
    uint32_t rows;
    uint32_t cols;
    DType dtype;
    uint32_t owner_device;   // placement policy, not math identity
};
```

**Memory note:** The compile-time function registry is not the HBM problem. Kernels add code
size; weights and activation arenas consume model-scale memory. Phase 5 should therefore
optimize weight placement, not worry about registering all needed `FuncType`s. For MoE models,
full expert replication on every GPU should not be the default. Load the prototype-required
layer/expert subset first, and keep placement metadata capable of sharding later.

---

### 5.0-G: Dtype Policy

**What:** Add an explicit dtype enum to model, tensor, and weight metadata.

**What for:** The current compute path is mostly `float*`, but real checkpoints commonly
store BF16 or FP16 tensors, and future quantized checkpoints require more metadata. Even if
the prototype converts everything to F32 for simplicity, the loader should not erase source
dtype knowledge.

**How:**
```cpp
enum class DType : uint8_t {
    F32,
    F16,
    BF16,
    I8,
    Q4,
    Unknown,
};
```

Prototype rule: source `BF16`/`F16` may be converted to `F32` on load; descriptors still
record both source dtype and resident dtype. Quantized dtypes remain post-5.5.

---

### 5.0-H: Static Batching Metadata

**What:** Make batch metadata explicit while implementing only `batch=1` first.

**What for:** Batching flexibility becomes painful if tensor shape is assumed to be just
`[seq, hidden]`. Even a fixed small batch wants row offsets, sequence lengths, and per-sequence
status. Continuous batching is deferred, but static batch shape should not require an ABI
rewrite later.

**How:**
- Extend `BatchContext` with `batch_size`, `seq_lens[]`, and row offsets within activation
  tensors.
- Prototype sets `batch_size = 1`.
- Fixed small batches can reuse the same descriptors before KV-cache-backed continuous batching
  is implemented.

**Boundary:** This is not continuous batching. No dynamic admission, no per-request KV slot
recycling, no decode scheduler. Those remain Phase 5.5-E.

---

### 5.0-I: Stripe-Priority Dispatch Ordering and Multi-Producer Dependencies

**What:** Two related scheduling concerns that surface as soon as one GEMM's output feeds the
next GEMM. (1) A host-side **emission-order policy** so a producer stage's tiles complete in
the order that unblocks the most downstream tiles soonest. (2) A **multi-producer dependency**
extension so a two-input op (e.g. `S = Q·Kᵀ`) can wait on stripes from two different producer
stages — the current dependency model is strictly linear and cannot express this.

**Background — what already exists (do not rebuild):** The stripe-level scoreboard is already
live. `StageDependency = {TileLocal, RowStripe, CrossStripe, FullBarrier}` (`buffer_types.cuh`),
per-stage `stage_row_finished[stage][row]` / `stage_col_finished[stage][col]` counters, and
`IsWaitingJobReady` (`scheduler_daemons.cu`) which pops a parked job the moment its producer
stripe is complete. Stage-1+ jobs park in `ScoreBoard::waiting_list`; `ScoreBoardWatcher` →
`PromoteReadyWaitingJobs` promotes them into per-worker `PromotionQueue`s (drained before the
main `JobQueue`). The dependency *test* exists; the two items below are the *ordering policy*
on top of it and the *multi-source* extension underneath it.

#### 5.0-I.1 — Emission-order policy (low risk, JobIssuer-only)

To compute output tile (i,j) of the next GEMM `C = A·B`, you need **row-stripe i of A** and
**col-stripe j of B**. So the order in which a *producer* stage's tiles finish determines how
early downstream tiles unblock. With `N_WORKERS_PER_DEVICE` workers draining a FIFO in parallel,
emission order does not strictly serialize completion, but it *biases the completion rate* of
whole stripes — enough to shorten the cross-stage critical path.

**The rule (complete for transformer dataflow):**

> **Emit a producer's tiles row-major if its output is a *left* operand downstream;
> column-major if its output is a *right* operand downstream.**

This single rule covers all three consumption shapes:

| Step-2 shape | What unblocks a step-2 tile | Step-1 emission order |
|---|---|---|
| step-1 output is step-2's **left** operand | a completed **row**-stripe | **row-major** |
| step-1 output is step-2's **right** operand | a completed **col**-stripe | **column-major** |
| step-2 = matmul of **two** step-1 outputs | left's row-stripe + right's col-stripe | the matmul that produced the **left** → row-major; the one that produced the **right** → column-major |

The third row needs no special handling because the two operands come from **two different
producer matmuls**, each with a single downstream role. Each producer optimizes its own axis;
there is no conflict.

**The one case the rule does not cover** — a *single* output consumed as a left operand by one
matmul **and** a right operand by another (a fan-out conflict). Only then would a blended
"L-shaped" emission order (emit row k and col k together so row-stripe k and col-stripe k both
close at step k) be needed, at the cost of each stripe closing later than under single-axis
priority. **This pattern does not occur in standard transformer dataflow** — activations are
almost always left operands; the right-operand activations (`K` in `Q·Kᵀ`, `V` in `P·V`) each
come from their own projection and are not reused as a left operand elsewhere. Recorded only so
a future non-transformer graph does not silently hit it.

**Predictability — fully host-schedulable.** The tile graph is static given matrix dims + tile
sizes, so JobIssuer knows every (row,col) tile and the downstream operand role before emission.
The axis choice is a property of the producer stage, derived from its consumer's operand role;
it is **orthogonal** to the `StageDependency` value (which gates readiness) and lives entirely in
emission order. MoE does **not** break this: token→expert routing is data-dependent only in
*how many* row-blocks an activation matrix has, never in *which axis* a matrix is ordered by —
that axis comes from the matrix's static operand role (routed activations = left, expert weights
= right). JobIssuer reads `BatchContext.n_tokens_per_expert` (after routing, before emission), so
by emit time the count is known; the ordering rule is unaffected by routing outcome.

**How:**
- Add a 1-byte `EmitOrder` tag to `StageDirective` using the existing free `reserved0` byte
  (currently `uint8_t reserved0` at `buffer_types.cuh:76`; `static_assert(sizeof(StageDirective)
  == 20)` is preserved — no ABI growth):
  ```cpp
  enum class EmitOrder : uint8_t { RowMajor, ColMajor, LShaped };
  // StageDirective: replace `uint8_t reserved0;` with `EmitOrder emit_order;`
  ```
- Host sets `emit_order` when building the `PipelineDescriptor`, derived from the downstream
  consumer's operand role for this stage's output.
- JobIssuer's tile-emission loop (`scheduler_daemons.cu` ~line 403, where `j.stage_idx` is set)
  orders enqueues by the tagged axis instead of a fixed traversal.

**Risk:** Low. Pure emission-order change + 1 repurposed byte. No kernel change, no scoreboard
change. Can land independently and incrementally (default `RowMajor` = current behavior is
already row-stripe-friendly).

#### 5.0-I.2 — Multi-producer dependency (HIGH refactor risk; structural)

**The gap:** The readiness test assumes a **linear chain** — `IsWaitingJobReady` computes
`prev_stage = stage_idx - 1` (single source) and `CrossStripe` checks the row **and** col of
*that one* stage (`scheduler_daemons.cu:556-571`). A two-input op whose operands come from **two
different** producer stages — `S = Q·Kᵀ` (Q from one projection stage, K from another), SwiGLU
(`gate` and `up` from two GEMMs), residual add (sublayer out + residual) — needs "row-stripe of
stage A **and** col-stripe of stage B." The current model **cannot express** this.

5.0-C adds `Job.secondary_input` (the *pointer* to the second operand) but does **not** add its
*dependency*. So a two-input op today would either over-synchronize (FullBarrier on the single
prev_stage) or read a not-yet-produced secondary input. This item closes that.

**How (design; implement when the first two-input op lands — FlashAttn 5.3 fuses QKV and sidesteps
it, so the first real consumer is likely SwiGLU/residual in 5.1/5.5-C):**
- Carry a **second source-stage index** for stage-1+ jobs (and optionally a per-operand axis):
  e.g. `uint8_t primary_src_stage`, `uint8_t secondary_src_stage` on `Job` (or in the
  `StageDirective` stage binding), replacing the implicit `stage_idx - 1`.
- Extend `IsWaitingJobReady` to AND the readiness of both sources, each against its own axis:
  primary's row-stripe **and** secondary's col-stripe (for a `Q·Kᵀ`-shaped consumer), or both
  tile-local (for element-wise SwiGLU/residual).
- Keep the single-source linear path as the default (`secondary_src_stage == UINT8_MAX` → behave
  exactly as today). Backward compatible.

**Why high refactor risk:** This touches the readiness predicate every parked job passes through
and the `Job`/`StageDirective` source-stage encoding. Adding it after multiple two-input ops are
already wired = re-touching every two-input stage's construction and the watcher simultaneously.
Deciding the encoding now (even if the predicate extension lands with the first consumer) keeps it
a localized change. Note this also generalizes the pipeline from a strict chain toward a small
static DAG — keep it *static* (host-declared edges), not a dynamic graph runtime.

**Dependency:** 5.0-C (secondary_input pointer must exist before its dependency is meaningful).
Pairs with 5.0-I.1 (the per-operand axis tag is shared between emission ordering and the
multi-source readiness check).

---

## Phase 5.1 — Func Registry Expansion

New `FuncType` kernels + `REGISTER_WORKER` entries. No architectural changes required, but
Phase 5.0 (specifically 5.0-B and 5.0-C) should land first so kernels are written correctly
from the start.

---

### 5.1-A: RMSNorm / LayerNorm

**What:** `FuncType::RMSNorm` (LLaMA-style) and optionally `FuncType::LayerNorm` (GPT-style).

**What for:** Every transformer layer requires a norm operation before attention and before
FFN. Without it, pre-activation values grow unbounded — output is mathematically incorrect
even if pipeline dispatch is working.

- **RMSNorm** (LLaMA, Mistral): `out[i] = x[i] / sqrt(mean(x^2) + eps) * gamma[i]`
  — no mean subtraction, no beta. Used by LLaMA-2, Mistral, Gemma.
- **LayerNorm** (GPT-2, BERT): `out[i] = (x[i] - mean) / sqrt(var + eps) * gamma[i] + beta[i]`
  — full normalization with mean subtraction and additive bias.

**How:**
- One thread per row. Each thread reduces its row (sum of squares for RMSNorm; mean + variance
  for LayerNorm), then writes normalized + scaled output.
- `gamma` (and `beta` for LayerNorm) read from `job->secondary_input` (5.0-C). When
  `secondary_input == nullptr`, skip scale/shift (useful for ablation testing).
- `NormParams.norm_eps` carries the epsilon. `NormParams.vector_width` carries the row width
  (d_model), using the runtime dimension from 5.0-B.
- Threads beyond `tile_height` return early (same pattern as Softmax).

**Dependency:** 5.0-B (runtime col_dim), 5.0-C (secondary_input for gamma/beta).

---

### 5.1-B: SiLU / SwiGLU

**What:** `FuncType::SiLU` (already in enum, kernel likely a stub) and `FuncType::SwiGLU`.

**What for:** LLaMA FFN uses SwiGLU activation:
`FFN(x) = SwiGLU(gate_proj(x), up_proj(x)) × down_proj` where
`SwiGLU(gate, up) = SiLU(gate) * up` element-wise.

SiLU alone: `out[i] = x[i] * sigmoid(x[i])` — pure element-wise, no secondary input.

SwiGLU: needs two inputs (gate tensor + up tensor) → `job->input` = gate,
`job->secondary_input` = up (5.0-C required).

**How:**
- SiLU: per-element `x / (1 + exp(-x))`. One thread per multiple elements for coalescing.
- SwiGLU: read `input[i]` (gate) and `secondary_input[i]` (up), write
  `output[i] = (gate / (1 + exp(-gate))) * up`.
- Both are embarrassingly parallel; use `t.linear_id + stride` grid-stride loop.

**Dependency:** 5.0-C (secondary_input) for SwiGLU. SiLU can land without it.

---

### 5.1-C: RoPE

**What:** `FuncType::RoPE` — applies Rotary Position Embeddings to Q and K tensors.

**What for:** LLaMA positional encoding. Unlike learned embeddings, RoPE is a geometric
rotation applied to query and key vectors before attention. Required for attention to be
position-aware.

**How:**
- Input shape: `[seq_len, n_heads, d_head]` (or equivalently `[seq_len, d_model]` then
  reshape implicitly in kernel).
- Per 2-element pair `(x_{2i}, x_{2i+1})` at position `pos`:
  `theta_i = pos / 10000^(2i/d_head)`
  `out_{2i}   = x_{2i} * cos(theta_i) - x_{2i+1} * sin(theta_i)`
  `out_{2i+1} = x_{2i} * sin(theta_i) + x_{2i+1} * cos(theta_i)`
- `pos` comes from `Job` — needs a position ID field. Options:
  1. Add `uint32_t pos_id` to `Job` struct (1 field, low cost, clean).
  2. Pack `pos_id` into `KernelParams.act.alpha` cast to uint32_t (hack, avoid).
  Option 1 preferred; add alongside 5.0-C changes.
- Precompute `cos`/`sin` table on host at model load; pass as `secondary_input`
  (avoids computing transcendentals per-token on GPU).

**Dependency:** 5.0-B (d_head from runtime dims), 5.0-C (cos/sin table via secondary_input).

---

### 5.1-D: Embedding Lookup (Gather)

**What:** `FuncType::Gather` — map integer token IDs to embedding vectors.

**What for:** First operation in every forward pass. Converts `[seq_len]` integer token IDs
to `[seq_len, d_model]` float vectors via indexed lookup into the embedding table
`[vocab_size, d_model]`.

**Boundary:** Tokenization is separate from embedding. The tokenizer performs the
dictionary-like conversion from text to token IDs and stays host-side/deferred. The GPU
embedding kernel is only a gather from an already-loaded weight matrix.

**How:**
- Input: `job->input` interpreted as `int32_t[]` token IDs, length `seq_len`.
- Weight: embedding table `float[vocab_size][d_model]` from `WeightPool` (5.0-D).
- Output: `float[seq_len][d_model]`.
- One thread block per output row. Each thread copies a contiguous chunk of one embedding
  vector. Coalesced if threads within a block cover adjacent `d_model` columns.
- Bounds check: `token_id < vocab_size` — clamp or assert.

**Note on type mismatch:** `job->input` is `const float*` but Gather needs `int32_t*`.
Options:
1. Reinterpret cast in kernel (`reinterpret_cast<const int32_t*>(job->input)`).
   Valid so long as the host populates the buffer with integer-typed data.
2. Add `const void* raw_input` to Job for non-float inputs (over-engineering for prototype).
Option 1 is acceptable for prototype.

**Dependency:** 5.0-B (d_model runtime dim), 5.0-D (WeightPool for embedding table).

---

## Phase 5.2 — Weight System

Host-side only. No GPU kernel changes. Populates the WeightPool (5.0-D) with actual model
weights from a checkpoint file and maps weight tensor names to WeightSlot indices.

The weight system has two layers:
- A **generic TAPID layer**: `ModelConfig`, `WeightRole`, `WeightSlot`, placement metadata,
  dtype policy, and device transfer.
- A **model adapter layer**: checkpoint-specific tensor names and graph conventions mapped
  into generic TAPID roles.

The first adapter should target the local DeepSeek-v2-lite checkpoint. That gives Phase 5 a
real MoE testbed while keeping the core engine architecture-neutral.

---

### 5.2-A: ModelConfig Parser

**What:** Parse HuggingFace `config.json` to populate `ModelConfig` struct.

**What for:** `config.json` is the standard model metadata file shipped alongside every
HuggingFace checkpoint. It contains `hidden_size` (= d_model), `num_attention_heads`,
`intermediate_size` (= d_ffn), `num_hidden_layers`, `vocab_size`, `rms_norm_eps`, etc.

**How:**
- Lightweight JSON parser. Options:
  1. `nlohmann/json` — header-only, single-file include, well-known.
  2. Hand-rolled (just need 6-8 integer/float fields) — ~100 lines, no dependency.
  Prefer option 1 for maintainability; add as a submodule or vendor copy.
- Map HuggingFace field names to `ModelConfig` fields (`hidden_size`, `intermediate_size`,
  `num_attention_heads`, `num_hidden_layers`, etc.) through adapter-specific normalization.
- Keep fields for MoE metadata when present: number of experts, top-k routing, routed expert
  intermediate size, shared experts, and router dtype/shape.

---

### 5.2-B: safetensors Loader

**What:** Parse `.safetensors` checkpoint, copy named tensors into `WeightPool` on device,
populate a name→WeightSlot index table.

**What for:** safetensors is the HuggingFace standard format for model weights. LLaMA-2,
Mistral, Gemma, and most recent open models distribute weights in this format. It has a
well-specified binary layout with no external parser dependency.

**How — format overview:**
```
[header_len: uint64_le]
[header: UTF-8 JSON, header_len bytes]
[tensor data: raw bytes, back-to-back]
```
Header JSON maps tensor name → `{dtype, shape, data_offsets: [start, end]}`.

- Open file, read `header_len`, parse JSON header.
- For each expected weight name (Q/K/V/O proj, FFN up/gate/down, RMSNorm gamma, embedding):
  1. Look up in header → get `dtype`, `shape`, `data_offsets`.
  2. Validate dtype = `F32` (or `BF16` — convert to F32 if needed for prototype).
  3. Compute `rows = shape[0], cols = shape[1]` (1D tensors: rows = shape[0], cols = 1).
  4. Call `WeightPool::Alloc(rows, cols)` → get `byte_offset`.
  5. `mmap` or `pread` the tensor bytes from the file.
  6. `cudaMemcpy` to `(uint8_t*)pool.base + byte_offset`.
  7. Record `WeightSlot{byte_offset, rows, cols}` in a `std::map<std::string, WeightSlot>`.

**Weight name table (example LLaMA-style convention):**
```
model.layers.{i}.self_attn.q_proj.weight     → Q projection for layer i
model.layers.{i}.self_attn.k_proj.weight     → K
model.layers.{i}.self_attn.v_proj.weight     → V
model.layers.{i}.self_attn.o_proj.weight     → output projection
model.layers.{i}.mlp.gate_proj.weight        → FFN gate
model.layers.{i}.mlp.up_proj.weight          → FFN up
model.layers.{i}.mlp.down_proj.weight        → FFN down
model.layers.{i}.input_layernorm.weight      → pre-attention RMSNorm gamma
model.layers.{i}.post_attention_layernorm.weight → pre-FFN RMSNorm gamma
model.embed_tokens.weight                    → token embedding table
model.norm.weight                            → final RMSNorm gamma
lm_head.weight                               → output logit projection
```

Do not hardcode this table in core runtime. It belongs in an adapter manifest.

**BF16 handling:** LLaMA-2 weights are BF16 in official HuggingFace releases.
For prototype: convert BF16 → F32 on CPU before `cudaMemcpy`. Later phase can add
native BF16 kernel variants (Gap 14 / quantization territory).

---

### 5.2-C: Model Adapter Manifest

**What:** A manifest that maps checkpoint tensor names and model-specific graph semantics
to generic TAPID `WeightRole`s and stage templates.

**What for:** Architecture neutrality. The core engine should know "Q projection" or "MoE
expert up projection," not `model.layers.0.self_attn.q_proj.weight` or a DeepSeek-specific
name. The adapter is the compatibility boundary.

**How:**
- Start with a simple C++/Python manifest structure loaded at model init.
- For each checkpoint tensor: `{name, role, layer_idx, expert_id, expected_shape}`.
- For graph construction: declare stage templates using generic roles.
- DeepSeek-v2-lite adapter can be handwritten first; general HF auto-detection can come later.

---

### 5.2-D: MoE Expert Placement Manifest

**What:** Placement metadata for MoE expert weights: which experts are loaded, where they
reside, and whether helper devices may request/migrate them.

**What for:** DeepSeek-v2-lite is useful specifically because it is MoE-shaped. Loading all
experts on all GPUs would hide the expert-parallel coordination behavior TAPID was built to
exercise and would waste HBM. Prototype loading should support a subset of experts and a
non-replicated placement policy.

**How:**
- Record `{layer_idx, expert_id, role, owner_device, resident_state}`.
- Let dense weights be replicated or placed once, independent of expert placement.
- Let routed expert weights participate in existing EP/help machinery after their identity
  is mapped through `WeightRole`.
- Benchmark balanced and skewed routing later in Phase 5.6.

---

### 5.2-E: GGUF Loader (deferred, optional)

**What:** Parse GGUF format checkpoints (llama.cpp ecosystem).

**What for:** GGUF covers quantized weights (Q4_K_M, Q8_0, etc.) and is the primary
distribution format for llama.cpp-compatible models. Broader model compatibility.

**Why deferred:** More complex binary format; quantized dtypes require dequant kernels
(Gap 14). Defer until safetensors path is validated end-to-end.

---

## Phase 5.3 — Attention (FlashAttn)

The architecturally hardest sub-phase and the only real prototype blocker (Gap D).

---

### 5.3-A: FlashAttn Kernel

**What:** `FuncType::FlashAttn` — fused multi-head attention kernel implementing Flash
Attention 2 algorithm.

**What for:** Standard attention has two problems that require architectural changes to fit
into TAPID's execution model:

1. **Tile-independence violation.** TAPID workers can steal tiles from each other — the
   cross-GPU load balancing daemons (HelpRequester/HelpProvider) rely on the invariant that
   any tile of any job can be executed by any worker independently. Standard softmax breaks
   this: computing `softmax(QK^T)` requires knowing the row maximum and sum over the full
   sequence, so a worker that only sees a tile cannot produce a correct partial result.
   FlashAttn fixes this via online softmax: the fused kernel accumulates running max and
   sum internally and emits one complete, normalized output tile. From the pipeline's
   perspective it is a single atomic Job — tile-independence is restored. The HelpRequester/
   HelpProvider daemons do not need to change; they just continue stealing tiles as usual.
2. **Fan-out problem.** Separate Q/K/V projections would require three Gemm stages all
   reading the same `[seq, d_model]` input simultaneously — the current linear pipeline
   has no fan-out primitive. Fused QKV inside FlashAttn eliminates the fan-out entirely.
3. **O(seq) HBM memory.** No full `[seq, seq]` materialization; tiled SRAM blocking.

**Input/output contract:**
- `job->input`: token activations `float[seq_len, d_model]`
- Weight access via `WeightPool` (5.0-D): fused `W_QKV [d_model, 3 * d_head]` + `W_O [d_head, d_model]`
- `job->output`: `float[seq_len, d_model]`
- `GemmParams.k_dim = d_model`, `GemmParams.n_dim = d_model` (runtime dims from 5.0-B)
- Page table pointer for KV cache: `nullptr` at prototype stage; paged path activated in 5.5-A.

**Algorithm outline (Flash Attention 2):**
```
For each query block Q_i (tile of seq_len rows):
  Load Q_i from input × W_Q
  Initialize output accumulator O_i = 0, running max m_i = -inf, running sum l_i = 0
  For each key-value block K_j, V_j:
    Compute S_ij = Q_i × K_j^T / sqrt(d_head)   (local attention scores, fits in SRAM)
    m_ij = rowmax(S_ij)
    Update running max: m_new = max(m_i, m_ij)
    Rescale: O_i = O_i * exp(m_i - m_new) * l_i; l_i = l_i * exp(m_i - m_new)
    Compute P_ij = exp(S_ij - m_ij)
    l_i += rowsum(P_ij)
    O_i += P_ij × V_j   (from input × W_V)
    m_i = m_new
  O_i /= l_i   (normalize)
Write O_i × W_O → output
```

**Implementation notes:**
- Block size: `BLOCK_Q = 64` rows, `BLOCK_KV = 64` rows (fits in SRAM with d_head ≤ 128).
- Shared memory: `sQ[BLOCK_Q][d_head]` + `sK[BLOCK_KV][d_head]` + `sV[BLOCK_KV][d_head]`
  + accumulators. Dynamic shared memory needed if d_head is runtime (5.0-B dependency).
- Causal masking: `S_ij[r][c] = -inf` where `c > r + query_block_start` — standard for
  autoregressive models.
- Multi-head: outer loop over `n_heads`; each head is independent.

**Architecture note for paged KV (5.5-A):** FlashAttn inner KV loop currently iterates
over a dense `[seq_len, d_head]` K/V buffer. For paged KV, replace this with a page table
walk: `page_table[block_idx]` → physical pointer, then load `block_size` rows. The outer
kernel structure is identical; only the K/V pointer resolution changes. Design the inner
loop to accept a `KVPageTable* pgt` pointer — `nullptr` means dense (prototype), non-null
means paged.

**Dependency:** 5.0-B (runtime d_model, d_head, d_ffn), 5.0-D (WeightPool for QKV+O weights),
5.2-B (weights actually loaded). Can be prototyped with random weights before 5.2.

---

## Phase 5.4 — End-to-End Integration

Wire all sub-phases together. Produce a stable single-layer runtime path with real weights
and a clear output contract. Deep numerical validation and benchmarking move to Phase 5.6.

---

### 5.4-A: Single-Layer Forward Pass Smoke Test

**What:** Integration test running one complete transformer layer:
```
Embed → RMSNorm → FlashAttn → RMSNorm → FFN (Gate + Up → SwiGLU → Down)
```
With real weights from the chosen testbed checkpoint.

**What for:** Validates the mechanical stack: config parse → WeightPool load → adapter
manifest → pipeline stage construction → GPU dispatch → result fetch.

**How:**
- Host: load config + layer 0 weights via safetensors loader (5.2-B) and adapter manifest
  (5.2-C).
- Host: construct 7-stage PipelineDescriptor:
  `[Gather, RMSNorm, FlashAttn, RMSNorm, Gemm(gate), Gemm(up), SwiGLU, Gemm(down)]`
  with appropriate FullBarrier placements.
- Submit token ID sequence; fetch float output.
- Verify shape, finite values, deterministic output for fixed weights and tokens.
- Exact reference comparison is Phase 5.6-A.

---

### 5.4-B: Minimal Python Inference API

**What:** `tapid.Model(checkpoint_path)` → `model.forward(token_ids: list[int]) → logits: np.ndarray`

**What for:** Hides pipeline construction and weight loading behind a single API call.
Makes the prototype usable without deep internals knowledge.

**How:**
- `Model.__init__`: parse config.json → `ModelConfig`; load weights → `WeightPool`;
  construct and submit `PipelineDescriptor` via existing `DaemonClient.set_pipeline`.
- `Model.forward`: call `DaemonClient.submit(token_ids as float reinterpret)`, call
  `DaemonClient.fetch()`, reshape output to `[seq_len, vocab_size]` logits.
- Thin wrapper; no new C++ code. Pure Python over `DaemonClient`.

---

### 5.4-C: DeepSeek-v2-lite Prototype Adapter

**What:** A concrete adapter for the local DeepSeek-v2-lite checkpoint.

**What for:** Provides a realistic lightweight MoE testbed. This exercises model config
normalization, safetensors loading, routed expert placement, and EP/help coordination.

**How:**
- Adapter maps DeepSeek checkpoint names to generic `WeightRole`s.
- Adapter records MoE routing metadata needed by TAPID, but TAPID core remains generic.
- Prototype may start with one layer and a small expert subset.
- Dense-only fallback path is acceptable for first bring-up; routed experts are needed before
  declaring Phase 5 useful for TAPID's EP story.

---

## Phase 5.5 — Production Extensions (Deferred)

Explicitly deferred. Not needed for prototype. Documented here so that when the time comes,
the extension path is clear and no prototype decision has closed the door.

---

### 5.5-A: KV Cache (Gap A)

**What:** Persistent K/V buffers per sequence across autoregressive decode steps. Pages
are fixed-size physical HBM blocks mapped to a contiguous virtual address range via CUDA
VMM API (`cuMemCreate`, `cuMemMap`, `cuMemAddressReserve`).

**What for:** Without KV cache, every decode step recomputes attention over the full
sequence (O(n²) compute, O(n) memory). KV cache reduces each step to O(n) compute by
caching past K/V projections.

**Why deferred:** Prototype recomputes full sequence per step. Wasteful but correct for
feasibility testing.

**Architecture design (must not be closed by prototype):**

```cpp
// Physical block (fixed size, e.g. 16 tokens × d_head × 2 × sizeof(float)):
struct KVBlock {
    uint32_t block_id;
    // physical HBM page, allocated via cuMemCreate
};

// Per-sequence page table (host-managed, device-readable):
struct KVPageTable {
    float**  pages;           // device-side pointer-to-pointer table
    uint32_t n_blocks;        // allocated so far
    uint32_t block_size;      // tokens per block (e.g. 16)
};
```

FlashAttn kernel inner loop must accept `KVPageTable* pgt` (nullptr = dense prototype path).
This is the one interface the prototype must leave open (see 5.3-A architecture note).

VMM approach rationale: `cuMemCreate` allocates fixed-size physical chunks (2MB pages on
H200). `cuMemMap` maps non-contiguous physical chunks to a reserved contiguous VA range.
Kernel sees a contiguous pointer; physical layout is paged. Fragmentation is impossible at
the CUDA VMM level — each chunk is independent. `~300 lines` for the allocator.

---

### 5.5-B: Transformer Layer Loop (Gap B)

**What:** `n_layers`-deep forward pass with per-layer weight pointers.

**What for:** Full model depth. LLaMA-2-7B has 32 layers; current flat `PipelineDescriptor`
(16 stages) handles one layer.

**How:** `JobIssuer` gains a layer-loop primitive: outer loop over `n_layers`, inner loop
over pipeline stages. Per-layer weight slot index table in `DeviceConfig`:
`layer_weights[layer_idx][proj_idx] → WeightSlot`. No change to kernel dispatch.

**Prototype note:** `MAX_PIPELINE_STAGES = 16` is sufficient for one layer (7-8 stages).
Increase to handle deeper pipeline when layer loop is added.

---

### 5.5-C: Residual Connections (Gap C)

**What:** `FuncType::Add` — element-wise add of two tensors.

**What for:** Standard skip connections in all production transformer architectures.
`out = sublayer_output + residual_input`.

**How:** One new kernel. `job->input` = sublayer output, `job->secondary_input` = residual
(5.0-C required). `StageDependency::TileLocal` (fully independent). ~20 lines.

**Prototype note:** Prototype omits residuals by design (validates dispatch substrate only).
Having 5.0-C in place means this is a 1-day add when needed.

---

### 5.5-D: Autoregressive Decode Loop (Gap E)

**What:** Host-side generation loop emitting one token per step.

**What for:** Actual text generation. `generate(prompt_ids) → token_ids[]`.

**How:** Host loop:
```python
while not eos:
    logits = model.forward(all_tokens_so_far)
    next_token = sample(logits[-1])   # argmax or top-k/top-p
    all_tokens_so_far.append(next_token)
    if next_token == EOS_TOKEN_ID: break
```
No GPU architecture change. New Python wrapper.

**What for (sampling kernels, Gap 10):** argmax is ~50 lines. top-k / top-p sampling is
host-side on the logits vector; no GPU kernel needed for prototype throughput levels.

---

### 5.5-E: Continuous Batching (Gap G)

**What:** Serve multiple sequences simultaneously in one GPU pass.

**What for:** Production throughput. Single-sequence prototype wastes GPU utilization.

**How:** Per-sequence `{seq_pos, is_complete, kv_slot}` metadata in `BatchContext`.
Dynamic slot management: completed sequences release KV pages; new sequences fill vacated
slots. Tied to 5.5-A (KV cache required for efficient batching).

---

## Phase 5.6 — Correctness and Benchmark Harness

Phase 5.6 is the evidence phase. Phase 5 builds the substrate; Phase 5.6 proves where it is
correct and where it is actually faster.

### 5.6-A: Golden Reference Harness

**What:** Compare TAPID outputs against a trusted reference at kernel, subgraph, and layer
levels.

**What for:** Attention, RoPE, normalization, and MoE routing bugs can produce plausible but
wrong tensors. A small reference harness prevents silent math drift while the runtime evolves.

**How:**
- Use PyTorch/Transformers or a model-specific reference for the selected checkpoint.
- Compare intermediate tensors where possible: embedding, norm, Q/K/V or attention output,
  FFN output, final hidden/logits.
- Track max absolute error and relative error by dtype.
- Start with FP32. Lower precision tolerances are defined only after BF16/F16 kernels exist.

### 5.6-B: Kernel Microbenchmarks

**What:** Measure individual kernels in isolation: GEMM, Gather, RMSNorm, RoPE, SwiGLU,
FlashAttn.

**What for:** TAPID's persistent daemon removes some launch/orchestration overhead, but raw
kernel quality still matters. Custom GEMM/attention may lose to cuBLASLt or production
FlashAttention if the kernels are naive.

**How:** Fixed shapes from `ModelConfig`, repeatable warmup/measurement loops, H200 timing
via CUDA events or device-side timing counters.

### 5.6-C: Pipeline Benchmarks

**What:** Measure whole graph execution: one layer first, then repeated layers once 5.5-B
exists.

**What for:** TAPID's likely advantage is not one isolated kernel. It is persistent execution,
reduced host orchestration, device-side scheduling, fewer sync points, and EP coordination.

**How:**
- Compare help system on/off.
- Compare barrier placements.
- Compare prefill sequence lengths.
- Separate data transfer time from GPU-resident execution time.

### 5.6-D: MoE / EP Coordination Benchmarks

**What:** Benchmark expert routing under balanced and skewed token-to-expert distributions.

**What for:** TAPID's EP coordination should matter most when expert load is imbalanced and
helper devices can absorb hotspots. DeepSeek-v2-lite is the first useful testbed for this.

**How:**
- Synthetic router outputs first: balanced, single-hotspot, multi-hotspot.
- Real router outputs later from the model adapter.
- Measure helper activation, migration cost, drain time, throughput, and tail latency.

### 5.6-E: Baseline Comparison

**What:** Compare TAPID against reasonable baselines.

**What for:** Avoid overclaiming. Persistent kernels avoid normal launch overhead, but modern
engines also use CUDA Graphs, fused kernels, cuBLASLt, and optimized attention.

**How:**
- PyTorch eager for basic correctness/perf sanity.
- PyTorch compiled/CUDA Graph path where convenient.
- Existing inference engines only where model support and measurement scope are fair.
- Report where TAPID wins: orchestration overhead, irregular MoE routing, help-system load
  balance, or full pipeline latency.

---

## Invariants to Preserve

All invariants from prior phases remain in force:

- Device state accessed through `__constant__ DeviceConfig d_config` — no kernel arguments.
- Pinned-mapped buffers for all host↔GPU shared state.
- `thread_scope_system` atomics for cross-device and host-visible flags.
- `thread_scope_device` atomics for block-local state.
- `__threadfence_system()` before any status publish visible to host or peer GPUs.
- P2P writes for GPU↔GPU direct state transitions.
- `KernelParams` union must not grow beyond `uint32_t raw[4]` without updating
  `static_assert(sizeof(StageDirective) == 20)` and the IPC wire protocol.

New invariants added in Phase 5:

- `ModelConfig` is the sole source of runtime dimension constants. No new hardcoded
  dimension literals in kernel code after 5.0-B lands.
- `WeightPool` is bump-only during inference. No mid-inference free. Reset only at model unload.
- `TensorDesc` carries actual runtime shape. Compile-time constants are capacity limits,
  not model dimensions.
- `WeightRole`/`WeightId` carry math identity. `expert`/owner device carries placement and
  EP coordination identity.
- Dtype is explicit in model, tensor, and weight metadata. Prototype conversion to F32 must
  not erase source dtype metadata.
- Core runtime is architecture-neutral. Model-specific tensor names and routing conventions
  stay in adapters/manifests.
- `Job.secondary_input` == nullptr in all pre-5.1 kernel paths. Kernels must guard all
  `secondary_input` reads with a nullptr check.
- FlashAttn inner KV loop must accept `KVPageTable* pgt`; pass nullptr at prototype stage.
  Do not hardcode dense-array assumption into the loop structure.
- Producer emission order is keyed on the downstream operand role: row-major if the output is a
  left operand, column-major if a right operand (5.0-I.1). This is orthogonal to `StageDependency`
  and must not be conflated with it.
- The cross-stage dependency model is no longer assumed strictly linear: any op whose operands
  come from two different producer stages must declare both source stages explicitly; the
  `stage_idx - 1` single-source path is the backward-compatible default only (5.0-I.2).
