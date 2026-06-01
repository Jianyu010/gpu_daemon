# Phase 5 — Engine Building: Progress

**Overall status: IN PROGRESS**
Last updated: 2026-06-01

Prerequisite: Phases 1–4.5 and Phase 4B in-tree CoordSystem scope complete (dispatch,
pipeline, RuntimeConfig, IPC socket, Python client, device-initiated CoordSystem).
Main branch at `cc73492` after the Phase 4B CoordSystem merge. Node_H200 verification
for Phase 4.5/4B is recorded in the prior phase progress docs (L20X `sm_89`, CUDA 13.0,
3× GPU used by `N_DEVICES=3`).

Phase 5 engine-building code has not landed yet except for pre-existing activation
coverage such as `FuncType::SiLU`. The remaining open items below are the gap-closing
work needed for a minimal single-layer inference engine.

See [GOVERNANCE.md](GOVERNANCE.html) for full design rationale of each item.

---

## Phase 5.0 — Structural Foundations

No functional output. Architecture safety changes. Required before any transformer code.

| Item | Description | Status | Notes |
|------|-------------|--------|-------|
| **5.0-A** | `ModelConfig` struct (d_model, n_heads, d_head, d_ffn, n_layers, vocab_size, seq_len_max, norm_eps) | `[ ]` open | New file `include/model_config.h`; add ptr to `DeviceConfig` |
| **5.0-B** | Runtime kernel dims — `k_dim`/`n_dim` in `GemmParams`; `col_dim` in softmax; remove `EXPERT_DIM_0/1` from kernel loops | `[ ]` open | Touches `gemm.cu`, `softmax.cu`, all `StageDirective` construction sites |
| **5.0-C** | `Job.secondary_input = nullptr` field | `[ ]` open | One-line struct change; verify all existing test builds pass unchanged |
| **5.0-D** | Heterogeneous `WeightPool` (bump allocator + per-slot `{byte_offset, rows, cols}`) | `[ ]` open | Replaces `ExpertMapLocal` homogeneous alloc in `device_agent.cu` |
| **5.0-E** | Minimal `TensorDesc` / activation arena — `{slot, dtype, rows, cols, stride, role}` for named intermediate tensors | `[ ]` open | Keeps prototype graph from being hardcoded to one linear matrix stream |
| **5.0-F** | Runtime `WeightId` / `WeightRole` table and stage-to-weight binding | `[ ]` open | Separates model weights from old `expert` identity; required for Q/K/V/O, FFN, norm, embedding, MoE experts |
| **5.0-G** | Dtype policy enum (`F32`, `F16`, `BF16`, later quantized) | `[ ]` open | Prototype may compute in F32, but loader and descriptors must preserve source dtype |
| **5.0-H** | Static-batch metadata in `BatchContext` (`batch_size`, per-sequence row offsets) | `[ ]` open | Implement `batch=1` first; ABI should not block fixed small batches later |

---

## Phase 5.1 — Func Registry Expansion

New kernels. Depends on 5.0-B (runtime dims) and 5.0-C (secondary_input) being landed first.

| Item | Description | Status | Notes |
|------|-------------|--------|-------|
| **5.1-A** | `FuncType::RMSNorm` kernel (+ optional `FuncType::LayerNorm`) | `[ ]` open | Per-row reduction; gamma via `secondary_input` |
| **5.1-B-i** | `FuncType::SiLU` — element-wise `x * sigmoid(x)` | `[x]` done | Enum, dispatch case, Python ABI mirror, and CUDA kernel already exist |
| **5.1-B-ii** | `FuncType::SwiGLU` — `SiLU(gate) * up`; gate=`input`, up=`secondary_input` | `[ ]` open | Depends on 5.0-C |
| **5.1-C** | `FuncType::RoPE` — rotary positional embeddings; cos/sin table via `secondary_input`; `pos_id` in `Job` | `[ ]` open | Depends on 5.0-B, 5.0-C; add `pos_id` field to `Job` |
| **5.1-D** | `FuncType::Gather` — embedding lookup; `input` reinterpreted as `int32_t[]` token IDs | `[ ]` open | Depends on 5.0-B, 5.0-D |

---

## Phase 5.2 — Weight System

Host-side only. Depends on 5.0-D (WeightPool).

| Item | Description | Status | Notes |
|------|-------------|--------|-------|
| **5.2-A** | `config.json` parser → `ModelConfig` | `[ ]` open | Architecture-neutral normalization layer; first adapter can target local DeepSeek-v2-lite |
| **5.2-B** | `safetensors` loader → `WeightPool`; name→`WeightSlot` table; BF16→F32 conversion | `[ ]` open | mmap or pread; load only prototype-required tensors first |
| **5.2-C** | Model adapter manifest — checkpoint tensor names → generic `WeightRole`s | `[ ]` open | DeepSeek-v2-lite adapter is the first concrete testbed; TAPID core stays model-neutral |
| **5.2-D** | MoE expert placement manifest | `[ ]` open | Allows sparse expert loading/sharding so EP coordination can be tested without full replication |
| **5.2-E** | GGUF loader | `[ ]` deferred | Post-safetensors; quantized dtypes require Gap 14 |

---

## Phase 5.3 — Attention

Hardest sub-phase. The only real prototype blocker.

| Item | Description | Status | Notes |
|------|-------------|--------|-------|
| **5.3-A** | `FuncType::FlashAttn` — fused QKV projection + Flash Attention 2 + output projection | `[ ]` open | Depends on 5.0-B, 5.0-D, 5.1 kernels for context; can prototype with random weights |
| ↳ causal masking | Upper-triangle mask applied during score accumulation | `[ ]` open | Part of 5.3-A |
| ↳ multi-head | Outer loop over `n_heads`; each head independent | `[ ]` open | Part of 5.3-A |
| ↳ paged KV interface | `KVPageTable* pgt` parameter (nullptr at prototype) | `[ ]` open | Must be in initial design; activated in 5.5-A |

---

## Phase 5.4 — End-to-End Integration

Prototype milestone.

| Item | Description | Status | Notes |
|------|-------------|--------|-------|
| **5.4-A** | Single-layer forward pass E2E smoke test — real weights, stable output contract | `[ ]` open | Full numerical reference harness moves to Phase 5.6 |
| **5.4-B** | `tapid.Model(checkpoint_path)` + `model.forward(token_ids)` → logits | `[ ]` open | Pure Python wrapper over `DaemonClient` |
| **5.4-C** | DeepSeek-v2-lite prototype adapter | `[ ]` open | Use local lightweight MoE model as testbed without baking architecture-specific assumptions into core |

---

## Phase 5.5 — Production Extensions (Deferred)

Not prototype blockers. Architecture notes in GOVERNANCE.md specify what the prototype must
leave open for each.

| Item | Description | Status | Prototype dependency |
|------|-------------|--------|---------------------|
| **5.5-A** | KV cache — VMM-paged allocator (`cuMemCreate`/`cuMemMap`) + `KVPageTable` + FlashAttn paged path | `[ ]` deferred | FlashAttn inner loop accepts `KVPageTable* pgt = nullptr` |
| **5.5-B** | Transformer layer loop — `n_layers` outer loop in `JobIssuer`; per-layer weight index table | `[ ]` deferred | `MAX_PIPELINE_STAGES` increase may be needed |
| **5.5-C** | Residual connections — `FuncType::Add`; reads `secondary_input` | `[ ]` deferred | Requires 5.0-C (already planned) |
| **5.5-D** | Autoregressive decode loop — host-side `generate()` API; argmax / top-k sampling | `[ ]` deferred | No GPU change; pure Python host loop |
| **5.5-E** | Continuous batching — per-sequence KV slot management | `[ ]` deferred | Tied to 5.5-A |

---

## Phase 5.6 — Correctness + Benchmark Harness (Next Phase)

Not required to build the first runtime substrate, but required before claiming the engine is
competitive. This phase replaces ad-hoc E2E checks with repeatable correctness and performance
evidence.

| Item | Description | Status | Notes |
|------|-------------|--------|-------|
| **5.6-A** | Golden reference harness | `[ ]` deferred | PyTorch/Transformers or model-specific reference; compare kernel and layer outputs |
| **5.6-B** | Kernel microbenchmarks | `[ ]` deferred | GEMM, Gather, RMSNorm, RoPE, SwiGLU, FlashAttn |
| **5.6-C** | Pipeline benchmarks | `[ ]` deferred | One layer, N layers later, help on/off, barrier placements |
| **5.6-D** | MoE / EP coordination benchmarks | `[ ]` deferred | Balanced vs skewed expert routing; local vs helper execution |
| **5.6-E** | Baseline comparison | `[ ]` deferred | Compare against PyTorch eager/compiled and, where fair, existing inference engines |

---

## Completed Prerequisites (from prior phases)

| Item | Status |
|------|--------|
| FuncType dispatch (`REGISTER_WORKER`) | ✓ Phase 1 |
| PipelineDescriptor + HostCommandDecoder | ✓ Phase 2 |
| RuntimeConfig (HBM-resident, UPDATE_CONFIG) | ✓ Phase 4A |
| Events system (device→host reactivity) | ✓ Phase 4B CoordSystem complete for in-tree scope; post-Phase-6 developer extension API remains deferred |
| IPC socket service (`tapid start/stop/ping`) | ✓ Phase 4.5 |
| Python `DaemonClient` (submit/fetch/set_pipeline/update_config) | ✓ Phase 4.5 |

---

## Known Gap → Sub-Phase Mapping

Cross-reference with `doc/gaps_from_LLM_inference_engine.md`:

| Gap | Sub-phase |
|-----|-----------|
| Gap 12 — ModelConfig | 5.0-A |
| Gap I — Runtime kernel dims (new) | 5.0-B |
| Gap J2 — Job secondary input (new) | 5.0-C |
| Gap J — Heterogeneous weight pool (new) | 5.0-D |
| Gap K — Tensor descriptors / activation arena (new) | 5.0-E |
| Gap L — Weight identity and stage binding (new) | 5.0-F |
| Gap M — Dtype policy (new) | 5.0-G |
| Gap N — Static batching metadata (new) | 5.0-H |
| Gap H — RMSNorm (new) | 5.1-A |
| Gap 7 — SiLU / SwiGLU | 5.1-B |
| Gap 8 — RoPE | 5.1-C |
| Gap 9 — Embedding Lookup | 5.1-D |
| Gap 11 — Weight Loading | 5.2-B, 5.2-C, 5.2-D |
| Gap D — Attention / FlashAttn | 5.3-A |
| Gap A — KV Cache | 5.5-A |
| Gap B — Layer Loop | 5.5-B |
| Gap C — Residual Connections | 5.5-C |
| Gap E — Decode Loop | 5.5-D |
| Gap F — Prefill/Decode Scheduling | tied to 5.5-A |
| Gap G — Continuous Batching | 5.5-E |
| Gap 10 — Sampling Kernels | 5.5-D |
| Gap 13 — Tokenizer | post-5.5 |
| Gap 14 — Quantization | post-5.5 |
| Gap 16 — Tensor/Pipeline Parallelism | Phase 6 |
| Gap O — Correctness + benchmark harness (new) | 5.6 |
