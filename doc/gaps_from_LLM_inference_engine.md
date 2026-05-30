# tapid → Fully Capable LLM Inference Engine: Gap Tracker

**Baseline:** phases 1–4.5 complete (GPU daemon runtime, FuncType dispatch, RuntimeConfig, events system, IPC socket service, Python client, expert weight migration).
**Phase 5** (Engine Building) — close the runtime gaps toward a minimal architecture-neutral LLM inference engine.
**Phase 6** (RDMA/NVSHMEM distributed transport) — deferred; not needed for single-node multi-card.

**Prototype scope:** single transformer layer, single forward pass, real weights, stable output contract.
**Testbed:** core runtime stays architecture-neutral; local DeepSeek-v2-lite is the first concrete adapter/testbed because it is lightweight and MoE-shaped enough to exercise EP coordination.
Gaps marked `[PROTO-SKIP]` are real for production but unnecessary at prototype stage.

Mark gaps `[x]` as implemented.

---

## Completion Estimate

| Scope | Est. % done |
|---|---|
| Phases 1–4 done | ~30% |
| + Phase 4.5 (IPC service + Python client) | ~35% |
| Single-layer prototype | ~60% |
| Single-node multi-card full inference | 100% |
| Full distributed (Phase 6) | bonus |

---

## Architectural Gaps

These require new primitives or structural changes — not just new kernel registrations.

---

### Gap A — KV Cache Persistence

**Status:** `[PROTO-SKIP]` — prototype recomputes full sequence each step; no decode loop needed

**Prototype rationale:** For feasibility testing, feed full token sequence each forward pass and recompute. Wasteful but correct. KV cache is an optimization for production decode, not a correctness requirement for a single forward pass.

**When needed:** autoregressive decode at scale.

**Architecture gap:** Pipeline is stateless across invocations. Job completes → all intermediate buffers released. No buffer survives to the next decode step. Fix requires one of:
- Persistent named buffers in `DeviceConfig` that survive job completion
- Host-managed KV pointers passed as metadata in each decode Job (`kv_k_ptr`, `kv_v_ptr`, `seq_pos`, `seq_capacity` added to Job struct)

---

### Gap B — Transformer Layer Loop

**Status:** `[PROTO-SKIP]` — prototype runs one layer; `MAX_PIPELINE_STAGES = 16` sufficient

**Prototype rationale:** Single layer fits trivially in current PipelineDescriptor. For N-layer expansion: increase `MAX_PIPELINE_STAGES` and add per-layer weight pointer table + layer-loop in JobIssuer. Straightforward extension, not a redesign.

**Architecture gap (production):** PipelineDescriptor is flat. A 32-layer model needs 224 stages. Real fix: `n_layers` + per-layer weight pointer table in `DeviceConfig`; JobIssuer gets layer-loop primitive.

---

### Gap C — Residual / Skip Connections

**Status:** `[PROTO-SKIP]` — not used in prototype by design

**Prototype rationale:** Prototype tests the dispatch + compute substrate for one layer without residual connections. Residuals are an architectural choice on top of that substrate, not a prerequisite for validating the pipeline machinery.

**Note:** Residual connections are standard in all production transformer architectures (pre-norm and post-norm). Skipping them in prototype is fine; omitting them in production changes the mathematical function being computed.

**Architecture gap (production):** Current token stream is a single buffer flowing stage → stage. `Add(sublayer_out, residual)` needs two named inputs. `StageDirective` has no `secondary_input_slot`. Needs: optional named buffer ref in `StageDirective` + `FuncType::Add` kernel.

---

### Gap J2 — Job Secondary Input

**Status:** `[ ]` open

**Why it matters:** Several transformer operations need more than one input: SwiGLU uses gate
and up tensors, residual add uses sublayer output and residual, norms use gamma/beta vectors,
and future masks/biases need side inputs.

**Fix:** Add a nullable `secondary_input` pointer or equivalent tensor binding to `Job`.
Existing kernels ignore it; new kernels guard all reads.

---

### Gap D — Attention and Tile-Independence Conflict  ⚠️ REAL EVEN FOR PROTOTYPE

**Status:** `[ ]` open

**Why this one is not skippable:** Attention softmax requires a reduction across the full sequence-length dimension. The help system's tile migration works because tiles are independent — any worker can execute any tile. Softmax breaks this: a worker seeing only tokens [0:64] cannot compute correct softmax without knowing `max` and `sum_exp` over the full row.

**Two options:**

1. **`FuncType::FlashAttn` — fused kernel (recommended).** Single kernel handles QK^T + online softmax + ×V internally. Tiles remain independent from the pipeline's perspective — one job, one output. Sidesteps the problem entirely. This is why Flash Attention was invented.

2. **Disable help system on softmax stage.** Allow tile migration on GEMM stages only; softmax stage runs on a single block with full row visibility. Simpler to implement, loses load balancing on attention.

**Recommendation for prototype:** Option 2 first (unblock working attention fast), Option 1 later for production performance.

---

### Gap I — Runtime Dimensions / Kernel Hardcoding

**Status:** `[ ]` open

**Why it matters:** Kernels and scoreboards still rely on compile-time `EXPERT_DIM_0`,
`EXPERT_DIM_1`, `N_ROWS_BUFFER`, and derived tile counts. A real model has runtime dimensions:
`d_model`, `d_ffn`, `vocab_size`, `seq_len`, `n_heads`, `head_dim`, and later batch dimensions.

**Fix:** Keep compile-time constants as capacity limits and launch/layout constants, but pass
actual dimensions through `ModelConfig`, `TensorDesc`, and kernel params (`k_dim`, `n_dim`,
`vector_width`, row/col/stride fields).

---

### Gap J — Heterogeneous Weight Pool

**Status:** `[ ]` open

**Why it matters:** Existing expert storage assumes uniform square matrices. LLM weights include
embeddings, Q/K/V/O projections, FFN gate/up/down projections, norm vectors, router weights,
and MoE expert weights with different shapes.

**Fix:** Static `WeightPool` bump allocator plus `WeightSlot` metadata:
`{byte_offset, rows, cols, dtype}`. Do not use this allocator for KV cache; KV cache gets a
separate paged allocator later.

---

### Gap K — Tensor Descriptors / Activation Arena

**Status:** `[ ]` open

**Why it matters:** The current pipeline models a single matrix stream. Transformer execution
needs named intermediate tensors: token IDs, hidden states, Q/K/V, attention output, FFN gate/up,
logits, and later residual/KV tensors.

**Fix:** Minimal `TensorDesc` metadata over a preallocated activation arena:
`{slot, dtype, rows, cols, stride, role}`. This is not a general graph runtime; it is enough to
make the static prototype graph explicit.

---

### Gap L — Weight Identity and Stage Binding

**Status:** `[ ]` open

**Why it matters:** `expert` id is a placement/coordination concept, not a complete model-weight
identity. Dense projections, norms, embeddings, router weights, and MoE expert weights need a
generic identity layer.

**Fix:** `WeightRole` / `WeightId` metadata and stage-to-weight binding. Model adapters map
checkpoint tensor names (DeepSeek-v2-lite first) into generic roles. TAPID core should not know
model-specific tensor names.

---

### Gap M — Dtype Policy

**Status:** `[ ]` open

**Why it matters:** The runtime mostly assumes `float*`, but checkpoints commonly store BF16 or
FP16 tensors. Future quantized formats need even more metadata.

**Fix:** Add dtype enum to model, tensor, and weight metadata. Prototype may convert resident
weights to F32, but source dtype must remain visible in metadata.

---

### Gap N — Static Batching Metadata

**Status:** `[ ]` open

**Why it matters:** Continuous batching is deferred, but shape metadata should not assume a
single unbatched `[seq, hidden]` matrix forever.

**Fix:** Add static batch fields (`batch_size`, per-sequence lengths/row offsets) while
implementing only `batch=1` first.

---

## Extension Gaps

Architecture is capable; needs targeted additions.

---

### Gap E — Autoregressive Decode Loop

**Status:** `[PROTO-SKIP]` — prototype does single forward pass only

**What's needed (production):** Host-side loop, `seq_pos` in Job struct, EOS detection, `DaemonClient.generate()` API. No GPU architecture change.

---

### Gap F — Prefill / Decode Scheduling

**Status:** `[PROTO-SKIP]` — prototype is prefill-only (full sequence, one shot)

**What's needed (production):** `TilingStrategy::GEMV` for decode (M=1 degenerate GEMM). Different job geometry, same dispatch path.

---

### Gap G — Continuous Batching

**Status:** `[PROTO-SKIP]` — single sequence prototype

**What's needed (production):** Per-sequence KV position + completion flag; dynamic slot management on top of existing scoreboard. Tied to Gap A.

---

## Functional Gaps (FuncType Registration Only)

No architectural change. Just new kernels + `REGISTER_WORKER`.

| Gap | Status | What |
|---|---|---|
| Gap 7 — SiLU / SwiGLU / GELU | `[ ]` open | `REGISTER_WORKER(FuncType::SiLU/SwiGLU/GELU, ...)` |
| Gap 8 — RoPE / ALiBi | `[ ]` open | `REGISTER_WORKER(FuncType::RoPE, ...)`; minor: `pos_id` field in Job |
| Gap 9 — Embedding Lookup | `[ ]` open | `REGISTER_WORKER(FuncType::Gather, ...)` |
| Gap H — RMSNorm / LayerNorm | `[ ]` open | `REGISTER_WORKER(FuncType::RMSNorm/LayerNorm, ...)`; gamma/beta via secondary input |
| Gap 10 — Sampling Kernels | `[PROTO-SKIP]` | Host-side argmax/top-k/top-p; ~50 lines |
| Gap 11 — Model Weight Loading | `[ ]` open | Host-side; parse safetensors/GGUF, fill weight pointer table |
| Gap 12 — Model Configuration | `[ ]` open | `ModelConfig` struct: `d_model`, `n_heads`, `d_ffn`, `norm_eps`, etc. |
| Gap 13 — Tokenizer | `[PROTO-SKIP]` | Host-side; bind existing library (tiktoken / sentencepiece) |
| Gap 14 — Quantization | `[PROTO-SKIP]` | New `FuncType::GemmINT8` etc.; production optimization |
| Gap 15 — Continuous Batching | `[PROTO-SKIP]` | See Gap G above |
| Gap 16 — Tensor / Pipeline Parallelism | `[PROTO-SKIP]` | Phase 6 territory; intra-node NVLink P2P already exists |
| Gap O — Correctness / Benchmark Harness | `[NEXT-PHASE]` | PyTorch/reference comparison + kernel/pipeline/MoE benchmarks |

---

## Phase + Gap Summary

```
Phase 1  (FuncType dispatch)           ✓ done
Phase 2  (Pipeline + HostCmdDecoder)   ✓ done
Phase 3  (RuntimeConfig)               ✓ done
Phase 4  (Events system)               ✓ done — fine-tuning
Phase 4.5 (IPC service + Python client)✓ done
Phase 5  (Engine Building)             [ ] active
Phase 6  (RDMA/NVSHMEM distributed)   — deferred

Gap A   KV Cache Persistence           [PROTO-SKIP]
Gap B   Transformer Layer Loop         [PROTO-SKIP]
Gap C   Residual Connections           [PROTO-SKIP]
Gap J2  Job Secondary Input            [ ]
Gap D   Attention / Tile Independence  [ ]  ← only real blocker for prototype
Gap E   Autoregressive Decode Loop     [PROTO-SKIP]
Gap F   Prefill/Decode Scheduling      [PROTO-SKIP]
Gap G   Continuous Batching            [PROTO-SKIP]
Gap 7   SiLU / SwiGLU / GELU          [ ]
Gap 8   RoPE / ALiBi                   [ ]
Gap 9   Embedding Lookup               [ ]
Gap H   RMSNorm / LayerNorm            [ ]
Gap 10  Sampling Kernels               [PROTO-SKIP]
Gap 11  Model Weight Loading           [ ]
Gap 12  Model Configuration            [ ]
Gap 13  Tokenizer                      [PROTO-SKIP]
Gap 14  Quantization                   [PROTO-SKIP]
Gap 15  Continuous Batching            [PROTO-SKIP]
Gap 16  Tensor / Pipeline Parallelism  [PROTO-SKIP]
Gap I   Runtime Kernel Dimensions      [ ]
Gap J   Heterogeneous Weight Pool       [ ]
Gap K   TensorDesc / Activation Arena   [ ]
Gap L   Weight Identity + Binding       [ ]
Gap M   Dtype Policy                    [ ]
Gap N   Static Batching Metadata        [ ]
Gap O   Correctness + Benchmarks        [NEXT-PHASE]
```

---

## Prototype Implementation Order

Minimum to get one transformer layer running end-to-end:

```
1. Gap 12  Model Configuration      — d_model, n_heads, d_ffn; drives everything below
2. Gap I   Runtime Dimensions       — remove EXPERT_DIM_* assumptions from kernels/shape flow
3. Gap J2  Job Secondary Input      — preserve multi-input path for SwiGLU, norms, residuals
4. Gap J/K Weight + Tensor Substrate — WeightPool, TensorDesc, activation arena
5. Gap L/M Binding + Dtype Metadata — model adapter maps checkpoint tensors to generic roles
6. Gap 9   Embedding Lookup         — token IDs → vectors; tokenizer remains host-side/deferred
7. Gap H   RMSNorm / LayerNorm      — normalization primitive
8. Gap 7   SiLU / SwiGLU            — FFN activation
9. Gap 8   RoPE                     — Q/K positional encoding before attention
10. Gap D  Attention Kernel         — FlashAttn fused OR chained+disable-help-on-softmax
11. Gap 11 Weight Loading           — load one layer / expert subset from checkpoint
12. Gap N  Static batch metadata    — implement batch=1 through batch-aware descriptors
```

After these: single-layer forward pass works. Full reference correctness and benchmark claims
belong to Gap O / Phase 5.6.
