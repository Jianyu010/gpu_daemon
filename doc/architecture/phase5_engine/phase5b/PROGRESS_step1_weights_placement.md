# Phase 5b Step 1 PROGRESS - Weight Loading and Placement

**Status:** partial. Host-side Hugging Face Qwen3.6 metadata parsing,
tensor-name classification, tensor-coverage checks, safetensors header parsing,
and coarse placement capacity validation are landed. The 2026-07-10 gap
analysis (see `IMPLEMENT_step1_weights_placement.md` §4) split the remaining
work into frontend items F1-F8 and core items B1-B8; none of those are landed.
**Primary milestone:** 2026-08-10 Inference ABI freeze.

## Checklist - Frontend (client code, public SDK only)

- [x] Add model-format tag and explicit unsupported-format result.
- [x] Parse Hugging Face Qwen3.6 `config.json` into text-prefill topology
      params.
- [x] Validate `tie_word_embeddings` and require separate `lm_head` tensors
      when the config is untied.
- [x] Parse `model.safetensors.index.json` and tensor headers.
- [x] Validate dtype, tensor coverage, and layer coverage.
- [x] Validate full-checkpoint total placement capacity, not only tiny fixture
      capacity.
- [x] Add host parser/fixture tests.
- [ ] F1: model deployment file (pipeline file) schema + parser — JSON doc
      carrying format, checkpoint path, pipeline sections, dims, placement
      profile/devices, endpoint policy (IMPLEMENT §3). Unknown SOP/template
      names are typed errors validated against the registered vocabulary.
- [ ] F2: complete `QwenTensorKind -> WeightRef` tensor-name map for dense,
      expert, shared expert, norm, `embed_tokens`, head, and linear-attn
      tensors (27 inspected text roles; current adapter has 20 and misses
      `A_log`, `conv1d`, `dt_bias`, `in_proj_a`, `in_proj_b`, `in_proj_z`, and
      linear-attention norm). Blocked on B4 role-key/descriptor-scale decision.
- [ ] F3: validate config-derived tensor shapes against safetensors headers.
- [ ] F4: DP-attn+EP-FFN and AFD placement plans as data — per-device
      ownership tables + per-device capacity checks, resolved over the
      immutable Step 0 active device pool (blocked on core issue #63 and the
      deployment-intent policy freeze).
- [ ] F5: host weight staging — shard reads, per-device copy lists, chunked.
- [ ] F6: structured `ModelLoadReport` surfaced by the frontend loader.
- [ ] F7: keep synthetic expert weights visibly test-only (flagged in
      `dump_config`).
- [ ] F8: endpoint policy plumbing; token-ID feed decision recorded
      (recommendation: defer token-ID feed to Step 2, IMPLEMENT §6).

## Checklist - TAPID Core (issue -> branch -> PR each)

- [ ] B1: `load_model` consumes `checkpoint`/`tensor_map` via format tag +
      typed params; program-only path stays intact for 5a tests.
- [ ] B2: per-device `WeightPool` realization — pre-allocated capacity,
      offset assignment (no runtime re-allocation; service never restarts),
      H2D copy path, host ownership mirror.
- [ ] B3: device-readable `WeightRef -> TensorDesc` descriptor table + host
      mirror + upload lifecycle; real `ResolveWeight` replacing the zero stub.
- [ ] B4: role-key ABI decision — recommendation: extend `WeightRole`
      minimally with kernel-consumed Qwen roles (IMPLEMENT §5).
- [ ] B5: typed error surface on the runtime API (`load_model` structured
      report; stderr-only is not acceptable).
- [ ] B6: `dump_config` model state — format, checkpoint, placement profile,
      layer pattern, WeightPool capacity/used, descriptor count,
      synthetic-vs-real.
- [ ] B7: weight + descriptor + program install as ONE quiesced transaction
      sharing `set_program`'s drain/install/resume boundary.
- [ ] B8 (= issue #30, owned by Step 3): `emit_row` WriteLocal/WriteRemote
      transport port — prerequisite for per-row recombine; run in parallel on
      its own core branch, not a Step 1 exit gate.

## Checklist - GPU gates

- [ ] GPU loaded-weight smoke: fixture tensor into `WeightPool`,
      `ResolveWeight` returns real desc, kernel readback matches.
- [ ] Loaded-weight GEMM/FFN WorkerOP tile vs CPU reference.
- [ ] Reload smoke under quiesce with `desc_epoch` advance.
- [ ] Record unsupported-feature behavior for vision, KV-cache decode, MTP,
      and unsupported quantization.

## Landed Host Adapter Slice

- `include/tapid/model_format_hf_qwen.cuh` defines `ModelFormat`,
  `ModelLoadStatus`, `QwenTextConfig`, `QwenTensorKind`, safetensors index/header
  metadata, and placement-capacity inputs.
- `src/tapid/model_format_hf_qwen.cu` parses the Qwen3.6 config shape
  (`model_type=qwen3_5_moe`, nested `text_config`, bf16 dtype, linear/full
  attention layer pattern), parses safetensors index/header metadata,
  classifies `model.language_model.*` tensor names, validates required tensor
  coverage, and fails capacity checks explicitly.
- `tests/phase5b_step1_model_format_test.cu` covers config parsing, index
  parsing, full-attention tensor classification, untied `lm_head` failure,
  safetensors header parsing, and capacity failure.

## Open Decisions

- **B4 role-key ABI** (blocks F2/B3): extend `WeightRole` vs separate endpoint
  table vs generic key. Recommendation and rationale in IMPLEMENT §5.
- **F8 input endpoint**: token-ID feed now vs post-embedding float rows until
  Step 2. Recommendation in IMPLEMENT §6.

## Source Truth

- `include/tapid/runtime_api.cuh` declares the manifest fields.
- `src/tapid/tapid_runtime.cu` currently ignores `checkpoint` and `tensor_map`.
- `include/buffer_types.cuh` contains the weight and placement substrate types.
- `include/data_substrate.cuh::ResolveWeight` is the current zero-descriptor
  stub to replace or route through.
- `include/tapid/model_format_hf_qwen.cuh` and
  `src/tapid/model_format_hf_qwen.cu` contain the Phase 5b host adapter slice.
- `IMPLEMENT_step1_weights_placement.md` holds the 2026-07-10 gap analysis,
  file schema draft, and frontend/core split.
