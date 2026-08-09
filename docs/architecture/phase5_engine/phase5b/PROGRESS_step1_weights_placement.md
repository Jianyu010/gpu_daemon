# Phase 5b Step 1 PROGRESS - Weight Loading and Placement

**Status:** partial. Host-side Hugging Face Qwen3.6 metadata parsing,
tensor-name classification, tensor-coverage checks, safetensors header parsing,
and coarse placement capacity validation are landed. The 2026-07-10 gap
analysis (see `IMPLEMENT_step1_weights_placement.md` §4) split the remaining
work into frontend items F1-F8 and core items B1-B11; none of those are landed.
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
      policy/overrides, endpoint policy (IMPLEMENT §3). Unknown SOP/template
      names are typed errors validated against the registered vocabulary.
- [ ] F2: complete `QwenTensorKind -> WeightRef` tensor-name map for dense,
      expert, shared expert, norm, `embed_tokens`, head, and linear-attn
      tensors (27 inspected text roles; current adapter has 20 and misses
      `A_log`, `conv1d`, `dt_bias`, `in_proj_a`, `in_proj_b`, `in_proj_z`, and
      linear-attention norm). B4 is now designed; implementation of its
      28-role/two-tier catalog ABI unblocks this mapper.
- [ ] F3: validate config-derived tensor shapes against safetensors headers.
- [ ] F4: DP-attn+EP-FFN and AFD placement plans as data — per-device
      ownership tables + per-device capacity checks, resolved over the
      immutable Step 0 active device pool (issue #63 is merged; the remaining
      dependency is the deployment-intent policy freeze).
- [ ] F5: host weight staging — shard reads, per-device copy lists, chunked.
- [ ] F6: structured `ModelLoadReport` surfaced by the frontend loader.
- [ ] F7: keep synthetic expert weights visibly test-only (flagged in
      `dump_config`).
- [ ] F8: endpoint policy plumbing; Step 1 uses post-embedding float rows and
      Step 2 owns token-ID feed plus the embedding program entry (IMPLEMENT
      §14).

## Checklist - TAPID Core (issue -> branch -> PR each)

- [ ] B1: `load_model` consumes `checkpoint`/`tensor_map` via format tag +
      typed params; program-only path stays intact for 5a tests.
- [ ] B2: per-device startup `WeightPool`, host free-span/generation allocator,
      aligned unpublished range assignment, bounded H2D copy path, and host
      ownership mirror. `load_model` performs no model-tensor `cudaMalloc`.
- [ ] B3: two-tier physical-storage + logical-view catalog, double-buffered
      device roots, O(1) dense/expert lookup, epoch checking, and typed
      `ResolveWeight` replacing the zero stub.
- [ ] B4: implement the frozen 28 logical roles, explicit no-layer/no-expert
      sentinels, and catalog caps (693 physical / 31,333 logical for Qwen).
- [ ] B5: typed error surface on the runtime API (`load_model` structured
      report; stderr-only is not acceptable).
- [ ] B6: `dump_config` model state — format, checkpoint, placement profile,
      layer pattern, WeightPool capacity/used, descriptor count,
      synthetic-vs-real.
- [ ] B7: prepare unpublished ranges plus an inactive program/catalog execution
      slot, then flip one slot+epoch through the drain/publish/resume boundary;
      partial multi-device publication rolls back before admission resumes.
- [ ] B8 (= issue #30, owned by Step 3): `emit_row` WriteLocal/WriteRemote
      transport port — prerequisite for per-row recombine; run in parallel on
      its own core branch, not a Step 1 exit gate.
- [ ] B9: typed `WeightOperand` in `Job`/`TileCtx`; explicit SOP-declared
      roles replace expert-base plus fixed-stride pointer manufacture.
- [ ] B10: isolate `CreateExperts`/`ExpertMapLocal` as an explicit synthetic
      compatibility store; production manifest mode never consults it.
  - 2026-08-09, branch `dummy_components_removal`: **first half landed.**
    `CreateExperts()` is gone from `DeviceAgent`; the generator now lives in
    `SyntheticExpertPool` (`include/synthetic_expert_pool.cuh`) and enters
    through `DeviceAgent::BindExpertPool` — the same door a real client uses.
    `HostScheduler::Initialize(..., synthetic_experts=false)` is the default, so
    production no longer allocates the legacy 16 GiB/GPU arena (§10's
    "avoid allocating both" constraint is satisfied for the legacy side).
    `ExpertMapLocal` publishes UNBOUND with `ids[]=EXPERT_ID_UNBOUND`.
    Contents are bit-identical to the old generator, so existing oracles hold.
  - Still open for B10: the `WeightStoreKind` split itself (`Manifest` store,
    `dump_config` naming the active store) and making production paths stop
    reading `ExpertMapLocal`. `ResolveWeight(WeightRef)` remains the stub at
    `data_substrate.cuh:386` — the dense path has no resolver yet.
- [ ] B11: preserve checkpoint-native BF16/output-major/stacked layouts;
      prohibit implicit loader-wide FP32 conversion or transpose.

## Checklist - GPU gates

- [ ] GPU loaded-weight smoke: fixture BF16 storage + logical view into
      `WeightPool`; typed `ResolveWeight` metadata and readback match.
- [ ] Checkpoint-native BF16 loaded-weight FFN WorkerOP tile vs CPU reference.
- [ ] Prepared/commit reload smoke with epoch advance and injected failure
      preserving the old model.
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

## Frozen Implementation Decisions

- **B4 identity/catalog:** 28 logical roles; 693 physical storages and 31,333
  logical views for the inspected Qwen text model; gate/up share physical
  storage; direct O(1) dense/expert lookup (IMPLEMENT §5).
- **Storage layout:** checkpoint-native BF16; typed operands carry dtype,
  logical shape/stride, layout, and epoch (IMPLEMENT §5/§8).
- **Lifetime:** WeightPools allocate once at launch; `load_model` reserves and
  fills unpublished spans, then commits a catalog/program generation
  atomically (IMPLEMENT §6/§9).
- **F8 endpoint:** Step 1 tests may begin post-embedding; token-ID feed and the
  embedding program entry land in Step 2 (IMPLEMENT §14).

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
