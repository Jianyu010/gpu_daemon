# Phase 5b Step 1 PROGRESS - Weight Loading and Placement

**Status:** not started.
**Primary milestone:** 2026-08-10 Inference ABI freeze.

## Checklist

- [ ] Add model-format tag and explicit unsupported-format result.
- [ ] Parse Hugging Face Qwen3.6 `config.json` into text-prefill topology
      params.
- [ ] Validate `tie_word_embeddings` and require separate `lm_head` tensors
      when the config is untied.
- [ ] Parse `model.safetensors.index.json` and tensor headers.
- [ ] Map Qwen tensor names to `WeightRef` roles for dense, expert, shared
      expert, norm, `embed_tokens`, and head tensors.
- [ ] Validate dtype, shape, tensor coverage, and layer coverage.
- [ ] Define DP-attn+EP-FFN placement data and capacity checks.
- [ ] Define AFD placement data and capacity checks.
- [ ] Validate full-checkpoint placement capacity, not only tiny fixture
      capacity.
- [ ] Allocate/fill per-device `WeightPool` and descriptor tables.
- [ ] Implement real `ResolveWeight(WeightRef)` descriptor lookup.
- [ ] Keep synthetic expert weights visibly test-only.
- [ ] Add host parser/fixture tests.
- [ ] Add GPU loaded-weight smoke.
- [ ] Record unsupported-feature behavior for vision, KV-cache decode, MTP, and
      unsupported quantization.

## Source Truth

- `include/tapid/runtime_api.cuh` declares the manifest fields.
- `src/tapid/tapid_runtime.cu` currently ignores `checkpoint` and `tensor_map`.
- `include/buffer_types.cuh` contains the weight and placement substrate types.
- `include/data_substrate.cuh::ResolveWeight` is the current zero-descriptor
  stub to replace or route through.
