# Phase 5b Step 1 IMPLEMENT - Weight Loading and Placement

## Current Code Facts

- `include/tapid/runtime_api.cuh` already carries `ModelManifest::checkpoint`
  and `tensor_map`, but the implementation in `src/tapid/tapid_runtime.cu`
  does not use them.
- `include/buffer_types.cuh` defines `WeightRef`, `TensorDesc`, `WeightPool`,
  `WeightRole`, `ResourceSlot`, and `ExpertLocationMap`.
- `include/data_substrate.cuh::ResolveWeight` currently returns a zeroed
  `TensorDesc`; real descriptor lookup lands here or behind this interface.
- `src/device_agent.cu` still creates synthetic expert matrices through the old
  test path. That path must not masquerade as loaded Qwen weights.
- Examples under `examples/qwen_moe_*.cu` are mock documentation, not compiled
  production code.

## Coding Strategy

1. Add a host-side model-format adapter module, for example
   `src/tapid/model_format_hf_qwen.cu` plus a public-light header under
   `include/tapid/` if external callers need the format enum.
2. Extend `ModelManifest` without making it Qwen-only. Use a format tag and an
   optional format parameter pointer or typed manifest builder:

   ```cpp
   enum class ModelFormat : uint16_t {
       Unsupported = 0,
       HuggingFaceQwen36Moe = 1,
   };
   ```

3. Parse `config.json` into a Qwen text-prefill params struct. Validate:
   `model_type`, `text_config`, `num_hidden_layers`, `layer_types`,
   `hidden_size`, expert counts, activated expert count, dtype,
   `tie_word_embeddings`, and required tensor-name families.
4. Parse `model.safetensors.index.json` to resolve tensor name to shard file.
   Read tensor headers before allocating full payloads.
5. Build a tensor-name map from Hugging Face names to
   `{layer_idx, WeightRole, expert_id, shard_id}`. This includes
   `embed_tokens`, per-layer dense/expert/shared-expert weights, final norm, and
   `lm_head`. Missing and extra tensors are reported with a typed error list.
6. Allocate `WeightPool` capacity per device from the placement plan, then copy
   only tensors assigned to that device. Keep a CPU metadata mirror for
   `dump_config`.
7. Fill a device-readable descriptor table so `ResolveWeight(WeightRef)` returns
   the real `TensorDesc`.
8. Keep synthetic test weights behind test-only code paths and label them in
   `dump_config`.

## Failure Handling

- Unsupported model format: `UnsupportedModelFormat`.
- Supported format but unsupported feature, such as vision path execution:
  `UnsupportedModelFeature`.
- Missing tensor: name, expected role, layer, and expert id are reported.
- Untied embedding/head without an `lm_head` tensor: report the missing head
  role explicitly.
- Shape mismatch: expected config-derived shape and actual safetensors shape are
  reported.
- Capacity failure: report target device, required bytes, and configured
  `WeightPool` capacity.

If fixing the failure needs TAPID core descriptor or allocation changes, open a
GitHub issue and land that core fix separately.

## Tests

- Host unit test for config parsing and tensor-name classification.
- Host unit test with a tiny safetensors fixture and index file.
- GPU smoke that loads one real or fixture tensor into `WeightPool` and
  resolves `WeightRef -> TensorDesc`.
- WorkerOP smoke that runs one loaded-weight GEMM/FFN tile against a CPU
  reference.
- Negative tests for unknown format, missing index, missing tensor, unsupported
  dtype, and incompatible placement.
