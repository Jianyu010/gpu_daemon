# Phase 5b Step 1 DESIGN - Weight Loading and Placement

## Goal

Make `TapidRuntime::load_model` consume real Hugging Face model artifacts for
Qwen3.6-35B-A3B and place the tensors into TAPID weight descriptors. This step
also defines deployment placement as data: DP-attn+EP-FFN and AFD must be two
validated manifests over the same compiled vocabulary.

## Scope

In scope:

- parse Hugging Face `config.json`, `model.safetensors.index.json`, and shard
  metadata;
- map tensor names into typed `WeightRef` and `TensorDesc` entries;
- allocate/copy weights into per-device `WeightPool` storage;
- represent embedding, dense, routed expert, shared expert, final norm, and
  `lm_head` placement;
- validate `tie_word_embeddings`; when false, `lm_head` is a separate required
  tensor rather than an alias of `embed_tokens`;
- report unsupported model-format, dtype, tensor, layer type, and placement
  choices explicitly;
- provide a small real-weight correctness gate before any large layer is run.

Out of scope:

- decode KV-cache, paged KV allocation, and multi-turn serving;
- vision encoder execution;
- production quantization or FP8 conversion;
- dynamic hot-expert migration policy, except that placement must leave room for
  `ResourceSlot`/swap use in Step 6.

## Architecture

Step 1 introduces a format adapter layer above TAPID core. The adapter reads
Hugging Face artifacts and produces a TAPID `ModelManifest` extension:

```text
Hugging Face repo/cache
  config.json
  model.safetensors.index.json
  model-*.safetensors
        |
        v
Format adapter: HuggingFaceQwen36TextPrefill
        |
        +-- model topology params for Step 2
        +-- tensor-name map: tensor name -> WeightRef
        +-- placement plan: WeightRef -> owner devices/shards
        +-- dtype/layout checks
        v
TAPID WeightPool + TensorDesc tables
```

The adapter is model-format-specific; the substrate remains generic. A later
Qwen3.5 adapter may share helpers, but it must still declare its own supported
config keys and tensor-name rules.

## Placement Contract

Placement is input data to `load_model`, not kernel code:

- the TAPID launch command fixes the active device pool. Placement policy may
  assign roles and weights only among logical ids
  `[0, active_device_count)`; a model manifest does not declare allowed
  devices or activate inactive `MAX_DEVICES` capacity;

- DP-attn+EP-FFN: dense/token-mixer weights are replicated or placed on the
  attention device group; expert weights are sharded by expert owner; shared
  expert placement is declared, not inferred.
- AFD: token-mixer devices and FFN devices are distinct groups; boundary refs
  and weight ownership change, but WorkerOP bodies do not.
- Placement validation must check device count, expert coverage, tensor
  coverage, endpoint tensor coverage, and capacity before any program install.
  Full-checkpoint capacity is part of the exit gate; tiny fixture success does
  not prove that Qwen3.6 placement is viable.

## Verification

The exit proof is deliberately narrow:

- load a tiny subset of real Qwen tensors from the real safetensors index;
- verify dtype, shape, byte size, and tensor-name mapping against `config.json`;
- verify `embed_tokens`, final norm, and `lm_head` coverage from the real index
  or from a fixture that preserves those names;
- copy one dense or expert matrix into `WeightPool`;
- resolve it through `WeightRef -> TensorDesc`;
- run a single GEMM/FFN WorkerOP against a CPU/Hugging Face reference using the
  loaded tensor;
- assert unsupported paths fail explicitly.
