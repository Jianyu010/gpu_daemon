# Phase 5b - TAPID-native Prefill Inference Engine

Phase 5b turns the Phase 5a TAPID substrate into a running prefill inference
engine. The first target is
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B); the later
larger target is Qwen3.5-122B. Phase 5b is not another substrate-polishing
phase: each remaining core seam is exercised by a real inference client.

## 1. Goal

Build a full, accurate, TAPID-native prefill path:

- load Hugging Face model artifacts and place weights into TAPID `WeightPool`
  and `TensorDesc` metadata;
- derive a TAPID `PipelineProgram` through `TapidRuntime::load_model`, not raw
  `set_program`;
- run Qwen text-prefill layers through registered SOPs, WorkerOPs, layer-shape
  templates, and coordination protocols;
- support two deployment profiles from the same compiled vocabulary:
  DP-attn+EP-FFN and AFD;
- switch between those profiles by model reload or placement reload, without
  recompiling and without restarting the TAPID service;
- compare each step against a Hugging Face or CPU reference with explicit
  tolerances and per-layer dumps.

Qwen3.6-35B-A3B is not a plain full-attention-only decoder. Its Hugging Face
model card/config describe a multimodal model with a text path containing 40
layers, hidden size 2048, 256 experts, 8 routed experts plus 1 shared expert,
and a repeating text layer pattern of linear-attention layers plus periodic
full-attention layers. Phase 5b starts text-only and prefill-only. Vision
encoder execution, decode KV-cache, and MTP are explicit follow-ons.

## 2. Non-Negotiable Rules

- TAPID core is consumed through public SDK/API surfaces. Inference code must
  not include private scheduler, scoreboard, queue, pool, or daemon headers.
- Core fixes are formal. If a TAPID-core bug blocks inference, create a GitHub
  issue, implement the core fix on a separate branch, land it by PR, then resume
  the Phase 5b client.
- Model-format adaptation must be branched. `ModelFormat::HuggingFaceQwen36`
  or equivalent is acceptable; hardcoding a single checkpoint into a generic
  API is not. Unknown formats and unsupported Qwen features must return an
  explicit unsupported error.
- Unsupported must be loud. No silent fallback from loaded real weights to test
  weights, no silent fallback from AFD to DP/EP, no silent skip of a missing
  tensor, and no silently ignored layer type.
- `DESIGN` is the architectural guideline, `IMPLEMENT` maps it to current code
  and coding strategy, and `PROGRESS` is the step-local status truth.

## 3. Current 5a Surface To Build On

The 5a code already exposes the right boundary for Phase 5b:

- `include/tapid/runtime_api.cuh` exposes `TapidRuntime::load_model`,
  coordination control, `update_config`, `dump_config`, `feed`, and `gather`.
- `include/tapid/sop.cuh`, `worker_op.cuh`, `coordination.cuh`, and
  `layer_shape.cuh` expose registration surfaces.
- `include/buffer_types.cuh` contains the generic pipeline, SOP, WorkerOP,
  sidecar, weight, and placement vocabulary.
- `include/data_substrate.cuh` contains `SubstrateMoveRow`,
  `SubstrateContribReset`, `SubstrateContribArrive`, `SubstrateContribReady`,
  slot-epoch recycle guards, and peer row/sidecar resolvers.
- `src/device_agent.cu` allocates terminal/work sidecar arenas, including
  `DestRoute`, `TokenId`, `ContribCount`, and work-pool `valid` arrays.
- `src/tapid/tapid_runtime.cu` currently derives and installs programs from
  layer-shape templates, but `checkpoint` and `tensor_map` are still unused.

These facts mean Phase 5b should not invent a parallel runtime. It should make
the existing facade real for Qwen.

## 4. Step Map

| Step | Primary milestone | Purpose | Exit gate |
| --- | --- | --- | --- |
| 1 | 2026-08-10 Inference ABI freeze | Weight loading and placement | Qwen Hugging Face tensors load into TAPID descriptors; DP/EP and AFD placement manifests validate or fail explicitly. |
| 2 | 2026-08-10 Inference ABI freeze | Pipeline loading | Qwen text-prefill layer-shape program loads via `load_model`; layer-type pattern is represented without recompilation. |
| 3 | 2026-08-31 Qwen3.6 MoE layer GPU correctness | Token mixer + dispatch, simple path | Norm + token mixer + router/dispatch produce conserved rows and stamped destinations. |
| 4 | 2026-08-31 Qwen3.6 MoE layer GPU correctness | Expert regroup + FFN + contribution dispatch, simple path | Sparse reception rows regroup into dense expert slabs, run FFN, and emit contribution carriers. |
| 5 | 2026-08-31 Qwen3.6 MoE layer GPU correctness | Recombine + next-mixer regroup, simple path | Top-k/shared/residual contributions combine and advance to the next mixer with conserved batch rows. |
| 6 | 2026-09-15 GPU N-layer loop | Coordination OPs | Hot-expert help is expressed through TAPID coordination SDK and can be enabled/disabled at runtime. |
| 7 | 2026-09-15 GPU N-layer loop | Token-level re-batching | Pre-FFN token-ready regrouping replaces static conserved-batch assumptions where needed. |
| 8 | 2026-09-15 GPU N-layer loop | Sequence-level re-batching | Pre-attention sequence-ready fire uses `TokenId.seq_rows` and `ContribCount` to avoid firing partial sequences. |
| 9 | 2026-09-15 GPU N-layer loop | Runtime-switch E2E | DP/EP and AFD reloads both produce correct output under one running TAPID service. |

## 5. Deployment Profiles

**DP-attn + EP-FFN** keeps the token mixer data-parallel and shards MoE experts
by expert owner. Route dispatch writes per-device reception blocks; receiver
local regroup packs expert slabs before FFN.

**AFD** places attention/token-mixer devices and FFN devices separately. The
same WorkerOP and SOP vocabulary must run; placement changes weights,
boundary destinations, and reserve/buffer budgets through `load_model`.

The runtime switch is a controlled model reload boundary. Old work drains, the
new manifest and placement install, `dump_config` reflects the new program, and
new `feed` calls use the new deployment.

## 6. Verification Principles

- Every step has a local GPU test or source-contract gate before it claims
  status.
- Early correctness uses small slices and real Qwen tensor names. Full-model
  size comes later than format and semantic correctness.
- Reference comparisons are layered: single tensor load, single WorkerOP,
  one SOP, one layer, N-layer loop, then runtime-switch E2E.
- Per-layer dumps are first-class artifacts for Step 9: norm output, token
  mixer output, router logits/top-k, expert output, recombine output, residual,
  and head logits.

## 7. Source Snapshot

- Hugging Face model page checked 2026-07-09:
  <https://huggingface.co/Qwen/Qwen3.6-35B-A3B>
- Qwen3.6 config checked 2026-07-09:
  <https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json>
- Repository files include `model.safetensors.index.json` plus 26 sharded
  safetensors files; Phase 5b loader must use the index rather than assuming
  one monolithic tensor file.
