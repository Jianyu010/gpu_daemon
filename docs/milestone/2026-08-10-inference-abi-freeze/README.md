# 2026-08-10 — Inference ABI Freeze

## Goal

Freeze the production-facing subset of the TAPID inference ABI so kernel, model-adapter, correctness,
and Ascend work can proceed in parallel.

## Success Criteria

- `ModelConfig` shape and ownership are fixed.
- `TensorDesc` and activation arena contracts are fixed.
- `WeightDesc` / `WeightRole` / `WeightId` semantics are fixed.
- Dtype enum and source dtype visibility are fixed.
- Layer-loop and adapter/manifest boundaries are fixed enough for Qwen3.6 work.

## Non-Goals

- No final full-loop correctness signoff.
- No decode/KV/continuous batching ABI.
- No final Qwen3.5 production placement policy.
