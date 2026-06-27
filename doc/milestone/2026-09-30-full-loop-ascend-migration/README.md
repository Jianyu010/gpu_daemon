# 2026-09-30 — Qwen3.6 Full Loop + TAPID Ascend Migration

## Goal

Run Qwen3.6 full-loop LLM inference through the TAPID SDK with correctness observability, while
finishing migration of the same model-neutral runtime spine to Ascend.

## Success Criteria

- Qwen3.6 full-loop inference runs through TAPID SDK on GPU.
- Per-kernel, single-layer, N-layer, and full-logit comparison paths exist.
- Qwen3.5 adapter differences are identified.
- Ascend runtime migration includes ABI, adapter, daemon-worker skeleton, coordination path, and core op wrappers.
- EPLB/vLLM evidence path is resumed using the TAPID-native MoE layer, not isolated replay.

## Non-Goals

- No production decode/KV cache.
- No final Ascend benchmark claim.
- No final Qwen3.5 full-loop requirement.
