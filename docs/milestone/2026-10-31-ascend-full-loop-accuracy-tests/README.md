# 2026-10-31 — Ascend C Full-Loop Accuracy Tests

## Goal

Complete full-loop inference accuracy tests on Ascend C NPU for Qwen3.5-122B and Qwen3.6, with GPU
kept as the reference path but not the main acceptance platform.

## Success Criteria

- Qwen3.6 full-loop accuracy passes or has named blockers on Ascend.
- Qwen3.5-122B full-loop accuracy passes or has named blockers on Ascend.
- GPU Qwen3.6/Qwen3.5 reference cases remain available for comparison.
- Layer-wise dump, full-logit comparison, dtype/tolerance policy, and platform-difference notes exist.
- Remaining optimization blockers are ranked for November.

## Non-Goals

- No performance-first optimization before accuracy is understood.
- No hidden substitution of GPU correctness for NPU correctness.
- No production service hardening.
