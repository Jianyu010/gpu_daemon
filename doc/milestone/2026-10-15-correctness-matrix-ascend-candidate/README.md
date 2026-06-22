# 2026-10-15 — Correctness Matrix + Ascend Candidate Gate

## Goal

Reach the mid-October stabilization gate: most correctness cases pass, and the Ascend Qwen3.6 candidate
is measurable.

## Success Criteria

- FP32 reference cases are stable.
- BF16/FP16 production-path cases mostly pass or have named blockers.
- GPU Qwen3.6 is a usable regression target.
- Ascend Qwen3.6 candidate can run measurable key paths.
- Shared GPU/NPU reference cases are tracked.

## Non-Goals

- No final optimization signoff.
- No final Qwen3.5 benchmark data.
