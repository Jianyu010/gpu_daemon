# 2026-11-30 — Ascend C NPU Optimization + Benchmarking

## Goal

Finish Ascend C NPU optimization, benchmark, comparison, and project closeout with Ascend NPU as the
acceptance platform.

## Success Criteria

- Optimization changes preserve the October accuracy gates.
- Final report explains TAPID's Ascend runtime status, correctness, performance, and limitations.
- Qwen3.5-122B-A10B is the main benchmark target where feasible.
- Qwen3.6-A3B is clearly labeled as debug/regression/fallback.
- vLLM/GPU reference results are used as comparison context, not as a substitute for Ascend acceptance.
- Reproduction guide, raw logs, plots, and limitation/future-work sections are complete.

## Non-Goals

- No hidden substitution of GPU results for Ascend results.
- No production service launch requirement.
