# 2026-08-31 — Qwen3.6-Weight TAPID-Native MoE Layer

## Goal

Run and verify a real TAPID-native MoE layer on the Phase 5a registry spine, using Qwen3.6-A3B weights
as the fast debug target.

This is the bridge between July's architecture/API convergence and the later EPLB/vLLM evidence path.
The point is not an isolated MoE demo; the point is a MoE layer that exercises the real TAPID runtime
shape with real model weights.

## Success Criteria

- Qwen3.6 weights are loaded/mapped into the TAPID weight/role convention.
- Trace-fed or HF-derived routing is accepted as the temporary router input.
- Dispatch uses the bulk-send/local-regroup path.
- ExpertFFN runs through the WorkerOP ABI.
- Combine performs weighted scatter-add and returns rows by back-route.
- Output matches `ffn_reference.py` or an equivalent numpy/PyTorch oracle within the agreed tolerance.
- The run records commands, GPU topology, commit, and any skipped pieces.

## Required Coupling

- The implementation must use the 5a DataBlock/Pipeline/SOP/WorkerOP substrate.
- Results should become the basis for the resumed Qwen3.5 EPLB/vLLM comparison path.
- Ascend acceptance cases should reuse the same reference inputs where possible.

## Non-Goals

- No full model forward yet.
- No on-device router requirement.
- No final Ascend benchmark claim.
