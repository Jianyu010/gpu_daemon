# 2026-08-31 — Qwen3.6-Weight TAPID-Native MoE Layer

## 2026-08-21 Scope Amendment — Coordination-Wheel Puncture Experiment

The project mainline has shifted to bringing up and optimizing the complete
Qwen3.6-27B dense-model flow on vLLM. Completing a production-comparable
TAPID-native MoE layer now would require optimizing TAPID core, Tensor Core
WorkerOPs, and the full inference backend at the same time, and would compete
directly with that mainline.

The 2026-08-31 MoE milestone is therefore re-scoped to a bounded puncture
experiment: run the existing coordination-wheel policy on top of vLLM's real
single-layer FusedMoE/Expert-Parallel data plane, using real
Qwen3.6-35B-A3B weights and real Transformers-generated prefill/decode traces
on eight GPUs. The experiment compares vLLM native, the patched harness with
coordination disabled, and dynamic coordination enabled. It does not compare
against vLLM async EPLB and does not claim that TAPID as a whole is faster than
vLLM.

The complete design, execution gates, hotspot policy, slot lifecycle, metrics,
and implementation work breakdown are in
[coord-wheel-vllm-fusedmoe-puncture-plan.md](coord-wheel-vllm-fusedmoe-puncture-plan.md).

The original goal below is retained as the historical productionization path.
It is no longer the active 8-31 acceptance contract.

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
- Combine performs weighted scatter-add and returns rows by dest-route.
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
