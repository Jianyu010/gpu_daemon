# Phase 5b Step 3 PROGRESS - Token Mixer + Dispatch, Simple Path

**Status:** not started.
**Primary milestone:** 2026-08-31 Qwen3.6 MoE layer GPU correctness.

## Checklist

- [ ] Add Qwen client WorkerOP ids.
- [ ] Register RMSNorm WorkerOP.
- [ ] Register RouterTopK WorkerOP.
- [ ] Register FullAttentionPrefill WorkerOP.
- [ ] Register LinearAttentionPrefill WorkerOP or explicit unsupported gate.
- [ ] Implement full-attention QK-norm, RoPE/`position_ids`, and causal or
      sliding-window mask semantics.
- [ ] Implement router `norm_topk_prob`, `routed_scaling_factor`, and
      `e_score_correction_bias` semantics.
- [ ] Add SOP for full-attention layer mixer + dispatch.
- [ ] Add SOP for linear-attention layer mixer + dispatch.
- [ ] Stamp `DestRoute`, `TokenId`, `valid`, and contribution expectation data.
- [ ] Use JobIssuer-owned `recv_refs[]`; workers must not claim blocks.
- [ ] Add hidden-state, router-logit, and top-k dump hooks.
- [ ] Add single-GPU token-mixer correctness tests.
- [ ] Add multi-GPU dispatch row-conservation test.
- [ ] Add SDK-boundary lint coverage for Qwen WorkerOP/SOP files.

## Source Truth

- `include/tapid/worker_op.cuh`
- `include/buffer_types.cuh`
- `src/scheduler_daemons.cu`
- `src/kernels/`
