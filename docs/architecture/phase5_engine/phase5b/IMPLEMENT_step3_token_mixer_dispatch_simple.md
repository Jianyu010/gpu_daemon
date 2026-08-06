# Phase 5b Step 3 IMPLEMENT - Token Mixer + Dispatch, Simple Path

## Current Code Facts

- `include/tapid/worker_op.cuh::TileCtx` already exposes inputs, weights,
  output refs, route sidecars, token sidecars, `valid`, and `emit_row`.
- Issue #30 (core, blocking) is a gate-zero prerequisite: `emit_row(dst_ref,
  row, route)` currently marks `DestRoute` + `valid[]` only and never writes the
  payload row into the pre-claimed reception block. The WriteLocal branch must
  land before single-device dispatch is verifiable; the WriteRemote
  inline/staged branches gate cross-device dispatch (Step 4) and fence stress
  (Step 9). Land #30 by PR before claiming Step 3 status.
- `ScoreBoard.recv_refs[]` and `recv_blocks[]` exist in `include/buffer_types.cuh`.
- `src/scheduler_daemons.cu` contains destination-table and receive-ring logic
  used by the current movement tests.
- `FuncType` currently has GEMM, Softmax, SiLU, GateUpSwiGLU, and Down, but no
  Qwen RMSNorm, router, full-attention, or linear-attention ids.
- `REGISTER_WORKER_OP` is keyed by `FuncType`; new registered bodies can use
  the Tier-2 fallback table only after the id-space decision from Step 2 is
  made explicit.
- `src/kernels/` has reusable GEMM, softmax, activation, and expert FFN kernels
  that can seed correctness tests.

## Coding Strategy

1. Use the WorkerOP identity strategy frozen in Step 2. If Qwen WorkerOP ids
   require new core `FuncType` values or a reserved client range, land that core
   ABI PR first; do not hide it inside the Step 3 client patch.
2. Add Qwen WorkerOP ids for RMSNorm, RouterTopK, FullAttentionPrefill, and
   LinearAttentionPrefill using that approved id strategy.
3. Register WorkerOP descriptors through `REGISTER_WORKER_OP`.
4. Add SOP descriptors for:
   - norm + full-attention + router/dispatch;
   - norm + linear-attention + router/dispatch.
5. Start with correctness kernels, not peak kernels. The full-attention path can
   first use a fused or materialized reference implementation, then optimize
   into FlashAttention once semantics are fixed.
6. Implement Qwen full-attention semantics before optimizing: QK-norm,
   RoPE/`position_ids`, causal or sliding-window mask, and config-derived head
   layout.
7. Implement router semantics before optimizing: top-k selection with
   correction bias, top-k weight normalization, and routed scaling factor.
8. Router WorkerOP stamps routed rows through `ctx.emit_row(dst_ref, row, route,
   expected)` or equivalent. `expected` should reflect top-k plus shared/residual
   contributions when that information is already available.
9. Ensure JobIssuer owns destination-table creation. WorkerOPs read
   `ctx.out_ref_for_device(dev)` only.
10. Add per-row reference dump hooks for hidden state after norm, token mixer,
   router logits, top-k ids, and top-k weights.

## Failure Handling

- If the current `TileCtx` or `Job` arity cannot express required Qwen operands,
  open a TAPID-core issue and fix the generic arity contract separately.
- If there is no approved WorkerOP id-space path, block on the Step 2 ABI
  decision or a core PR rather than casting arbitrary integers to `FuncType`.
- If `BulkByDevice` transport lacks a production path for this SOP, keep the
  client branch blocked and issue a core transport bug rather than embedding
  dispatch into a Qwen kernel. Issue #30 is the known transport-port gap here.
- If Qwen linear attention is too large for the first slice, the step may
  initially gate `full_attention` layers only, but `linear_attention` must fail
  as unsupported rather than run the wrong node.

## Tests

- CPU/Hugging Face comparison for RMSNorm.
- CPU/Hugging Face comparison for router logits/top-k.
- Small full-attention prefill comparison.
- Small linear-attention prefill comparison or explicit unsupported test until
  implemented.
- Multi-device dispatch conservation test: every `(seq_id, pos, expert)` lands
  once and only once.
- Source-contract check that no Qwen WorkerOP includes private core headers.
