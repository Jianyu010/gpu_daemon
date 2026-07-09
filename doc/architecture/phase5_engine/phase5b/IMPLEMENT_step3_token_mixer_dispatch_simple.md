# Phase 5b Step 3 IMPLEMENT - Token Mixer + Dispatch, Simple Path

## Current Code Facts

- `include/tapid/worker_op.cuh::TileCtx` already exposes inputs, weights,
  output refs, route sidecars, token sidecars, `valid`, and `emit_row`.
- `ScoreBoard.recv_refs[]` and `recv_blocks[]` exist in `include/buffer_types.cuh`.
- `src/scheduler_daemons.cu` contains destination-table and receive-ring logic
  used by the current movement tests.
- `FuncType` currently has GEMM, Softmax, SiLU, GateUpSwiGLU, and Down, but no
  Qwen RMSNorm, router, full-attention, or linear-attention ids.
- `src/kernels/` has reusable GEMM, softmax, activation, and expert FFN kernels
  that can seed correctness tests.

## Coding Strategy

1. Add Qwen WorkerOP ids for RMSNorm, RouterTopK, FullAttentionPrefill, and
   LinearAttentionPrefill. Keep ids in a Qwen client header.
2. Register WorkerOP descriptors through `REGISTER_WORKER_OP`.
3. Add SOP descriptors for:
   - norm + full-attention + router/dispatch;
   - norm + linear-attention + router/dispatch.
4. Start with correctness kernels, not peak kernels. The full-attention path can
   first use a fused or materialized reference implementation, then optimize
   into FlashAttention once semantics are fixed.
5. Router WorkerOP stamps routed rows through `ctx.emit_row(dst_ref, row, route,
   expected)` or equivalent. `expected` should reflect top-k plus shared/residual
   contributions when that information is already available.
6. Ensure JobIssuer owns destination-table creation. WorkerOPs read
   `ctx.out_ref_for_device(dev)` only.
7. Add per-row reference dump hooks for hidden state after norm, token mixer,
   router logits, top-k ids, and top-k weights.

## Failure Handling

- If the current `TileCtx` or `Job` arity cannot express required Qwen operands,
  open a TAPID-core issue and fix the generic arity contract separately.
- If `BulkByDevice` transport lacks a production path for this SOP, keep the
  client branch blocked and issue a core transport bug rather than embedding
  dispatch into a Qwen kernel.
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

