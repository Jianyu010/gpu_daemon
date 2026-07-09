# Phase 5b Step 3 DESIGN - Token Mixer + Dispatch, Simple Path

## Goal

Build the first post-input Qwen computation slice: normalization, token mixer,
router, and dispatch into per-device reception blocks. This step keeps a
simple conserved-batch path: no dynamic re-batching, no spill, and no
token/sequence-ready fire. It proves the issue path and sidecar stamping before
the harder regrouping steps.

## Scope

In scope:

- RMSNorm and token-mixer WorkerOPs for Qwen text prefill;
- full-attention path using a fused FlashAttention-style WorkerOP for
  `full_attention` layers;
- Qwen linear-attention mixer path as a sibling WorkerOP/SOP for
  `linear_attention` layers;
- router/top-k output for MoE;
- `BulkByDevice` dispatch into JobIssuer-stamped `ScoreBoard.recv_refs[]`;
- `DestRoute`, `TokenId`, `ContribCount.expected`, and `valid` sidecar writes
  where needed by downstream steps.

Out of scope:

- expert FFN compute;
- receiver local regroup and overflow handling;
- sequence-ready pre-attention re-batch;
- dynamic hot-expert coordination.

## Architecture

The simple path treats one input cohort as conserved rows. Routing may send rows
to different expert devices, but it does not yet create multiple dynamic
windows. JobIssuer pre-claims the destination table from placement and SOP
metadata. WorkerOP bodies compute routing and write payload rows to stamped
destinations; they do not claim blocks or choose transport.

```text
Input block
  -> RMSNorm
  -> TokenMixer(linear_attention or full_attention)
  -> Router/TopK
  -> BulkByDevice dispatch
  -> Reception blocks on expert-owner devices
```

For Qwen3.6, "token mixer" is deliberately broader than "FlashAttn":
`full_attention` layers use the full-attention path, while `linear_attention`
layers use a separate Gated-DeltaNet/linear-attention path. The layer-shape
template from Step 2 chooses the node kind per layer.

## Verification

Exit proof:

- one Qwen layer's norm + token mixer output matches a reference within
  tolerance for small prefill batches;
- router/top-k ids and weights match reference output for the same hidden
  states;
- dispatch writes every routed row exactly once per selected expert;
- `valid` marks only occupied reception rows;
- `DestRoute` and `TokenId` survive the hop;
- no worker claims output blocks dynamically.

