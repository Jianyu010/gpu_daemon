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
- router/top-k output for MoE, including Qwen selection and weighting
  semantics;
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

Correctness cautions:

- Full attention must include QK-norm: apply RMSNorm to query and key per head
  before RoPE.
- Full attention must consume `position_ids`, apply RoPE with the config
  parameters, and use a causal prefill mask. If a full-attention layer declares
  sliding-window behavior, that mask variant must be represented explicitly.
- Linear attention has its own positional/state handling. Do not route it
  through the full-attention RoPE path just to reuse a kernel.
- Router selection and weights must follow the inspected Qwen3.6 semantics:
  `[tokens,2048] @ [256,2048]^T`, fp32 softmax over all 256 experts, top-8
  selection, then renormalize the selected probabilities to sum to one and
  cast them back to the router-logit dtype. This checkpoint has no
  `routed_scaling_factor` or `e_score_correction_bias`; adding semantics from a
  different model family would be a correctness bug.
- Gated-DeltaNet/linear-attention prefill is the top Step 3 kernel risk. A
  materialized or chunked reference implementation is acceptable for the first
  correctness gate before a fused production WorkerOP lands.

## Verification

Exit proof:

- one Qwen layer's norm + token mixer output matches a reference within
  tolerance for small prefill batches;
- router/top-k ids and weights match reference output for the same hidden
  states;
- per-layer and cumulative tolerance budgets are recorded for bf16 TAPID output
  compared against fp32-aware reference accumulation;
- dispatch writes every routed row exactly once per selected expert;
- `valid` marks only occupied reception rows;
- `DestRoute` and `TokenId` survive the hop;
- no worker claims output blocks dynamically.
