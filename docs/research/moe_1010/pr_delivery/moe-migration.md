# feat(moe): migrate both expert matrices with durable acceptance evidence

Manage preallocated helper slots, copy GateUp and Down over P2P, publish complete tables at drained request boundaries, and retract bindings before reclaiming slots. Add fail-closed correctness, helper-compute and latency gates plus source/build provenance. Provide a complete-layer EP1/EP2 reproduction runner and capacity-safe benchmark inputs.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_moe_acceptance.py; bash tests/ut/source_contracts/sdk_boundary_lint.sh`. Per-branch results are recorded in the PR body.

The fixed-world warm-help path uses already launched GPUs. It does not provide live process joining or global expert repartition. The EP1/EP2 frozen fixture covers all 256 experts with a 224/32 partition.
