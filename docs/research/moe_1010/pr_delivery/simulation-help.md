# feat(moe): execute the existing HelpManager policy on real GPUs

Adapt the repository's existing simulation HelpManager without replacing its decisions. Preserve thresholds, least-loaded unhelped expert selection, exclusive helper ownership, shared capacity pool, retraction threshold ; pending TTL is bypassed by synchronous copy/publication completion. Replace simulated transfer completion with observed P2P completion and publish only after requests drain. Add parity tests and the real-GPU timeline runner.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_moe_sim_help_timeline.py`. Per-branch results are recorded in the PR body.

The frozen four-layer/T64 test passes baseline, help1..4 and retraction twice (12/12). The adapter preserves the original simulation limitation that transferred work is subtracted from source load without adding it to provider load; this is documented rather than silently changed. The policy-independent native common module provides checkpoint loading and verification helpers; this runner uses SimulationHelpPolicy, not HotReplicaPolicy or ReplicaController.
