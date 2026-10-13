# fix(ep): snapshot layer-specific owners and distribute replica work

Publish actual (layer, expert) residency from each bound weight table. Snapshot the owner mask during count and reuse it during scatter, preventing destination reservation mismatches. Select replicated destinations deterministically across the legal owner set rather than always selecting its lowest rank. Extend checkpoint sharding and placement validation to the compiled 1..8-rank envelope.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_qwen35_122b_placement.py tests/ut/python/test_qwen35_122b_loader.py; c++ ep_replica_host_test`. Per-branch results are recorded in the PR body.
