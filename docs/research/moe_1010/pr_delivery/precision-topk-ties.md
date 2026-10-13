# fix(precision): reproduce reference top-k tie ordering

Replay the pinned torch 2.6 top-k gather and unstable bitonic ordering for 256 experts and top-8. Resolve equal-probability slot ordering that changes later FFN reduction results, including the observed layer-34 tie. Selection is computed from probabilities and valid lanes, with no fixed expert IDs.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `git diff --check; python -m pytest -q tests/ut/python/test_qwen35_verify.py`. Per-branch results are recorded in the PR body.

This arithmetic matches the pinned reference implementation; a different Torch/backend version needs a fresh numerical gate rather than an assumption that its tie behavior is identical.
