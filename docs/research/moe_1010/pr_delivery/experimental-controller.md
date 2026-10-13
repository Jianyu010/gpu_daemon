# feat(moe): isolate the experimental cost-aware replica controller

Keep the earlier EWMA/copy-cost replica policy and warm/cold diagnostic runners in a separate reviewable patch. Model helper memory reserves and transfer costs, enforce numerical/compute gates and exercise real outstanding-request quotas in A/B runs. This policy is experimental and is not the HelpManager method used for the requested original-policy acceptance.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_moe_balance.py tests/ut/python/test_moe_controller.py tests/ut/python/test_qwen35_help_ab.py tests/ut/python/test_moe_metrics.py`. Per-branch results are recorded in the PR body.

Maintain this PR as a draft unless this alternative policy is desired. Eight-card execution is not verified.
