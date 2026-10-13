# fix(ep): finish descriptor and plan uploads before publication

Order expert descriptors, graph templates, graph headers and plan mailboxes on their nonblocking upload streams. Complete each upload before publishing router ownership or ringing the device command doorbell, so persistent workers cannot consume stale descriptors. Include explicit timeout and plan diagnostics.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `git diff --check; python -m pytest -q tests/ut/python/test_pyshim_source.py`. Per-branch results are recorded in the PR body.

Rebinding and reclamation in the delivered runners occur only after all earlier requests have been fetched. This patch does not authorize changing weights while an old request is still executing.
