# fix(profile): capture explicit multi-request windows and idle helpers

Add schema 6 and mode 3 with host-controlled start/end boundaries on every participating GPU, including a helper that has no terminal output. Record real per-layer/expert routed tokens, jobs and WorkerOP body time, expose the window API and decoder, and calibrate GPU clocks against host-monotonic intervals with uncertainty bounds.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_core_profile.py tests/ut/python/test_moe_metrics.py tests/ut/python/test_moe_clock.py`. Per-branch results are recorded in the PR body.
