# fix(precision): preserve grouped expert sum order across EP return

Reduce the first eight routed contributions through four strided FP32 accumulators and then append the shared expert and residual tail. Preserve slot order across scatter/return. Enable the generic prefix rule only for the reference FFN build; the default combine remains available.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `git diff --check; python -m pytest -q tests/ut/python/test_qwen35_verify.py`. Per-branch results are recorded in the PR body.

Diagnostic Python probes are delivered in #224, after their native C symbols, SOP registrations and common helpers exist. They live under `python/tapid/bench/qwen35/`. This PR contains the production arithmetic change; the measured full48 acceptance is a combined-stack result.
