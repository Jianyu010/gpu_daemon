# fix(precision): choose expert FFN reductions from actual segment lengths

Use actual contiguous expert token spans to select the measured GateUp-SiLU and Down projection reductions for segment lengths 1..1024. Include the small-M Down path and fallback for unsupported shapes. The CUDA WorkerOP computes the outputs; probe code only measures and checks them.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_bench_ffn.py tests/ut/python/test_bench_expert_weights.py`. Per-branch results are recorded in the PR body.

Diagnostic Python probes are delivered in #224, after their native C symbols, SOP registrations and common helpers exist. They live under `python/tapid/bench/qwen35/`. This PR contains the production arithmetic change; the measured full48 acceptance is a combined-stack result.
