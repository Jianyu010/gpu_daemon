# fix(precision): reproduce GDN projection and operand arithmetic

Match the observed BF16-weight BA projection split reduction, ConvSiLU division, q/k L2 normalization and log1p softplus order behind the HF operand switch. Keep FP64 diagnostics out of FP32 staged/thin fast paths. Use shape-based arithmetic selection without hard-coded expert IDs or output values.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_gdn_prefill_e2e.py tests/ut/python/test_gdn_bench_case.py`. Per-branch results are recorded in the PR body.

Diagnostic Python probes are delivered in #224, after their native C symbols, SOP registrations and common helpers exist. They live under `python/tapid/bench/qwen35/`. This PR contains the production arithmetic change; the measured full48 acceptance is a combined-stack result.

HF packed B/A stripes require T1024, K3072, BA128 and F32. Other token lengths retain GemmTile. T4/32/64 are tolerance passes, not byte-identity claims. The #224 runner logs applicable arithmetic paths once per input length.
