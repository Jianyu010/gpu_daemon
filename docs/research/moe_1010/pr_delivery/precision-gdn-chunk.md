# fix(precision): align the 64-token GDN chunk recurrence with HF

Implement the reference 64-token triangular chunk recurrence, scan order and FP32 FMA reduction inside the native WorkerOP. Select the matching shared-memory descriptors only when the HF chunk mode is enabled and retain the earlier path for other builds.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_gdn_sop_source.py tests/ut/python/test_gdn_mlp_layer_case.py`. Per-branch results are recorded in the PR body.

Diagnostic Python probes are delivered in #224, after their native C symbols, SOP registrations and common helpers exist. They live under `python/tapid/bench/qwen35/`. This PR contains the production arithmetic change; the measured full48 acceptance is a combined-stack result.

HF chunk dispatch requires F32, DK=DV=128, head-aligned columns and 256 worker threads; other shapes retain the generic recurrence. The pinned transformers path must be recorded with the oracle (export branch versus triangular solve). The full48 tolerance and saved-file byte comparisons are measured observations, not a claim that upstream always takes the explicit inverse branch.
