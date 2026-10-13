# build(moe): expose consistent worker, token and device capacities

Share explicit WORKERS/MAX_TOKENS/TOKEN_BUFFERS/MAX_DEVICES across every ABI participant, retain A100 defaults and legacy aliases, append the compiled row capacity to the Python ABI, and allow reduced-capacity MoE carriers with runtime input limits. Register the arithmetic and timeline build switches used by the following patches; the switches do not add their implementations here.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_capacity_profiles.py tests/ut/python/test_bench_abi.py`. Per-branch results are recorded in the PR body.

Device capacity permits 1..8 ranks; it does not provide live rank joining or prove an eight-card run.

Review correction: the legacy `BindExpertPool` cap is `256 / MAX_DEVICES`: 32 per rank for MAX_DEVICES=8, formerly 64 for four ranks. Its total legacy pool stays 256. The model-side MoE `bind_expert_weights` table is separate and is not restricted to that cap. The a100 profile test now checks evaluated defaults (99 workers, 16 slabs). The source contract also prepares for append-only trace-capacity introspection; the legacy mirror remains checked until the ABI is exported.
