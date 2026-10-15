# fix(precision): match HF normalization and router reduction order

Align RMSNorm, GDN gate normalization, router projection splits, probability normalization and shared-gate reduction with the measured reference arithmetic. Preserve the diagnostic accumulation modes and the probability-ordered route slots required by the complete reference FFN path. Tie ordering is handled by a separate following patch. All output arithmetic remains native WorkerOP code.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `python -m pytest -q tests/ut/python/test_qwen35_verify.py tests/ut/python/test_qwen35_122b_loader.py`. Per-branch results are recorded in the PR body.

Diagnostic Python probes are delivered in #224, after their native C symbols, SOP registrations and common helpers exist. They live under `python/tapid/bench/qwen35/`. This PR contains the production arithmetic change; the measured full48 acceptance is a combined-stack result.

## Dense model isolation (2026-10-15)

The MoE mixer now registers its own WorkerOP IDs 186-196 and tags prefixed
`qwen35_122b_`. Its GDN, attention and final-norm SOPs use those IDs.
The implementation and mixer metadata live under `qwen3_5_122b_moe`; the build
no longer links dense mixer translation units for `MODEL=qwen3_5_122b_moe`.
The dense workers and its GDN metadata header are restored to the common
upstream ancestor, preserving the upstream branch's later dense decode changes
when this stack is merged. Subsequent precision PRs modify only the private MoE bodies.

The common GateUp/Down bodies are unchanged. Dense MLP uses common GateUp
(ID 8), then dense DownAccum (ID 68) with its residual. MoE uses MoeGateUp
(ID 184) and MoeDown (ID 185), plus route weights and EP combine. The HF FFN
path remains confined to the MoE wrappers.

Run `python -m pytest -q tests/ut/python/test_qwen35_workerop_isolation.py`
and `make qwen35-sop-registration-test MODEL=qwen3_5_122b_moe` followed by
`./build/qwen35_sop_registration_test`. GPU evidence for the renamed bodies
must be collected separately; earlier measurements retain their original source IDs.
