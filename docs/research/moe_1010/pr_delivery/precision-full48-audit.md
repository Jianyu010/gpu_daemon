# test(moe): add streamed full48 precision and independent byte audits

Propagate actual native outputs through all 48 checkpoint layers in fresh per-layer runtime contexts, using saved initial checkpoint embeddings. Add an independent CPU audit of complete layer and final-norm bytes and repeat determinism; the streamed producer separately verifies router sets/order. Publish the combined-run boundary and reproduction commands.

This patch is one part of the October 13 delivery. Its immediate predecessor is the PR base, so its diff contains only this patch. Merge in the listed stack order; the stack ultimately targets `codex/issue188-ep` (existing draft #193).

## Validation boundary

The frozen combined implementation was validated on real A800 GPUs before these review branches were split. Its immutable source is [`98e1004`](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593). Those GPU results describe the complete stack, not an independently GPU-tested intermediate PR. The delivery checkout is on macOS; CUDA compilation and GPU reruns are unavailable here. Eight-GPU validation remains pending.

Frozen evidence: [precision report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md)

CPU checks for this scope: `python -m py_compile python/benchmarks/qwen35/qwen35_122b_streamed.py python/benchmarks/qwen35/qwen35_122b_streamed_identity.py; full Python unit suite`. Per-branch results are recorded in the PR body.

Frozen T4/T32/T64/T1024 runs pass the original atol=0.01/rtol=0.01 gate twice. T1024 all-layer outputs and final norm match HF bytes; short-sequence HF byte identity is not claimed. This is streamed validation, not a fully resident 48-layer prompt-to-token generation benchmark. Raw frozen evidence links belong to BESTTOOLBOX/gpu_daemon@98e1004 even when the document is reviewed in Jianyu's repository.

Review correction: numerical tolerance, router set/order equality and repeat byte identity are separate named gates. `passed` requires all of them, including repeat identity at every layer, not only final norm. The independent saved-file audit checks hidden/final bytes on a little-endian host; router evidence comes from the streamed producer. CPU test counts depend on optional torch/safetensors/jq availability.
