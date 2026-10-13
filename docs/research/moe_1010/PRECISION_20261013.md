# Native MoE precision work, October 13

> Frozen validation: BESTTOOLBOX/gpu_daemon@98e1004, including Jianyu development snapshot 7dd5cfc.
> These are combined-stack GPU results from before dense decode merge b88f89b (PR #201).
> The split review heads have CPU checks; CUDA/GPU reruns and eight-GPU validation remain pending.

## Gate and current status

🟢 **The final v12 full48 numerical propagation gate passed on October 13.**
All 48 layers and final normalization pass for T4/32/64/1024, with two repeats.
All outputs are finite; every layer and final output is repeat-identical.
Router expert sets and order agree at every layer. A separate SHA256 audit of
the saved native F32 files establishes exact HF byte identity for all 48
T1024 layer outputs and final normalization. Shorter lengths pass the original
tolerance but are not byte-identical to HF. The fix first passed as v11; v12 passes again after the latest upstream merge.
Earlier failures remain below.

| Tokens | Final relRMS | Final max absolute error | Out-of-tolerance elements | Result |
| --- | --- | --- | --- | --- |
| 4 | 5.193351572578708e-6 | 0.0006351470947265625 | 0 | 🟢 PASS |
| 32 | 2.6863057261556756e-6 | 0.0005044937133789062 | 0 | 🟢 PASS |
| 64 | 2.666036073862957e-6 | 0.0003528594970703125 | 0 | 🟢 PASS |
| 1024 | 0 | 0 | 0 | 🟢 PASS; exact HF bytes |

The gate retains `atol=0.01, rtol=0.01`, finite outputs, exact repeat identity,
and separately reported routing comparisons. Actual native F32 outputs feed
the next checkpoint layer. Each layer uses a fresh process to fit the current
server. This establishes a numerical propagation test, not resident full48
EP8 execution. The initial input is the pinned checkpoint embedding stored in
the reference artifact. Every subsequent layer consumes the previous native
layer's output; no reference expert IDs or intermediate layer activations are
injected. Component oracles run outside the persistent session.

## Concrete arithmetic changes

| Path | Change and measured component result |
| --- | --- |
| GDN b/a projections | Three outer K splits and four internal 8-wide streams reproduce the pinned HF reduction |
| GDN convolution, normalization, softplus | Explicit rounding/division and matching CUDA reduction order |
| GDN scan | Native 64-token chunk algebra and matching cumulative/triangular reductions; seven L0 stages and residual bitwise exact |
| MoE GateUp | Use the actual contiguous expert segment extent to select the measured K reduction; all 195 routed experts used by L0 plus the shared expert are bitwise exact on their complete actual operands |
| Shared gate | Descending warp reduction with FMA; complete T1024 output bitwise exact |
| MoE Down | Shape-dependent K splits plus cache-sized K chunks, per-lane merges and a serial 16-lane sum for small GEMM/GEMV; all 196 complete L0 expert outputs now match on identical operands |
| Attention K/V projections | Eight K splits for the pinned M1024/N512/K3072 shape |
| RoPE frequencies | Match the reference generator's CUDA-materialized F32 frequency buffers; standalone probes explicitly reproduce that configuration-derived materialization |
| Attention | Explicit native eager FP32 QK → softmax → P×V → sigmoid gate, matching HF's arithmetic rather than online accumulation |
| Complete L3 FA mixer | All five prefix/final endpoints were exact with the v8 standalone CPU-frequency oracle; v10 aligns the oracle with the saved full reference's CUDA-frequency materialization |
| Routed-expert combine | Preserve top-k probability order and use the full model's four-accumulator strided sum, then add shared/residual tails; the reconstructed grouped sum matches the saved L0 expert output bitwise |

All bodies remain CUDA WorkerOP computations. The runtime never calls Torch
or cuBLAS to substitute a native stage. Public CUDA/CUPTI launch metadata was
queried only in standalone probes with no persistent session running.

The shape policies were measured on the pinned sm80 / Torch 2.6.0+cu124
reference with TF32 disabled. They contain dimensions and reduction choices,
not weights, expert IDs, or reference outputs. They are not a portable cuBLAS
selection contract. New arithmetic is opt-in through `GDN_HF_OPERANDS`,
`GDN_HF_CHUNK`, `FA_HF_OPERANDS`, and `MOE_HF_FFN`; original paths remain
available for comparison and unsupported shapes.

## Why component matches alone were insufficient

The v6 candidate had final T1024 relRMS `0.06087085653` and 499,069 elements
outside tolerance. The v7 candidate aligned GateUp/shared gate but retained
the old attention arithmetic. It still failed: final relRMS
`0.13670142382382092`, 1,756,228 mismatched elements. Tiny upstream changes can
alter discrete top-k routing, so reducing one local error does not guarantee
a smaller full-model error. Failed candidates remain attached as evidence.

The v8 candidate additionally aligns attention operands, eager attention, and
most Down reductions. The full-model regression is the deciding result.

| Historical candidate | T1024 final relRMS | Out-of-tolerance elements | Outcome |
| --- | --- | --- | --- |
| v6 | 0.060870856530073195 | 499,069 | Failed; first route-set difference L15 |
| v7 | 0.13670142382382092 | 1,756,228 | Failed; first route-set difference L6 |
| v8 | 0.0027124089410587734 | 9,407 | Failed; first route-set difference L45 |
| v10 | 0.002066981110625932 | 2,624 | Failed; exact through L33, equal-probability ordering difference L34, first route-set difference L46 |

All four candidates had finite, repeat-identical final outputs. A small final
relRMS is insufficient when individual elements still fail the original gate.

The decisive integration difference was the HF backend. Constructing the
complete `Qwen3_5MoeTextModel` selects `config._experts_implementation =
"grouped_mm"`. A standalone sparse module with `None` falls back to its
ascending-expert loop. The complete reference restores original top-k order
and calls `weighted_out.view(tokens, top_k, hidden).sum(dim=1)`. The previous
native ascending serial sum therefore differed even when every individual
expert matrix result matched. The grouped reduction was reproduced exactly
against the saved reference before changing native combine semantics.

`EP_SUM_PREFIX` is a generic core arithmetic policy: a four-accumulator
strided prefix followed by a serial tail. It defaults to zero (legacy serial
sum). The Qwen grouped-expert build selects eight, preserves original top-k
ordinals, and uses its final two slots for shared and residual contributions.
The core contains no model IDs or expert-selection policy. The profiler
builder selects this automatically with `--moe-hf-ffn`.

After grouped sum alignment, T1024 was bitwise exact through L33. At L34,
two equal probabilities were returned in a different order despite an identical
expert set. That one rounding difference later changed a router decision.
The native opt-in path now reproduces the pinned Torch algorithm: gather by
index above the kth threshold, append kth ties, then apply the padded-32
unstable bitonic network. There are no hardcoded row IDs or expert IDs.
The actual L34 oracle now matches both expert order and probabilities exactly.
Source: [Torch CUDA top-k](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/TensorTopK.cpp),
[small-sort selection](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/Sort.cu),
and the installed `SortUtils.cuh` network.

## Reproduction and evidence

Use the server environment in [PROJECT_STATUS](../../../PROJECT_STATUS.md).
Build in a fresh directory, preserving the source/library seal:

```sh
python scripts/research/moe_1010/build_profile_library.py \
  --build-dir build-accuracy-long --workers 80 --max-tokens 10240 \
  --token-buffers 15 --router-accum 5 \
  --gdn-hf-operands --gdn-hf-chunk --fa-hf-operands --moe-hf-ffn \
  --cccl-include ../toolchain/cccl/nvidia/cuda_cccl/include
python python/tapid/bench/qwen35/qwen35_122b_streamed.py \
  --checkpoint ../data/Qwen3.5-122B-A10B --reference-dir ../data/reference48 \
  --lib build-accuracy-long/libtapid_profile_py.so \
  --output-dir ../data/results/new-accuracy-full48 --layers 48 \
  --token-lengths 4,32,64,1024 --repeats 2 --candidate hf-moe-ffn \
  --require-build-provenance --work-slabs 9
```

- [Passing v12 full48 native report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_stream48_hf_v12.json)
- [Independent saved-output SHA256 audit](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_streamed_identity_v12.json)
- [Full48 execution log](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_stream48_hf_v12.log)
- [Complete FFN component probe](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_moe_probe_v8.json)
- [All 196 complete L0 FFN outputs, including small-row Down reductions](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_moe_probe_v9.json.gz)
- [Grouped-expert reduction reconstruction](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_moe_grouped_sum.json.gz)
- [Actual L34 top-k tie-order probe, v11](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_router_tie_v11.json)
- [Complete FA component probe](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_fa_probe_v8.json)
- [Attention launch metadata](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_fa_attention_launches.json)
- [Failed v7 full48 report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_stream48_hf_ffn_v7.json)
- [v8 full48 report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_stream48_hf_v8.json)
- [Failed v10 full48 report](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_stream48_hf_v10.json.gz)
- [v12 long build seal](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/build-night-20261013-r5-hf-w80-v12.build.json)
- [v12 short/timeline build seal](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/build-night-20261013-r5-hf-w32-v12.build.json)
- [Final SDK boundary check](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/evidence/night_20261012/codex_20261013_night_sdk_v12.log)

Raw native/HF component carriers, full propagated outputs, diagnostic launches,
and failure logs remain under the server project's `data/results` and `logs`.
Checkpoints, reference tensors, and CUDA libraries are external to Git.
