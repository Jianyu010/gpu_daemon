# Qwen3.6-27B Real Prefill Comparison Results

**Date:** 2026-08-15

**Issue:** #121

## Experiment

The comparison ran `Qwen/Qwen3.6-27B` at immutable revision
`6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`. The checkpoint index SHA-256 was
`a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b`.

Transformers 5.14.1 widened the official BF16 checkpoint values exactly to
FP32 and ran FP32 activations across two NVIDIA L20X GPUs. TAPID used BF16
weight storage and FP32 activation storage on one L20X. Ten prompts were run
independently with 4–8 tokens each. Inputs were tokenizer embedding matrices;
outputs were the matrices after the model-wide final RMSNorm and immediately
before the LM head.

All CUDA commands ran through `gpu run`. The dirty shared checkout on the node
was not modified; the experiment used
`$HOME/software/gpu_daemon_issue121_prefill`.

## Real-model contract findings

The initial run exposed three assumptions that synthetic tests had not covered:

1. Ordinary Qwen3.6 RMSNorm checkpoint parameters are zero-centered.
   Transformers multiplies by `1 + weight`, while the TAPID WorkerOP accepts a
   direct multiplicative scale. The adapter now materializes `1 + weight` and
   stores the resulting scale as BF16. The GDN gated RMSNorm already stores a
   direct scale and is not transformed.
2. Full-attention `q_proj` stores per-head `[q_head, gate_head]` rows. The
   adapter now deinterleaves them into TAPID's `[all_q, all_gate]` layout.
3. Transformers applies `attention * sigmoid(gate)`; the earlier TAPID
   synthetic contract used SiLU, so the FA WorkerOP and goldens were corrected
   to sigmoid.

Depth probes made both failures unambiguous. Before the norm fix, layer-0 GDN
had relative RMS error `0.851`; after it, the error was `1.75e-4`. Before the FA
fix, the first full-attention layer jumped from layer-2 error `3.62e-4` to
layer-3 error `1.21`; after the fix, the layer-3 mixer error was `0.00184` with
cosine similarity `0.99999968`.

The FA gate correction is a small WorkerOP arithmetic change. Therefore the
original hypothesis that only SOP dtype identifiers needed modification is not
fully valid for the pinned real model.

## Final matrix comparison

| Prompt | Tokens | Relative RMS | Relative max | Max abs | Cosine |
|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 0.003184 | 0.003218 | 0.111660 | 0.999994975 |
| 1 | 5 | 0.002723 | 0.002444 | 0.139149 | 0.999996319 |
| 2 | 7 | 0.002831 | 0.003158 | 0.145363 | 0.999996033 |
| 3 | 6 | 0.003739 | 0.003337 | 0.081778 | 0.999993025 |
| 4 | 4 | 0.002595 | 0.001988 | 0.104193 | 0.999996640 |
| 5 | 6 | 0.002594 | 0.002607 | 0.136253 | 0.999996634 |
| 6 | 5 | 0.003501 | 0.003475 | 0.091549 | 0.999993872 |
| 7 | 4 | 0.003674 | 0.003891 | 0.117374 | 0.999993293 |
| 8 | 6 | 0.002702 | 0.003863 | 0.146198 | 0.999996371 |
| 9 | 8 | 0.003940 | 0.003410 | 0.155777 | 0.999992276 |

Aggregate results across the ten prompts:

- relative RMS: mean `0.003148`, median `0.003008`, maximum `0.003940`;
- relative max: mean `0.003139`, median `0.003278`, maximum `0.003891`;
- RMSE: mean `0.006100`, median `0.005799`, maximum `0.007705`;
- cosine similarity: mean `0.999994944`, median `0.999995504`, minimum
  `0.999992276`;
- maximum absolute error: mean `0.122929`, maximum `0.155777`.

The report's `rel_rms > 1e-3` diagnostic trigger fires for all ten prompts. It
was deliberately defined as a localization trigger, not a pass/fail threshold.
After correcting the three real-model contract mismatches, the remaining error is
stable across prompts at roughly 0.26%–0.39% relative RMS and is consistent
with BF16 weight storage plus FP32 activation and differing accumulation order.

## Verification

- The local Python suite, excluding the pre-existing environment-dependent
  `test_gdn_scan_capture_is_reproducible`, passed with `127 passed`, `7 skipped`,
  and `1 deselected`. The issue-specific suite passed `23/23`.
- The SDK boundary lint passed. Its local NVCC self-containment portion was
  skipped because NVCC is not installed on the Mac host.
- On `gpu_node`, an incremental `sm_89` build of `qwen27b-kernel-test`,
  `sop-gate-test`, and `tapid-pyshim` exited successfully.
- Both CUDA gates ran through a one-GPU `gpu run` reservation: the Qwen kernel
  gate passed `14/14`, and the registered-SOP gate passed `7/7`.
- Regenerating the packed `fa_full_attn` golden was required after the sigmoid
  correction. Its local and remote SHA-256 is
  `79ea4c3fe6ba409491071211880f12abd8dcc23aa4102df3b374d0d94776cb67`.

## Artifacts on `gpu_node`

```text
$HOME/software/gpu_daemon_issue121_prefill/golden/real/issue121-prefill/
  reference/               # 10 Transformers safetensors + manifest
  tapid-fa-corrected/       # 10 TAPID safetensors + manifest
  comparison.json          # strict per-prompt and aggregate report
```

The reference prompt-0 artifact additionally contains selected decoder depth
boundaries used for localization. Earlier deliberately incorrect diagnostic
directories remain separate and are not inputs to `comparison.json`.

## Warm steady-state latency follow-up

The original per-prompt TAPID timer did not include checkpoint reading, host
weight preparation, session startup, or weight upload. It started immediately
before `submit` and ended after the blocking `fetch`, CPU tensor construction,
and artifact write. Prompts 1–9 already shared one session and one weight bind.

A follow-up benchmark narrowed the timed TAPID region to `submit` through the
blocking `fetch`, with no tensor construction or artifact write. It used one
unmeasured warmup followed by multiple requests in the same Python process,
session, weight binding, and 129-step pipeline. Transformers similarly used one
warmup, then synchronized all participating GPUs immediately before and after
each decoder forward.

On GPU 0, which is local to NUMA node 0, TAPID took `124.614 s` for warmup and
`128.355 s` / `129.412 s` for warmed 4-token / 5-token requests. Weight
preparation (`43.601 s`), session open (`0.981 s`), weight binding (`14.796 s`),
and launch/program setup (`0.321 s`) were outside those request timings.
`submit` itself took about `0.075 ms`; almost all request time was spent waiting
for `fetch` to observe completion of the full pipeline.

Transformers loaded the FP32-widened model across two L20X GPUs in `19.755 s`.
Its first 4-token warmup took `0.645 s`; warmed 4-, 5-, 7-, and 6-token forwards
took `0.2379 s`, `0.2366 s`, `0.2451 s`, and `0.2367 s`, respectively (mean
`0.2391 s`). Against the two warmed GPU-0 TAPID requests, this is approximately
a 543x latency difference. This small-sequence experiment is a latency check,
not a throughput benchmark.

TAPID was sensitive to NUMA placement. An unbound run on GPU 7 (NUMA node 1)
measured `204.96–208.20 s` after warmup. Repeating on GPU 7 with both CPU and
memory bound to NUMA node 1 reduced a warmed 4-token request to `142.278 s`.
The production benchmark command should therefore bind host CPU and memory to
the NUMA node local to the selected GPU; otherwise cross-run latency is not
comparable.
