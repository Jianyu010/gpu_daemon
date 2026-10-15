# Detailed precision PR validation

October 13, 2026 (Asia/Shanghai). Measured on one real A800 80GB PCIe, physical GPU3. Prefill only.

## Read the results correctly

The complete implementation is frozen at delivery head `7cb27b743abe75ab74adb41277d2276c0af60ce3`. This report measures feature ablations of that implementation, not every intermediate PR branch. Each before/after implementation change is explained below and its exact Git diff is supplied. All GPU tests use the real pinned Qwen3.5-122B-A10B weights and the saved HF FP32 oracle; activations stay FP32, checkpoint BF16 values are widened exactly, and TF32 is disabled.

The numerical acceptance criterion is finiteness, the original per-element `abs(native - HF) <= 0.01 + 0.01 * abs(HF)` at every executed layer and final norm, and byte-identical repeats. Expert-set/order matching and exact HF byte identity are additional observations. Relative RMS is `||native - HF||2 / ||HF||2`; it is not a percentage drop in language-model accuracy.

Accuracy propagates native saved outputs from the initial embedding through 48 layers. No golden expert IDs or HF intermediate activations are supplied to that chain. A rejected variant retains its first failed gate and then its failing lengths plus T1024 continue to the final norm. Non-failing short lengths can remain partial; the coverage table identifies them.

Performance uses the first four real layers resident on the GPU plus identical-input GDN L0 and attention L3 mixer microbenchmarks. Initialization/model loading/program installation and two warmups are excluded. Each setting has seven profile-off requests in three fresh processes, giving 21 samples. Variants are randomized per round. `tapid_fetch` writes into preallocated CPU F32 output, avoiding Python output lists and Torch tensor construction. Native wall still includes request submission, runtime scheduling and host/device copies.

One additional mode3 profile per case/process times every WorkerOP body. Count equality is checked, and profiling must preserve output bytes. Worker body milliseconds are summed across persistent workers; they are not elapsed GPU time or a utilization percentage.

![Actual layer-by-layer numerical error](full48_precision_error_heatmap.png)

## 1. Full48 precision results

Final-error columns below refer to T1024, repeat0. Every listed T1024 chain reaches all 48 layers and final norm. Layers are zero based.

| Configuration | Original numerical gate | First failed layer/input | Final max abs | Final relative RMS | Out-of-tolerance elements / 3,145,728 | Final HF bytes | Repeat bytes |
|---|---|---|---:|---:|---:|---|---|
| FULL original switch control | PASS | none | 0 | 0.00000% | 0 | identical | identical |
| Only combine + router/norm5 | FAIL | L22 / T1024 | 6.53998 | 6.37632% | 834,775 | different | identical |
| Only combine + old router/norm0 | FAIL | L28 / T1024 | 2.76337 | 2.16394% | 234,475 | different | identical |
| Legacy operators + router/norm5 | FAIL | L22 / T1024 | 6.54879 | 6.10114% | 499,358 | different | identical |
| Remove GDN operands | FAIL | L22 / T1024 | 6.53888 | 6.37470% | 847,326 | different | identical |
| Remove GDN chunk | FAIL | L17 / T1024 | 10.7864 | 13.72625% | 1,879,870 | different | identical |
| Remove both GDN changes | FAIL | L17 / T1024 | 10.7833 | 13.69317% | 1,756,434 | different | identical |
| Remove attention | FAIL | L28 / T1024 | 2.76582 | 2.83513% | 583,789 | different | identical |
| Remove expert FFN | FAIL | L22 / T1024 | 6.53988 | 6.37612% | 834,761 | different | identical |
| Remove slot order + prefix | FAIL | L22 / T1024 | 6.53987 | 6.37611% | 834,751 | different | identical |
| FULL tie-switch control | PASS | none | 0 | 0.00000% | 0 | identical | identical |
| Legacy router/norm group | FAIL | L28 / T1024 | 2.7661 | 2.83692% | 586,779 | different | identical |
| Remove tie helper only | FAIL | L46 / T1024 | 1.21856 | 0.20670% | 2,624 | different | identical |
| Remove sum prefix only | FAIL | L17 / T1024 | 10.785 | 13.72511% | 1,880,001 | different | identical |

A tolerance PASS does not imply exact HF identity. The unmodified posted harness separately passed T4/T32/T64/T1024 with two repeats; its independent audit confirms T1024 all 48 layer endpoints plus final norm are HF-byte-identical. Short inputs pass the original tolerance gate without a claim of all-layer HF byte identity. The new default-on tie-switch control matches the original control outputs in all resident benchmark scopes and in the full48 T1024 chain.

## 2. Native four-layer prefill latency by precision patch

![Measured native prefill latency effects](precision_pr_latency_effects.png)

OFF means the indicated feature is removed while the other complete-precision features remain enabled. ON is its matching FULL control in the same randomized experiment. Positive change means higher latency. Three-round ranges are observed variability, not confidence intervals. These marginal changes must not be added to estimate the total cost of all PRs.

| PR / feature | Tokens | OFF P50 ms | ON P50 ms | ON/OFF change | OFF P95 ms | ON P95 ms | Three paired-round change range |
|---|---:|---:|---:|---:|---:|---:|---|
| #216 Normalization / router group | 64 | 309.177 | 205.455 | -33.55% | 309.745 | 206.526 | -33.58% to -33.43% |
| #216 Normalization / router group | 1024 | 1137.511 | 1033.337 | -9.16% | 1139.475 | 1035.852 | -9.30% to -8.99% |
| #217 GDN operands / b-a projection | 64 | 206.286 | 205.768 | -0.25% | 206.841 | 206.665 | -0.39% to -0.23% |
| #217 GDN operands / b-a projection | 1024 | 1005.265 | 1032.826 | +2.74% | 1006.377 | 1034.011 | +2.63% to +2.81% |
| #218 GDN 64-token chunk recurrence | 64 | 203.081 | 205.768 | +1.32% | 203.367 | 206.665 | +1.08% to +1.33% |
| #218 GDN 64-token chunk recurrence | 1024 | 995.434 | 1032.826 | +3.76% | 996.708 | 1034.011 | +3.71% to +3.85% |
| #219 Attention projections / RoPE / eager core | 64 | 205.793 | 205.768 | -0.01% | 206.576 | 206.665 | -0.19% to +0.04% |
| #219 Attention projections / RoPE / eager core | 1024 | 992.861 | 1032.826 | +4.03% | 994.497 | 1034.011 | +3.93% to +4.06% |
| #220 Expert GateUp / Down reductions | 64 | 157.513 | 205.768 | +30.64% | 157.901 | 206.665 | +30.45% to +30.68% |
| #220 Expert GateUp / Down reductions | 1024 | 817.912 | 1032.826 | +26.28% | 818.895 | 1034.011 | +26.23% to +26.32% |
| #221 EP sum prefix only | 64 | 205.423 | 205.613 | +0.09% | 206.215 | 206.233 | +0.02% to +0.17% |
| #221 EP sum prefix only | 1024 | 1032.577 | 1032.737 | +0.02% | 1035.690 | 1034.456 | -0.18% to +0.05% |
| #222 Top-k tie helper only | 64 | 205.630 | 205.455 | -0.09% | 206.359 | 206.526 | -0.20% to +0.14% |
| #222 Top-k tie helper only | 1024 | 1032.773 | 1033.337 | +0.05% | 1034.559 | 1035.852 | +0.01% to +0.21% |

The router/norm row restores the old row router and old normalizations as a group; its warp-only tie helper is inapplicable. The #221 row changes only the prefix sum and preserves slot order. The earlier `no_combine` experiment instead removed both slot order and prefix; it is not labelled a pure #221 effect. #222 now disables only the tie helper and retains the shared gate, FFN and sum changes.

PR #226 contains test/documentation changes and no native operator changes. A device-operator latency percentage is not applicable; startup, streaming loads and CPU byte audits were not separately benchmarked.

Lower latency for a configuration that fails the full48 accuracy gate does not establish equal-quality acceleration. The same initial prompt/input is used in resident comparisons; whole-chain counterfactuals can change routes and expert spans. Identical-input mixer comparisons and actual body totals provide more specific operator evidence.

## 3. Isolated GDN and attention mixer latency

| Feature | Scope | Tokens | OFF P50 ms | ON P50 ms | Change | Three paired-round change range |
|---|---|---:|---:|---:|---:|---|
| GDN operands | gdn_layer0 | 64 | 9.783 | 9.439 | -3.52% | -6.41% to +2.79% |
| GDN operands | gdn_layer0 | 1024 | 72.934 | 81.159 | +11.28% | +10.33% to +12.09% |
| GDN chunk | gdn_layer0 | 64 | 8.568 | 9.439 | +10.17% | +8.78% to +13.73% |
| GDN chunk | gdn_layer0 | 1024 | 69.235 | 81.159 | +17.22% | +15.57% to +19.40% |
| GDN operands + chunk | gdn_layer0 | 64 | 8.731 | 9.439 | +8.11% | +3.79% to +12.72% |
| GDN operands + chunk | gdn_layer0 | 1024 | 60.566 | 81.159 | +34.00% | +33.88% to +34.49% |
| Router/norm group | gdn_layer0 | 64 | 9.643 | 9.623 | -0.21% | -4.42% to +2.13% |
| Router/norm group | gdn_layer0 | 1024 | 84.336 | 82.188 | -2.55% | -3.44% to -2.29% |
| Attention group | attention_layer3 | 64 | 8.007 | 8.039 | +0.40% | +0.30% to +2.57% |
| Attention group | attention_layer3 | 1024 | 56.729 | 96.337 | +69.82% | +68.78% to +70.64% |

GDN uses identical checkpoint embeddings. Attention uses identical saved HF L2 residuals only in these microbenchmarks. GDN operand and chunk marginal effects are measured separately, with the other option enabled; they are not additive. The original GDN/attention native timing series remains in RESULTS.md as an independent earlier measurement.

## 4. Actual per-WorkerOP cost inside four-layer T1024 prefill

Body values are the median of three individually profiled requests, each value being a sum over all persistent worker executions of that operation. Job-count triples are retained to expose workload changes. These units differ from the P50 request latency above.

| PR | WorkerOP | OFF body sum ms | ON body sum ms | Change | OFF job counts (three rounds) | ON job counts (three rounds) |
|---|---|---:|---:|---:|---|---|
| #216 | qwen27b_rmsnorm | 9.157 | 20.096 | +119.47% | [316, 316, 316] | [316, 316, 316] |
| #216 | qwen27b_gdn_gate_norm | 1103.479 | 265.861 | -75.91% | [15168, 15168, 15168] | [15168, 15168, 15168] |
| #216 | qwen35_122b_router_topk | 10222.575 | 2845.295 | -72.17% | [316, 316, 316] | [316, 316, 316] |
| #217 | qwen27b_gdn_input_proj | 3105.981 | 3402.936 | +9.56% | [3888, 3888, 3888] | [3888, 3888, 3888] |
| #217 | qwen27b_gdn_conv_silu | 476.284 | 502.639 | +5.53% | [19197, 19197, 19197] | [19197, 19197, 19197] |
| #217 | qwen27b_gdn_scan_prep | 1102.226 | 698.241 | -36.65% | [19197, 19197, 19197] | [19197, 19197, 19197] |
| #218 | qwen27b_gdn_scan | 1840.245 | 4264.692 | +131.75% | [384, 384, 384] | [384, 384, 384] |
| #219 | qwen27b_qkv_proj | 875.999 | 1134.662 | +29.53% | [1088, 1088, 1088] | [1088, 1088, 1088] |
| #219 | qwen27b_qk_norm_rope | 186.552 | 156.657 | -16.03% | [1343, 1343, 1343] | [1343, 1343, 1343] |
| #219 | qwen27b_full_attn_prefill | 1465.859 | 4163.554 | +184.04% | [2528, 2528, 2528] | [2528, 2528, 2528] |
| #220 | qwen35_122b_moe_gate_up | 13518.925 | 22636.482 | +67.44% | [6668, 6668, 6668] | [6668, 6668, 6668] |
| #220 | qwen35_122b_moe_down | 13308.968 | 20958.862 | +57.48% | [21671, 21671, 21671] | [21671, 21671, 21671] |
| #221 | core_ep_emit_cohort | 163.120 | 178.277 | +9.29% | [3792, 3792, 3792] | [3792, 3792, 3792] |
| #222 | qwen35_122b_router_topk | 2828.251 | 2845.295 | +0.60% | [316, 316, 316] | [316, 316, 316] |

## 5. Precision and latency interpretation for each patch

### PR #216: Normalization / router group

The measured OFF configuration is `no_router_norm`; its original numerical gate is **FAIL**. First elementwise failure: L28 / T1024. Final T1024 max abs=2.7661, relative RMS=2.83692%, out-of-tolerance elements=586,779. First observed expert-set mismatch: L22 / 1024-r0; first observed slot-order mismatch: L9 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by -33.55% at T64 and -9.16% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

### PR #217: GDN operands / b-a projection

The measured OFF configuration is `no_gdn_operands`; its original numerical gate is **FAIL**. First elementwise failure: L22 / T1024. Final T1024 max abs=6.53888, relative RMS=6.37470%, out-of-tolerance elements=847,326. First observed expert-set mismatch: L15 / 1024-r0; first observed slot-order mismatch: L13 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by -0.25% at T64 and +2.74% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

### PR #218: GDN 64-token chunk recurrence

The measured OFF configuration is `no_gdn_chunk`; its original numerical gate is **FAIL**. First elementwise failure: L17 / T1024. Final T1024 max abs=10.7864, relative RMS=13.72625%, out-of-tolerance elements=1,879,870. First observed expert-set mismatch: L6 / 1024-r0; first observed slot-order mismatch: L6 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by +1.32% at T64 and +3.76% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

### PR #219: Attention projections / RoPE / eager core

The measured OFF configuration is `no_attention`; its original numerical gate is **FAIL**. First elementwise failure: L28 / T1024. Final T1024 max abs=2.76582, relative RMS=2.83513%, out-of-tolerance elements=583,789. First observed expert-set mismatch: L22 / 1024-r0; first observed slot-order mismatch: L20 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by -0.01% at T64 and +4.03% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

### PR #220: Expert GateUp / Down reductions

The measured OFF configuration is `no_expert_ffn`; its original numerical gate is **FAIL**. First elementwise failure: L22 / T1024. Final T1024 max abs=6.53988, relative RMS=6.37612%, out-of-tolerance elements=834,761. First observed expert-set mismatch: L15 / 1024-r0; first observed slot-order mismatch: L7 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by +30.64% at T64 and +26.28% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

### PR #221: EP sum prefix only

The measured OFF configuration is `no_sum_prefix`; its original numerical gate is **FAIL**. First elementwise failure: L17 / T1024. Final T1024 max abs=10.785, relative RMS=13.72511%, out-of-tolerance elements=1,880,001. First observed expert-set mismatch: L6 / 1024-r0; first observed slot-order mismatch: L6 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by +0.09% at T64 and +0.02% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

The paired T1024 rounds cross zero change. These measurements do not resolve a consistent whole-request slowdown or speedup for this small effect.

### PR #222: Top-k tie helper only

The measured OFF configuration is `no_topk_ties`; its original numerical gate is **FAIL**. First elementwise failure: L46 / T1024. Final T1024 max abs=1.21856, relative RMS=0.20670%, out-of-tolerance elements=2,624. First observed expert-set mismatch: L46 / 1024-r0; first observed slot-order mismatch: L34 / 1024-r0. Repeats retain identical final bytes.

Enabling this feature changes four-layer native median latency by -0.09% at T64 and +0.05% at T1024, compared with its indicated OFF configuration. The table above gives all 21-sample P50/P95 values and the three paired rounds.

### PR #226: validation harness and independent saved-byte audit

The unmodified posted harness passes the complete numerical gate and the independent repeat-byte audit. Its long T1024 endpoints are HF-byte-identical. This is verification evidence, not an operator speedup; no on/off GPU latency is assigned to a test-only patch.

## 6. Per-input execution coverage and final outputs

One row represents repeat0; repeat1 has matching coverage and byte-identical results. “Partial” means the variant was rejected at another length and this shorter input was not continued. It is neither a completed48-layer PASS nor a fabricated final output.

| Variant | Tokens | Executed layers / 48 | Final norm | Final max abs | Final relative RMS | Final bad elements |
|---|---:|---:|---|---:|---:|---:|
| FULL original switch control | 4 | 48/48 | PASS | 0.000635147 | 0.00052% | 0 |
| FULL original switch control | 32 | 48/48 | PASS | 0.000504494 | 0.00027% | 0 |
| FULL original switch control | 64 | 48/48 | PASS | 0.000352859 | 0.00027% | 0 |
| FULL original switch control | 1024 | 48/48 | PASS | 0 | 0.00000% | 0 |
| Only combine + router/norm5 | 4 | 23/48 | Partial; not executed | — | — | — |
| Only combine + router/norm5 | 32 | 23/48 | Partial; not executed | — | — | — |
| Only combine + router/norm5 | 64 | 23/48 | Partial; not executed | — | — | — |
| Only combine + router/norm5 | 1024 | 48/48 | FAIL | 6.53998 | 6.37632% | 834,775 |
| Only combine + old router/norm0 | 4 | 29/48 | Partial; not executed | — | — | — |
| Only combine + old router/norm0 | 32 | 29/48 | Partial; not executed | — | — | — |
| Only combine + old router/norm0 | 64 | 29/48 | Partial; not executed | — | — | — |
| Only combine + old router/norm0 | 1024 | 48/48 | FAIL | 2.76337 | 2.16394% | 234,475 |
| Legacy operators + router/norm5 | 4 | 23/48 | Partial; not executed | — | — | — |
| Legacy operators + router/norm5 | 32 | 23/48 | Partial; not executed | — | — | — |
| Legacy operators + router/norm5 | 64 | 23/48 | Partial; not executed | — | — | — |
| Legacy operators + router/norm5 | 1024 | 48/48 | FAIL | 6.54879 | 6.10114% | 499,358 |
| Remove GDN operands | 4 | 23/48 | Partial; not executed | — | — | — |
| Remove GDN operands | 32 | 23/48 | Partial; not executed | — | — | — |
| Remove GDN operands | 64 | 23/48 | Partial; not executed | — | — | — |
| Remove GDN operands | 1024 | 48/48 | FAIL | 6.53888 | 6.37470% | 847,326 |
| Remove GDN chunk | 4 | 18/48 | Partial; not executed | — | — | — |
| Remove GDN chunk | 32 | 18/48 | Partial; not executed | — | — | — |
| Remove GDN chunk | 64 | 18/48 | Partial; not executed | — | — | — |
| Remove GDN chunk | 1024 | 48/48 | FAIL | 10.7864 | 13.72625% | 1,879,870 |
| Remove both GDN changes | 4 | 18/48 | Partial; not executed | — | — | — |
| Remove both GDN changes | 32 | 18/48 | Partial; not executed | — | — | — |
| Remove both GDN changes | 64 | 18/48 | Partial; not executed | — | — | — |
| Remove both GDN changes | 1024 | 48/48 | FAIL | 10.7833 | 13.69317% | 1,756,434 |
| Remove attention | 4 | 29/48 | Partial; not executed | — | — | — |
| Remove attention | 32 | 29/48 | Partial; not executed | — | — | — |
| Remove attention | 64 | 29/48 | Partial; not executed | — | — | — |
| Remove attention | 1024 | 48/48 | FAIL | 2.76582 | 2.83513% | 583,789 |
| Remove expert FFN | 4 | 23/48 | Partial; not executed | — | — | — |
| Remove expert FFN | 32 | 23/48 | Partial; not executed | — | — | — |
| Remove expert FFN | 64 | 23/48 | Partial; not executed | — | — | — |
| Remove expert FFN | 1024 | 48/48 | FAIL | 6.53988 | 6.37612% | 834,761 |
| Remove slot order + prefix | 4 | 23/48 | Partial; not executed | — | — | — |
| Remove slot order + prefix | 32 | 23/48 | Partial; not executed | — | — | — |
| Remove slot order + prefix | 64 | 23/48 | Partial; not executed | — | — | — |
| Remove slot order + prefix | 1024 | 48/48 | FAIL | 6.53987 | 6.37611% | 834,751 |
| FULL tie-switch control | 4 | 48/48 | PASS | 0.000635147 | 0.00052% | 0 |
| FULL tie-switch control | 32 | 48/48 | PASS | 0.000504494 | 0.00027% | 0 |
| FULL tie-switch control | 64 | 48/48 | PASS | 0.000352859 | 0.00027% | 0 |
| FULL tie-switch control | 1024 | 48/48 | PASS | 0 | 0.00000% | 0 |
| Legacy router/norm group | 4 | 29/48 | Partial; not executed | — | — | — |
| Legacy router/norm group | 32 | 29/48 | Partial; not executed | — | — | — |
| Legacy router/norm group | 64 | 29/48 | Partial; not executed | — | — | — |
| Legacy router/norm group | 1024 | 48/48 | FAIL | 2.7661 | 2.83692% | 586,779 |
| Remove tie helper only | 4 | 47/48 | Partial; not executed | — | — | — |
| Remove tie helper only | 32 | 47/48 | Partial; not executed | — | — | — |
| Remove tie helper only | 64 | 47/48 | Partial; not executed | — | — | — |
| Remove tie helper only | 1024 | 48/48 | FAIL | 1.21856 | 0.20670% | 2,624 |
| Remove sum prefix only | 4 | 18/48 | Partial; not executed | — | — | — |
| Remove sum prefix only | 32 | 18/48 | Partial; not executed | — | — | — |
| Remove sum prefix only | 64 | 18/48 | Partial; not executed | — | — | — |
| Remove sum prefix only | 1024 | 48/48 | FAIL | 10.785 | 13.72511% | 1,880,001 |

A final-norm PASS in this table does not override a prior layer failure. All-layer numerical gate status is reported separately in table 1.

## 7. Implementation before and after


This guide describes the eight precision-related review patches at the frozen
delivery head `7cb27b743abe75ab74adb41277d2276c0af60ce3`. The companion
`PRECISION_PR_DETAILS.md` contains the measured accuracy and prefill performance
tables. Exact before/after Git diffs are included in
[implementation_diffs.tar.gz](implementation_diffs.tar.gz), as `PR_N_implementation.patch`.

“Before” below means the code in the immediate parent of the corresponding
patch. The measured counterfactuals disable one mathematical feature inside the
complete current implementation. They are not GPU runs of all intermediate PR
heads. Runtime, real-weight loader, EP carrier handling and profiling support
remain fixed. Dependencies and grouped switches are identified explicitly.

The target is fidelity to the pinned HF FP32 computation with exactly widened
BF16 checkpoint weights. Matching this oracle is different from measuring
language-model benchmark accuracy, and different from maximizing mathematical
accuracy against an infinite-precision calculation. FP64 accumulation can be
closer to an exact dot product while differing from the chosen HF FP32 oracle.

### PR #216: normalization, router projection, probabilities and shared gate

Source: [PR #216](https://github.com/Jianyu010/gpu_daemon/pull/216).

| Subchange | Before | After | Why the bytes can differ |
|---|---|---|---|
| Mixer RMSNorm | Existing lane loading and reduction; ordinary FP32 square/sum expressions | Four independent FP32 accumulators per lane for supported widths, explicit separately rounded multiply/add, then ascending shuffle offsets 1,2,4,8,16 | Addition is not associative in FP32; a compiler-fused square/add and a materialized square followed by reduction have different rounding points |
| GDN gated RMSNorm | A thread reduces one head; normalization divides by a square root and multiplies by a reciprocal-form SiLU | A warp handles a 128-wide head with four values per lane; ascending reduction; multiply by `rsqrt`; SiLU uses an explicit division `z / (1 + exp(-z))` | The head reduction tree and division/multiplication sequence affect rounding; this also replaces repeated serial head reduction work |
| Router input RMSNorm | Serial per-row square reduction | The HF-compatible four-stream/warp reduction with explicitly rounded scale multiplications | Small normalized-input changes can move a logit across the eighth-expert boundary |
| Router projection | One thread handles a token row; each expert dot is accumulated in FP64 and rounded once | One warp handles a row; FP32 FMA partials use the observed five contiguous K splits, `ceil(3072/5)=615`, merged in order | The reference uses a specific FP32 GEMM reduction, rather than the closest FP64 dot product |
| Router probability and top-8 normalization | Select the largest logits and normalize exponentials over just the selected eight | Form FP32 softmax over all 256 experts, select the top eight, then normalize their probabilities using the reference eight-value tree | Equivalent over real numbers, but the normalization and rounding sequence is different |
| Shared-expert gate | Serial FP32 dot, followed by sigmoid | Warp-strided FP32 FMA dot and shuffle reduction when the reference FFN option is enabled | A different scalar gate scales the shared-expert contribution differently |
| Route-slot policy within the new warp implementation | The older row router already emits selected slots in value order; the new warp implementation additionally has a fallback policy that sorts slots by expert ID | The reference FFN policy preserves probability/top-k order rather than selecting that fallback policy | This is a selectable compatibility policy in PR #216, not a claim that the old row router sorted slots by expert ID; the EP sum consumes the selected order |

The tested `no_router_norm` variant uses `ROUTER_ACCUM=0` with the other complete
precision options enabled. This restores the old row router plus the old mixer
RMSNorm and GDN gated norm as a group. The HF tie helper is a warp-router feature
and is inapplicable in this row-router counterfactual. Therefore its four-layer
latency change is the cost/benefit of this group, not a standalone RMSNorm cost
or a pure isolated router-projection cost. Per-WorkerOP body totals expose the
different normalization and router contributions.

Diagnostic `GDN_ACCUM=1/2` FP64 projection support is also introduced by this
patch. All acceptance and performance tests here use `GDN_ACCUM=0`; they do not
measure or recommend those FP64 diagnostics.

### PR #217: GDN input projection and elementary operand arithmetic

Source: [PR #217](https://github.com/Jianyu010/gpu_daemon/pull/217).

| Subchange | Before | After | Selection boundary |
|---|---|---|---|
| b/a projection | Generic staged/thin FP32 accumulation over BF16 weights | At the observed long-prefill shape, three outer K splits of 1024; four inner 8-wide streams; pairwise stream merge followed by ordered outer merge | Encoded Qwen MoE dimensions, F32 input/output, K=3072, packed BA width=128, total rows=1024 |
| Convolution SiLU | `x * (1 / (1 + exp(-x)))` | Explicitly rounded `x / (1 + exp(-x))` | HF operand option enabled |
| q/k L2 normalization | Serial per-head square reductions | 128-wide warp reduction with four independent squared values per lane and the reference shuffle order | Supported F32, 128-wide heads and warp-sized thread layout |
| Softplus | `log(1 + exp(x))`, with the existing large-value branch | `log1p(exp(x))`, retaining the same large-value branch | HF operand option enabled |
| Diagnostic projections | Fast staged/thin paths could bypass a requested diagnostic accumulator | Guard fast paths by the selected accumulator policy, with explicit FP32/FP64 helpers | Diagnostic modes only; tests use FP32 mode 0 |

`no_gdn_operands` turns off only `GDN_HF_OPERANDS`, retaining the HF chunk,
normalization, attention, FFN, route order and tie changes. The group can make
some WorkerOPs faster and others slower: the additional projection reduction
work and the cooperative q/k normalization must be reported separately. It is
incorrect to assign the entire GDN slowdown to this patch alone.

### PR #218: GDN 64-token chunk recurrence

Source: [PR #218](https://github.com/Jianyu010/gpu_daemon/pull/218).

Before, the native scan processes one token at a time with a rank-one state
update: decay state, calculate its key projection, form the gated delta, update
state and project onto the query. Its FP32 operation order follows that serial
recurrence.

After, the optional native implementation follows the HF 64-token chunk
algorithm. It computes the reference cumulative-g scan, constructs and updates
a lower-triangular correction matrix, forms the corrected value and cumulative
key projections, emits inter-chunk plus intra-chunk output and carries the
state into the next chunk. Materialized products, strided partial sums and FMA
steps preserve the reference rounding sequence. The SOP chooses the associated
shared-memory/job descriptors when this path is enabled.

The recurrence is mathematically related to the serial rule, but its FP32
intermediate states and rounding order differ. The extra triangular work,
scratch storage and synchronization explain why a reference-compatible chunk
implementation can cost more than the original serial path on this runtime.
The measured `no_gdn_chunk` variant changes only `GDN_HF_CHUNK`.

### PR #219: full-attention projections, QK normalization, RoPE and eager attention

Source: [PR #219](https://github.com/Jianyu010/gpu_daemon/pull/219).

| Subchange | Before | After | Selection boundary |
|---|---|---|---|
| K/V projections | Generic GEMM reduction | Eight ordered outer K splits of 384 for the pinned long-input K/V shape; Q/gate keep the original path | K=3072, K width 512, total rows 1024, F32 activations and BF16 K/V weights |
| QK head RMSNorm | Original warp square reduction | Four independent per-lane streams, source-order combination and ascending shuffles | Supported head widths greater than 128 and divisible by 4 |
| RoPE frequency/trigonometry | Fast `__powf`, `__cosf`, `__sinf` intrinsics and ordinary arithmetic expressions | CUDA FP32 `powf`, `cosf`, `sinf`, explicit reciprocal and separate rotation multiply/add/subtract | HF attention operand option enabled |
| QK-softmax-PV-gate | Existing native prefill attention microkernel | Explicit FP32 eager-compatible QK FMA order, causal mask, reference softmax reduction, ascending P@V FMA and gate | 1024 tokens, head dimension256, F32 input/output |
| Scratch descriptor | Original descriptor | Additional eager-path scratch selected for the enabled option | Option enabled; no independently measured occupancy claim |

`no_attention` disables this entire operand/attention group while retaining the
other precision changes. Isolated attention timing uses the same saved HF L2
hidden state for both paths; full four-layer timing propagates native outputs
internally. The microbenchmark stage input is never injected into the full48
accuracy chain. The reported attention change therefore includes projections,
QK norm/RoPE and the attention core, rather than just the QK-softmax-PV body.

### PR #220: expert GateUp/SiLU and Down reductions

Source: [PR #220](https://github.com/Jianyu010/gpu_daemon/pull/220).

Before, routed and shared experts use the generic staged/thin GEMM/FFN kernels.
Their tile-based reductions do not reproduce every GEMM algorithm selected by
the pinned HF backend for each expert's actual token count.

After, the reference option finds the complete contiguous token span for the
current expert, rather than treating a worker tile's height as the GEMM's M.
For routed spans from 1 through 1024 it chooses the measured shape-dependent
GateUp and Down reduction policy, including small-M vector reductions, ordered
split-K sums and four-stream merges. GateUp keeps explicit SiLU division and
multiplies the up result afterward. Shared-expert special shapes have their
own reduction selections. Unsupported shapes/storage types use the original
fallback.

This policy depends on shapes and the pinned backend/platform, not fixed token
values, fixture output tensors or hard-coded expert selections. It is an
oracle-compatibility policy, not a portable cuBLAS algorithm-selection contract
and not a guarantee for other GPU architectures or Torch versions.

`MOE_HF_FFN` also affects shared-gate arithmetic, route ordering and tie handling.
The experiment therefore adds `ABLATION_EXPERT_FFN` and uses `no_expert_ffn` to
disable only the actual GateUp/Down paths. All those router-related changes
remain enabled. The two FFN WorkerOP body-time rows provide an independent
view of where the measured whole-request cost comes from.

### PR #221: the ordered EP prefix sum

Source: [PR #221](https://github.com/Jianyu010/gpu_daemon/pull/221).

Before, `CoreEpEmitBody` serially sums all returned weighted contribution slots
in their stored order.

After, an optional generic prefix rule sends the first eight contributions to
four strided FP32 accumulators:

```
p0 = (0.0f + c0) + c4
p1 = (0.0f + c1) + c5
p2 = (0.0f + c2) + c6
p3 = (0.0f + c3) + c7
prefix = ((p0 + p1) + p2) + p3
out = (prefix + shared_contribution) + residual_contribution
```

The implementation uses separately rounded additions. The core knows only a
prefix length, not model-specific expert IDs. Probability/top-k order is
supplied by the model-side router and the existing carrier/return contract.

Two different counterfactuals are deliberately kept separate:

- `no_sum_prefix`: only `EP_SUM_PREFIX=8` becomes 0; probability-order slots,
  FFN, shared gate and top-k tie ordering stay enabled. This directly isolates
  the native change in PR #221.
- `no_combine`: both probability-order slot preservation and the prefix rule
  are disabled. This measures the logical combined order fix, which spans the
  router dependency in PR #216 and the emit rule in PR #221. It cannot be
  called a measurement of PR #221 alone.

The sum change affects `core_ep_emit_cohort`. It does not replace the expert
matrix multiplication or the weighted-accumulate stage. Tiny whole-request
differences must be interpreted alongside paired-round variation, not promoted
to a large end-to-end gain or loss.

### PR #222: pinned Torch top-k tie ordering

Source: [PR #222](https://github.com/Jianyu010/gpu_daemon/pull/222).

Before, a streaming top-8 insertion sorts by descending value. Equal values
retain its insertion/scan ordering, which can differ from Torch's CUDA result.

After, the native helper uses the eighth-value threshold, gathers candidates
above it, appends threshold ties in index-scan order and applies the pinned
padded 32 unstable bitonic network. This reproduces the reference slot order,
which the grouped expert summation consumes. The helper derives all choices
from the current probabilities; it stores no fixture expert IDs.

The supplemental `ABLATION_TOPK_TIES` switch controls only this helper call.
`no_topk_ties` keeps the shared-expert gate reduction, FFN and combine fixes.
This avoids the incorrect experiment of disabling `MOE_HF_FFN` and calling
all of those changes a tie-only effect.

The report separates the original tolerance gate from exact HF byte identity.
A tie-order difference may break exact identity without necessarily failing
the 0.01 elementwise gate on a given fixture. Its necessity must be stated at
the measured level rather than assumed from the patch title. The backend
version is part of this compatibility target.

### PR #226: streamed full48 validation and independent byte audits

Source: [PR #226](https://github.com/Jianyu010/gpu_daemon/pull/226).

Before, a resident full48 test entrypoint already existed. It did not provide
the fresh-process, saved-output propagation chain and independent all-layer
byte audit used here to validate the model on the available single-card memory.

After, each layer runs in a fresh CUDA/runtime process. The initial embedding
is the only oracle activation supplied to the chain. Each layer saves its
actual native F32 output, and the next layer consumes that output. Final norm,
all-layer tolerance, finiteness, repeat hashes and router set/order observations
are recorded. A separate CPU audit rereads the saved native bytes and compares
them with the reference and with each repeat, rather than trusting a report's
assertion alone.

This patch changes test/documentation code and does not change a native
WorkerOP. No device-operator on/off latency percentage is assigned to it.
Fresh process startup, model loading, host copies and saved-file audits have
test-harness costs; they are excluded from resident prefill timing and were
not separately benchmarked here. A streamed48 validation run must not be
reported as full48 resident latency or prompt-to-token throughput.

### Build defaults and interpretation

| Option in the posted Makefile | Default | What that implies |
|---|---|---|
| `ROUTER_ACCUM` | 5 | The supported MoE router/norm reference paths are selected by default |
| `GDN_ACCUM` | 0 | No diagnostic FP64 projection accumulation in these measurements |
| `GDN_HF_OPERANDS` | 0 | GDN operand reference path is optional |
| `GDN_HF_CHUNK` | 0 | GDN chunk reference path is optional |
| `FA_HF_OPERANDS` | 0 | Attention reference path is optional |
| `MOE_HF_FFN` | 0 | Expert reference reductions and their dependent router options are optional |
| `EP_SUM_PREFIX` | 8 when MoE reference FFN is1, otherwise0 | Model build chooses the prefix policy |

All complete-precision tests explicitly enable the reference options. A passing
report for that build does not establish that a default build has the same
numerical output. Conversely, the measured enabled-path costs do not establish
that every optional path slows every default invocation.

The only newly added switches are in isolated experiment sources. They do not
change any posted precision implementation. Eight-A100 execution, complete 48 resident
performance, decode and generated-token quality remain outside these results.


## 8. Reproduction and evidence

- [Original experiment protocol](EXPERIMENT.md)
- [Original complete measured summary](summary.json)
- [Supplemental machine-readable summary](details_summary.json)
- [Every executed layer/repeat: numerical results](accuracy_by_layer.csv)
- [Every measured native timing case](native_performance_cases.csv)
- [Exact per-PR latency effects](pr_performance_effects.json)
- [Original raw reports, builds and logs](reports.tar.gz)
- [Supplemental raw reports, builds and logs](supplement_reports.tar.gz)
- [Source/commit index](pr_source_index.json)

Supplemental source, build flags, library hashes, log hashes, oracle manifest hash and each result digest are sealed in the archives. `supplement.py` adds only an independent tie-call switch in a private source copy; `prefix_supplement.py` measures prefix-only removal using that same source. Existing FFN/combine/GDN/attention libraries are reused by their exact sealed hashes. Each native child verifies its own matching source manifest.

Server evidence root: `/datapool/BESTTOOLBOX/gpu-daemon/data/results/precision_ablation_20261013/`. Large raw F32 activations and shared libraries remain there; the downloadable reports retain their hashes. Model weights are not packaged. All GPU stages use the physical GPU3 UUID and the same serialized GPU lock. No posted precision implementation or native source is changed; only documentation is updated with these results.

Not measured: eight-A100 execution, full48 resident latency, decode, generated-token quality, production throughput, a cumulative benchmark of every intermediate PR head, or a separately isolated latency for every elementary expression inside a grouped patch. One saved fixture is used per input length; the four lengths do not represent every prompt, expert-span distribution or backend selection. The before/after source table is exhaustive at the described feature level; numerical and performance attribution is limited to the listed ablations.
