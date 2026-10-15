# Precision PR ablation results

Detailed per-PR supplement: [before/after explanations and complete test tables](PRECISION_PR_DETAILS.md). The original measurements below are retained as an earlier independent run.

Measured on October 13, 2026: one A800 80GB PCIe, physical GPU3. All experiments cover prefill.

The unmodified posted PR harness and independently switched FULL build both reproduce the passing 48-layer control. The fixed reference remains FP32 with exact widening of real BF16 checkpoint weights. Original atol=.01/rtol=.01 and repeat byte determinism are retained.

## Decision

MoE combine order alone does not meet the current precision acceptance criterion. Both isolated GDN changes and the attention change are necessary in the tested full configuration: removing either GDN change or the attention change fails the original every-layer gate. Removing the expert FFN reductions or combine-order fix also fails. This is numerical fidelity to the pinned HF FP32 oracle; it does not measure language-model task accuracy or establish that every legacy operator is mathematically incorrect.

Keep the tested precision path for this acceptance target. Optimize its expensive operators while retaining the same numerical gate. The existing GDN_HF_OPERANDS, GDN_HF_CHUNK, FA_HF_OPERANDS and MOE_HF_FFN Makefile defaults are zero, so these optional paths can coexist with the original fast paths. This experiment does not prove the entire PR stack has zero default-build overhead, or establish a minimum sufficient subset for every input and device.

The combine-only variant that retains the router/norm fix first changes an expert set at L15/token row834, before its first elementwise gate failure at L22. Removing both GDN changes first changes a route at L6/row380; removing attention first changes a route at L22/row896. These observed discrete route changes help explain why fixing only the final summation order does not restore the propagated hidden states.

## Numerical necessity

| Variant | Original every-layer gate | First failing layer / input | Final T1024 max abs | Final T1024 relRMS | Final out-of-tolerance elements |
|---|---|---|---:|---:|---:|
| All precision fixes | PASS | none | 0 | 0 | 0 |
| Combine only + router/norm fix | FAIL | L22 / 1024-r0 | 6.539982 | 0.06376317 | 834775 |
| Combine only + old router/norm | FAIL | L28 / 1024-r0 | 2.763368 | 0.0216394 | 234475 |
| Legacy operators + router/norm fix | FAIL | L22 / 1024-r0 | 6.548788 | 0.06101143 | 499358 |
| Remove GDN operands/projection fix | FAIL | L22 / 1024-r0 | 6.538877 | 0.06374702 | 847326 |
| Remove GDN chunk fix | FAIL | L17 / 1024-r0 | 10.78638 | 0.1372625 | 1879870 |
| Remove both GDN fixes | FAIL | L17 / 1024-r0 | 10.78329 | 0.1369317 | 1756434 |
| Remove attention fix | FAIL | L28 / 1024-r0 | 2.765821 | 0.02835127 | 583789 |
| Remove expert FFN fix | FAIL | L22 / 1024-r0 | 6.539885 | 0.06376119 | 834761 |
| Remove combine-order fix | FAIL | L22 / 1024-r0 | 6.539867 | 0.06376106 | 834751 |

All layer indices are zero based. A first failed layer remains a failed gate even if a final output later falls within tolerance. After a failure, its input length plus T1024 are propagated through layer48/final norm; other short lengths may remain partial. Exact per-case layer coverage is in summary.json. No HF intermediate states or golden routes are inserted into these native propagation runs.


## Native interface latency with preallocated output

The public tapid_fetch C ABI writes into preallocated contiguous CPU F32 tensors. No Python float list or Torch tensor construction is included in the timing window. This benchmark-only helper preserves inputs, native kernels and output-byte checks; production Session is unchanged.

| Scope | Tokens | Fix off median ms | Fix on median ms | Cost change | Paired round ratios on/off |
|---|---:|---:|---:|---:|---|
| Four layers: GDN changes | 64 | 203.805 | 205.822 | +1.0% | 1.011, 1.011, 1.008 |
| Four layers: GDN changes | 1024 | 967.280 | 1032.674 | +6.8% | 1.066, 1.068, 1.069 |
| Four layers: attention changes | 64 | 205.662 | 205.822 | +0.1% | 1.001, 1.002, 1.002 |
| Four layers: attention changes | 1024 | 993.506 | 1032.674 | +3.9% | 1.039, 1.038, 1.040 |
| Isolated GDN mixer | 64 | 8.567 | 9.566 | +11.7% | 1.047, 1.142, 1.153 |
| Isolated GDN mixer | 1024 | 60.472 | 81.636 | +35.0% | 1.386, 1.345, 1.355 |
| Isolated attention mixer | 64 | 8.046 | 7.960 | -1.1% | 0.951, 0.987, 1.009 |
| Isolated attention mixer | 1024 | 57.011 | 96.390 | +69.1% | 1.673, 1.668, 1.721 |

Twenty-one samples per case in three fresh processes. Native wall includes runtime scheduling and host/device transfers; WorkerOP body sums independently isolate GPU work. A configuration that fails the full48 numerical gate is not an equal-quality speedup baseline.

For T1024, the GDN fixes increase the isolated mixer median by 35.0% and the first-four-layer median by 6.8%. The attention fixes increase the isolated mixer median by 69.1% and the first-four-layer median by 3.9%. Short T64 attention shows no material slowdown in these samples; the observed -1.1% mixer difference is not claimed as an acceleration.

| T1024 WorkerOP | Fix off body sum ms | Fix on body sum ms | Ratio on/off |
|---|---:|---:|---:|
| qwen27b_gdn_scan | 613.274 | 1422.535 | 2.320 |
| qwen27b_full_attn_prefill | 1468.733 | 4167.732 | 2.838 |

Body sums are medians of three separate profiled requests, summed across persistent workers. They are not elapsed GPU milliseconds or a utilization percentage. Raw samples, counts and clock telemetry are retained in the collected reports.

## Python-interface four-layer warm prefill cost

| Variant | T64 median ms | T1024 median ms | T1024 ratio to FULL | Paired round ratios to FULL |
|---|---:|---:|---:|---|
| All precision fixes | 235.431 | 1607.974 | 1.000 | 1.000, 1.000, 1.000 |
| Combine only + router/norm fix | 185.560 | 1300.803 | 0.809 | 0.801, 0.802, 0.808 |
| Combine only + old router/norm | 291.208 | 1392.956 | 0.866 | 0.861, 0.847, 0.879 |
| Legacy operators + router/norm fix | 186.487 | 1295.002 | 0.805 | 0.800, 0.790, 0.804 |
| Remove GDN operands/projection fix | 237.034 | 1580.488 | 0.983 | 0.979, 0.954, 0.993 |
| Remove GDN chunk fix | 232.490 | 1576.382 | 0.980 | 0.976, 0.960, 0.993 |
| Remove both GDN fixes | 235.212 | 1540.166 | 0.958 | 0.944, 0.936, 0.980 |
| Remove attention fix | 235.767 | 1570.354 | 0.977 | 0.990, 0.964, 0.981 |
| Remove expert FFN fix | 188.028 | 1400.191 | 0.871 | 0.848, 0.855, 0.885 |
| Remove combine-order fix | 235.403 | 1602.456 | 0.997 | 0.997, 0.969, 1.003 |

These Python-interface times include Session.fetch float-list creation and Torch tensor construction. That cost dominates the long-input mixer measurements; use the preallocated C-ABI section for operator latency conclusions. Lower latency from a failed-accuracy configuration does not establish equal-quality acceleration. These are first-four-layer resident timings, not complete48 latency or tokens-out throughput. Fresh-process/checkpoint initialization is excluded. Twenty-one samples come from seven warmed profile-off requests in each of three randomized rounds.

## Isolated mixers and actual WorkerOP costs

| Mixer | Tokens | Fix-off wall ms | Fix-on wall ms | Wall cost change | Fix-off total worker body ms | Fix-on total worker body ms |
|---|---:|---:|---:|---:|---:|---:|
| gdn_layer0 | 64 | 30.884 | 30.715 | -0.5% | 355.982 | 398.879 |
| gdn_layer0 | 1024 | 651.890 | 651.275 | -0.1% | 2684.722 | 3460.296 |
| attention_layer3 | 64 | 27.789 | 28.113 | +1.2% | 324.430 | 325.146 |
| attention_layer3 | 1024 | 625.003 | 676.922 | +8.3% | 2933.891 | 5864.250 |

Mixer microbenchmarks use fixed, identical stage inputs. HF L2 hidden states are used only for isolated attention timing; they are never fed into the full-model accuracy chain. Worker body time is the sum across all persistent workers, captured in a separate explicit profile window with every job timed. It is not GPU elapsed time, kernel residence or Nsight utilization. All measured outputs remain repeat identical and profiling preserves their bytes.

## Evidence and scope

- [Machine-readable results](summary.json)
- [Experiment and independent-switch definitions](EXPERIMENT.md)
- [Detailed collected reports](reports.tar.gz)
- [Native mixer performance figure](native_prefill_mixer_cost.png)
- [Exact native latency comparisons](native_comparisons.json)
- Posted precision PRs: [#216](https://github.com/Jianyu010/gpu_daemon/pull/216), [#217](https://github.com/Jianyu010/gpu_daemon/pull/217), [#218](https://github.com/Jianyu010/gpu_daemon/pull/218), [#219](https://github.com/Jianyu010/gpu_daemon/pull/219), [#220](https://github.com/Jianyu010/gpu_daemon/pull/220), [#221](https://github.com/Jianyu010/gpu_daemon/pull/221), [#222](https://github.com/Jianyu010/gpu_daemon/pull/222).

The collected archive contains JSON reports, saved-byte identity audits, build/profiling logs, scripts and the isolated switch patch. The large raw F32 activation files and shared libraries remain at the server evidence root documented in EXPERIMENT.md; the archive retains their hashes and does not contain model weights.

No posted PR branch is changed by these ablations. Current native source matches the frozen combined implementation before adding independent experimental switches. Eight-A100 results, full48 resident timing and generation quality are outside the measured scope.
