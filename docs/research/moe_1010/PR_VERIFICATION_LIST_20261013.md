# Submitted PR verification checklist

October 13, 2026. Scope: #210–#229 and the directly necessary CI repair #232 in Jianyu010/gpu_daemon. PR #231 is a separate benchmark used as a reference; it is not an authored fix in this checklist. Repository documentation remains English.

> **October 15 update:** The mixer WorkerOPs are now private to the MoE model.
> [Isolation changes, current tests, and reproduction](QWEN_WORKEROP_ISOLATION_20261015.md)
> supersede the head/source-identity statements below. The October 13 ablation
> numbers and inspected SHAs remain historical evidence, not results for the renamed heads.

## Verification recorded on October 13

- All 21 inspected PR diffs pass `git diff --check` after removing five extra EOF blank lines. The cleanup changes no Python AST and no native CUDA/source bytes. No new functionality was added in this audit.
- The complete current evidence checkout passes **441 CPU tests, 10 skipped**. Actual C++ host replica selection and top-k tie tests also pass. Per-implementation-head full-suite results and their exact tested commits are preserved below; native-library/CUDA/model-dependent skips do not count as GPU passes.
- The latest native `Makefile/include/src/models/tools` files are byte-identical to the newly A800-tested repaired implementation. Both W32 timeline and W80 long sm80 libraries built successfully. The complete native tree passes full48 prefill precision at T4/32/64/1024, twice, with every-layer and final repeat identity and router set/order checks.
- Precision-feature timing/ablation data are from frozen combined source `7cb27b743abe75ab74adb41277d2276c0af60ce3`, one A800 80GB PCIe. They are not independent GPU tests of each intermediate PR, nor new latency measurements of the repaired head. Both report CSV files regenerate exactly from the raw archives.
- Latest cross-card migration/help, intermediate-head CUDA/GPU smoke, eight-A100 acceptance and resident full48 prompt-to-token inference remain pending. This checklist does not certify all PRs merge-ready.

## Measurement rules

The numerical gate is finiteness and `abs(native-HF) <= 0.01 + 0.01*abs(HF)` at every endpoint. Relative RMS is `||native-HF||2 / ||HF||2`, not language-model task accuracy. The complete acceptance build explicitly uses:

```text
GDN_HF_OPERANDS=1 GDN_HF_CHUNK=1 FA_HF_OPERANDS=1 MOE_HF_FFN=1
ROUTER_ACCUM=5 EP_SUM_PREFIX=8 GDN_ACCUM=0
```

`MOE_HF_FFN=1` is opt-in, calibrated to sm80/Torch 2.6, and is not a guarantee for other hardware/reference stacks. Reported PASS values describe the explicit configuration above.

In the feature table, OFF removes one feature while the other precision features stay ON. ON is its matching full control. All rows use the **first four resident layers**, prefill only, initialization/loading/two warmups excluded, 7 requests ×3 fresh processes =21 profile-off samples per side. Positive latency change means slower. Effects are marginal and must not be added. Unmeasured performance is labelled unmeasured, never 0%.

## Precision-feature summary

| PR | First OFF numerical failure (T1024) | OFF final relative RMS | OFF bad elements / 3,145,728 | Four-layer T1024 OFF → ON P50 (ms) | T1024 change | T64 change |
|---|---|---:|---:|---:|---:|---:|
| [#216](https://github.com/Jianyu010/gpu_daemon/pull/216) | L28 | 2.83692% | 586,779 | 1137.511 → 1033.337 | -9.16% | -33.55% |
| [#217](https://github.com/Jianyu010/gpu_daemon/pull/217) | L22 | 6.37470% | 847,326 | 1005.265 → 1032.826 | +2.74% | -0.25% |
| [#218](https://github.com/Jianyu010/gpu_daemon/pull/218) | L17 | 13.72625% | 1,879,870 | 995.434 → 1032.826 | +3.76% | +1.32% |
| [#219](https://github.com/Jianyu010/gpu_daemon/pull/219) | L28 | 2.83513% | 583,789 | 992.861 → 1032.826 | +4.03% | -0.01% |
| [#220](https://github.com/Jianyu010/gpu_daemon/pull/220) | L22 | 6.37612% | 834,761 | 817.912 → 1032.826 | +26.28% | +30.64% |
| [#221](https://github.com/Jianyu010/gpu_daemon/pull/221) | L17 | 13.72511% | 1,880,001 | 1032.577 → 1032.737 | +0.02% | +0.09% |
| [#222](https://github.com/Jianyu010/gpu_daemon/pull/222) | L46 | 0.20670% | 2,624 | 1032.773 → 1033.337 | +0.05% | -0.09% |

The matched T1024 ON controls have zero final error. Short ON inputs pass tolerance and repeat identity, without a claim of exact HF bytes. [All P95/sample/body-time and layer details](precision_pr_validation_20261013/PRECISION_PR_DETAILS.md) retain the complete raw-derived tables.

## Repaired-stack accuracy recorded on October 13

| Tokens | Layers + final norm | Repeats | Final max abs | Final relative RMS | Bad elements | Routes/repeats | All endpoints equal HF bytes |
|---:|---|---:|---:|---:|---:|---|---|
| 4 | 48 + 1 | 2 | 0.000635147094727 | 5.19335157258e-06 | 0 | PASS | No; tolerance/repeat PASS |
| 32 | 48 + 1 | 2 | 0.000504493713379 | 2.68630572616e-06 | 0 | PASS | No; tolerance/repeat PASS |
| 64 | 48 + 1 | 2 | 0.00035285949707 | 2.66603607386e-06 | 0 | PASS | No; tolerance/repeat PASS |
| 1024 | 48 + 1 | 2 | 0 | 0 | 0 | PASS | Yes |

All 392 endpoint hashes also match the frozen full control. This verifies native hidden-state propagation, not resident generated-token inference.

## Per-PR purpose, changes and evidence recorded on October 13

### [PR #210](https://github.com/Jianyu010/gpu_daemon/pull/210) — build(moe): merge the validated development snapshot into issue188 EP

- **Purpose:** Establish the agreed upstream development baseline for the existing issue188 EP branch.
- **Changes:** Merge upstream snapshot 7dd5cfc into codex/issue188-ep, retaining the existing EP work and both sides of the Makefile target list. This baseline imports upstream dense-runtime changes; it is not an isolated numerical optimization.
- **Accuracy/correctness:** No independent baseline-before/after numerical A/B. The complete repaired MoE tree passes the combined acceptance above.
- **Performance:** No independently measured baseline speedup.
- **Full CPU evidence:** 372 passed, 9 skipped in 4.80s. Recorded test commit `120b60360f89879bb0197a6cf9c931347cd325c2`. Inspected head `120b60360f89879bb0197a6cf9c931347cd325c2`; base `codex/issue188-ep`.
- **Online gate:** architecture and current-head review pass; GPU smoke remains pending.

### [PR #211](https://github.com/Jianyu010/gpu_daemon/pull/211) — build(moe): expose consistent worker, token and device capacities

- **Purpose:** Make worker, token, buffer and device capacities consistent across every ABI participant.
- **Changes:** Expose MAX_DEVICES/WORKERS/MAX_TOKENS/TOKEN_BUFFERS, preserve deployment-profile aliases, enforce capacity limits and append N_ROWS_BUFFER to the ABI. The legacy pool becomes 256/MAX_DEVICES slots per rank (32 at capacity 8); the model expert binding table is separate. Fix the first affected profile test and the library count assertion (26 fields).
- **Accuracy/correctness:** Combined full48 acceptance passes with explicit W32/W80 builds. Intermediate-head GPU acceptance remains pending.
- **Performance:** Capacity settings affect memory and concurrency; no isolated latency or memory-saving percentage was measured for this PR.
- **Full CPU evidence:** 377 passed, 9 skipped in 7.36s. Recorded test commit `0a9b5d17548ef7dd15de6f0da67fcd5890a25c73`. Inspected head `0a9b5d17548ef7dd15de6f0da67fcd5890a25c73`; base `codex/besttoolbox-1013-moe-base`.
- **Online gate:** architecture passes at the previously checked submitted head; current-head review and GPU smoke remain pending.

### [PR #212](https://github.com/Jianyu010/gpu_daemon/pull/212) — fix(ep): snapshot layer-specific owners and distribute replica work

- **Purpose:** Let real layer-specific replicas receive routed work without stale count/scatter ownership.
- **Changes:** Publish (layer, expert, rank) availability, snapshot each firing's owner mask, select one replica deterministically from row/slot/expert/origin, and reuse that selection in count/scatter. Move the owner-mask fixture to its first use and add the real C++ host replica gate.
- **Accuracy/correctness:** The actual helper passes deterministic single-owner, high-rank helper and all-eight-rank host checks (8,192 generated rows). Combined EP1 full48 passes. Frozen pre-repair EP1/EP2 evidence covers T4/32/64; latest cross-card rerun is pending.
- **Performance:** Host selection reaches all eight ranks; that is a distribution correctness check, not measured GPU speedup. No isolated EP latency A/B.
- **Full CPU evidence:** 378 passed, 9 skipped in 4.43s. Recorded test commit `c98effc347a72b6fc7028815dea33bcdaf33f650`. Inspected head `c98effc347a72b6fc7028815dea33bcdaf33f650`; base `codex/besttoolbox-1013-moe-capacity`.
- **Online gate:** architecture passes at the previously checked submitted head; current-head review and GPU smoke remain pending.

### [PR #213](https://github.com/Jianyu010/gpu_daemon/pull/213) — fix(ep): finish descriptor and plan uploads before publication

- **Purpose:** Publish expert tables and programs only after their uploads are complete.
- **Changes:** Use the nonblocking upload stream for descriptor/template/header/mailbox uploads and synchronize that stream before router ownership or the command doorbell is published. Add error/timeout plan diagnostics.
- **Accuracy/correctness:** Ordering contracts and the full CPU suite pass; combined full48 passes. Fresh cross-card publication stress remains pending.
- **Performance:** Upload synchronization can affect installation/migration latency; that cost was not separately benchmarked.
- **Full CPU evidence:** 378 passed, 9 skipped in 4.49s. Recorded test commit `e169aad372bea7a4333ed893221f1a32001348c3`. Inspected head `e169aad372bea7a4333ed893221f1a32001348c3`; base `codex/besttoolbox-1013-ep-router-map`.
- **Online gate:** architecture passes at the previously checked submitted head; current-head review and GPU smoke remain pending.

### [PR #214](https://github.com/Jianyu010/gpu_daemon/pull/214) — fix(runtime): prepare all peers before launching persistent kernels

- **Purpose:** Avoid lazy CUDA preparation deadlocks when launching persistent kernels on multiple GPUs.
- **Changes:** Prepare and preload every peer before launching any persistent kernel, validate residency and mutual P2P, and propagate a launch failure through the shim for cleanup. Include actionable GPU-pair and launch-resource diagnostics. Remove one trailing blank line from the existing Python test.
- **Accuracy/correctness:** Source/launch-failure tests pass; combined CUDA libraries build and single-card full48 passes. Latest multi-card startup smoke remains pending.
- **Performance:** No measured startup or request-latency A/B. The change addresses lifecycle correctness, not a demonstrated throughput gain.
- **Full CPU evidence:** 379 passed, 9 skipped in 7.36s. Recorded test commit `3ae6c49fb63578d36a22ec994b161fc0fdb2b0ea`. Inspected head `3ae6c49fb63578d36a22ec994b161fc0fdb2b0ea`; base `codex/besttoolbox-1013-ep-publication`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** architecture passes at the previously checked submitted head; current-head review and GPU smoke remain pending.

### [PR #215](https://github.com/Jianyu010/gpu_daemon/pull/215) — fix(profile): capture explicit multi-request windows and idle helpers

- **Purpose:** Measure explicit profiling windows, including multiple requests and idle helper ranks.
- **Changes:** Add schema 6/mode 3 Window boundaries, per-layer/expert token/job/body counters, host/GPU clock calibration and the window API. Resolve telemetry layers through immutable program[pc]. Append N_TRACE at ABI index 26, read compiled capacity in the dense profiler and validate the 27-field library schema. Remove the metrics test's extra EOF blank line.
- **Accuracy/correctness:** Window/ABI/metrics checks pass. The combined #215/#223/#224 W32 real Window has 2 requests, 2,654 paired bodies/jobs and exact body-counter agreement. Native-library Python tests remain skipped on this Mac.
- **Performance:** Measured combined Window WorkerOP fraction is 27.9333%, defined as body sum/(32 workers × full capture span). This is a measured utilization value, not a before/after improvement; profiling overhead is unmeasured.
- **Full CPU evidence:** 393 passed, 10 skipped in 4.14s. Recorded test commit `f35c0052419fe87beed4d72942ba91d10c9322a2`. Inspected head `f35c0052419fe87beed4d72942ba91d10c9322a2`; base `codex/besttoolbox-1013-multigpu-launch`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #216](https://github.com/Jianyu010/gpu_daemon/pull/216) — fix(precision): match HF normalization and router reduction order

- **Purpose:** Align normalization and routing arithmetic with the pinned HF reference.
- **Changes:** Replace the relevant normalization/router reduction orders, retain diagnostic accumulation modes and probability-ordered slots, and reserve warp-row shared memory for every applicable router mode. Defer probes that depend on later native symbols to #224.
- **Accuracy/correctness:** Frozen feature ablation `no_router_norm` fails first at L28/T1024. Final relative RMS=2.83692%, max abs=2.7661, out-of-tolerance elements=586,779. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 1137.511→1033.337 ms (-9.16%); T64 309.177→205.455 ms (-33.55%). Each side has 21 profile-off samples.
- **Full CPU evidence:** 393 passed, 10 skipped in 4.41s. Recorded test commit `bbfce0feb1801eef54ba5f58f4e28ce3314e09e0`. Inspected head `5fd6fcef0a7f7836d65903ff73f59fd4e2cd6758`; base `codex/besttoolbox-1013-moe-profile-window`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #217](https://github.com/Jianyu010/gpu_daemon/pull/217) — fix(precision): reproduce GDN projection and operand arithmetic

- **Purpose:** Align GDN projection and operand arithmetic with the reference.
- **Changes:** Add the measured BF16 B/A split projection, division-based ConvSiLU, q/k L2 normalization and log1p/softplus order; retain FP32 fast-path semantics. The B/A stripe path is guarded for T1024/K3072/BA128/F32. Validate diagnostic lane/unroll bounds; defer dependent probes to #224.
- **Accuracy/correctness:** Frozen feature ablation `no_gdn_operands` fails first at L22/T1024. Final relative RMS=6.37470%, max abs=6.53888, out-of-tolerance elements=847,326. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 1005.265→1032.826 ms (+2.74%); T64 206.286→205.768 ms (-0.25%). Each side has 21 profile-off samples. Identical-input GDN mixer T1024: 72.934→81.159 ms (+11.28%).
- **Full CPU evidence:** 393 passed, 10 skipped in 4.74s. Recorded test commit `20fca4d9c7cfee8ead989c839b0a0f582e8c179b`. Inspected head `d06fab8d3b60fd6fb3f9d02d9d5cef7f52e0ed09`; base `codex/besttoolbox-1013-precision-router-norm`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #218](https://github.com/Jianyu010/gpu_daemon/pull/218) — fix(precision): align the 64-token GDN chunk recurrence with HF

- **Purpose:** Align the 64-token GDN recurrent chunk computation.
- **Changes:** Implement the measured triangular chunk recurrence and FP32 reduction order, select its shared-memory descriptors only on supported F32/DK=DV128/256-thread layouts, and remove an unused V scratch store/barrier. Unsupported layouts use the existing recurrence.
- **Accuracy/correctness:** Frozen feature ablation `no_gdn_chunk` fails first at L17/T1024. Final relative RMS=13.72625%, max abs=10.7864, out-of-tolerance elements=1,879,870. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 995.434→1032.826 ms (+3.76%); T64 203.081→205.768 ms (+1.32%). Each side has 21 profile-off samples. Identical-input GDN mixer T1024: 69.235→81.159 ms (+17.22%). Both GDN changes together: 60.566→81.159 ms (+34.00%).
- **Full CPU evidence:** 393 passed, 10 skipped in 4.56s. Recorded test commit `a2c4ebc1a98d548112e640fa784ba2069482ea16`. Inspected head `bf83f7511983720e2cfa939f4914d98dd5f3ae6c`; base `codex/besttoolbox-1013-precision-gdn-projections`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #219](https://github.com/Jianyu010/gpu_daemon/pull/219) — fix(precision): align FA projections, RoPE and eager attention arithmetic

- **Purpose:** Align full-attention projections, RoPE and eager prefill arithmetic.
- **Changes:** Add the measured K/V split reductions, CUDA-materialized RoPE frequency arithmetic and native QK/softmax/PV/gate path. Guard the calibrated T1024/HD256 path and head-width multiples; shorter shapes retain their generic paths. Defer native probes to #224.
- **Accuracy/correctness:** Frozen feature ablation `no_attention` fails first at L28/T1024. Final relative RMS=2.83513%, max abs=2.76582, out-of-tolerance elements=583,789. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 992.861→1032.826 ms (+4.03%); T64 205.793→205.768 ms (-0.01%). Each side has 21 profile-off samples. Identical-input attention mixer T1024: 56.729→96.337 ms (+69.82%).
- **Full CPU evidence:** 393 passed, 10 skipped in 4.43s. Recorded test commit `36b7ce54d742d84d56c3e9ce2e0efab1776ba786`. Inspected head `4edac1c5b030a756409d562cbb088d46b5433ea2`; base `codex/besttoolbox-1013-precision-gdn-chunk`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #220](https://github.com/Jianyu010/gpu_daemon/pull/220) — fix(precision): choose expert FFN reductions from actual segment lengths

- **Purpose:** Align routed and shared expert FFN arithmetic using actual expert spans.
- **Changes:** Select GateUp/SiLU and Down reduction orders by the full contiguous expert span length, including small-M vector cases. Assert hidden=3072/intermediate=1024/256 threads and retain generic fallbacks. MOE_HF_FFN is opt-in and calibrated to sm80/Torch 2.6; shared GateUp's HF path is T1024-specific.
- **Accuracy/correctness:** Frozen feature ablation `no_expert_ffn` fails first at L22/T1024. Final relative RMS=6.37612%, max abs=6.53988, out-of-tolerance elements=834,761. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 817.912→1032.826 ms (+26.28%); T64 157.513→205.768 ms (+30.64%). Each side has 21 profile-off samples.
- **Full CPU evidence:** 393 passed, 10 skipped in 4.45s. Recorded test commit `1bed3246fddc2f11ffc86fa64dac03454a8ffa2d`. Inspected head `9d941d054947e4a9049f866138176478e2de8414`; base `codex/besttoolbox-1013-precision-fa`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #221](https://github.com/Jianyu010/gpu_daemon/pull/221) — fix(precision): preserve grouped expert sum order across EP return

- **Purpose:** Preserve the grouped contribution sum across EP return.
- **Changes:** Keep slot order and sum the first eight routed contributions through four strided FP32 accumulators before the shared/residual tail. Reject MOE_HF_FFN=1 unless EP_SUM_PREFIX=8. The unrelated owner-mask fixture belongs in #212.
- **Accuracy/correctness:** Frozen feature ablation `no_sum_prefix` fails first at L17/T1024. Final relative RMS=13.72511%, max abs=10.785, out-of-tolerance elements=1,880,001. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 1032.577→1032.737 ms (+0.02%); T64 205.423→205.613 ms (+0.09%). Each side has 21 profile-off samples. The paired-round T1024 range crosses zero (-0.18% to +0.05%); a consistent slowdown/speedup is not resolved.
- **Full CPU evidence:** 393 passed, 10 skipped in 4.47s. Recorded test commit `77d028232d836d1e29c99c55d449ce2c40c3da89`. Inspected head `cefd7c2a5dcd8ae0294630bbf9e3d4c1918d375e`; base `codex/besttoolbox-1013-precision-expert-ffn`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #222](https://github.com/Jianyu010/gpu_daemon/pull/222) — fix(precision): reproduce reference top-k tie ordering

- **Purpose:** Reproduce the pinned reference's top-8 ordering when expert probabilities tie.
- **Changes:** Use the probability-based gather/unstable bitonic tie helper for 256 experts/top-8, without fixed expert IDs. Reject HF tie mode on raw-logit router modes. Make the actual helper host-callable and test rank-eight ties against a captured Torch 2.6 CUDA oracle.
- **Accuracy/correctness:** Frozen feature ablation `no_topk_ties` fails first at L46/T1024. Final relative RMS=0.20670%, max abs=1.21856, out-of-tolerance elements=2,624. The matching all-feature ON control passes; final T1024 relative RMS/max abs/bad elements are zero. This is removal from a complete stack, not proof that this intermediate PR alone passes full48.
- **Performance:** Four-layer prefill P50 OFF→ON: T1024 1032.773→1033.337 ms (+0.05%); T64 205.630→205.455 ms (-0.09%). Each side has 21 profile-off samples.
- **Full CPU evidence:** 393 passed, 10 skipped in 4.49s. Recorded test commit `4ee5ce7a6167415d18298831943aa382a22acb82`. Inspected head `9ed4c5b2ffbc7dfe38f9638043a0f0681e8c7207`; base `codex/besttoolbox-1013-precision-ep-combine`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #223](https://github.com/Jianyu010/gpu_daemon/pull/223) — feat(profile): trace actual per-layer WorkerOP intervals

- **Purpose:** Produce actual per-worker, per-layer WorkerOP body intervals.
- **Changes:** Emit event 32/33 pairs with worker/job/layer/expert/request metadata and a store fence. Read capacity from the compiled ABI, use immutable program layer identity, add the Session reader, and reject wrapped/full, missing/duplicate/orphan or inconsistent records. Decode fetched, closed Windows; live snapshots retain their documented limitations.
- **Accuracy/correctness:** Real combined W32 Window: 2,654 pairs = 2,654 aggregate jobs; summed intervals = aggregate body time = 984,497,152 ns. Two request outputs pass tolerance and repeat-byte checks. Ordinary/timeline ABI capacities are 4,096/65,536.
- **Performance:** 27.9333% WorkerOP fraction in the single-card layer0/T4 Window. Trace collection overhead and an independent latency effect of #223 were not measured.
- **Full CPU evidence:** 406 passed, 10 skipped in 4.47s. Recorded test commit `e365a4d482d41a665cce86c4500f97d5fd5d6878`. Inspected head `2a646083aade7120458ba52f934d32a9ab5a7a04`; base `codex/besttoolbox-1013-precision-topk-ties`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #224](https://github.com/Jianyu010/gpu_daemon/pull/224) — feat(moe): migrate both expert matrices with durable acceptance evidence

- **Purpose:** Execute both-matrix expert migration with reproducible real-GPU harnesses.
- **Changes:** Preallocate helper slots, copy GateUp and Down, wait for copy completion, publish bindings/maps only after requests drain, and retract before reuse. Deliver dependent probes/runners under python/benchmarks/qwen35, permit --arch selection, fix dead default phases and add geometry/copy/publication tests. Clean native_common.py's EOF blank line.
- **Accuracy/correctness:** Migration ordering/rollback/geometry CPU tests pass. The relocated real Window entrypoint passes. Frozen prior evidence: complete 256-expert EP1/EP2 fixture partitioned 224/32, T4/32/64 ×2 with equal outputs. The new repaired migration path has not been rerun across cards.
- **Performance:** No validated migration speedup or isolated transfer/publication latency A/B. Warm help uses an already launched world; live rank joining/global repartition are not implemented acceptance claims.
- **Full CPU evidence:** 426 passed, 10 skipped in 4.36s. Recorded test commit `8d50601fde92b1fa2260a7658bb0f3366308036c`. Inspected head `8d50601fde92b1fa2260a7658bb0f3366308036c`; base `codex/besttoolbox-1013-worker-timeline`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #225](https://github.com/Jianyu010/gpu_daemon/pull/225) — feat(moe): execute the existing HelpManager policy on real GPUs

- **Purpose:** Run the existing simulation HelpManager method on real prestarted GPUs.
- **Changes:** Preserve its thresholds, least-loaded unhelped-expert choice, exclusive helpers, shared capacity and retraction rule. Replace simulated completion with synchronous real copy/publication, which bypasses pending TTL. Put retraction/binding/allocation in rollback and retain old slot bytes until success.
- **Accuracy/correctness:** CPU parity/rollback tests pass. Frozen earlier four-layer/T64 baseline, help1..4 and retraction pass twice (12/12). Latest transactional changes still require real cross-card rerun.
- **Performance:** No new validated speedup after these repairs. The original simulation's provider-load accounting limitation is preserved and documented, not silently replaced by the optional controller.
- **Full CPU evidence:** 429 passed, 10 skipped in 4.61s. Recorded test commit `37e636e1c1463c144d8bce62e0d73e51024d469c`. Inspected head `b7081cf59f681d4bf0aa1700a18530e803470777`; base `codex/besttoolbox-1013-moe-migration`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #226](https://github.com/Jianyu010/gpu_daemon/pull/226) — test(moe): add streamed full48 precision and independent byte audits

- **Purpose:** Make full48 acceptance and repeat-byte audits fail closed.
- **Changes:** Stream actual weights layer by layer, propagate native outputs from the initial embedding, require numerical/router set/order/every-layer and final repeat checks, and retain an independent little-endian saved-byte audit. Missing/partial endpoints cannot produce a global pass. Clean streamed.py's EOF blank line.
- **Accuracy/correctness:** Latest repaired native run: 4 token lengths ×2, all 48 layers plus final norm pass; all 392 endpoint hashes equal the frozen control. T1024 all endpoints equal HF bytes; short lengths pass tolerance and repeat identity.
- **Performance:** No native operator change. Streaming/loading/audit overhead and resident full48 prompt-to-token latency were not measured.
- **Full CPU evidence:** 436 passed, 10 skipped in 4.31s. Recorded test commit `4cf99c574aac1de2e1ea1bf1b0dcf6b7115bd409`. Inspected head `4cf99c574aac1de2e1ea1bf1b0dcf6b7115bd409`; base `codex/besttoolbox-1013-simulation-help`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #227](https://github.com/Jianyu010/gpu_daemon/pull/227) — feat(moe): isolate the experimental cost-aware replica controller

- **Purpose:** Keep the experimental cost-aware replica controller independent and optional.
- **Changes:** Use shared checkpoint/verification helpers, correct helper free-HBM accounting and reserved-byte bookkeeping, and include policy/metrics tests. Clean the balance test's EOF blank line. The mandatory real-policy runner continues to use #225's simulation method.
- **Accuracy/correctness:** CPU controller/metrics suite passes. No actual GPU numerical acceptance of this controller is established.
- **Performance:** Predicted transfer/gain metrics are model estimates. No measured controller speedup; no mandatory acceptance depends on this PR.
- **Full CPU evidence:** 453 passed, 10 skipped in 4.29s. Recorded test commit `e783dc252337e27f435c95e7ffdc8c081b37e3fd`. Inspected head `e783dc252337e27f435c95e7ffdc8c081b37e3fd`; base `codex/besttoolbox-1013-precision-full48-audit`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #228](https://github.com/Jianyu010/gpu_daemon/pull/228) — fix(build): honor explicit capacities over deployment profile defaults

- **Purpose:** Honor explicit capacity overrides on the current dense-development branch.
- **Changes:** Apply the same worker/token/buffer alias precedence to current development, preserve PROFILE=a100 defaults and update the existing test to assert evaluated 99 workers/16 slabs. It targets vllm_qwen3-6-27B_dev independently of the MoE stack.
- **Accuracy/correctness:** Five Makefile configurations and full CPU suite pass. The reviewer previously built the original capacity change on gpu_node; this updated test head has no fresh dense numerical/GPU smoke pass.
- **Performance:** No new measured dense latency, precision delta or memory-saving percentage.
- **Full CPU evidence:** 287 passed, 8 skipped in 4.00s. Recorded test commit `040bb049894eceb946e7ce326d270483eb1a8cc5`. Inspected head `040bb049894eceb946e7ce326d270483eb1a8cc5`; base `vllm_qwen3-6-27B_dev`.
- **Online gate:** architecture passes at the previously checked submitted head; current-head review and GPU smoke remain pending.

### [PR #229](https://github.com/Jianyu010/gpu_daemon/pull/229) — docs(bench): publish PR repairs and reproducible precision/prefill evidence

- **Purpose:** Publish the precision/performance evidence and exact reproduction entrypoints.
- **Changes:** Move maintained Python harnesses to python/benchmarks/qwen35/precision and shell launchers to scripts/benchmark. Add source-pinned preparation/configuration/staged execution/report-only replay; update English READMEs, raw evidence, diagrams and the requested per-PR checklist.
- **Accuracy/correctness:** The recorded 14 configurations/3,778 endpoints and 72 timing cases regenerate both CSV files byte-for-byte; prepared frozen source/alias manifests verify. Current complete CPU suite: 441 passed, 10 skipped. This documentation PR adds no native arithmetic.
- **Performance:** Publishes the frozen 21-sample feature timing data below; it does not measure a new documentation/harness speedup. Full GPU rerun of every refactored experiment arm remains pending.
- **Full CPU evidence:** 441 passed, 10 skipped in 7.18s. Recorded test commit `20be8de3d1ad9d03a0e1c5b5f505d4ceca4f0965`. Inspected head `20be8de3d1ad9d03a0e1c5b5f505d4ceca4f0965`; base `codex/besttoolbox-1013-precision-full48-audit`.
- **Audit delta:** only EOF whitespace differs in Python source from the previously submitted/tested head; parsed ASTs are identical. The complete evidence branch is rerun after cleanup.
- **Documentation head:** the final commit adds this requested checklist and README link after the inspected head; no implementation or benchmark algorithm changes.
- **Online gate:** the old trusted default-branch trace parser blocks architecture until #232 lands and fresh runs use it. Independent current-head review/GPU smoke remain pending.

### [PR #232](https://github.com/Jianyu010/gpu_daemon/pull/232) — ci: validate compiled trace capacities in trusted source contracts

- **Purpose:** Fix the trusted gate that rejects compiled-ABI trace capacities.
- **Changes:** Parse inspected Python as AST data, check the native/Python ABI indices, accessor guards and read_trace capacity; retain strict legacy mirror checks. Fix the grep fallback's ripgrep-only --glob option and test positive/negative cases plus no execution of PR Python.
- **Accuracy/correctness:** 301 CPU tests pass with 8 skips; 20 dedicated positive/negative/isolation cases pass; proposed trusted contracts accept all 20 feature/evidence heads. Its own online architecture job passes. No model arithmetic change.
- **Performance:** No GPU inference-performance effect is claimed. CI execution overhead was not separately benchmarked.
- **Full CPU evidence:** 301 passed, 8 skipped. Recorded test commit `0cec6e5a766306f29259b4ba16edbfdc72c55d4c`. Inspected head `0cec6e5a766306f29259b4ba16edbfdc72c55d4c`; base `vllm_qwen3-6-27B_dev`.
- **Online gate:** architecture passes at the previously checked submitted head; current-head review and GPU smoke remain pending.

## Dependencies and remaining merge gates

- #210→#226 is the mandatory ordered stack ultimately targeting `codex/issue188-ep`, not main. #227 is optional; #229 is evidence/reproduction documentation. #228 independently targets `vllm_qwen3-6-27B_dev`.
- #232 is an independent prerequisite targeting the default branch. The online workflow uses trusted `b88f89b` scripts, whose literal-only parser rejects ABI-derived capacity. A head-local lint pass does not update trusted online tools. The proposed contracts pass all 20 #210–#229 sources locally; #232's own architecture job passes.
- `TAPID_CODEX_REVIEWER=Jianyu010` requires his review of each exact new head. Old reviews cannot certify new commits. The user assigned the final four-GPU smoke to Jianyu; preserve the automatically generated exact-SHA command and actual results.
- Full GPU acceptance is still needed for the new intermediate/cross-card paths and eight-card environment. Full48 streamed precision does not establish resident full48 latency, live rank joining, global repartition or prompt-to-token generation.

## Reproduction and source evidence

- [Exact CPU head records](pr_review_fixes_20261013/head_checks.json) and [review repairs](PR_REVIEW_20261013.md).
- [Latest repaired A800 report](pr_review_fixes_20261013/summary.json), [native identity proof](pr_review_fixes_20261013/native_tree_identity.json), [raw GPU archive](pr_review_fixes_20261013/gpu_reports.tar.gz), [measured Window figure](pr_review_fixes_20261013/prefill_window_timeline.png).
- [Complete weight/reference/build/run instructions](precision_pr_validation_20261013/README.md); Python benchmarks are in `python/benchmarks/qwen35/`, shell entrypoints in `scripts/benchmark/`.
- [Detailed feature results](precision_pr_validation_20261013/PRECISION_PR_DETAILS.md), [native timing CSV](precision_pr_validation_20261013/native_performance_cases.csv), [layer accuracy CSV](precision_pr_validation_20261013/accuracy_by_layer.csv), [exact report-regeneration proof](pr_review_fixes_20261013/report_regeneration.json).
- [Online gate handoff](GATE_STATUS_20261013.md) and [CI policy](../../CI.md).

Basic local validation:

```sh
python3 -m pytest -q tests/ut/python
make ep-replica-host-test qwen35-topk-host-test
bash scripts/ci/run_architecture_lints.sh .
```

The last command uses that checkout's own contracts. For the online-policy reproduction, invoke #232's trusted `scripts/ci/run_architecture_lints.sh` from a separate checkout against the exact PR source. Follow the linked README for actual GPU precision/performance runs; local CPU checks do not produce GPU timing data.
