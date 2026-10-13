# Atomic precision and MoE pull request delivery

Updated October 13, 2026. [Review repairs and new validation](PR_REVIEW_20261013.md); [executable reproduction guide](precision_pr_validation_20261013/README.md). Each fix has its own English PR, implementation diff,
scope note, dependencies and validation boundary. The implementation and evidence PRs are open drafts; the independent CI prerequisite #232 is open for review.

[Online gates and Jianyu GPU handoff](GATE_STATUS_20261013.md) track actual GitHub requirements separately from local checks.

| Delivery gate | Progress | Status |
| --- | --- | --- |
| Mandatory MoE/precision PRs posted | `██████████` 17/17 | 🟢 Created |
| Optional experimental controller PR posted | `██████████` 1/1 | 🟢 Created independently |
| Current dense-dev capacity PR posted | `██████████` 1/1 | 🟢 Created independently |
| Full CPU suites and local architecture source contracts | `██████████` 19/19 | 🟢 Passed on recorded heads |
| Combined-stack FP32 prefill precision on real A800 | `██████████` 4/4 lengths, two repeats | 🟢 Passed, source-pinned control |
| Per-feature accuracy and native prefill cost evidence | `██████████` 7/7 precision features | 🟢 Measured; counterfactual failures retained |
| CUDA compilation and GPU reruns on split heads | `░░░░░░░░░░` | 🟡 Pending |
| Eight-GPU EP/help validation | `░░░░░░░░░░` 0 verified | 🟡 Pending |
| Resident full48 MoE prompt-to-token inference | `░░░░░░░░░░` | 🟡 Pending |

## Mandatory stack and target branches

The existing MoE work is `codex/issue188-ep`, draft #193. `main` is not the
target. The first PR merges the previously validated upstream snapshot
`7dd5cfc` into that existing MoE branch. The following PRs use their predecessor
as the review base so each displayed diff contains one modification.

Review and merge in table order. After merging a predecessor into
`codex/issue188-ep`, retarget its successor to `codex/issue188-ep` before merging.
Do not merge fixes into temporary review branches. This lets the complete MoE
branch continue through #193. None of these patches claims compatibility with
the newer `b88f89b` dense decode merge without a subsequent CUDA/GPU gate.

| Order | PR and fix | Immediate review base | Latest full CPU suite (this environment) |
| --- | --- | --- | --- |
| 01 | [#210 — build(moe): merge the validated development snapshot into issue188 EP](https://github.com/Jianyu010/gpu_daemon/pull/210) | `codex/issue188-ep` | 🟢 372 passed, 9 skipped in 4.80s |
| 02 | [#211 — build(moe): expose consistent worker, token and device capacities](https://github.com/Jianyu010/gpu_daemon/pull/211) | `codex/besttoolbox-1013-moe-base` | 🟢 377 passed, 9 skipped in 7.36s |
| 03 | [#212 — fix(ep): snapshot layer-specific owners and distribute replica work](https://github.com/Jianyu010/gpu_daemon/pull/212) | `codex/besttoolbox-1013-moe-capacity` | 🟢 378 passed, 9 skipped in 4.43s |
| 04 | [#213 — fix(ep): finish descriptor and plan uploads before publication](https://github.com/Jianyu010/gpu_daemon/pull/213) | `codex/besttoolbox-1013-ep-router-map` | 🟢 378 passed, 9 skipped in 4.49s |
| 05 | [#214 — fix(runtime): prepare all peers before launching persistent kernels](https://github.com/Jianyu010/gpu_daemon/pull/214) | `codex/besttoolbox-1013-ep-publication` | 🟢 379 passed, 9 skipped in 4.41s |
| 06 | [#215 — fix(profile): capture explicit multi-request windows and idle helpers](https://github.com/Jianyu010/gpu_daemon/pull/215) | `codex/besttoolbox-1013-multigpu-launch` | 🟢 393 passed, 10 skipped in 4.46s |
| 07 | [#216 — fix(precision): match HF normalization and router reduction order](https://github.com/Jianyu010/gpu_daemon/pull/216) | `codex/besttoolbox-1013-moe-profile-window` | 🟢 393 passed, 10 skipped in 4.41s |
| 08 | [#217 — fix(precision): reproduce GDN projection and operand arithmetic](https://github.com/Jianyu010/gpu_daemon/pull/217) | `codex/besttoolbox-1013-precision-router-norm` | 🟢 393 passed, 10 skipped in 4.74s |
| 09 | [#218 — fix(precision): align the 64-token GDN chunk recurrence with HF](https://github.com/Jianyu010/gpu_daemon/pull/218) | `codex/besttoolbox-1013-precision-gdn-projections` | 🟢 393 passed, 10 skipped in 4.56s |
| 10 | [#219 — fix(precision): align FA projections, RoPE and eager attention arithmetic](https://github.com/Jianyu010/gpu_daemon/pull/219) | `codex/besttoolbox-1013-precision-gdn-chunk` | 🟢 393 passed, 10 skipped in 4.43s |
| 11 | [#220 — fix(precision): choose expert FFN reductions from actual segment lengths](https://github.com/Jianyu010/gpu_daemon/pull/220) | `codex/besttoolbox-1013-precision-fa` | 🟢 393 passed, 10 skipped in 4.45s |
| 12 | [#221 — fix(precision): preserve grouped expert sum order across EP return](https://github.com/Jianyu010/gpu_daemon/pull/221) | `codex/besttoolbox-1013-precision-expert-ffn` | 🟢 393 passed, 10 skipped in 4.47s |
| 13 | [#222 — fix(precision): reproduce reference top-k tie ordering](https://github.com/Jianyu010/gpu_daemon/pull/222) | `codex/besttoolbox-1013-precision-ep-combine` | 🟢 393 passed, 10 skipped in 4.49s |
| 14 | [#223 — feat(profile): trace actual per-layer WorkerOP intervals](https://github.com/Jianyu010/gpu_daemon/pull/223) | `codex/besttoolbox-1013-precision-topk-ties` | 🟢 406 passed, 10 skipped in 4.47s |
| 15 | [#224 — feat(moe): migrate both expert matrices with durable acceptance evidence](https://github.com/Jianyu010/gpu_daemon/pull/224) | `codex/besttoolbox-1013-worker-timeline` | 🟢 426 passed, 10 skipped in 4.56s |
| 16 | [#225 — feat(moe): execute the existing HelpManager policy on real GPUs](https://github.com/Jianyu010/gpu_daemon/pull/225) | `codex/besttoolbox-1013-moe-migration` | 🟢 429 passed, 10 skipped in 4.61s |
| 17 | [#226 — test(moe): add streamed full48 precision and independent byte audits](https://github.com/Jianyu010/gpu_daemon/pull/226) | `codex/besttoolbox-1013-simulation-help` | 🟢 436 passed, 10 skipped in 4.71s |

## Independent and optional PRs

| PR | Target | Relationship to acceptance |
| --- | --- | --- |
| [#227 — feat(moe): isolate the experimental cost-aware replica controller](https://github.com/Jianyu010/gpu_daemon/pull/227) | `codex/besttoolbox-1013-precision-full48-audit` | 🟢 453 passed, 10 skipped in 4.66s |
| [#228 — fix(build): honor explicit capacities over deployment profile defaults](https://github.com/Jianyu010/gpu_daemon/pull/228) | `vllm_qwen3-6-27B_dev` | 🟢 287 passed, 8 skipped in 4.00s |

## What was validated

The frozen combined implementation is [BESTTOOLBOX/gpu_daemon@98e1004](https://github.com/BESTTOOLBOX/gpu_daemon/tree/98e10045d5660e38b91f5b8c0cb776bccd793593).
Its native `Makefile`, `include/`, `src/` and `models/` trees match the initial
mandatory stack before the later review repairs. The repaired native tree is
measured separately in [the new review report](PR_REVIEW_20261013.md). The shared native checkpoint/verification functions
were extracted unchanged into `qwen35_122b_native_common.py` so the original
policy runner does not import the experimental controller. That harness
refactor has CPU import/numerical-gate checks. The unmodified posted harness
has now also been rerun on real GPU3, A800 80GB, with the source-pinned combined
implementation. All four input lengths pass across all 48 layers and final
norm, with two byte-identical repeats. This is a combined-stack rerun, not a
claim that every intermediate split PR head was independently CUDA-tested.

### Per-precision-PR implementation and measurement details

[Detailed before/after explanations and test tables](precision_pr_validation_20261013/PRECISION_PR_DETAILS.md)
cover #216–#222 and the #226 audit harness. They include 14 numerical
configurations, 3,778 saved endpoint records, 72 supplemental native timing
cases, per-case P50/P95 and paired-round ranges, actual WorkerOP body costs,
exact Git diffs, source/library hashes and raw collected reports.

![Native prefill cost of each precision feature](precision_pr_validation_20261013/precision_pr_latency_effects.png)

The first-four-layer T1024 native median increases by 26.28% when reference
expert FFN reductions are enabled, while the router/norm group reduces it by
9.16%. Prefix-only and tie-only changes have very small whole-request costs.
Every individually tested feature removal fails the original T1024
every-layer numerical gate; tolerance is not relaxed. These are marginal
feature ablations of the combined implementation and must not be added to
infer cumulative PR cost. Single-card prefill measurements do not establish
eight-card speedup, full48 resident latency or generated-token quality.

- All 48 streamed layers and final norm pass the original every-element
  `atol=0.01, rtol=0.01` gate for T4/32/64/1024 twice. T1024 matches HF bytes;
  shorter lengths pass tolerance and repeat byte-for-byte but are not HF byte-identical.
- A complete layer with all 256 experts, partitioned 224/32 on two A800s,
  has identical EP1/EP2 outputs for T4/32/64 twice.
- The original HelpManager path passes baseline, help1..4 and retraction twice
  in a four-resident-layer T64 run: 12/12. Both matrices move, ownership changes
  after drain, and helpers execute real expert WorkerOPs.
- 293748 previously recorded real WorkerOP intervals are completely paired, with no ring wrap;
  their summed durations exactly match aggregate body-time counters.

See [precision evidence](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/PRECISION_20261013.md),
[real-GPU acceptance](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/NIGHT_20261012.md), and
[original-method details](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/REAL_HELP_METHOD.md).

All 19 implementation heads now have full CPU suites and passing architecture source contracts; see the recorded head hashes in the review report. The mandatory stack finishes
with **436 passed, 10 skipped**; including the optional controller gives
**453 passed, 10 skipped**. The independent current-dev build PR passes its five Makefile configuration cases and its full CPU suite (287 passed, 8 skipped in this environment). The C++ replica test passes
eight rank IDs on the CPU. SDK boundary lint passes, with nvcc compilation
skipped. The latest full CPU runs include the review-gate tests with jq installed. Earlier per-scope logs excluded those checks; their counts are historical and environment-dependent. These results do not
substitute for GPU validation of the new PR heads.

## Timeline figure and remaining work

![Actual per-layer WorkerOP intervals](https://raw.githubusercontent.com/BESTTOOLBOX/gpu_daemon/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/figures/night_20261012/gpu_timeline_per_moe_layer.png)

[Helper zoom](https://github.com/BESTTOOLBOX/gpu_daemon/blob/98e10045d5660e38b91f5b8c0cb776bccd793593/docs/research/moe_1010/figures/night_20261012/gpu_timeline_helper_zoom.png).
The y-axis identifies physical GPUs and the x-axis is milliseconds. Task
colors represent actual WorkerOP body intervals; blue is wait. Single and
double vertical markers identify layer and step boundaries. Worker utilization
is summed body time divided by workers times the measured capture span.

Merge/rebase review, CUDA compilation and reruns of the split heads remain.
After integrating dense decode PR #201 into the MoE branch, repeat the numerical
and cross-card gates rather than carrying forward the old pass. Then run the
four-layer and resident full48 scopes on eight GPUs with complete clocks,
owner tables, route histograms, helper execution and numerical evidence.

Warm help currently uses a fixed, prestarted world and drained-request
publication. Live rank joining, global expert repartition, controlled speedup
and resident MoE prompt-to-token generation are not verified acceptance claims.
