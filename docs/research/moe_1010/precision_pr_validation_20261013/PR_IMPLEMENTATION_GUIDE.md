# What each precision change actually does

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

## PR #216: normalization, router projection, probabilities and shared gate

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

## PR #217: GDN input projection and elementary operand arithmetic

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

## PR #218: GDN 64-token chunk recurrence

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

## PR #219: full-attention projections, QK normalization, RoPE and eager attention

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

## PR #220: expert GateUp/SiLU and Down reductions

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

## PR #221: the ordered EP prefix sum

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

## PR #222: pinned Torch top-k tie ordering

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

## PR #226: streamed full48 validation and independent byte audits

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

## Build defaults and interpretation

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
