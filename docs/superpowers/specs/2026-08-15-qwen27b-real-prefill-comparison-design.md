# Qwen3.6-27B Real Prefill Comparison Design

**Date:** 2026-08-15

**Issue:** #121

## Goal

Compare Hugging Face Transformers and TAPID on ten text-only Qwen3.6-27B
prefill requests at the exact matrix boundary immediately before the untied LM
head. Both paths use the values in the official BF16 checkpoint and FP32
activations. The experiment preserves the tokenizer embedding matrices, the
reference LM-head input matrices, the TAPID output matrices, provenance, and
per-prompt numerical metrics.

## Fixed comparison contract

- Model: `Qwen/Qwen3.6-27B` at immutable revision
  `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`.
- Requests: ten fixed, short, text-only prompts, tokenized and executed
  independently. No padding or concatenation may make one prompt attend to
  another.
- Transformer weights and activations: the BF16 checkpoint values are widened
  exactly to FP32 before computation. Widening appends zero fraction bits and
  cannot change a BF16 value.
- TAPID weights: BF16 storage, widened by the existing runtime tensor helpers
  when WorkerOPs load operands. TAPID activation and SOP storage is F32.
- Input boundary: the output of the checkpoint's token embedding table,
  represented as a contiguous `[tokens, 5120]` FP32 matrix.
- Output boundary: the output of the model-wide final RMSNorm, represented as a
  contiguous `[tokens, 5120]` FP32 matrix, immediately before `lm_head`.
- Scope: prefill only. The experiment does not execute the LM head, sample
  tokens, exercise decode/KV cache, or claim vLLM integration.

## Chosen architecture

The experiment is a two-stage artifact replay rather than one process holding
both engines.

### Stage 1: Transformers reference capture

A repository-owned Python tool loads the pinned checkpoint with Transformers
in FP32 on a compliant multi-GPU reservation. It resolves the text decoder,
embedding module, decoder layers, and final norm introspectively instead of
assuming a fragile top-level model path. For each prompt it runs the text
prefill path without the LM head and writes:

- input ids and decoded tokens;
- the FP32 embedding matrix;
- the last decoder-layer residual before the final norm, for failure
  localization;
- the FP32 final-norm output used as the comparison reference;
- model, revision, tokenizer, library, CUDA, GPU, prompt, shape, and dtype
  provenance.

The ten captures are independent artifacts. A completed reference capture is
reusable if a later TAPID run fails or must be rebuilt.

### Stage 2: TAPID replay

A second repository-owned Python tool reads the same checkpoint with
`safetensors`, validates the config and index, and maps all 64 decoder layers
to the DenseWeight roles consumed by the production Qwen SOPs.

The adapter performs these explicit layout conversions:

- Hugging Face linear `[out, in]` tensors become contiguous TAPID `[in, out]`
  tensors.
- GDN `in_proj_qkv` and `in_proj_z` become the column-concatenated
  `GdnInputQkvz` tensor.
- GDN `in_proj_b` and `in_proj_a` become the column-concatenated
  `GdnInputBa` tensor in beta-then-alpha order.
- Grouped Conv1d `[channels, 1, width]` becomes `[channels, width]`.
- Full-attention `q_proj` rows are per-head `[q_head, gate_head]` in the
  checkpoint. The adapter deinterleaves them into the Worker's
  `[all_q, all_gate]` column layout.
- All norm vectors and scalar-per-head vectors retain their checkpoint order.
  Qwen3.6 ordinary RMSNorm parameters (decoder input/post norms, full-attention
  q/k norms, and the model-wide final norm) are zero-centered in the checkpoint:
  Transformers applies `1 + weight`. The adapter materializes that effective
  scale and rounds it to BF16 storage before binding. The GDN gated RMSNorm is
  not zero-centered and remains unchanged.

The adapter binds the resulting BF16 tensors once to one TAPID session, installs
the folded 64-layer production pipeline, and replays the ten saved embedding
matrices sequentially with F32 activation storage.

The real Transformers implementation applies the full-attention output gate as
`attention * sigmoid(gate)`. The earlier synthetic contract used SiLU. The FA
WorkerOP and its tiny goldens are updated to the real-model sigmoid semantics;
this is the only WorkerOP arithmetic change discovered by the experiment.

## Strict final-norm boundary

The existing #116 cadence ends after layer 63's MLP residual and does not
include the model-wide final RMSNorm. A test-only SOP therefore registers the
existing RMSNorm WorkerOP at `qwen27b::node::FinalNorm`; no WorkerOP or TAPID core
runtime behavior changes.

The current DenseWeight ABI has no model-global or `FinalNormScale` role. To
avoid an ABI expansion for a one-off correctness experiment, the adapter binds
the final norm vector to `(layer=63, role=GdnNormScale)`. Layer 63 is a
full-attention layer, so that slot is otherwise unused. The test-only final-norm
SOP requests exactly this role. Source tests and the JSON report must name this
alias explicitly so it cannot be mistaken for a production loader contract.

## Pipeline

The production program is:

```text
15 x Repeat[
  GDN(F32), MLP(F32),
  GDN(F32), MLP(F32),
  GDN(F32), MLP(F32),
  FullAttention(F32), MLP(F32)
]
+ flat layers 60..63
+ FinalRMSNorm(F32)
```

Every decoder step carries the real layer index. All 752 decoder DenseWeights
use checkpoint BF16 storage; the final norm alias is the 753rd binding.

## Artifact layout

Generated data stays under an ignored experiment directory on `gpu_node` and
is not committed:

```text
golden/real/issue121-prefill/
  prompts.json
  reference/
    manifest.json
    prompt-00.safetensors ... prompt-09.safetensors
  tapid/
    manifest.json
    prompt-00.safetensors ... prompt-09.safetensors
  comparison.json
```

Each tensor artifact records a schema version. Manifests contain SHA-256 for
the checkpoint index and prompt list, so stale or mixed runs fail closed.

## Metrics

For every prompt, compare TAPID final-norm output to the Transformers
final-norm output in host FP64 accumulation and report:

- maximum and mean absolute error;
- RMSE;
- global relative maximum error, `max(abs(error)) / max(abs(reference))`;
- relative RMS error, `rms(error) / rms(reference)`;
- cosine similarity;
- worst token and hidden-column index.

The comparison report also gives the mean, median, and maximum across the ten
prompts. It does not assign a passing tolerance before observing the real-model
distribution. Exact shapes, finite values, matching prompt hashes, and matching
checkpoint provenance are mandatory validity checks.

If any strict output has `rel_rms > 1e-3`, `rel_max > 1e-2`, or a non-finite
value, the tool treats that condition only as a diagnostic trigger—not as a
predeclared pass/fail threshold. It reruns the first affected prompt without the
final-norm step and compares that TAPID result with the saved last-layer
residual. This distinguishes decoder drift from a final-norm adapter defect
without doubling the default workload.

## GPU-node execution policy

- Checkpoint download and source/build preparation are CPU-only and do not hold
  a GPU reservation.
- Every CUDA-launching command runs through `gpu run`; no bare CUDA process or
  borrowed manual reservation is permitted.
- The Transformers reference receives a multi-GPU reservation sized for the
  roughly 129 GiB FP32 model plus runtime headroom.
- TAPID receives one L20X reservation; its approximately 64.6 GiB BF16
  checkpoint fits the configured 96 GiB weight pool and the node's 143771 MiB
  physical memory.
- Commands include bounded wait and execution timeouts plus an issue-specific
  note. The scheduler owns `CUDA_VISIBLE_DEVICES` and release.
- The dirty shared checkout at `$HOME/software/gpu_daemon` is never modified.
  Source is synced to a separate issue-specific remote directory without a
  deletion flag.

## Verification

Before the real run, CPU tests cover:

- exact tensor-name generation for all layer types;
- required-shard discovery and missing-tensor failures;
- GDN concatenation order and every transpose/reshape rule;
- prompt/reference artifact schema and provenance rejection;
- metric calculations and worst-index reporting;
- production pipeline cadence plus terminal final-norm node;
- source-level proof that the final-norm SOP is F32 and reuses the existing
  RMSNorm WorkerOP.

Remote verification proceeds in increasing cost order:

1. clean build of `tapid-pyshim` for `sm_89`;
2. registry listing confirms the production F32 Qwen SOPs and final norm;
3. one-prompt Transformers capture;
4. one-prompt TAPID replay and artifact validation;
5. the remaining nine prompts;
6. independent comparison from saved artifacts;
7. optional first-failure pre-final-norm replay only when needed.

## Non-goals

- No WorkerOP arithmetic changes beyond aligning the FA output gate with the
  pinned Transformers implementation's sigmoid semantics.
- No BF16 activation experiment.
- No Tensor Parallel implementation or multi-device TAPID sharding.
- No embedding or LM-head WorkerOP integration.
- No decode, KV cache, token sampling, throughput benchmark, or serving API.
- No production checkpoint-loader contract is inferred from the test-only final
  norm alias.
