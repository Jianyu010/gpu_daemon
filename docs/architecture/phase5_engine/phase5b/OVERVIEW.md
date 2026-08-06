# Phase 5b - TAPID-native Prefill Inference Engine

Phase 5b turns the Phase 5a TAPID substrate into a running prefill inference
engine. The first target is
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B); the later
larger target is Qwen3.5-122B. Phase 5b is not another substrate-polishing
phase: each remaining core seam is exercised by a real inference client.

## 1. Goal

Build a full, accurate, TAPID-native prefill path:

- accept pre-tokenized token ids at `feed` time; Phase 5b does not own a C++
  tokenizer;
- load Hugging Face model artifacts and place weights into TAPID `WeightPool`
  and `TensorDesc` metadata;
- derive a TAPID `PipelineProgram` through `TapidRuntime::load_model`, not raw
  `set_program`;
- own the full text-prefill endpoint sequence: embedding lookup, per-layer
  body, final norm, and `lm_head`;
- run Qwen text-prefill layers through registered SOPs, WorkerOPs, layer-shape
  templates, and coordination protocols;
- support two deployment profiles from the same compiled vocabulary:
  DP-attn+EP-FFN and AFD;
- launch one immutable active device pool whose cardinality may be smaller than
  the binary's compile-time `MAX_DEVICES` capacity;
- switch between those profiles by model reload or placement reload, without
  recompiling and without restarting the TAPID service;
- compare each step against a Hugging Face or CPU reference with explicit
  tolerances and per-layer dumps.

Qwen3.6-35B-A3B is not a plain full-attention-only decoder. Its Hugging Face
model card/config describe a multimodal model with a text path containing 40
layers, hidden size 2048, 256 experts, 8 routed experts plus 1 shared expert,
and a repeating text layer pattern of linear-attention layers plus periodic
full-attention layers. Phase 5b starts text-only and prefill-only. Vision
encoder execution, decode KV-cache, and MTP are explicit follow-ons.

### 1.1 Inspected checkpoint and host baseline (2026-07-10)

The planning baseline below comes from the actual local checkpoint, not a
parameter-count estimate:

- host: `L20X-4`, four NVIDIA L20X GPUs, compute capability 8.9;
- HBM: 143,771 MiB = 140.401 GiB per GPU;
- topology: every GPU pair is `NV18`; `nvidia-smi topo -p2p` reports read,
  write, and atomics supported for every pair;
- checkpoint snapshot:
  `/home/models/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/995ad96eacd98c81ed38be0c5b274b04031597b0`;
- 26 safetensors shards, 1,045 stored tensors, all BF16;
- exact checkpoint payload: 71,903,645,408 bytes = 66.965 GiB.

The originally suggested `/home/model/hub` path is not present in the current
job; the mounted cache is `/home/models/hub`.

### 1.2 Text model shape

| Property | Actual value |
| --- | --- |
| Text layers | 40 |
| Layer pattern | 10 repetitions of 3 Gated-DeltaNet layers + 1 full-attention layer; 30 linear + 10 full |
| Hidden width | 2,048 |
| Vocabulary / LM output width | 248,320 |
| Maximum native context | 262,144 tokens |
| Full attention | 16 Q heads, 2 KV heads, head dim 256; gated Q projection; Q/K RMSNorm + partial RoPE |
| Linear attention | 16 QK heads × 128, 32 V heads × 128, convolution width 4, Gated DeltaNet |
| MoE | 256 routed experts per layer, top 8 selected, plus 1 shared expert |
| Routed/shared intermediate width | 512 |
| Endpoint tying | `tie_word_embeddings=false`; embedding and `lm_head` are separate |
| Initial weight/activation target | BF16 weights; activation dtype still requires a TAPID ABI decision |

The inspected Transformers implementation computes router logits over 256
experts, performs fp32 softmax, selects top 8, and renormalizes the selected
probabilities to sum to one. This checkpoint has no
`e_score_correction_bias` or `routed_scaling_factor` field. Correctness tests
must pin the exact reference implementation version rather than inherit router
rules from another Qwen/DeepSeek variant.

### 1.3 Exact text-prefill weight inventory

Phase 5b text-prefill needs 693 stored tensors covering **27 distinct tensor
roles/patterns**. Vision and MTP remain excluded and must fail explicitly if
requested.

Global endpoints:

| Role | Shape | Count | Size each |
| --- | ---: | ---: | ---: |
| `EmbedTokens` | `[248320, 2048]` | 1 | 970 MiB |
| `LmHead` | `[248320, 2048]` | 1 | 970 MiB |
| `FinalNorm` | `[2048]` | 1 | 4 KiB |

Common weights in every layer:

| Role | Shape | Count | Size each |
| --- | ---: | ---: | ---: |
| `InputLayerNorm` | `[2048]` | 40 | 4 KiB |
| `PostAttentionLayerNorm` | `[2048]` | 40 | 4 KiB |
| `RouterGate` | `[256, 2048]` | 40 | 1 MiB |
| `StackedExpertGateUp` | `[256, 1024, 2048]` | 40 | 1 GiB |
| `StackedExpertDown` | `[256, 2048, 512]` | 40 | 512 MiB |
| `SharedExpertGate` | `[512, 2048]` | 40 | 2 MiB |
| `SharedExpertUp` | `[512, 2048]` | 40 | 2 MiB |
| `SharedExpertDown` | `[2048, 512]` | 40 | 2 MiB |
| `SharedExpertGateScore` | `[1, 2048]` | 40 | 4 KiB |

Each routed expert therefore costs exactly 6 MiB/layer: 4 MiB gate+up plus
2 MiB down. All 256 experts cost 1.5 GiB/layer and 60.000 GiB across 40
layers.

Linear-attention-only weights (30 layers):

| Role | Shape | Count | Size each |
| --- | ---: | ---: | ---: |
| `LinearAlog` | `[32]` | 30 | 64 B |
| `LinearConv1d` | `[8192, 1, 4]` | 30 | 64 KiB |
| `LinearDtBias` | `[32]` | 30 | 64 B |
| `LinearInProjA` | `[32, 2048]` | 30 | 128 KiB |
| `LinearInProjB` | `[32, 2048]` | 30 | 128 KiB |
| `LinearInProjQkv` | `[8192, 2048]` | 30 | 32 MiB |
| `LinearInProjZ` | `[4096, 2048]` | 30 | 16 MiB |
| `LinearNorm` | `[128]` | 30 | 256 B |
| `LinearOutProj` | `[2048, 4096]` | 30 | 16 MiB |

Full-attention-only weights (10 layers):

| Role | Shape | Count | Size each |
| --- | ---: | ---: | ---: |
| `AttentionQProj` | `[8192, 2048]` | 10 | 32 MiB |
| `AttentionKProj` | `[512, 2048]` | 10 | 2 MiB |
| `AttentionVProj` | `[512, 2048]` | 10 | 2 MiB |
| `AttentionOProj` | `[2048, 4096]` | 10 | 16 MiB |
| `AttentionQNorm` | `[256]` | 10 | 512 B |
| `AttentionKNorm` | `[256]` | 10 | 512 B |

Size summary:

| Scope | Stored tensors | Bytes | GiB |
| --- | ---: | ---: | ---: |
| Text prefill (Phase 5b) | 693 | 69,321,221,376 | 64.560 |
| Routed expert weights within text | 80 stacked tensors | 64,424,509,440 | 60.000 |
| Non-routed text weights | 613 | 4,896,711,936 | 4.560 |
| Vision encoder (excluded) | 333 | 893,142,496 | 0.832 |
| MTP (excluded) | 19 | 1,689,281,536 | 1.573 |
| Whole checkpoint | 1,045 | 71,903,645,408 | 66.965 |

The loader sees 693 physical text tensors. Step 1 freezes a two-tier catalog:
693 physical storage descriptors plus 31,333 logical weight views. Each routed
expert contributes separate gate, up, and down views, but gate/up share the
same physical stacked storage. The logical count is 784 per linear layer, 781
per full-attention layer, plus 3 endpoints. This supplies explicit
`WeightRef{layer, role, expert_id, shard}` metadata without duplicating the
60 GiB routed-expert payload.

### 1.4 Model-implied SOP and WorkerOP scale

SOPs represent issuing/fetch/fan-out topology; WorkerOPs represent reusable
computation bodies. There is no per-layer or per-expert registration. Layer and
expert identity arrive through `Step.layer_idx`, `WeightRef`, and routing
metadata.

Planning SOP vocabulary for the simple correctness path:

| SOP kind | Per-layer use | Principal WorkerOP bodies |
| --- | --- | --- |
| `EmbedInput` | model entry | embedding lookup / row materialization |
| `LinearMixerResidual` | one of 30 layers | RMSNorm, dense projections, causal depthwise-conv+SiLU, Gated-DeltaNet prefill, RMSNorm-gated output, residual add |
| `FullMixerResidual` | one of 10 layers | RMSNorm, Q/K/V projections, QK-norm+RoPE, causal attention, sigmoid output gate, O projection, residual add |
| `MoeRouteDispatch` | every layer | post-attention RMSNorm, router projection, fp32 softmax+top-8+renorm, destination stamping/emit |
| `RoutedExpertFfnReturn` | every layer / active expert windows | expert regroup, stacked gate+up SwiGLU, down projection, route-weight scale, contribution return |
| `SharedExpert` | every layer | gate/up/down SwiGLU plus sigmoid scalar gate |
| `RecombineResidual` | every layer | weighted contribution combine, shared add, residual add, row-order restoration |
| `FinalNormHead` | model exit | final RMSNorm, 248,320-wide logits projection, gather view |

This is 8 distinct simple-path SOP kinds and 5 SOP instances per layer, plus
entry/exit: approximately 202 flat program positions. Token-ready and
sequence-ready regroup add about 2 more SOP kinds and 40-80 positions,
yielding a planning envelope of 242-282 positions. That fits
`MAX_PROGRAM_STEPS=512`, but the current 3-section × 7-step folded payload
cannot encode the heterogeneous 40-layer pattern and still needs the generic
Step 2 loader extension.

Expected reusable WorkerOP vocabulary is about 15 body kinds:

1. embedding lookup;
2. RMSNorm;
3. descriptor-driven dense/BF16 GEMM (including router and head tilings);
4. causal depthwise-conv + SiLU;
5. Gated-DeltaNet prefill scan;
6. RMSNorm-gated linear-attention output;
7. QK RMSNorm + RoPE;
8. causal full-attention prefill;
9. sigmoid gate multiply;
10. fp32 router softmax + top-k + renormalization;
11. sidecar-preserving expert/sequence regroup;
12. expert gate+up SwiGLU;
13. expert down + route-weight scale + emit;
14. weighted recombine + residual;
15. ready-row/sequence pack and emit.

Fusion may merge bodies, but it must not change the logical dump points or
resource declarations. `MAX_PIPELINE_STAGES=16`, `MAX_BLOCK_CLASS=64`, and the
WorkerOP id space are large enough for this vocabulary if the client id range
is frozen.

### 1.5 Weight-placement feasibility on L20X-4

A placement planner must reserve buffers, kernel workspace, CUDA/runtime
overhead, and a safety margin before assigning weight bytes:

```text
weight_budget(device) = discovered_HBM
                      - persistent_DataBlock_pools
                      - boundary_reception_rings
                      - WorkerOP_workspace_peak
                      - runtime_and_CUDA_reserve
                      - operator_safety_margin
```

Weights fit when every assigned tensor range is within this remainder. For a
set of whole layers, use the exact per-layer bytes: 1.570 GiB for a linear
layer and 1.558 GiB for a full-attention layer, plus any endpoints assigned to
that device.

Observed weight-only examples, before buffers/workspace:

| Placement assumption | Per-device weight bytes |
| --- | ---: |
| All Phase 5b text weights on one GPU | 64.560 GiB |
| Whole checkpoint on one GPU | 66.965 GiB |
| DP attention/common weights replicated + routed experts sharded over 2 GPUs | 34.560 GiB/GPU |
| Same over 3 GPUs | 24.560 GiB/GPU |
| Same over 4 GPUs | 19.560 GiB/GPU |
| AFD, 1 attention/control GPU + 3 FFN GPUs, unique ownership | about 4.326 GiB on attention GPU; 20.078 GiB per FFN GPU |

Therefore **L20X-4 does not require sharding for capacity**: one 140.401 GiB
GPU can hold the entire 66.965 GiB checkpoint. DP/EP or AFD on this host is a
throughput, overlap, and traffic decision, not a weight-fit necessity.
Deployment policy must not infer “use all four GPUs” merely because they exist.

### 1.6 TAPID buffer and suffix-max implications

Current Phase 5a buffers are deliberately synthetic-shaped:

- one matrix `DataBlock` is `8192 × 8192 × float` = 256 MiB;
- 15 input + 15 output blocks plus `3 + 4D` work/reception blocks consume
  9.25/10.25/11.25/12.25 GiB for active device counts 1/2/3/4;
- a Qwen hidden block with 8,192 rows is only 32 MiB in BF16 (`8192 × 2048`)
  or 64 MiB in fp32;
- the current `float* matrix`, `TOKEN_COL_CAP=8192`, and uniform block bytes do
  not express Qwen BF16 hidden, expert-intermediate, QKV, router, or logits
  shapes.

For an 8,192-row window, important materialized activation bounds are:

| Carrier/workspace | Logical shape | BF16/fp32 size |
| --- | ---: | ---: |
| hidden/residual block | `[8192, 2048]` | 32 MiB BF16 |
| linear mixed QKV | `[8192, 8192]` | 128 MiB BF16 |
| linear `z` / full Q or gate half | `[8192, 4096]` | 64 MiB BF16 |
| full-attention K or V | `[8192, 512]` | 8 MiB BF16 each |
| router logits | `[8192, 256]` | 8 MiB fp32 |
| routed hidden rows, top-8 total | `[8192 × 8, 2048]` | 256 MiB BF16 |
| routed expert intermediate | `[8192 × 8, 512]` | 64 MiB BF16 |
| routed contribution rows, top-8 total | `[8192 × 8, 2048]` | 256 MiB BF16 |

These are upper bounds only if fully materialized. Fusion/chunking may keep
QKV, expert intermediates, and router temporaries in WorkerOP-owned workspace;
that choice directly changes the SOP scratch declaration.

The current scalar demand is:

```text
demand = fetch_sources + sink_or_fanout_targets + n_pingpong + n_pinned
reserve_peak[pc] = max demand reachable from pc
```

Literal Qwen demands expose a mismatch:

| SOP shape | Current scalar demand on 4 devices |
| --- | ---: |
| single-sink body, no scratch | 2 |
| mixer with two ping-pong scratch blocks | 4 |
| `BulkByDevice` dispatch | at least 1 source + 4 destinations = 5; residual/scratch raises it |
| routed expert body with one scratch | at least 3 before return fan-out |
| shared expert body with one scratch | 3 |
| top-8 + shared recombine if represented as 9 gathered blocks | 9 sources + 1 sink = 10 |

That would make much of the repeated-layer suffix array equal to at least 10,
while current `N_WORK_SLABS=3` and `M_MAX=4`. The model cannot honestly be
declared loadable under that interpretation.

The intended architecture already says local work, reception rings, and
combine carve-outs are separate ledgers. Before fixing an exact suffix array,
the resource compiler must therefore decide:

- which intermediates are ordinary `DataBlock`s versus WorkerOP workspace;
- whether a residual reuses the source block or consumes a distinct pinned
  block;
- which dispatch/return blocks belong to receiver-ring budgets rather than the
  local `ReservedSet`;
- whether combine consumes arrivals incrementally into a retained accumulator
  instead of holding nine source blocks simultaneously;
- the typed block classes `(dtype, row_cap, col_cap, sidecars)` for hidden,
  expert, router, and output carriers.

A plausible target is local `reserve_peak <= 4`, with dispatch rings and a
retained combine accumulator budgeted separately, but this is a **design
hypothesis**, not a frozen result. The current `SopWorkDemand` scalar cannot be
used as the final deployment memory calculator.

### 1.7 Hard capability audit before deployment design

| Current TAPID cap/contract | Qwen requirement | Verdict |
| --- | --- | --- |
| `MAX_LAYERS=64` | 40 text layers | fits |
| `MAX_EXPERTS_PER_LAYER=256` | 256 | fits |
| `MAX_EXPERT_ID=MAX_DEVICES×64` with `MAX_DEVICES=4` | expert ids 0-255 | fits capacity; runtime ownership still comes from placement |
| `N_LOCAL_EXPERT_PER_DEVICE=64` | 64/device for even 4-way EP | fits synthetic 4-way tests; production must not infer placement from it |
| `WEIGHT_POOL_CAP_BYTES=96 GiB` ABI cap | 19.560 GiB/GPU for 4-way DP/EP; 64.560 GiB single-GPU | weight bytes fit; startup allocation and reserve-aware validation still missing |
| current loader `QwenTensorKind` | 20 of 27 text roles; misses 7 linear-attention roles | blocking |
| `DataBlock.matrix` is `float*`, uniform 8192-wide allocation | BF16 and multiple logical widths | blocking/over-allocation |
| `N_WORK_SLABS=3`, `M_MAX=4` | literal scalar demand up to 10 | blocking until ledgers/decomposition freeze |
| `MAX_PROGRAM_STEPS=512` | planning envelope 202-282 | fits |
| 3 sections × 7 steps | actual heterogeneous 40-layer pattern | blocking loader encoding |
| `MAX_PIPELINE_STAGES=16` | estimated largest SOP body under 10-12 stages | likely fits; verify after fusion plan |

Before deployment intent can become an algorithm, freeze these missing inputs:

1. maximum rows per admission window, sequence packing, and target concurrent
   windows;
2. activation dtype/layout and typed `DataBlock` classes;
3. WorkerOP fusion/chunking plus byte-level workspace declarations;
4. exact SOP boundaries, residual lifetime, and resource-ledger ownership;
5. physical-storage and logical-view catalog caps/layout, including the frozen
   693-storage / 31,333-view Qwen baseline;
6. per-device runtime/CUDA reserve and safety-margin policy;
7. measured communication bandwidth/latency and intended throughput/SLO—not
   merely P2P availability;
8. representative router-skew traces for capacity and hot-expert planning;
9. endpoint ownership (`embed_tokens`, final norm, `lm_head`) and whether DP
   replicas are required;
10. the pinned reference package/model revision and explicit rejection of
    vision, decode cache, and MTP in the initial engine.

`gather` must expose enough data for both serving and verification. The minimum
contract is all-position hidden states and logits for correctness tests, plus a
last-token logits view for serving-oriented smoke tests. The exact buffer shape
is part of the Step 1/2 ABI freeze.

## 2. Non-Negotiable Rules

- TAPID core is consumed through public SDK/API surfaces. Inference code must
  not include private scheduler, scoreboard, queue, pool, or daemon headers.
- Core fixes are formal. If a TAPID-core bug blocks inference, create a GitHub
  issue, implement the core fix on a separate branch, land it by PR, then resume
  the Phase 5b client.
- Model-format adaptation must be branched. `ModelFormat::HuggingFaceQwen36`
  or equivalent is acceptable; hardcoding a single checkpoint into a generic
  API is not. Unknown formats and unsupported Qwen features must return an
  explicit unsupported error.
- Unsupported must be loud. No silent fallback from loaded real weights to test
  weights, no silent fallback from AFD to DP/EP, no silent skip of a missing
  tensor, and no silently ignored layer type.
- `DESIGN` is the architectural guideline, `IMPLEMENT` maps it to current code
  and coding strategy, and `PROGRESS` is the step-local status truth.

## 3. Current 5a Surface To Build On

The 5a code already exposes the right boundary for Phase 5b:

- `include/tapid/runtime_api.cuh` exposes `TapidRuntime::load_model`,
  coordination control, `update_config`, `dump_config`, `feed`, and `gather`.
- `include/tapid/sop.cuh`, `worker_op.cuh`, `coordination.cuh`, and
  `layer_shape.cuh` expose registration surfaces.
- `include/buffer_types.cuh` contains the generic pipeline, SOP, WorkerOP,
  sidecar, weight, and placement vocabulary.
- `include/data_substrate.cuh` contains `SubstrateMoveRow`,
  `SubstrateContribReset`, `SubstrateContribArrive`, `SubstrateContribReady`,
  slot-epoch recycle guards, and peer row/sidecar resolvers.
- `src/device_agent.cu` allocates terminal/work sidecar arenas, including
  `DestRoute`, `TokenId`, `ContribCount`, and work-pool `valid` arrays.
- `src/tapid/tapid_runtime.cu` currently derives and installs programs from
  layer-shape templates, but `checkpoint` and `tensor_map` are still unused.

These facts mean Phase 5b should not invent a parallel runtime. It should make
the existing facade real for Qwen and owns the unfinished weight/tensor-map
surface.

## 4. Step 0 Preflight Contracts

### 4.1 Launch-time device pool

Before deployment policy is defined, TAPID separates compile-time device
capacity from realized topology. `MAX_DEVICES` sizes fixed ABI arrays and
requires a rebuild when changed. `tapid start` accepts 1..`MAX_DEVICES`
physical GPU ids; their count becomes the immutable service-lifetime
`active_device_count`, mapped to logical ids `[0, active_device_count)`.

Fixed tables keep `MAX_DEVICES` entries, but only the active prefix is valid;
the tail is zero/null and excluded from routing, fan-out, peer setup, budgets,
and introspection. Resource-heavy peer-dependent allocations use active demand
rather than paying for unused capacity. Core issue #63 owns the migration.

Deployment policy and model reload operate only within this launch-fixed pool.
They cannot select additional devices or activate an unused capacity slot.

### 4.2 Reference harness

Before Step 1 claims model correctness, add a small reference harness owned by
Phase 5b tooling. It captures golden vectors from a Hugging Face/PyTorch run
with forward hooks and freezes the dump-name schema used by every later step.

Required dump names:

- `embed_out`
- `layer.N.pre_norm_out`
- `layer.N.mixer_out`
- `layer.N.router_logits`
- `layer.N.router_topk_ids`
- `layer.N.router_topk_weights`
- `layer.N.expert_out`
- `layer.N.recombine_out`
- `layer.N.residual_out`
- `final_norm_out`
- `head_logits`

The reference accumulation path should keep fp32 intermediates where the
framework does, while TAPID may run bf16 kernels. Each step must state both
per-layer tolerance and cumulative N-layer tolerance so a sequence of passing
local comparisons cannot drift silently by Step 9.

## 5. Endpoint Ownership

Embedding and head are Phase 5b work, not optional test wrappers:

- Step 1 loads and validates `embed_tokens`, final norm, and `lm_head` weights.
  It must validate `tie_word_embeddings`; if the config is untied, `lm_head` is
  a separate required tensor.
- Step 2 places embedding as the program input endpoint and final norm/head as
  terminal output endpoints under `load_model`.
- Step 3 starts after embedding, at the first per-layer normalization and token
  mixer.
- Step 9 proves all-position logits and last-token logits after the head.

## 6. Step Map

| Step | Primary milestone | Purpose | Exit gate |
| --- | --- | --- | --- |
| 0 | 2026-08-10 Inference ABI freeze | Preflight contracts: device pool plus reference harness | One binary launches with `active_device_count <= MAX_DEVICES` under #63, and Hugging Face/PyTorch hooks emit stable named tensors for embedding, layer internals, final norm, and head. |
| 1 | 2026-08-10 Inference ABI freeze | Weight loading and placement | Qwen Hugging Face tensors load into TAPID descriptors; DP/EP and AFD placement manifests validate or fail explicitly. |
| 2 | 2026-08-10 Inference ABI freeze | Pipeline loading | Qwen text-prefill layer-shape program loads via `load_model`; layer-type pattern is represented without recompilation. |
| 3 | 2026-08-31 Qwen3.6 MoE layer GPU correctness | Token mixer + dispatch, simple path | Norm + token mixer + router/dispatch produce conserved rows and stamped destinations. |
| 4 | 2026-08-31 Qwen3.6 MoE layer GPU correctness | Expert regroup + FFN + contribution dispatch, simple path | Sparse reception rows regroup into dense expert slabs, run FFN, and emit contribution carriers. |
| 5 | 2026-08-31 Qwen3.6 MoE layer GPU correctness | Recombine + next-mixer regroup, simple path | Top-k/shared/residual contributions combine and advance to the next mixer with conserved batch rows. |
| 6 | 2026-09-15 GPU N-layer loop | Coordination OPs | Hot-expert help is expressed through TAPID coordination SDK and can be enabled/disabled at runtime. |
| 7 | 2026-09-15 GPU N-layer loop | Token-level re-batching | Pre-FFN token-ready regrouping replaces static conserved-batch assumptions where needed. |
| 8 | 2026-09-15 GPU N-layer loop | Sequence-level re-batching | Pre-attention sequence-ready fire uses `TokenId.seq_rows` and `ContribCount` to avoid firing partial sequences. |
| 9 | 2026-09-15 GPU N-layer loop | Runtime-switch E2E | DP/EP and AFD reloads both produce correct output under one running TAPID service. |

## 7. Deployment Profiles

The launch command, not the model manifest, selects the physical device pool.
Within that immutable pool, deployment uses policy plus explicit overrides.
The exact policy schema is frozen through the design discussion before Step 1
implements its planner.

**DP-attn + EP-FFN** keeps the token mixer data-parallel and shards MoE experts
by expert owner. Route dispatch writes per-device reception blocks; receiver
local regroup packs expert slabs before FFN.

**AFD** places attention/token-mixer devices and FFN devices separately. The
same WorkerOP and SOP vocabulary must run; placement changes weights,
boundary destinations, and reserve/buffer budgets through `load_model`.

The runtime switch is a controlled model reload boundary. Old work drains, the
new manifest and placement install, `dump_config` reflects the new program, and
new `feed` calls use the new deployment.

Pipeline arrangement remains runtime data: an ordered/repeated composition of
registered OPs plus dimensions, row-availability semantics, and live constants.
The compiler owns executable OP registrations and capacity limits, not the
pipeline arrangement. Load-time validation binds pipeline data and resolved
deployment into the installed flat program.

## 8. Verification Principles

- Every step has a local GPU test or source-contract gate before it claims
  status.
- Early correctness uses small slices and real Qwen tensor names. Full-model
  size comes later than format and semantic correctness.
- Reference comparisons are layered: single tensor load, single WorkerOP,
  one SOP, one layer, N-layer loop, then runtime-switch E2E.
- Per-layer dumps are first-class artifacts for Step 9: norm output, token
  mixer output, router logits/top-k, expert output, recombine output, residual,
  and head logits.

## 9. Risk Notes

- Step 1 is shallow but capacity-sensitive. A 35B-class bf16 checkpoint is
  about 70 GB before runtime buffers, so placement capacity validation is a
  hard Step 1 exit gate even when early tests use tiny tensor fixtures.
- Step 3 linear attention is the deepest kernel in the simple path. A
  materialized or chunked reference implementation is acceptable before a fused
  Gated-DeltaNet WorkerOP.
- Steps 7 and 8 are architectural, not polish. They exercise ReadyEmit,
  `ContribCount`, sidecar preservation, and combine-window behavior under real
  skewed MoE traffic. If that reopens a TAPID-core issue, use the formal
  issue/branch/PR path before resuming the Phase 5b client.
- Step 6 hot-expert coordination is lower risk than Steps 7/8 because most of
  the ExpertShare substrate landed in 5a; it can move earlier if the re-batch
  path slips.

## 10. Source Snapshot

- Hugging Face model page checked 2026-07-09:
  <https://huggingface.co/Qwen/Qwen3.6-35B-A3B>
- Qwen3.6 config checked 2026-07-09:
  <https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json>
- Repository files include `model.safetensors.index.json` plus 26 sharded
  safetensors files; Phase 5b loader must use the index rather than assuming
  one monolithic tensor file.
- L20X-4 checkpoint headers and topology checked 2026-07-10 at snapshot
  `995ad96eacd98c81ed38be0c5b274b04031597b0`; byte totals above come from
  every safetensors header and match `metadata.total_size` exactly.
- Qwen execution semantics were cross-checked against the installed
  Transformers 5.9.0 `modeling_qwen3_5_moe.py`; Step 0 artifacts must record
  and pin the actual reference package version because the checkpoint's
  `transformers_version` field alone does not freeze implementation behavior.
