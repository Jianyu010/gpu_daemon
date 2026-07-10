# Phase 5b Step 1 IMPLEMENT - Weight Loading and Placement

Revised 2026-07-10 after the first Step 0/1 implementation slice exposed the
missing surface. This document now records the full gap analysis, the
frontend-versus-core split, and the coding order. The controlling scope
decision: Phase 5b builds a **minimal inference engine without a tokenizer**.
`load_model` must therefore do two jobs in one call: (a) load and place real
weights, and (b) derive and install the pipeline program — both driven by data
files, not by caller-authored C++ structures.

## 1. Current Code Facts (post first slice)

Landed (client-side adapter, commit-pending on `codex/phase5b-step0-1`):

- `include/tapid/model_format_hf_qwen.cuh` + `src/tapid/model_format_hf_qwen.cu`:
  `ModelFormat`, `ModelLoadStatus`/`ModelFormatError` typed errors,
  `QwenTextConfig` parsing (`model_type=qwen3_5_moe`, nested `text_config`,
  bf16, `layer_types[]` linear/full pattern), `QwenTensorKind` classification,
  `model.safetensors.index.json` parsing, safetensors header parsing, tensor
  coverage validation, untied `lm_head` enforcement, and
  `ValidatePlacementCapacity` over `PlacementProfile{DpAttentionEpFfn, Afd}`.
- `tests/phase5b_step1_model_format_test.cu` host gate over the above.

Still true (unchanged core):

- `src/tapid/tapid_runtime.cu::load_model` builds the program purely from
  `manifest.layer_shapes[]`; `checkpoint` and `tensor_map` are ignored. Errors
  are `fprintf(stderr)` + invalid `ModelHandle` — the adapter's typed errors
  never reach the caller through the runtime API.
- `include/buffer_types.cuh` defines `WeightRef{layer_idx, WeightRole,
  expert_id, shard_id}`, `TensorDesc`, `WeightPool{base, capacity, used}`,
  `ResourceSlot`, `ExpertLocationMap` — ABI only. Nothing allocates or fills a
  `WeightPool`; no per-device ownership table exists.
- `include/data_substrate.cuh::ResolveWeight(WeightRef)` returns a zeroed
  `TensorDesc`.
- `WeightRole` (11 values) cannot express `embed_tokens`, `lm_head`,
  shared-expert gate/up/down/gate-score, linear-attention auxiliaries, or
  q/k norms. The adapter's `QwenTensorKind` (20 values) can, but it is
  loader-local and has no bridge to `WeightRef`.
- `src/device_agent.cu` still fabricates synthetic expert matrices through the
  old test path.
- `dump_config` reports caps, vocabulary, runtime config, and coord snapshot —
  nothing about a loaded model.
- `HostScheduler::set_program` owns the quiesce boundary (drain admission,
  install on all devices, publish entry_pc, resume). Weight/descriptor install
  has no relationship to it yet.
- Issue #30: `TileCtx::emit_row` is sidecar-mark only; no payload row is ever
  written. Per-row recombine (Step 5) and dispatch reception fill (Step 3)
  are blocked on it.

## 2. Target Shape: `load_model` Driven by Data Files

```text
model deployment file (JSON)          HF checkpoint dir
  format, checkpoint path,              config.json
  pipeline sections, dims,              model.safetensors.index.json
  placement policy + overrides,          model-*.safetensors
  endpoint policy
        |                                    |
        v                                    v
  frontend: manifest-file parser  +  HF Qwen format adapter
        |
        |  ModelManifest (format tag + typed params)
        |  tensor-name map: HF name -> WeightRef
        |  placement plan: WeightRef -> owner device
        |  per-device copy lists + descriptor entries
        v
  core: TapidRuntime::load_model  (ONE quiesced install transaction)
        1. validate vocabulary: every referenced SOP / WorkerOP /
           layer-shape template is registered, else typed error
        2. allocate/assign WeightPool ranges (pre-assigned capacity,
           references created — no runtime re-allocation, the service
           does not restart)
        3. H2D copy per-device weight payloads
        4. upload WeightRef -> TensorDesc descriptor table
        5. derive + install program (existing layer-shape path)
        6. publish; dump_config reflects model state
```

The pipeline file and the checkpoint are both **inputs to the same call**.
Reload (Step 9 runtime switch) replays the same transaction under the same
quiesce boundary.

## 3. Pipeline / Model Deployment File Schema (frontend-owned)

One JSON document (`*.tapid_model.json`). Draft schema:

```jsonc
{
  "format": "hf_qwen36_moe",              // ModelFormat tag; unknown => UnsupportedModelFormat
  "checkpoint": "/path/to/hf/snapshot",   // dir containing config.json + index + shards
  "pipeline": {
    // Either a registered layer-shape template (preferred for Qwen)...
    "sections": [
      { "template": "qwen36_text_prefill_layer",
        "count": "from_config",           // or an integer; from_config => num_hidden_layers
        "params": { "hidden": "from_config", "moe_topk": "from_config" } },
      // ...or an explicit SOP sequence (generic escape hatch):
      { "steps": ["norm_sop", "mixer_sop", "dispatch_sop"],
        "repeat": 4,
        "dims": { "rows": 128, "hidden": 2048 } }
    ],
    "layer_pattern": "from_config"        // layer_types[] drives linear/full mixer choice
  },
  "placement": {
    "profile": "dp_attn_ep_ffn",          // or "afd"
    // Policy and optional overrides are resolved only over the immutable
    // launch-time DevicePool. Exact fields are frozen in the deployment-intent
    // design discussion; this document does not pre-empt that schema.
    "policy": "automatic",
    "overrides": []
  },
  "endpoints": {
    "input": "token_ids_to_embedding",    // or "post_embedding_rows" (test mode)
    "output": "final_norm_head_logits"
  }
}
```

Rules:

- Every `template` name must resolve against `g_layer_shapes[]`; every `steps`
  entry must resolve against the registered SOP/WorkerOP vocabulary
  (the same registry `dump_config` lists). Unknown name => typed
  `UnknownSop` / `UnknownTemplate` error naming the offending string. The
  frontend only reads the doc and reports; it never invents fallbacks.
- `from_config` values are resolved from the parsed `QwenTextConfig`, so the
  file cannot contradict the checkpoint (a literal that disagrees with
  config.json is a `ShapeMismatch`-class error, reported with both values).
- `layer_pattern` must be emitted from the actual `layer_types[]` array
  (DESIGN_step2 rule: no assumed periodicity).
- The manifest never supplies allowed devices or HBM capacities. Those are
  launch/discovery facts from the Step 0 `DevicePool`; placement may only
  express policy and explicit role/owner overrides within its active prefix.
- The parser is frontend code (`src/tapid/model_manifest_file.cu` or an
  extension of `model_format_hf_qwen.cu`) reusing the existing minimal JSON
  helpers. No third-party JSON dependency.

Ownership note: the schema and parser are Step 1 deliverables because
`load_model` needs them for weights+placement; the **template that converts
sections into flat TAPID steps** stays Step 2 (`REGISTER_LAYER_SHAPE` for the
Qwen text-prefill body). Step 1 may land the explicit-`steps` escape hatch
first to unblock testing with existing dummy SOPs.

## 4. Gap Analysis and Split: Frontend vs TAPID Core

Frontend = Phase 5b client code under `src/tapid/model_*`/`python/tapid/phase5b`
using only public SDK surfaces. Core = TAPID substrate/runtime edits, which per
the entry rules go issue -> branch -> PR before the client step consumes them.

### 4.1 Frontend work items

| ID | Item | Detail |
| --- | --- | --- |
| F1 | Model deployment file schema + parser | §3. Produces `ModelManifest` + typed params; typed errors for malformed doc, unknown format, unknown SOP/template names, config contradictions. |
| F2 | Complete tensor-name map | Bridge `QwenTensorKind -> WeightRef` once the role-key decision (§5) lands. Covers dense, stacked expert gate/up + down, shared expert, norms, `embed_tokens`, `lm_head`, linear-attn auxiliaries. Missing/extra tensors reported as a typed list. |
| F3 | Shape validation | Config-derived expected shapes vs safetensors header shapes, per tensor kind (currently unchecked). |
| F4 | Placement plan builder | DP-attn+EP-FFN and AFD as **data**: resolve policy + overrides against the Step 0 launch `DevicePool`; emit per-device ownership table `WeightRef -> device`, expert-owner assignment, replicated dense set, endpoint tensor owner, and per-device byte totals checked against discovered/allocated capacity. Full-checkpoint capacity (35B) is part of the gate, not just fixtures. |
| F5 | Host weight staging | Read shard files, slice per-device copy lists (tensor bytes + target `WeightRef`), hand to core install API (B2). Streaming/chunked reads; never materialize the whole checkpoint in host RAM at once. |
| F6 | Structured error surfacing | Frontend loader wrapper returns `ModelLoadReport` (status + detail list) to callers/tests; stderr text becomes secondary. Needs B5 for the runtime-API leg. |
| F7 | Synthetic-weight quarantine | Keep `device_agent.cu` synthetic experts behind a test-only flag surfaced in `dump_config` as `weights: synthetic`. |
| F8 | Endpoint policy plumbing | Parse `endpoints` block; `token_ids_to_embedding` requires the token-ID feed decision (§6). |

### 4.2 Core work items (each needs its own issue + PR)

| ID | Item | Detail |
| --- | --- | --- |
| B1 | `load_model` consumes checkpoint/tensor_map | Extend `ModelManifest` with a `ModelFormat format` tag and typed params pointer (builder-validated); `tapid_runtime.cu` calls the adapter outputs instead of ignoring them. Keep the existing pure-program path working for 5a tests (format = `Unsupported`/none => program-only load). |
| B2 | WeightPool realization | Per-device `WeightPool` allocated once at startup (capacity from deployment file / RuntimeConfig); `load_model` **assigns** offsets (bump within pre-allocated capacity — the service never restarts, so base allocations are fixed and reload reuses/rewrites ranges); H2D copy path for per-device lists; host-side ownership/metadata mirror for `dump_config`. |
| B3 | Descriptor table + real `ResolveWeight` | Device-readable `WeightRef -> TensorDesc` table + host mirror + upload lifecycle with `desc_epoch` bump. Indexing: dense `[layer][role][shard]`, expert `[layer][expert][role]`; endpoints per §5. Replace the zero-desc stub in `data_substrate.cuh` behind the same signature. |
| B4 | Role-key ABI decision | §5. Touches `buffer_types.cuh` — core change. |
| B5 | Typed error surface on runtime API | `load_model` gains a structured out-report (status enum + detail strings) covering missing tensor, unsupported dtype/format/feature, capacity, unknown SOP/template. Invalid handle + stderr alone is not acceptable. |
| B6 | `dump_config` model state | Add: loaded format, checkpoint path/index, placement profile, layer pattern summary, per-device WeightPool capacity/used, descriptor count, synthetic-vs-real flag, model handle id. |
| B7 | Weight install under quiesce | Weight copy + descriptor upload + program install must share `set_program`'s drain/install/resume boundary as ONE transaction: no kernel may observe new program with old descriptors or half-copied weights. `desc_epoch`/`slot_epoch` bump inside the quiesced window. Reload (Step 9) replays it. |
| B8 | Issue #30 `emit_row` transport port | WriteLocal materialization + WriteRemote inline/staged branches. Owned by Step 3 in the issue map, but it is the prerequisite for per-row recombine (Step 5) and dispatch reception fill; schedule the core fix in parallel with Step 1/2 client work so Step 3 is not gate-blocked. Not a Step 1 exit criterion. |

### 4.3 Ordering

1. B4 role-key decision (unblocks F2; smallest ABI change, largest fan-out).
2. F1 schema/parser + F3 shape validation + F4 placement plan (host-only, no
   GPU dependency, testable now).
3. B2 + B3 as one core PR (WeightPool fill + descriptor upload + real
   `ResolveWeight`), with a GPU smoke: copy one fixture tensor, resolve it,
   run one GEMM tile vs CPU reference.
4. B1 + B5 + B6 as the runtime-API PR (`load_model` wiring + report + dump).
5. B7 quiesce coupling (can ride the B1 PR if small; else follow-up).
6. F5 staging + F2 full map -> full-checkpoint load on the dev node.
7. B8 (#30) proceeds in parallel on its own core branch.

## 5. Role-Key Decision (B4) - Options and Recommendation

`ResolveWeight` needs a total key for every tensor a kernel will touch.
Options:

- (a) Extend `WeightRole` with every Qwen kind (embed, head, shared-expert
  gate/up/down/score, linear-attn aux, q/k norms). Single lookup path; enum
  grows model-flavored.
- (b) Keep `WeightRole` narrow; endpoints + auxiliaries live in a separate
  endpoint-descriptor table with its own resolver. Two lookup ABIs.
- (c) Keep `WeightRef` as-is but make `role` a generic `uint16_t` descriptor
  key namespaced by the loaded format. Maximum flexibility, loses typed enum.

**Recommendation: (a) minimally.** Embedding, final norm, and head are
kernel-consumed in Steps 2/9 (they are program endpoints, not host-side
wrappers — OVERVIEW §5), so they belong behind the same `ResolveWeight` the
FFN uses. Add: `EmbedTokens`, `LmHead`, `SharedExpertGate/Up/Down/GateScore`,
the exact linear roles `LinearAlog`, `LinearConv1d`, `LinearDtBias`,
`LinearInProjA`, `LinearInProjB`, `LinearInProjQkv`, `LinearInProjZ`,
`LinearNorm`, `LinearOutProj`, and full-attention `Q/K/V/O` plus `QNorm` /
`KNorm`. The inspected checkpoint has 27 total text tensor roles; the current
20-role `QwenTensorKind` omits seven linear-attention roles. `QwenTensorKind`
stays the loader-local
classification; F2 provides the explicit `QwenTensorKind -> WeightRole`
bridge, and kinds with no kernel consumer (if any) are simply not bridged.
Revisit only if a second model format makes the enum unwieldy.

Descriptor scale must also be frozen: keep 693 physical tensor descriptors and
resolve slices inside the two stacked expert tensors, or expand to 21,093
logical per-expert `WeightRef`s. Do not accidentally allocate the expanded
table while still indexing it as 693 whole tensors.

## 6. Input/Output Endpoint Decision (F8) - Open

Two options for tokenizer-free operation:

- (a) `feed_tokens(const int32_t* ids, ...)` variant now; embedding WorkerOP
  is the program's first step; Step 0 golden `embed_out` verifies it.
- (b) Keep the float-row `feed` and start Step 3 tests after embedding;
  token-ID feed lands with Step 2 endpoints.

**Recommendation: (b) for Step 1, (a) landed inside Step 2** (Step 2 already
owns "embedding as program input endpoint"). Step 1's exit gate does not need
token flow, only weight residency + descriptor resolution. Record the choice
here once confirmed.

## 7. Failure Handling (unchanged intent, now typed end-to-end)

`ModelLoadStatus` (adapter) extends with `UnknownSop`, `UnknownTemplate`,
`ManifestFileInvalid`. Every failure carries a detail string naming tensor /
SOP / device / byte counts. After B5, the same report is visible through the
runtime API, and `dump_config` shows no model on failure (install is
transactional: any error before publish leaves the previous model intact).

## 8. Tests

Host (extend `tests/phase5b_step1_model_format_test.cu` + new manifest-file test):

- deployment-file parse: good doc, unknown format, unknown template name,
  unknown SOP name, `from_config` contradiction, malformed JSON;
- tensor-name map completeness over the full fixture index (zero unknown, all
  bridged kinds resolve to a `WeightRef`);
- shape validation positive/negative;
- placement plans: DP/EP and AFD ownership tables over the fixture; capacity
  pass/fail per device; full-checkpoint (real index, no payload) capacity math.

GPU (dev node, `make` + remote gate):

- load one fixture tensor into `WeightPool`, `ResolveWeight` returns the real
  desc (offset/nbytes/dtype/shape), kernel-side readback matches host bytes;
- one loaded-weight GEMM/FFN WorkerOP tile vs CPU reference;
- reload smoke: second `load_model` re-installs under quiesce, `desc_epoch`
  advanced, old refs invalid;
- negative: capacity exceeded on device K reports device + required + capacity.

Cross-check with Step 0: golden `embed_out`/`head_logits` become usable the
moment `embed_tokens`/`lm_head` load — wire one comparison as soon as B3 lands.

## 9. Core-Issue Checklist

Per entry rules, before coding core items open issues for: B1+B5+B6 (runtime
API wiring + report + dump), B2+B3 (WeightPool + descriptor table), B4 (role
ABI), B7 (quiesce transaction). B8 already exists as issue #30.
