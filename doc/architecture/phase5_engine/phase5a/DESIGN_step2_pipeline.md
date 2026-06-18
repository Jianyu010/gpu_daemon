# Phase 5a · Step 2 — Pipeline (program)

**Depends on:** Step 1 (DataBlock carries the `(class, layer)` program counter). **Status:** not started.

## 1. Scope

Introduce the **Pipeline** — the global model program, distinct from per-stage execution. It is a
state machine over stages: given the current stage `(class, layer)`, it yields the **successor**
`(class', layer')`. This is the layer that lets the runtime know **what to run next** after one
SOP completes, including the layer loop (`…→ combine → attention(L+1) → …`) and termination.

This step adds the Pipeline object + the transition lookup + the **issue-time successor stamp** in
JobIssuer. It does **not** yet define real SOPs (Step 3) — it is validated with dummy SOPs so the
transition machinery is testable in isolation.

### In scope
- `Pipeline` descriptor: a transition table over `BlockClass` × layer, loaded once (host → device).
- `Pipeline(class, layer) -> (class', layer')` lookup (device-side, cheap, constant-ish).
- JobIssuer stamps the **output** DataBlock with `(class', layer')` at `InitOutBuffer` time.
- Layer counter advance + terminal handling (final layer → output head / done).
- Single next-class edges only; fan-out stays inside SOPs (Step 8).

### Out of scope
- The SOP recipes themselves (Step 3).
- Fan-out / dispatch (Step 8) — the `route → dispatch` edge is a single edge here.
- Multi-program / speculative paths.

## 2. Model

```cpp
struct PipelineEdge {
    BlockClass next_class;
    int16_t    layer_delta;   // 0 within a layer; +1 on combine→attention; sentinel for terminal
    uint8_t    flags;         // e.g. TERMINAL, NEEDS_NEW_BATCH
};

struct Pipeline {
    cuda::atomic<uint32_t, cuda::thread_scope_system> version{0};
    uint16_t n_classes;
    uint16_t n_layers;
    // transition keyed by current class (and, where it matters, layer band).
    PipelineEdge edge[MAX_BLOCK_CLASS];   // class-major; layer_delta carries the loop
};
```

**`MAX_BLOCK_CLASS` (reviewer gap — must be defined for this to compile).** Not in today's code.
Add to `config.cuh` as a fixed cap on registered block-classes — set **`MAX_BLOCK_CLASS = 64`**
(comfortably covers attention/route/dispatch/ffn/combine/output-head × any per-layer variants;
`BlockClass` is `uint16_t` from Step 1 so the id space is far larger — 64 is just the `edge[]` /
SOP-registry table size). The class→SOP registry (Step 3) is sized by the same constant.

Example program (MoE transformer):
`AttnIn →(0) NormRoute →(0) Dispatch →(0) ExpertIngress →(0) CombineIn →(+1 to AttnIn)` … until
`layer == n_layers` → `TERMINAL` (output head).

`Pipeline` is the generalization of today's single global `PipelineDescriptor`
([buffer_types.cuh:83](../../../../include/buffer_types.cuh)) — but where that object is *one linear
stage list applied to every buffer*, `Pipeline` is the **graph of stage-classes**; the per-stage
"how" moves to SOP (Step 3).

## 3. Where it is consulted

```
JobIssuer (per round):
  src = claim DataBlock (B_READY)          // carries (class C, layer L)
  ... issue this stage via SOP(C) ...      // SOP arrives Step 3; dummy here
  (C', L') = Pipeline.edge[C] applied to L
  InitOutBuffer(sink): sink.block_class = C'; sink.layer_idx = L'   // ← successor stamp
ScoreBoardWatcher:
  flip sink B_READY (UNCHANGED) → downstream JobIssuer sees (C', L')
```

SBW stays a one-line flip; the successor is already on the buffer. Terminal edge → JobIssuer routes
the sink to the output path instead of re-queuing.

**Successor stamp also selects the sink's meta-pool (Step 1 §3c).** The edge tells JobIssuer whether
the sink is `TERMINAL` (→ claim from the small **pinned-DRAM** model-output pool, host-readable) or
internal (→ **HBM** work pool). So host-visibility is decided by the same `Pipeline.edge` lookup — no
separate decision point; layer L→L+1 stays HBM, only the final layer crosses to DRAM.

## 3b. Lifecycle & versioning (reviewer gap)

`Pipeline.version` mirrors today's `PipelineDescriptor.version` semantics (checked at issue):
- **Read at issue.** JobIssuer reads the current `Pipeline` when computing the successor stamp. The
  `(class, layer)` PC is **self-contained on the buffer**, so an in-flight buffer carries its own
  program identity — it finishes its current SOP regardless of a concurrent version bump.
- **Host swap.** Host writes a new `Pipeline` graph + bumps `version` (release). New rounds picked up
  *after* the bump use the new program; buffers already stamped under the old program drain naturally
  (no explicit barrier needed because the PC travels with the buffer).
- **No mid-SOP reprogram.** A version change never rewrites a buffer already stamped — it only
  affects the *next* successor computation. So there is no torn-program hazard.
- **D2.4 — cross-program drain.** If a swap must guarantee *no* old-program buffers remain (e.g.
  model reload), add an explicit drain handshake (quiesce JobIssuer until pool has no old-version
  PCs). *Lean: not needed for 5a prefill; note for model-reload later.*

## 4. Files touched

| File | Change |
|------|--------|
| `include/config.cuh` | add `MAX_BLOCK_CLASS = 64` |
| `include/buffer_types.cuh` | add `Pipeline`, `PipelineEdge`; keep `PipelineDescriptor` until Step 3 migrates SOP out of it |
| `include/device_config.cuh` | add `Pipeline* pipeline_graph` (HBM, versioned — D2.2) alongside existing `pipeline` |
| `src/scheduler_daemons.cu` | JobIssuer computes successor + stamps sink; terminal handling |
| host command path | a `SetPipeline`-class command to load the `Pipeline` graph (extend existing `HostCommandType`) |
| `tests/` | dummy-SOP transition test |

## 5. Test gate

- **Transition test** — a 3-class cycle `A→B→A` with `layer_delta` on the `B→A` edge over dummy
  SOPs: drive several rounds; assert each sink is stamped with the correct `(class, layer)` and the
  layer counter advances and terminates at `n_layers`.
- **Regression** — Legacy single-op flow still runs (Legacy class has a self/terminal edge).

`make pipeline-test ARCH=sm_89 && ./build/pipeline_test` → PASS.

## 6. Open questions

- **D2.1** — layer-band keying: is `edge[class]` enough, or do some classes transition differently
  by layer (e.g. dense-FFN layers vs MoE layers in Qwen)? *Lean: add an optional per-layer override
  table; most edges are class-only.*
- **D2.2** — where the Pipeline lives: constant memory vs HBM `d_config`. *Lean: HBM, versioned like
  `PipelineDescriptor`, so the host can swap programs.*
- **D2.3** — terminal/output-head representation: a real class with a terminal SOP, or a JobIssuer
  special case? *Lean: a class (`OutputHead`) so it's uniform.*
