# Phase 5b Step 2 DESIGN - Pipeline Loading

## Goal

Load the Qwen text-prefill program through `TapidRuntime::load_model` so the
model topology, layer-type pattern, and deployment placement become runtime
data. No caller may hand-build a Qwen program through raw `set_program`.

The pipeline itself is runtime-owned pure data: an arrangement of registered
SOPs and their parameters, repetition, dimensions, row-availability semantics,
and live constants. The compiler owns the OP implementations and registries
needed to execute those ids; it does not own the pipeline arrangement.

## Scope

In scope:

- Qwen3.6 text-prefill layer-shape template registration;
- layer-type pattern support for `linear_attention` and `full_attention`;
- placement-derived boundary flags and budgets for DP-attn+EP-FFN and AFD;
- validation that all required SOPs, WorkerOPs, and layer-shape templates are
  registered or explicitly reported unavailable;
- `dump_config` visibility for model format, placement profile, and registered
  Qwen vocabulary.

Out of scope:

- implementing the WorkerOP math bodies; later steps do that;
- decode/KV-cache pipeline;
- vision encoder pipeline.

## Architecture

The pipeline loader has two responsibilities:

1. convert the parsed Qwen config into layer-shape params;
2. install an executable TAPID program through the existing load path.

The current `LayerShapeRef {shape, count, params}` model handles repeated
identical fragments. Qwen3.6 exposes its per-layer mixer kind through
`layer_types[]`. Step 2 must drive the program entirely from that config array,
not from an assumed periodicity. A known checkpoint may contain mostly
linear-attention layers with periodic full-attention layers, but the loader must
validate and emit the actual array supplied by the model artifacts.

Acceptable approaches:

- extend the host-side layer-shape API so one registered topology template can
  emit a flat sequence up to `MAX_PROGRAM_STEPS`;
- or add generic section-list chunking so a format adapter can emit multiple
  flat sections without exceeding current section limits.

Unacceptable approaches:

- compile a separate binary for DP/EP versus AFD;
- silently coerce `linear_attention` into `full_attention`;
- ignore layer types and emit one repeated layer body for all 40 layers;
- hardcode a 3:1 or any other periodic layer pattern instead of reading
  `layer_types[]`;
- assume `MAX_PROGRAM_STEPS` headroom. The loader must compute the unrolled
  step count, including embedding and final norm/head endpoints, before install;
- make scheduler daemons branch on Qwen node names.

## Verification

Step 2 exits when:

- `load_model` accepts a Qwen text-prefill manifest and installs a program;
- the unrolled program preserves the Qwen layer-type pattern;
- both DP-attn+EP-FFN and AFD placements install without recompilation;
- missing vocabulary produces a clear load-time or issue-time error, according
  to the existing Step 6 boundary;
- `dump_config` shows the loaded model format, placement profile, layer-shape
  template, and registered Qwen vocabulary.
