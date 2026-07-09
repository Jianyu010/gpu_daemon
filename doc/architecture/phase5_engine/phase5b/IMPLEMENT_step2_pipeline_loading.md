# Phase 5b Step 2 IMPLEMENT - Pipeline Loading

## Current Code Facts

- `include/tapid/layer_shape.cuh` exposes host-only
  `REGISTER_LAYER_SHAPE`.
- `src/tapid/tapid_runtime.cu::TapidRuntime::load_model` resolves
  `LayerShapeRef`s, concatenates repeated sections, appends a terminal tail,
  validates with `ValidateAndUnrollProgram`, then calls
  `HostScheduler::set_program`.
- `include/config.cuh` currently sets `MAX_PROGRAM_STEPS = 512`,
  `MAX_SECTION_STEPS = 7`, and `MAX_PROGRAM_SECTIONS = 3`.
- The current section payload is too tight for a literal 40-layer Qwen program
  if emitted as many independent sections. Step 2 must address that as a
  generic loader capability, not as a Qwen scheduler hack.

## Coding Strategy

1. Define Qwen node-kind ids in a client vocabulary header, not in core enum
   branches. They may use `BlockClass` casts within the configured id range.
2. Add a Qwen text-prefill layer-shape template. The params must include
   config-derived hidden size, layer count, layer type array, expert count,
   top-k, shared-expert flag, and placement profile.
3. Add one generic loader improvement if current section encoding blocks Qwen:
   either flat-program chunks or a pattern section emitted by host-side
   `load_model`. Keep daemon-side `PipelineProgram.steps[]` unchanged.
4. Validate Qwen layer-type strings. `linear_attention` maps to a Qwen linear
   mixer node; `full_attention` maps to a full-attention/FlashAttention node.
   Unknown layer types fail.
5. Make placement affect only step flags, boundary metadata, weight ownership,
   and budget derivation. WorkerOP ids stay unchanged.
6. Extend `dump_config` with a concise loaded-model mirror if needed:
   format, model id, placement profile, n_layers, and layer-type counts.
7. Add a source-contract test that greps out raw `set_program` usage from Qwen
   client tests.

## Failure Handling

- Missing layer-shape template: return invalid model handle with template id.
- Program too large: report `MAX_PROGRAM_STEPS` and required steps.
- Section encoding too small: report the section cap and suggest the generic
  chunking path.
- Missing SOP/WorkerOP: follow the Step 6 rule. Vocabulary-valid programs may
  load if the runtime is expected to fail at issue with a precise unavailable
  status; tests must document which behavior is chosen for Qwen.

## Tests

- Host test for Qwen layer-type pattern conversion.
- Host test for DP/EP and AFD placement-derived program differences.
- Runtime API GPU smoke that loads a 1-layer Qwen fragment.
- Runtime API GPU smoke that loads a pattern/N-layer Qwen fragment once section
  encoding supports it.
- Negative tests for unknown layer type, missing template, and program too
  large.

