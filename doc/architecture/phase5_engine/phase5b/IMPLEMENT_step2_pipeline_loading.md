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
- `include/buffer_types.cuh::FuncType` is a `uint8_t` enum. `REGISTER_WORKER_OP`
  registers by `FuncType`, and the Tier-2 fallback table can dispatch registered
  bodies, but there is no documented client-owned id range yet.

## Coding Strategy

1. Define Qwen SOP node-kind ids in a client vocabulary header, not in core enum
   branches. They may use `BlockClass` casts within the configured id range.
2. Add a Qwen text-prefill layer-shape template. The params must include
   config-derived hidden size, layer count, layer type array, expert count,
   top-k, shared-expert flag, and placement profile.
3. Freeze the WorkerOP identity decision before Step 3:
   - preferred: define a documented client/Tier-2 `FuncType` id range that
     works with `REGISTER_WORKER_OP` without scheduler or dispatch edits;
   - fallback: if new enum values are required, open a TAPID-core issue and
     land the reserved range or descriptors on a separate core branch before
     adding Qwen WorkerOPs.
   Do not let Step 3 rely on ad hoc enum casts that are not ABI-owned.
4. Add one generic loader improvement if current section encoding blocks Qwen:
   either flat-program chunks or a pattern section emitted by host-side
   `load_model`. Keep daemon-side `PipelineProgram.steps[]` unchanged.
5. Validate Qwen layer-type strings. `linear_attention` maps to a Qwen linear
   mixer node; `full_attention` maps to a full-attention/FlashAttention node.
   Unknown layer types fail.
6. Compute the complete unrolled node count from the emitted program, including
   embedding and final norm/head endpoints, and assert it against
   `MAX_PROGRAM_STEPS = 512`. Report the required count on failure.
7. Make placement affect only step flags, boundary metadata, weight ownership,
   and budget derivation. WorkerOP ids stay unchanged.
8. Extend `dump_config` with a concise loaded-model mirror if needed:
   format, model id, placement profile, n_layers, and layer-type counts.
9. Add a source-contract test that greps out raw `set_program` usage from Qwen
   client tests.

## Failure Handling

- Missing layer-shape template: return invalid model handle with template id.
- Program too large: report `MAX_PROGRAM_STEPS` and required steps.
- Section encoding too small: report the section cap and suggest the generic
  chunking path.
- No valid WorkerOP id strategy: block Step 3 and route through a core issue or
  ABI freeze decision, not a hidden client-side cast.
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
