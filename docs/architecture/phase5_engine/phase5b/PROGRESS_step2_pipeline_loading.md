# Phase 5b Step 2 PROGRESS - Pipeline Loading

**Status:** not started.
**Primary milestone:** 2026-08-10 Inference ABI freeze.

## Checklist

- [ ] Define Qwen client node-kind id range.
- [ ] Freeze the WorkerOP `FuncType` identity strategy or open a core issue for
      the required ABI range.
- [ ] Define Qwen text-prefill params struct from Step 1 config parsing.
- [ ] Register Qwen layer-shape template through `REGISTER_LAYER_SHAPE`.
- [ ] Represent `linear_attention` and `full_attention` distinctly.
- [ ] Drive layer emission from config `layer_types[]`, not an assumed periodic
      pattern.
- [ ] Decide and implement generic loader support for Qwen's 40-layer topology.
- [ ] Place embedding input and final norm/head terminal endpoints.
- [ ] Assert the full unrolled program, including endpoints, against
      `MAX_PROGRAM_STEPS`.
- [ ] Preserve `PipelineProgram.steps[]` as the daemon-side authority.
- [ ] Add DP-attn+EP-FFN placement-derived step/budget output.
- [ ] Add AFD placement-derived step/budget output.
- [ ] Add `dump_config` loaded-model visibility if current dump is insufficient.
- [ ] Add one-layer load smoke.
- [ ] Add N-layer/pattern load smoke.
- [ ] Add negative tests for missing template, unknown layer type, and section
      cap failure.

## Source Truth

- `include/tapid/layer_shape.cuh`
- `src/tapid/tapid_runtime.cu`
- `include/tapid/pipeline.cuh`
- `include/pipeline_validate.cuh`
- `include/config.cuh`
