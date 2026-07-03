# Phase 5a SDK/API Mock Examples

These files are intentionally non-runnable sketches. They show the desired TAPID authoring model once Step 4
WorkerOP, Step 6 SDK/API, model loading, and the 5b MoE movement clients are complete.

The goal is to keep one concrete reference for this contract:

- model math lives in reusable `REGISTER_WORKER_OP` bodies;
- issuing topology lives in reusable `REGISTER_SOP` descriptors;
- placement-specific shape and budgets live in a `REGISTER_LAYER_SHAPE` template plus manifest data;
- runtime users switch deployment by changing placement and weight layout, not TAPID core code.

## Files

- `qwen_moe_sdk_mock.cu` sketches the reusable SDK vocabulary for a one-layer causal decoder block:
  attention, router/dispatch, expert FFN, gather/regroup, and combine.
- `qwen_moe_deployments_mock.cu` sketches two deployments for the same model:
  DP attention + EP MoE, and attention/FFN-disaggregated placement.

## Current Implementation Status

Pieces that exist today:

- `REGISTER_SOP`, `REGISTER_WORKER_OP`, `TileCtx`, `KernelDescriptor`, and the SOP/WorkerOP registrar slice.
- `tapid::PipelineBuilder` and `SetProgram` payload plumbing.
- Data substrate hooks such as `BlockRef`, `DestRoute`, `TokenId`, `valid`, and peer row pointer arithmetic.

Pieces still missing before these examples can become runnable:

- full Step 4 WorkerOP migration, including descriptor `dim_rule`, real `TileCtx` shape/emit helpers, and
  pre-stamped weight resolution;
- `REGISTER_LAYER_SHAPE`, `TapidRuntime::load_model`, tensor-name adapter, and public `feed`/`gather`;
- running `BulkByDevice`, `LocalScatter`, and `Combine` movement SOPs;
- Qwen attention/router/FFN WorkerOPs and real manifest-backed `WeightRef -> TensorDesc` loading.
