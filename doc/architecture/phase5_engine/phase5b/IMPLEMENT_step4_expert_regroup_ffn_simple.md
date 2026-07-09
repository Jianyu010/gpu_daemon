# Phase 5b Step 4 IMPLEMENT - Expert Regroup + FFN + Contribution Dispatch, Simple Path

## Current Code Facts

- `include/data_substrate.cuh::SubstrateMoveRow` copies matrix rows plus
  `DestRoute`, `TokenId`, and `ContribCount`; it intentionally does not carry
  `valid`.
- `DataBlock.valid` is allocated for the work pool in `src/device_agent.cu`.
- `src/kernels/expert_ffn.cu` already implements registered
  `GateUpSwiGLU` and `Down` WorkerOP bodies.
- `WeightSource::RoutedExpert`, `SharedExpert`, and `DenseWeight` exist, but
  real Qwen tensor binding comes from Step 1.
- `FetchRule::GatherByKeyWindow` and `FanoutRule::LocalScatter` exist as the
  generic vocabulary for gather/regroup clients.

## Coding Strategy

1. Add or complete a reusable `LocalScatter` helper that loops occupied source
   rows, selects a destination slab, performs a local `count` bump, and calls
   `SubstrateMoveRow`.
2. Build `RegroupByExpert` as a Qwen/MoE policy over `LocalScatter`, not as a
   core daemon branch.
3. Define `Reception` and `ExpertGrouped` logical node kinds in the Qwen client
   vocabulary.
4. Use the existing `GateUpSwiGLU` and `Down` WorkerOPs first. Extend their
   descriptor/weight binding only if Step 1 real Qwen shapes require generic
   arity or stride improvements.
5. Emit contribution carriers after each expert FFN result. Include branch id,
   scale/gate, key, `TokenId`, and `DestRoute`.
6. Add shared expert as a separate dense FFN branch over the same input cohort.
7. Keep overflow disabled in this step. If a slab overflows, fail loudly in the
   test profile and defer spill behavior to Step 7.

## Failure Handling

- If local regroup needs new generic row-movement substrate, open a core issue.
- If FFN dimensions do not fit current compile-time caps, treat that as a
  capacity/config issue, not a silent dimension clamp.
- If shared expert placement is not available, report unsupported shared expert
  placement and block the Qwen correctness gate.

## Tests

- Local regroup unit/GPU test with sparse `valid` rows and sidecar preservation.
- Expert FFN loaded-weight comparison for one expert.
- Shared expert comparison.
- Contribution carrier metadata test.
- Multi-device reception-to-expert-slab test with skewed expert distribution.

