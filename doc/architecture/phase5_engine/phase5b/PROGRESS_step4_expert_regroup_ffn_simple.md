# Phase 5b Step 4 PROGRESS - Expert Regroup + FFN + Contribution Dispatch, Simple Path

**Status:** not started.
**Primary milestone:** 2026-08-31 Qwen3.6 MoE layer GPU correctness.

## Checklist

- [ ] Implement reusable `LocalScatter` helper.
- [ ] Implement `RegroupByExpert` policy over `LocalScatter`.
- [ ] Define Qwen `Reception` and `ExpertGrouped` node kinds.
- [ ] Pack sparse `valid` rows into dense expert slabs.
- [ ] Preserve `DestRoute`, `TokenId`, and `ContribCount` under row moves.
- [ ] Bind loaded Qwen expert weights to `GateUpSwiGLU` and `Down`.
- [ ] Add shared expert branch.
- [ ] Emit contribution carrier blocks.
- [ ] Add overflow-as-error behavior for the simple path.
- [ ] Add regroup sidecar preservation test.
- [ ] Add expert FFN loaded-weight correctness test.
- [ ] Add shared expert correctness test.
- [ ] Add multi-device skewed reception test.

## Source Truth

- `include/data_substrate.cuh`
- `include/buffer_types.cuh`
- `src/device_agent.cu`
- `src/kernels/expert_ffn.cu`
