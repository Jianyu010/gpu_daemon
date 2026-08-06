# Phase 5b Step 5 IMPLEMENT - Recombine + Next-Mixer Regroup, Simple Path

## Current Code Facts

- `ContribCount` and helper primitives exist in `include/data_substrate.cuh`.
- `TokenId` includes `seq_id`, `pos`, and `seq_rows`.
- `SubstrateReleaseToCleaned` bumps `slot_epoch`, and stale refs are rejected by
  substrate resolution.
- `src/scheduler_daemons.cu` already contains test-oriented combine-window code
  and ready counters. Phase 5b must turn the needed behavior into a Qwen client
  SOP path, not depend on test-only assumptions.

## Coding Strategy

1. Define a Qwen Recombine SOP with `FetchRule::GatherByKeyWindow`,
   `CombineRule::WeightedSum`, and a simple whole-cohort emit rule.
2. Populate `ContribCount.expected` at dispatch or contribution emission from
   routing metadata: routed top-k plus shared plus residual if present.
3. Implement local accumulation into a `B_FILLING` sink. The sink remains an
   ordinary `DataBlock`, not a retained join object.
4. Validate `slot_epoch` before accepting a contribution.
5. Add order-randomized tests where contribution carriers are fed in different
   orders.
6. Add next-mixer formation that restores conserved row order by `TokenId`.
7. Add dumps for expert contribution, shared contribution, residual, recombine
   output, and next-mixer input.

## Failure Handling

- Missing contribution: simple path times out/fails the request; Step 8 owns
  partial sequence recirculation.
- Duplicate contribution: fail the request and dump key/branch metadata.
- Stale contribution: reject it and count it in diagnostics; do not accumulate.
- Mismatched expected count: fail with token key and expected/arrived values.

## Tests

- Single-token top-k recombine against reference.
- Multi-token conserved-batch recombine against reference.
- Shared expert and residual inclusion test.
- Order-independence test.
- Stale slot-epoch rejection test.
- Next-mixer row-order restoration test.

