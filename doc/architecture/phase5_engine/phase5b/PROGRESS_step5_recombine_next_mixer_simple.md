# Phase 5b Step 5 PROGRESS - Recombine + Next-Mixer Regroup, Simple Path

**Status:** not started.
**Primary milestone:** 2026-08-31 Qwen3.6 MoE layer GPU correctness.

## Checklist

- [ ] Register Qwen Recombine SOP.
- [ ] Populate `ContribCount.expected` from routing metadata.
- [ ] Accumulate contribution carriers into ordinary `B_FILLING` sinks.
- [ ] Add weighted routed expert sum.
- [ ] Add shared expert contribution.
- [ ] Add residual contribution.
- [ ] Reject stale `slot_epoch` contributions.
- [ ] Restore conserved row order for next mixer input.
- [ ] Add per-layer recombine dumps.
- [ ] Add top-k recombine correctness test.
- [ ] Add shared/residual correctness test.
- [ ] Add order-independence test.
- [ ] Add stale contribution rejection test.

## Source Truth

- `include/data_substrate.cuh`
- `include/buffer_types.cuh`
- `src/scheduler_daemons.cu`
