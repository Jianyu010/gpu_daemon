# Phase 5b Step 7 PROGRESS - Token-Level Ready Fire and Pre-FFN Re-Batching

**Status:** not started.
**Primary milestone:** 2026-09-15 GPU N-layer loop.

## Checklist

- [ ] Add window parameters for pre-FFN regroup.
- [ ] Implement token-ready predicate.
- [ ] Implement spill/recirculate behavior.
- [ ] Preserve sidecars across multiple windows.
- [ ] Add per-window metrics.
- [ ] Add backpressure behavior for slab exhaustion.
- [ ] Add repeated-spill failure policy.
- [ ] Add skewed hot-expert test.
- [ ] Add max-batch overflow test.
- [ ] Add conservation test across windows.
- [ ] Add FFN correctness after dynamic regroup.
- [ ] Add Mode T/P trace test if scheduler mode participates.

## Source Truth

- `include/buffer_types.cuh`
- `include/data_substrate.cuh`
- `src/scheduler_daemons.cu`
- `tests/movement_e2e_test.cu`
