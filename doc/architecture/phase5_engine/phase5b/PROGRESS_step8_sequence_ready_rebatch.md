# Phase 5b Step 8 PROGRESS - Sequence-Level Ready Fire and Pre-Attention Re-Batching

**Status:** not started.
**Primary milestone:** 2026-09-15 GPU N-layer loop.

## Checklist

- [ ] Enable `EmitRule::EmitPerSequence` in Qwen Recombine SOP.
- [ ] Use `TokenId.seq_rows` as the sequence cohort size.
- [ ] Track per-sequence ready rows from per-token readiness.
- [ ] Emit complete sequences in `(seq_id, pos)` order.
- [ ] Recirculate incomplete sequence state.
- [ ] Add timeout/failure policy.
- [ ] Add sequence-readiness dumps.
- [ ] Add mixed complete/incomplete block test.
- [ ] Add out-of-order contribution test.
- [ ] Add recirculation test.
- [ ] Add never-complete sequence test.
- [ ] Add next-mixer correctness test.

## Source Truth

- `include/buffer_types.cuh`
- `include/data_substrate.cuh`
- `src/scheduler_daemons.cu`
- `tests/wheel_e2e_test.cu`
