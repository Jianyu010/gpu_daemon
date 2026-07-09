# Phase 5b Step 8 IMPLEMENT - Sequence-Level Ready Fire and Pre-Attention Re-Batching

## Current Code Facts

- `TokenId` includes `seq_rows`, added for per-sequence cohort gating.
- `EmitRule::EmitPerSequence` exists in `CombineRule`.
- `OutputPcPolicy::RecirculateCurrent` exists.
- `SubstrateContribReady` provides per-row readiness.
- Test-oriented combine-window code exists in `src/scheduler_daemons.cu`; the
  Qwen path must turn the behavior into registered SOP policy.
- Issue #46 (core, enhancement): the declared zero-row-destination half of #46
  belongs here. A sequence that routes nothing to a destination must be
  representable as `expected == finished == 0` without a physical landed block,
  so sequence-ready gating does not wait on a destination that will never land.
- Issue #32 (core, test-infra) provides the BoundaryLeave/BoundaryArrive/
  RemoteTerminal/ReadyEmit lineage events backing this step's `ReadyEmit` trace
  check.

## Coding Strategy

1. Extend the Qwen Recombine SOP to use `EmitRule::EmitPerSequence`.
2. Track per-sequence `ready_rows` from token readiness. The authority is
   `TokenId.seq_rows`, not a hardcoded batch length.
3. Emit complete sequences into dense next-mixer blocks ordered by
   `(seq_id, pos)`.
4. Emit or retain incomplete state through a recirculating carrier stamped with
   `RecirculateCurrent`.
5. Add timeout/failure policy for never-complete sequences. Release credits and
   rely on `slot_epoch` to reject late contributions.
6. Add debug dumps for sequence readiness, emitted rows, recirculated rows, and
   per-token counters.

## Failure Handling

- Missing contribution before timeout: fail or recirculate according to the
  configured policy; never publish a partial sequence as complete.
- Duplicate token row: fail with sequence id and position.
- `seq_rows == 0`: reject the input or normalize it at feed time; do not infer
  a sequence length from the current block if metadata is expected.
- Late stale contribution: reject by epoch and count diagnostics.

## Tests

- Mixed complete/incomplete sequence block.
- Out-of-order contribution arrivals.
- Recirculation across two windows.
- Timeout/failure for never-complete sequence.
- Next-mixer correctness after sequence-ready regroup.
- Trace check for `ReadyEmit` events if compiled with pipeline trace.

