# EP determinism and multi-card verification

The user authorizes continued implementation through G2.7 and requires bit-identical
results across repeats. This supersedes the old arrival-order tolerance exception.
Primary Codex runs and interprets top-level GPU checks; hp-laptop prepares bounded
patches and diagnostic scripts. Every GPU execution uses queued `gpu run`.

## Implementation and acceptance sequence

- [x] Independently reproduce the existing G2.1 failure at 4/32/64/1024 tokens,
  five repeats. Preserve report and source/library provenance under
  `docs/results/issue188-primary-0927/`. All four lengths fail determinism and
  final hidden tolerance. These are primary-run results, not delegated claims.
- [x] Trace dtype flow: F32 activations, BF16 matrices widened on load in math,
  but loader materializes RMSNorm `1+w` then unnecessarily rounds back to BF16.
- [x] Preserve norm scales in F32; support independent router norm/matrix dtypes.
  Test a nonrepresentable BF16 sum before the fix, then run the original golden
  comparison with the same library recipe and unchanged tolerance.
- [x] Preserve router slot identity through dispatch, expert, return and window
  placement. Store weighted contributions separately in bounded retained storage;
  reduce ascending slots during emit. Test shuffled arrivals, cancellation,
  malformed/duplicate slots, multiple sequences, capacity and window recycling.
- [x] Run fixed G2.1 with raw-byte hashes, five or more repeats per length,
  separate fresh processes, and all per-layer/final golden comparisons. Never
  substitute relative RMS for the element-wise acceptance check.
- [ ] Review multi-card harness and run EP2, zero/skew destinations, K=2,
  EP4, AFD and same-process deployment transitions. Record actual case execution,
  skipped tests, source revision, build recipe and raw output evidence.
- [ ] Extend program/loader format for full 48 layers only after four-layer
  multi-card paths work; generate and validate streaming full-model references.
- [ ] Update PR #193 description and repository results to match observed status.
  Unexecuted or failing gates remain open; do not merge on partial evidence.

## Deterministic combine design

Arrival order and worker scheduling must not determine floating-point reduction
order. Dispatch carries the original router slot ordinal. Consume places each
weighted contribution into a unique token/slot location; emit sums slots in fixed
ordinal order after the existing window completion handshake. Packed storage may
reuse the retained slab only with checked footprint, expected-count consistency,
slot uniqueness and token bounds. Generic non-EP window behavior is unchanged.

Serializing atomic additions alone would still depend on cross-card arrival order.
Storing a full slab per expert would waste pool capacity. Compact indexed storage
provides a bounded alternative and preserves early release of incoming ring slots.
