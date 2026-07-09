# Phase 5b Step 7 IMPLEMENT - Token-Level Ready Fire and Pre-FFN Re-Batching

## Current Code Facts

- `valid` sidecar and receive-ring slots exist in the work pool.
- `FanoutRule::LocalScatter` and `FetchRule::GatherByKeyWindow` exist as
  vocabulary.
- Existing tests and comments already discuss window policy, but production
  Qwen token-ready regroup is not implemented.
- `RuntimeConfig::SchedMode` supports T/L/P modes; Mode P is intended for
  pipelined boundary behavior.

## Coding Strategy

1. Promote the Step 4 static regroup into a windowed SOP with parameters:
   `T_window`, `max_rows`, `max_batch`, and routing-epoch watermark.
2. Add ready predicates based on valid rows and expert ownership.
3. Implement spill records as ordinary recirculating carriers or queued rows,
   not hidden host state.
4. Preserve all sidecars through `SubstrateMoveRow`.
5. Add metrics: window id, rows accepted, rows spilled, rows dropped by error,
   and expert slab counts.
6. Exercise the path under Mode T and Mode P once Mode P is ready for this
   workload.

## Failure Handling

- Claim failure means defer, not drop.
- Repeated spill beyond a configured bound returns a visible request failure.
- Late rows for a released slot must be rejected by `slot_epoch`.
- Any loss/duplicate in row conservation fails the test immediately.

## Tests

- Skewed expert distribution with one hot expert.
- Overflow spill to next window.
- Backpressure when grouped slabs are exhausted.
- Conservation check over `(seq_id, pos, expert)`.
- FFN correctness after dynamic regroup.
- Mode T/P trace check if the scheduler mode is involved.

