# Phase 5b Step 7 DESIGN - Token-Level Ready Fire and Pre-FFN Re-Batching

## Goal

Replace the simple conserved-batch pre-FFN path with token-level ready fire and
dynamic regrouping. This lets the MoE path form efficient expert batches under
skew, partial arrival, and capacity pressure without waiting for an entire
original cohort.

## Scope

In scope:

- dynamic reception windows;
- token-ready predicates for pre-FFN regrouping;
- spill to later windows when `max_batch` is exceeded;
- `valid`-driven sparse-to-dense packing;
- local regroup by expert, then FFN over `[0, count)`;
- backpressure and explicit failure for never-servable tokens.

Out of scope:

- sequence-ready attention fire; Step 8 owns it;
- decode KV-cache scheduling;
- hot-expert policy, except that Step 6 may change expert availability.

## Architecture

The static regroup of Step 4 becomes a windowed token-ready SOP:

```text
Reception arrivals
  -> window by routing epoch / max rows / timeout
  -> ready token rows selected
  -> RegroupByExpert packs dense expert slabs
  -> overflow rows recirculate or spill to the next window
  -> FFN runs on dense prefix
```

Window close is a correctness boundary. The SOP must distinguish "not enough
rows yet" from "cannot make progress." It must log truncation and spill; it
must not silently drop rows.

## Verification

Exit proof:

- skewed routing creates dense hot-expert batches without remote atomic hot
  spots;
- `max_batch` overflow spills to a later window without loss;
- backpressure defers claims rather than corrupting output;
- per-token metadata remains correct across multiple regroup windows;
- FFN output still matches the Step 4 reference after dynamic regrouping.

