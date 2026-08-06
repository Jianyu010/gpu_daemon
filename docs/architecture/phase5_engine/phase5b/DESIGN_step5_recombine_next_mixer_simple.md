# Phase 5b Step 5 DESIGN - Recombine + Next-Mixer Regroup, Simple Path

## Goal

Combine top-k expert, shared expert, and residual contributions into the next
hidden-state block, then present a conserved-batch block to the next token
mixer. This step is still the simple path: it proves correctness with complete
cohorts before adding dynamic ready-fire and re-batching.

## Scope

In scope:

- destination-side Recombine over contribution carrier blocks;
- weighted sum for routed expert outputs;
- shared expert and residual addition;
- `ContribCount.expected/arrived` usage for per-token completion;
- slot-epoch validation before accumulation;
- per-layer dump after recombine and residual;
- next-mixer input formation with the original row order.

Out of scope:

- firing partial token cohorts;
- sequence-ready attention regroup;
- never-arriving branch timeout policy beyond explicit failure in the simple
  path.

## Architecture

Contributions are ordinary blocks. A Recombine SOP gathers them by token key,
accumulates locally into an ordinary sink, and publishes when expected
contributions arrive.

```text
Contribution blocks
  -> Recombine by TokenId/DestRoute key
  -> weighted sum + shared + residual
  -> next hidden-state block
  -> next token mixer input
```

For the simple path, every token in the cohort must complete before the block
advances. Step 8 later changes the fire granularity to sequence-ready cohorts.

## Verification

Exit proof:

- top-k weighted sum matches reference for each token;
- shared expert and residual are included exactly once;
- contributions arriving in different orders produce the same output;
- stale `slot_epoch` contributions are rejected;
- next token mixer receives rows in the original `(seq_id, pos)` order for the
  conserved-batch profile.

