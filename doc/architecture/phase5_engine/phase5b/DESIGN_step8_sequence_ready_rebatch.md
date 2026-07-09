# Phase 5b Step 8 DESIGN - Sequence-Level Ready Fire and Pre-Attention Re-Batching

## Goal

Fire the next token mixer only for complete sequences. MoE recombine completes
per token, but attention/full token mixing consumes sequence cohorts. A
per-block ready signal is wrong when a block contains mixed or partial
sequences.

## Scope

In scope:

- per-sequence completion using `TokenId.seq_rows`;
- `ContribCount.expected/arrived` as per-token readiness;
- sequence-ready emit rule;
- regroup complete sequences into next-mixer input blocks;
- recirculate incomplete sequences with partial accumulators;
- timeout/failure for never-complete sequences.

Out of scope:

- decode KV-cache lifecycle;
- speculative batching;
- changing Qwen mathematical kernels.

## Architecture

The Step 5 whole-cohort emit becomes a sequence-ready emit:

```text
Contribution arrivals
  -> per-token Recombine counters
  -> per-sequence ready_rows counter
  -> complete sequences emit to next mixer
  -> incomplete sequences recirculate with partial state
```

The moving state is still ordinary `DataBlock` state. There is no retained join
object, no hidden per-sequence substrate anchor, and no special status beyond
the existing block lifecycle. `OutputPcPolicy::DefaultNext` advances complete
sequence blocks; `RecirculateCurrent` keeps incomplete carriers at the same pc.

## Verification

Exit proof:

- a sequence fires only after all `seq_rows` rows are ready;
- mixed blocks containing complete and incomplete sequences split correctly;
- incomplete sequence state recirculates without losing partial sums;
- late stale contributions are rejected by `slot_epoch`;
- next attention/token-mixer output matches reference after re-batching.

