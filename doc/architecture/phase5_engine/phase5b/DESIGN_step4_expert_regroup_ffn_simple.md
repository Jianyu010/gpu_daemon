# Phase 5b Step 4 DESIGN - Expert Regroup + FFN + Contribution Dispatch, Simple Path

## Goal

Consume sparse reception blocks on expert-owner devices, pack rows into dense
per-expert slabs, run Qwen expert FFN, and emit contribution carrier blocks back
toward recombine. The simple path keeps static windows and conserved batch
assumptions so correctness is isolated from re-batching policy.

## Scope

In scope:

- receiver local regroup from `Reception` rows into `ExpertGrouped` slabs;
- `valid`-driven row selection;
- `SubstrateMoveRow` sidecar-preserving row movement;
- Qwen expert FFN using Gate/Up SwiGLU and Down projections;
- shared expert branch;
- contribution carrier emission for top-k/shared/residual combine;
- per-row provenance and `DestRoute` preservation.

Out of scope:

- overflow/spill windows;
- dynamic token-level ready fire;
- hot-expert migration;
- final sequence-ready attention regroup.

## Architecture

Dispatch writes sparse reception blocks: rows are placed at static offsets and
`valid[row] = 1` marks occupancy. Step 4 locally packs those rows by expert:

```text
Reception block(s)
  -> RegroupByExpert(LocalScatter + SubstrateMoveRow)
  -> ExpertGrouped slab per active expert
  -> GateUpSwiGLU + Down
  -> Contribution carrier block(s)
```

The expert FFN WorkerOP consumes loaded weights from Step 1. The body reads
pre-stamped operands and writes output; it does not know whether weights came
from the static expert owner or a future swap slot.

Contribution carriers are ordinary `DataBlock`s. They carry value rows plus
sidecars needed by Step 5: key, branch identity, weight/scale, `TokenId`, and
destination route. Direct remote atomic-add is not the baseline.

## Verification

Exit proof:

- sparse reception rows pack into dense expert slabs with no loss or duplicate;
- packed sidecars match the source rows;
- expert FFN output matches a CPU/Hugging Face reference for loaded Qwen expert
  weights;
- shared expert contribution is represented explicitly;
- contribution carriers contain enough metadata for Step 5 recombine.

