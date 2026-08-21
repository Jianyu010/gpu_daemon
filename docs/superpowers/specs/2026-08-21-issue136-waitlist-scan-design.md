# Issue 136 WaitList Scan Design

**Status:** approved for implementation from GitHub issue #136 and the user request

**Baseline:** local `vllm_qwen3-6-27B_dev` at `d5aa02165de89d36072bbedf6dbd5c8df158bd4b`

## Goal

Reduce the per-round cost of `JobPromoter`'s per-ScoreBoard WaitList scan while preserving
the existing correctness rule: shared-memory state is only a candidate-pruning hint; the
`ready` CAS, the live `Job`, and live `IsWaitingJobReady` remain authoritative.

The implementation will land the four issue-136 phases in the issue's order of value:

1. occupancy bitmap;
2. direct-index enqueue with a bounded probe and counted fallback;
3. monotone completion-counter snapshots;
4. WaitKey sidecar snapshots.

## Data layout

`JobWaitingList` becomes a dedicated type instead of an alias of `JobQueue`. It keeps the
existing `Slot[]`, `capacity`, `head`, `tail`, and `count` fields, and adds:

- one 32-bit occupancy word per 32 slots;
- one packed 8-byte `WaitKey` per slot containing the four dependency fields used to decide
  candidacy;
- a device atomic counting bounded-probe fallbacks.

`WaitCounterPlane` stores the four completion arrays and four per-stage scalar values that
`IsWaitingJobReady` can read. Its layout is fixed at 1552 bytes. Host/device static assertions
cover the WaitKey and counter-plane sizes and all field bounds.

Enqueue writes the Job and atomically publishes the packed WaitKey before publishing `ready=1`, then sets the occupancy bit.
Promotion clears the occupancy bit while the slot is still claimed (`ready=2`) and only then
publishes `ready=0`; this prevents an enqueue that reuses the slot from having its new bit
cleared by the retiring consumer. A stale set bit is harmless because the `ready` CAS decides
ownership.

The direct-index path reserves a monotonically increasing ticket, starts at `ticket %
capacity`, probes eight slots, and falls back to the existing full-capacity search when the
bounded probe fails. The fallback counter makes the capacity assumption observable.

## JobPromoter snapshot path

The production and profile JobPromoter paths will use the same block-uniform snapshot
sequence. Thread 0 publishes the current ScoreBoard pointer and active/non-empty flags;
all 256 threads reach each barrier. This is required because the snapshot lives in shared
memory and the old production path could diverge per thread on `in_use`.

The logical snapshot contains the 1024 WaitKeys, the 32-word occupancy bitmap, a counter plane
for each pipeline stage, and a stage-valid mask. The existing `omni_entry` is a unified
persistent worker/daemon launch whose FFN dynamic shared-memory reservation leaves only a
small static window if two CTAs are to remain resident on L20X. Therefore the immutable key
array and staged counter plane use per-WaitList HBM scratch, while the occupancy bitmap,
stage mask, and snapshot metadata remain CTA-local. Copies are still coalesced and the scan
never reads a 128-byte Job until after the sidecar filters pass. Every occupied slot is
refreshed after the occupancy load as the correctness boundary; this remains correct when
bounded probing publishes into a slot different from the ticket's modulo start. Only stages
named by occupied WaitKeys are copied into the counter scratch each round.

The scan order is:

1. reject an unoccupied bit from shared memory;
2. evaluate the WaitKey against the shared monotone counter plane;
3. CAS `ready` from 1 to 2;
4. reread the real Job from HBM;
5. run live `IsWaitingJobReady`;
6. enqueue to the target PromotionQueue, or restore the claimed slot if the live check or
   queue enqueue fails.

An epoch mismatch makes the hint unusable for that round. Completion counters are only used
as stale-low pruning hints; any stale or reused key is rejected by the live check.

The HBM scratch is a deliberate resource constraint of the current persistent launch, not a
change to the correctness model: the sidecars remain hints, and live `ready` CAS, Job, and
dependency checks remain authoritative. The packed WaitKey uses one 64-bit atomic store/load
so a slot-reuse write cannot race a snapshot's sidecar read. On gpu_node the resulting `omni_entry` resource
footprint is 23,680 B static plus the existing 24,576 B dynamic reservation, allowing the
96-SM L20X to keep the existing persistent worker topology.

## Tests

Add a focused CUDA contract test covering:

1. bitmap/ready agreement after concurrent churn;
2. stale occupancy and stale-key hints without false promotion;
3. monotone counter snapshots deferring but never losing a promotion;
4. slot reuse with stricter dependencies;
5. bounded-probe overflow and fallback accounting;
6. WaitKey packing bounds, atomic WaitKey round-trip, and counter-plane layout.

Retain and extend the existing source contracts so the production JobPromoter contains no
barrier reachable only by a subset of threads and the real queue paths publish/clear sidecars
in the required order.

## Verification and measurement

Run the existing `coord`, `wheel`, `movement`, `step6p5`, `pipeline`, `workerop`, and `sop`
gates. If the node exposes fewer than four GPUs, let multi-GPU gates skip according to their
existing behavior; do not weaken or bypass their assertions. Build and run all GPU work on
`gpu_node` through its reservation tool (`gpu run`), never as a bare CUDA process.

For the candidate and the exact base commit, run interleaved paired measurements at 4, 32,
and 64 tokens with the same checkpoint, prompt, GPU reservation, warmups, and repeats. Report
medians, spread, correctness (`rel_rms`/`rel_max`), and the WaitList/profile counters. Run a
1024-token candidate benchmark only if the 4/32/64 comparison shows a material improvement;
otherwise record that it was intentionally omitted.
