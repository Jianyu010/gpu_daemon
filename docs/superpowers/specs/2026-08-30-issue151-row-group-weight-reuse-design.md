# Issue 151: Row-group weight reuse design

## Scope and evidence

PR #150's graph emits one `DependencyList` per `(stage, row_group)` and one job
per column tile inside that list. At 1024 rows the MLP has eight live row lists.
`FrontierPop` rotates only the frontier *word*, then selects the least-significant
ready bit. Since all eight row lists fit in word zero, workers converge on the
same row list and cache it until its complete column sweep is drained.

For the Qwen3.6-27B MLP, gate, up, and down weights total 510 MiB (535 MB)
per row-group sweep. `gpu_node` reports 60 MiB of L2 on the L20X. A later row
therefore revisits a column tile only after substantially more data than L2 can
retain. The existing profile's 1024/4 ratios (8x jobs and 8.9x body time) match
that access order.

Nsight Compute and Nsight Systems were both attempted on a one-layer real-weight
MLP at 4 and 1024 rows, filtered to `omni_entry`. The driver rejected hardware
counter access with `ERR_NVGPUCTRPERM`; no DRAM-counter value is claimed. The
unprofiled correctness runs passed. The rejected NCU captures are retained at
`gpu_node:/data/ljy/issue151-rowgroup-bench/ncu-baseline/`; the Nsight Systems
capability query is under `profiler-capability/`.

## Considered approaches

1. Rotate selection by rank among the set bits in a ready frontier word.
   Workers start at different row lists even when all live bits are clustered
   at the bottom of the word, so the eight lists advance through similar column
   indices at the same time. Their CTAs request the same weight tile within its
   L2 lifetime. This preserves job count, dependency topology, and job-level
   concurrency.
2. Collapse each stage to one 1024-row job per column. The current GEMM bodies
   keep one 128-row accumulator fragment per thread. Reusing one staged weight
   tile across eight row fragments would require eight accumulator fragments or
   global partial-sum spills, so this is not a small graph-only change.
3. Emit a one-row-group tile plan. Existing bodies subdivide a large rectangle
   by row outside the K loop and therefore still reload weights; this reduces
   scheduling width without addressing the traffic.

Approach 1 is the first experiment because it directly shortens the cache reuse
distance and cannot reduce the available row/column CTA width. If wall time does
not improve, the branch remains unmerged and the result documents that cache
locality alone is insufficient.

## Behavior and invariants

`FrontierPop` keeps the existing worker-rotated word scan. Within each non-empty
word it chooses rank
`(worker_rotation / kFrontierWords) % popcount(ready_bits)` among the bits that
are actually ready. Ranking the ready set is essential: a positional scan with
bits 0-7 and workers 0-79 produced the rejected `59,3,3,3,3,3,3,3`
distribution, while the rank selector gives ten first claims per list.

- One ready list behaves exactly as before, covering the 4-token no-regression
  requirement.
- Every returned index still names a set ready bit; exhaustion and exactly-once
  retirement remain unchanged.
- Work-first successor handoff remains authoritative because a cached
  `WorkerCtx::current_list` bypasses `FrontierPop`.
- No public ABI, graph template, dependency edge, or body implementation changes.

## Test and benchmark design

Add a graph-runtime test that gives eight root lists more jobs than the
production 80-worker fleet, launches one claim per worker rotation, accounts for
all 80 claims, and requires the maximum and minimum list hit counts to differ by
at most one. It fails on the current least-significant-bit policy and on the
rejected positional rotation, then passes with set-bit-rank rotation. Existing
exactly-once, work-first, and cross-scoreboard cases remain green.

On `gpu_node`:

1. Run the focused graph runtime and real one-layer MLP correctness gates.
2. Build baseline and candidate libraries identically.
3. Run interleaved, order-rotated A/B at 1024, 64, and 4 rows/tokens, with each
   comparison inside one reservation, reporting median, min, max, spread, and
   `rel_rms`.
4. Run the full relevant gate sweep if the A/B is positive.

Merge requires a repeatable 1024-token wall improvement, unchanged correctness,
and no measurable 4-token regression. Otherwise the PR remains open and unmerged.
