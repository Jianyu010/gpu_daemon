# Issue 151: Row-group weight locality experiment results

**Date:** 2026-08-30  
**Node:** `gpu_node`, NVIDIA L20X, CUDA 13.0, `ARCH=sm_89`; every CUDA run used
`gpu run`  
**Base:** `substrate_refactor` at `3846b2979f27aab7281883a0190cde1971720650`  
**Candidate:** `d71f2971`  
**Artifacts:** `gpu_node:/data/ljy/issue151-rowgroup-bench/`

## Verdict

**Do not merge.** Rotating the starting ready bit distributed first claims
across all eight row lists, but it did not improve full-model 1024-token wall
time. The candidate median was 0.15% slower, far inside the 4.6-4.7% run spread.
Correctness was unchanged. The experiment will remain in an open PR as a
documented negative result.

## Root-cause check and profiler limitation

The source-level access order is unambiguous:

- eight `(stage, row_group)` lists are ready at 1024 rows;
- the old frontier scan selects the lowest ready bit and a worker caches that
  list;
- a row list drains every column tile before the next row gets selected;
- the three BF16 MLP matrices total 510 MiB per sweep, while the device reports
  only 60 MiB of L2.

Nsight Compute was run against the existing one-layer real-weight MLP gate at 4
and 1024 rows with `omni_entry` filtering and the requested
`dram__bytes_read.sum` plus L2 hit/miss metrics. Nsight Systems GPU metrics were
also queried. Both mechanisms were denied by the driver with
`ERR_NVGPUCTRPERM`; no hardware-counter result is fabricated or inferred. The
logs and successful correctness JSONs are retained under `ncu-baseline/`.

## Red/green contract

The new graph-runtime case gives every one of the eight stage-zero row lists
more jobs than the 88-worker fleet and lets each worker rotation acquire once.

- RED, base selection: `list_hits[list] != 0u` failed because only the lowest
  ready list received claims.
- GREEN, in-word rotation: `graph_runtime` reported **7 passed, 0 failed** on
  `gpu_node`.
- Local focused contracts: graph completion-order contract passed; selected
  Python profile/pipeline contracts reported **9 passed**.

The implementation changes only `FrontierPop`: it retains the word rotation,
starts at bit `worker_rotation & 31`, and wraps within the word. Cached
work-first handoff, list counters, memory ordering, and the graph/job ABIs are
unchanged.

## A/B protocol

Baseline and candidate production libraries were built by `buildlib.sh` from
fresh detached worktrees with identical flags:

| arm | commit | library SHA-256 |
|---|---|---|
| base | `3846b297` | `cad4bc6da03a2ac5c7b5a375d63571477723d319932dfd1ca902d70b47ff44fe` |
| candidate | `d71f2971` | `02883c7aebc557c6fd0732bbc27d5f144afe33e526be1caa5f743fa6141688dc` |

Each comparison used three rounds interleaved inside one reservation. Arm order
rotated every round, every arm had one warmup and one measured repeat, and the
full `run.log` plus JSON report was retained. Only the library changed; both
arms used the base worktree's Python harness.

## 1024-token kill shot

| arm | round 0 | round 1 | round 2 | median | min | max | spread | `rel_rms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 11.7137 s | 11.1804 s | 11.4372 s | **11.4372 s** | 11.1804 s | 11.7137 s | 4.66% | 0.019233005 |
| candidate | 11.4546 s | 11.7353 s | 11.2114 s | **11.4546 s** | 11.2114 s | 11.7353 s | 4.57% | 0.019233005 |

Median change: **+0.15% (slower)**. Paired candidate changes were -2.21%,
+4.96%, and -1.97%. The sign reversal and arm spreads are much larger than the
median delta, so the correct conclusion is neutral, not an improvement.

## 4-token no-op control

At four tokens only one row list is live, so the new in-word starting point has
no choice to change.

| arm | round 0 | round 1 | round 2 | median | min | max | spread | `rel_rms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 3.4556 s | 2.9199 s | 2.6584 s | 2.9199 s | 2.6584 s | 3.4556 s | 27.30% | 0.003905663 |
| candidate | 3.0720 s | 2.8903 s | 3.0278 s | 3.0278 s | 2.8903 s | 3.0720 s | 6.00% | 0.003905663 |

The raw median is +3.69% for the candidate, but the base's first/cold arm made
its spread 27.3%. Paired changes were -11.10%, -1.01%, and +13.89%, which bracket
zero and have no plausible mechanism on a single-ready-list path. This control
is noisy but shows no repeatable patch-caused regression.

## Interpretation

The patch successfully changed scheduling order without changing results, but
wall time did not move. The result rejects the narrow hypothesis that merely
placing equal column tiles from different row groups concurrently is enough to
turn their logical rereads into an end-to-end win. It does not establish actual
DRAM bytes because the node forbids the required counters, and it does not
reject a deeper kernel design that explicitly stages one weight tile while
processing multiple row fragments. Such a design needs a different accumulator
strategy; the current per-thread 8x8 fragments cannot cover eight row groups
without register growth or global partial sums.
