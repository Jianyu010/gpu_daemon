# Issue 151: row-group weight-locality experiment results

**Date:** 2026-08-30

**Node:** `gpu_node`, NVIDIA L20X, CUDA 13.0, `ARCH=sm_89`; every CUDA run used
`gpu run`

**Base:** `substrate_refactor` at
`3846b2979f27aab7281883a0190cde1971720650`

**Candidate:** `22ff8f4eb7e2b10c1de63147af17fbda0c48ed1f`

**Artifacts:** `gpu_node:/data/ljy/issue151-rowgroup-bench/`

## Verdict

**Do not merge.** The corrected candidate evenly distributes the production
80-worker fleet across the eight ready row lists, but it made the 1024-token
median **2.53% slower**. All three paired 64-token measurements were also slower.
The 4-token no-op control and every numerical comparison remained correct. The
experiment stays in an open PR as a documented negative result.

## Root-cause check and profiler limitation

The source-level access order is unambiguous:

- eight `(stage, row_group)` lists are ready at 1024 rows;
- the base frontier scan selects the lowest ready bit and a worker caches that
  list;
- a row list drains every column tile before the next row gets selected; and
- the three BF16 MLP matrices total 510 MiB per sweep, while the device reports
  only 60 MiB of L2.

Nsight Compute was run against the existing one-layer, real-weight MLP gate at
4 and 1024 rows, filtering `omni_entry` and requesting
`dram__bytes_read.sum` plus L2 hit/miss metrics. It rejected hardware-counter
access with `ERR_NVGPUCTRPERM`, although both correctness runs completed.
Nsight Systems independently reported every installed GPU unsupported due to
the same insufficient privilege. No DRAM or cache-counter claim is inferred.
The NCU logs/JSON are retained under `ncu-baseline/`; the Nsight Systems query
is under `profiler-capability/nsys-gpu-metrics-query.log`.

## Red/green contract and rejected first attempt

The graph-runtime case gives every one of the eight stage-zero row lists more
jobs than `N_WORKERS_PER_DEVICE` and lets each worker rotation acquire once. It
asserts that all 80 claims are accounted for and that the maximum and minimum
list counts differ by at most one.

- RED, base selection: the balance assertion fails because all claims choose
  the lowest ready list.
- RED, the first positional-rotation attempt: the distribution is
  `59,3,3,3,3,3,3,3`, so merely asserting nonzero coverage was insufficient.
- GREEN, set-bit-rank rotation: `graph_runtime` reports **7 passed, 0 failed**
  on `gpu_node`, with ten first claims per row list.

The final implementation keeps word rotation, then selects
`(worker_rotation / kFrontierWords) % popcount(ready_bits)` among the bits that
are actually ready. Cached work-first handoff, list counters, memory ordering,
and graph/job ABIs are unchanged.

The rejected positional implementation (`d71f2971`) was benchmarked before the
review caught its skew. Its 1024-token median was neutral (+0.15%, within 4.6%
spread). Those raw logs remain under `issue151-1024-killshot/`, but they are not
evidence for the final candidate and are excluded from the merge decision.

## Reproducible A/B protocol

Baseline and candidate production libraries were built from fresh detached
worktrees with identical commands:

```bash
TAPID_BENCH_ROOT=/data/ljy/issue151-rowgroup-bench \
  TAPID_REPO=/data/ljy/software/gpu_daemon \
  TAPID_WORKTREE_ROOT=/data/ljy/worktrees \
  scripts/bench/buildlib.sh issue151base \
  3846b2979f27aab7281883a0190cde1971720650

TAPID_BENCH_ROOT=/data/ljy/issue151-rowgroup-bench \
  TAPID_REPO=/data/ljy/software/gpu_daemon \
  TAPID_WORKTREE_ROOT=/data/ljy/worktrees \
  scripts/bench/buildlib.sh issue151cand-balanced \
  22ff8f4eb7e2b10c1de63147af17fbda0c48ed1f
```

| arm | commit | library SHA-256 |
|---|---|---|
| base | `3846b2979f27aab7281883a0190cde1971720650` | `cad4bc6da03a2ac5c7b5a375d63571477723d319932dfd1ca902d70b47ff44fe` |
| candidate | `22ff8f4eb7e2b10c1de63147af17fbda0c48ed1f` | `18a811554946ca207461ba8b1894d16159a18630d2aeaf3fdb0b4838d97837be` |

Every comparison used three rounds interleaved inside one reservation via
`scripts/bench/runint.sh`. Arm order rotated each round; every arm had one
warmup and one measured repeat with a hard timeout. The full `run.log` and JSON
report for every arm are retained. Only the library changed; both arms used the
base worktree's Python harness.

The invocations were:

```bash
# 1024 tokens
PROMPTS=/data/ljy/issue136-waitlist-scan-bench/prompts-1024.json \
REFDIR=/data/ljy/issue136-waitlist-scan-bench/reference-1024 \
ARMTMO=900 scripts/bench/runint.sh issue151-1024-balanced 0 3 \
  base=/data/ljy/issue151-rowgroup-bench/libs/issue151base.so \
  candidate=/data/ljy/issue151-rowgroup-bench/libs/issue151cand-balanced.so

# 64 and 4 tokens
ARMTMO=420 scripts/bench/runint.sh issue151-64-balanced 2 3 \
  base=/data/ljy/issue151-rowgroup-bench/libs/issue151base.so \
  candidate=/data/ljy/issue151-rowgroup-bench/libs/issue151cand-balanced.so
ARMTMO=420 scripts/bench/runint.sh issue151-4-balanced 0 3 \
  base=/data/ljy/issue151-rowgroup-bench/libs/issue151base.so \
  candidate=/data/ljy/issue151-rowgroup-bench/libs/issue151cand-balanced.so
```

All invocations also set `TAPID_BENCH_ROOT`, `TAPID_HARNESS_TREE`, and
`TAPID_ARTIFACTS` to the paths recorded above.

## 1024-token kill shot

| arm | round 0 | round 1 | round 2 | median | min | max | spread | `rel_rms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 11.5634 s | 10.7549 s | 11.2846 s | **11.2846 s** | 10.7549 s | 11.5634 s | 7.17% | 0.019233005 |
| candidate | 11.8165 s | 11.4805 s | 11.5701 s | **11.5701 s** | 11.4805 s | 11.8165 s | 2.90% | 0.019233005 |

Median change: **+2.53% (slower)**. Paired candidate changes were +2.19%,
+6.75%, and +2.53%. The candidate did not win any paired round.

## 64-token correctness/control

| arm | round 0 | round 1 | round 2 | median | min | max | spread | `rel_rms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 3.1916 s | 3.4757 s | 3.4710 s | **3.4710 s** | 3.1916 s | 3.4757 s | 8.18% | 0.004228761 |
| candidate | 3.2482 s | 3.6023 s | 3.5789 s | **3.5789 s** | 3.2482 s | 3.6023 s | 9.90% | 0.004228761 |

Median change: **+3.11% (slower)**. Paired candidate changes were +1.77%,
+3.64%, and +3.11%. Correctness was identical in all six runs.

## 4-token no-op control

At four tokens only one row list is live, so the set-bit rank has no choice to
change.

| arm | round 0 | round 1 | round 2 | median | min | max | spread | `rel_rms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 2.7384 s | 3.0058 s | 2.8527 s | **2.8527 s** | 2.7384 s | 3.0058 s | 9.38% | 0.003905663 |
| candidate | 2.8692 s | 2.7499 s | 3.0531 s | **2.8692 s** | 2.7499 s | 3.0531 s | 10.57% | 0.003905663 |

The raw median is +0.58% for the candidate, far below the 9.4-10.6% arm
spreads. Paired changes were +4.78%, -8.52%, and +7.03%, reversing sign on a
path where the selector is functionally identical. This is noise, not a
repeatable patch-caused regression.

## Interpretation

The patch proves that row-list scheduling order can be changed safely, but the
final balanced experiment rejects the proposed end-to-end optimization: simply
placing equal column tiles from different row groups concurrently does not turn
their logical weight rereads into a wall-time win. It does not establish actual
DRAM bytes because the node forbids the required counters. A deeper kernel that
explicitly stages one weight tile across multiple row fragments remains a
separate hypothesis with different accumulator and register-pressure tradeoffs.
