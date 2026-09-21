# Issue 172 Prefill Optimization Stack Design

## Objective

Turn issue #172 into a sequence of independently reviewable, stacked performance
changes. Each step gets its own branch and pull request. The first branch starts
from `vllm_qwen3-6-27B_dev`; every later branch starts from the previous branch's
HEAD and targets that previous branch until the stack is merged in order.

The stack must improve Qwen3.6-27B prefill without regressing decode or the
existing small-batch advantage. Performance claims require interleaved A/B data,
not unpaired before/after runs.

## Baseline and performance regimes

The post-#175 L20X baseline is:

| Tokens | TAPID | Transformers FP32 | TAPID / HF |
|---:|---:|---:|---:|
| 4 | 0.111 s | 0.225 s | 0.50x |
| 32 | 0.420 s | 0.228 s | 1.84x |
| 64 | 0.805 s | 0.230 s | 3.50x |
| 1024 | 6.731 s | 1.329 s | 5.06x |
| 10000 | 74.552 s | 12.244 s | 6.09x |

Two regimes need different treatment:

- 4--64 tokens are sensitive to job granularity, SOP handoff, issuer gaps, and
  dependency-chain utilization.
- 1024--10000 tokens are dominated by GEMM body throughput and memory staging.

The optimization stack must preserve this distinction. A scheduler improvement
is not accepted as a long-prefill solution, and a faster large GEMM is not
accepted if it regresses the thin/small-batch path.

## Stack topology

| Order | Branch | Pull-request base | Deliverable |
|---:|---|---|---|
| 1 | `codex/issue-172-profile-non-gemm` | `vllm_qwen3-6-27B_dev` | Non-GEMM body and critical-path profiling |
| 2 | `codex/issue-172-non-gemm-tiling` | branch 1 | Pointwise batching and reduction-width tiling |
| 3 | `codex/issue-172-issuer-handoff` | branch 2 | Evidence-driven handoff/gap reduction |
| 4 | `codex/issue-172-gdn-chunked-scan` | branch 3 | Algorithmic GDN scan parallelism |
| 5 | `codex/issue-172-remove-legacy-tiling` | branch 4 | Legacy tile-strategy-plane removal |

Every branch is pushed before the next one is created. Each PR description must
state its base branch, the preceding PR, measured scope, and whether it changes
numeric accumulation order.

The staged GEMM work from issue #171 is owned by another developer and is not a
dependency of branches 1--5. Do not duplicate or cherry-pick that work. Once its
PR has merged, create a separate integration checkpoint on top of the then-current
stack, rerun the GEMM body benchmark, regenerate the GEMM crossover table, and
resolve any overlap in `qwen_tiling.cuh`. Its absence does not block non-GEMM or
scheduler work.

## PR 1: non-GEMM profiling

### Purpose

Make the remaining performance decisions measurable. Extend the existing
`op_body_bench` and core profile reporting so non-GEMM WorkerOPs can be compared
using the same vocabulary as GEMMs.

### Measurements

For every supported non-GEMM operation and job shape, record:

- rows and columns per job;
- jobs per stage and per request;
- median body microseconds per job;
- stage wall time and aggregate CTA-seconds;
- active-worker count or occupancy proxy;
- ready-to-issue, stamp-to-first-job, and last-job-to-next-issue gaps when the
  data comes from an end-to-end profile;
- failure count and enough metadata to reproduce the run.

The benchmark interface should accept operation and shape selections rather than
hard-coding one production shape. Unsupported operation/shape combinations must
fail explicitly instead of producing a zero-time row.

### Boundary

This PR adds measurement capability and tests only. It does not change production
tiling, WorkerOP arithmetic, or scheduling policy. That keeps the baseline usable
by every later PR.

Another agent is concurrently producing the multi-batch throughput baseline and
may add Markdown and Python artifacts to the original checkout. PR 1 must not edit
or copy partially written versions. At PR 1 closeout, inspect the completed files,
review their diff, run their tests, and include all stable throughput-baseline
artifacts in this PR.

## External checkpoint: staged 128x128 GEMM

Issue #171's owner will rebase the software-pipelined staged GEMM onto the
post-#175 dynamic-tiling bodies. This stack does not implement it. After that PR
merges, re-measure body costs and replace the staged entries in the Qwen cost
table so the thin/staged crossover is selected from current L20X data.

Status at 2026-09-21: issue #171's PR #178 merged as commit a349311. It did not
touch `models/sop/qwen3_6_27b_dense/qwen_tiling.cuh`, and `CostDrivenGemmTiling`
still prices the staged 128x128 body at the pre-#178 `r128c128` entries recorded
2026-09-18, so the re-measurement is now owed and the thin/staged crossover is
being selected from stale data until the table is regenerated. Two facts this
design anticipated did materialise: #178 raised
`tapid::capacity::kWorkerSmemBytes` from 40960 to 57344 (40 KiB to 56 KiB), and
the stack rebases onto #178 with zero conflicts.

The implementation must resolve the current 40 KiB worker shared-memory contract
against the earlier 56 KiB design. Increasing the contract is allowed only with
measured occupancy and daemon-residency evidence. The PR must document carveout,
register count, active CTAs, and any descriptor-bound changes.

FMA order remains unchanged in this PR. Tensor Core, TF32, and reduced-precision
accumulation are follow-up work because they require an explicit tolerance.

## PR 2: non-GEMM tiling

This PR has two production changes backed by PR 1 measurements:

1. Batch more rows into overhead-bound pointwise jobs, especially
   `gdn_scan_prep` and `gdn_conv_silu`, until body work clearly dominates the
   approximately 20 microsecond acquire/decode/retire cost.
2. Add a WorkerOP-descriptor reduction width for per-head reductions such as
   `gdn_gate_norm` and `qk_norm_rope`. A legal tile spans an integer number of
   reduction units. The fixed `StageDirective` wire ABI does not change. A new
   descriptor or ABI contract does not land without at least one production
   consumer and a measured change in job geometry (job count or concurrent CTAs)
   attributable to it; shipping the descriptor, validating it in core, and
   returning full width from every production tiling policy leaves the mechanism
   with no consumer and the original problem untouched, and is a rejection even
   though every written contract is satisfied.

The core validates the descriptor contract; SOP tiling chooses the rectangle;
WorkerOP bodies remain unaware of scheduler internals. Completion topology,
RowStripe dependencies, and list-group capacity are validated at registration or
graph-build time.

`gdn_scan` is explicitly excluded because changing its column width does not
increase its 48-heavy-tile parallelism.

## PR 3: issuer handoff

Use the trace points added or exposed by PR 1 to identify the dominant part of:

1. issue/stamp to first worker start;
2. last worker completion to the next issue.

Only the confirmed dominant component is changed. Existing collective scoreboard
initialization is treated as already optimized and is not rewritten without new
evidence. Candidate areas include reserved-set claim, graph frontier publication,
and SBW park/promotion. Each hypothesis gets an isolated A/B test.

The expected benefit is primarily at 4--64 tokens. This PR must not claim to
solve the 1024--10000 token gap.

## PR 4: chunked GDN scan

Introduce sequence chunks so more than the fixed 48 value-head jobs can carry the
heavy scan work. The design must define chunk input state, chunk output state,
merge order, and completion semantics before production code changes. The design
must also state, and the PR must measure, how many heavy scan jobs are in flight
simultaneously before and after the change. Before the change that number is the
fixed 48 value-head jobs. A change that does not raise it is not a chunking win
regardless of what else it achieves: a strictly sequential chunk chain satisfies
the chunk input/output state, merge-order, and completion-semantics requirements
above while adding zero parallelism, and is rejected on that ground.

Because scan regrouping can change numeric order, this PR has its own correctness
contract. Bit identity remains preferred; if impossible, a tolerance is agreed
and recorded before implementation. The unchunked path remains available until
the new path passes full-model and boundary-shape validation.

## PR 5: remove the legacy tile-strategy plane

Remove the old `REGISTER_TILE_STRATEGY` path only after all production and
compatibility consumers use `SopTiling`/`StageTilingFn`. Migrate host graph
construction, `set_pipeline` compatibility, tests, registry dumps, source
contracts, and documentation before deleting the legacy types and tables.

This is an architecture cleanup with no performance claim. It is isolated from
the performance PRs so regressions are attributable and the cleanup can be
reviewed mechanically.

## Data flow and ownership

The intended production ownership remains:

1. the SOP's registered stage tiling chooses a job rectangle from realized rows,
   columns, inner dimension, and worker count;
2. the core validates that choice against the WorkerOP descriptor and graph/list
   capacity;
3. the graph runtime derives jobs from the validated shape;
4. the WorkerOP executes the rectangle without inspecting scheduler policy;
5. profiling observes the same rectangle and operation descriptor but does not
   influence production choices.

This separation is required for every PR. Benchmark-only metadata must not enter
the production wire ABI.

## Verification and acceptance

Every performance PR must provide fresh evidence for:

- interleaved A/B at 4, 32, 64, 1024, and 10000 tokens with at least four measured
  repetitions where runtime permits;
- per-op job counts, median microseconds/job, stage wall time, and critical-path
  attribution;
- correctness against the current reference artifacts;
- no regression in decode/small-batch latency;
- focused unit/source-contract tests plus the repository's host tests;
- single-GPU gates and `scripts/run_gates.sh --arch sm_89` on the GPU node;
- the 4-GPU sweep when the change can affect multi-pipeline scheduling or shared
  core behavior.

Benchmark reports record commit, library hash, GPU, CUDA, relevant compile flags,
warmups, repetitions, and raw output paths. A PR is not declared faster from a
single unpaired run. A performance PR whose interleaved A/B lands inside
run-to-run noise either withdraws the change or converts the PR to a recorded
refutation. Shipping production code while adding "no causal speedup claim is
made" is not an outcome: the change is reverted or written up as a refutation.
The repository already records refutations in `docs/superpowers/specs/`, e.g.
`2026-08-23-kill-128-row-tile-padding-results.md` and
`2026-08-24-kloop-staging-and-doorbell-results.md`; a losing PR follows that
convention.

## Throughput follow-up

Single-prefill latency and serving throughput remain separate metrics. The GPU
node evaluation should cover concurrent requests, TTFT, decode ITL, tokens/s, and
requests/s at 1/2/4 GPUs. Public vLLM 14--24x throughput figures are context, not
acceptance evidence for this model and hardware.

The reference matrix should eventually include strict FP32, TF32, and BF16 paths.
The current strict-FP32 Transformers comparison remains the stable numerical
baseline while reduced-precision production paths are developed.
