# Issue #172 PR4: chunked GDN scan plan

> Execute on `codex/issue-172-gdn-chunked-scan`, stacked on PR3.

## Goal

Split the Gated DeltaNet prefill scan into row chunks so the scheduler can
issue more than one job per value-head while preserving the exact sequential
recurrence. This PR changes the scan's job geometry and synchronization only;
it does not regroup tokens or change floating-point arithmetic order.

## Correctness contract

- A scan job owns one row interval `[row_beg, row_end)` and one or more
  complete value-head column groups. The interval size is at most
  `kGdnScanChunkRows` (32), subject to the global list/job capacity envelope.
- The state sidecar is stored in the unused physical tail of the scan output
  slab. Its logical shape is `[NV, DV, DK]` plus one acquire/release epoch word
  per value head. It is not part of the logical output extent and is never
  consumed by later SOP stages.
- Chunk `c=0` starts from the zero state. The dynamic graph publishes row
  chunks in order, and every later chunk additionally waits for the
  previous chunk's per-head epoch, loads exactly that state, runs the original
  token loop in increasing row order, stores the final state, fences, and then
  publishes the execution generation. A later chunk can therefore start on a
  different worker CTA without changing recurrence order.
- The existing recurrence body remains unchanged inside a chunk:
  `S*=exp(g)`, `kv=S@k`, `delta=(v-kv)*beta`, `S+=k outer delta`, `o=S@q`.
  The z pass is chunk-local and keeps its existing column mapping.
- If the output tail cannot hold the sidecar, or a legacy/raw body context has
  no execution generation, the body retains the original full-row path. The
  production and reduced GDN fixtures must use the sidecar path.

Acceptance requires all reduced GDN E2E cases and boundary row counts to match
the existing reference within the current FP32 comparison tolerance, with no
trace drops or wraps. The implementation must not claim a speedup until an
interleaved before/after measurement is complete.

## Task 1: failing contracts first

- Add Python source contracts for the chunk constant, sidecar state/epoch
  protocol, `TileCtx` execution generation, and the GDN tiling registration.
- Update the runtime-shape contract to accept a partial-row `Sequence` choice;
  row-striped sequence stages use one ordered list per chunk, while the
  default/full-barrier sequence still spans all rows in one list.
- Run the focused tests before implementation and record the expected failure.

## Task 2: implement chunk geometry and state handoff

- Add `execution_generation` to `ScoreBoard`, increment it in
  `InitScoreboard`, and copy it into `TileCtx` without changing `Job` size.
- Let `ResolveStageShape` represent row-striped chunked `Sequence` stages and
  add same-stage list chaining in the dynamic graph.
- Add `GdnScanTiling` with 32-row chunks and 128-column tiles, and register it
  for all four GDN SOP variants.
- Extend `GdnScanBody` to accept nonzero `row_beg`, use the output-tail
  sidecar with atomic-ref acquire/release epochs, and preserve an unchunked
  fallback when the sidecar contract is unavailable.

## Task 3: verify and measure

- Run focused Python/source tests, `git diff --check`, runtime-shape and graph
  builder tests locally.
- On `gpu_node`, build and run runtime shape, graph builder/runtime, qwen kernel,
  core profile, and reduced GDN E2E tests. Add explicit boundary rows around
  1, 32, 33, and 257 where the harness permits it.
- Rebuild the profile shim and run paired 4/32/64-token E2E with four repeats.
  Require correctness, zero dropped/wrapped records, and complete profile
  accounting. Report latency as evidence only.

## Task 4: record and stack

- Add PR4 Markdown/JSON evidence with the state layout, commands, hashes,
  correctness results, job counts, and any measured comparison.
- Commit, push `codex/issue-172-gdn-chunked-scan`, create a ready PR targeting
  PR3, attach it, update issue #172, then create the PR5 branch immediately.
