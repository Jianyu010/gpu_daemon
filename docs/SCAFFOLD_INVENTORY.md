# Scaffold consolidation — 2026-08-21

Record of a workbench audit and cleanup. Before this, the issue #121/#122
measurement work was spread across 36 local branches, 24 worktrees, two dirty
trees, and a pile of loose shell scripts in a remote home directory. This file
says what was found, what landed, and where the rest went.

## What was wrong

**The per-SOP profiler was not on `vllm_qwen3-6-27B_dev`.** PR #129 (the
CTA-parallel `InitScoreboard` reset, PreIssue −93%) was merged, but the
instrument its numbers were produced with was not. It sat on two
pushed-but-never-proposed branches since 2026-08-19. The dev branch carried the
fix with no trace of the measurement that found it.

**`golden/real/` was gitignored with no recipe.** Merged tools —
`qwen36_prefill_core_profile.py`, `qwen36_per_sop_profile.py` — take
`--reference-dir` and `--prompts` pointing into it, so they looked portable
while depending on 73 MB of data that existed on exactly one machine. Nothing
in the repo said so.

**343 commits existed on no server.** Five issue #122 probe branches had never
been merged anywhere and had no remote ref.

**Two trees held uncommitted work.** A 324-line per-op ablation harness
locally, and 73 lines on gpu_node.

## What landed

| PR | What |
|---|---|
| [#131](https://github.com/Jianyu010/gpu_daemon/pull/131) | The per-SOP profiler, merged onto #129 |
| [#132](https://github.com/Jianyu010/gpu_daemon/pull/132) | `golden/real` provenance + the prompt files now tracked |

### #131 — the per-SOP profiler

Merging required resolving 9 hunks in `src/scheduler_daemons.cu`: the profile
branch carried its own copy of the CTA-parallel `InitScoreboard` reset that
#129 had landed upstream independently. Same optimization, different comment
wording. Every comment-only hunk took the upstream side; every probe hunk took
upstream's comment plus the branch's `#ifdef TAPID_TEST_CORE_PROFILE` blocks.

Net **+112 / −0** on `src/scheduler_daemons.cu`, every added line inside a
profile guard, so production codegen is unchanged.

The instrument adds: schema **2 → 4**; `CORE_PROFILE_WORKER_SAMPLE_RATE`
**8 → 1** (all worker timing slots populate instead of 1/8-sampled); four
PreIssue sub-buckets (`preissue_reserved_claim`, `preissue_init_scoreboard`,
`preissue_threadfence`, `preissue_other`) — the split that localized the #129
win; the all-workers-idle probe; `peak_active_workers`; worker phase breakdown
(`dequeue_to_dispatch` / `body` / `retirement` / `r2d`); the `sopgate_profile`
build set and its `sop-gate-profile-test` target; python cases `mlp` and
`final_norm`; `--repeats` on the per-SOP runner.

### #132 — `golden/real` provenance

The prompt files are now tracked — 855 B and 6.5 KB, and they are the input
that determines every capture. `.gitignore` switched from ignoring the
directory to ignoring its contents with three explicit exceptions, verified
with `git check-ignore`; every `reference/` tree stays ignored.

`golden/real/README.md` records the checkpoint snapshot id, the capture
environment, and the `gpu run` invocation that regenerates a reference. Two
traps are written down there: the issue #122 prompt file is a **sibling** of
the reference directory rather than a child (the tools README documents a path
that does not exist), and `--prompts` silently defaults to a *different*
tracked 10-prompt set; and `manifest.prompts_sha256` hashes the parsed JSON
list, not the file bytes, so `sha256sum` never matches.

## Where the rest went

Nothing was deleted without a restorable copy first.

| Archive | Contents |
|---|---|
| `~/Archives/gpu_daemon-orphan-branches-2026-08-21.bundle` (12 MB) | All 19 branches holding the 343 commits that were on no server. `git bundle verify` reports a complete history; restore with `git fetch <bundle> <branch>` |
| `~/Archives/issue122-harness-and-results.tgz` (3.0 MB, 250 entries) | The gpu_node measurement harness and the result JSONs behind merged #124 / #127 / #129 — `ab_run.sh`, `build_ab.sh`, `build_prof_ab.sh`, `build_40w.sh`, `combo.sh`, `gates_ab.sh`, `persop_reps.sh`, `parse_ab.py`, `parse_40w.py`, `persop_tables.py`, `reps_tables.py`, `fullpipe_worker.py`, `probe64.py`, plus `issue122_ab/` and `issue122_prof/`. Binaries excluded |
| `~/Archives/stash-patent-docs-wip-2026-08-21.patch` (21 KB) | The one stash — 138 lines of `doc/tapid_full_project_breakdown{,_zh}.md` edits |
| [`archive/perop-fullbarrier-ablation`](https://github.com/Jianyu010/gpu_daemon/tree/archive/perop-fullbarrier-ablation) | The per-op SOP + FullBarrier ablation, committed as-is and pushed. Deliberately not merged — see below |

### The perop ablation, and why it is not merged

It runs one reduced-width GDN+MLP layer two ways: fused (the production
7-stage + 3-stage SOPs) versus 10 single-stage SOPs, one per WorkerOP, all
`dep=FullBarrier` — simulating kernel-per-op dispatch on the megakernel
substrate. The wall-time delta isolates per-op stamp/issue cost plus the
absence of cross-stage promotion, which is the substrate's core value claim
measured directly.

It is unfinished. `perop` is registered in no Makefile target and no SOP
registry, so `perop_sops.cu` never compiles. `run_case()` was changed to return
`(ok, detail, wall_ms)` but two call sites in
`python/tests/test_bench_runtime_shape.py` still unpack two values. The
ablation has never been run. The branch commit message lists all three.

The gpu_node dirty tree needed no archive: `N_DAEMON_BLOCKS = 8`, the
JobPromoter role, and `tests/waitlist_contention_bench.cu` with its make target
are all already in `vllm_qwen3-6-27B_dev` via PR #125. It was superseded work.

## Resulting state

Both checkouts sit on `vllm_qwen3-6-27B_dev` @ `87f153f`, clean, no extra
worktrees, no stashes.

| | before | after |
|---|---|---|
| local branches | 36 | 2 (`vllm_qwen3-6-27B_dev`, `main`) |
| local worktrees | 24 | 1 |
| local stashes | 1 | 0 |
| gpu_node repos / worktrees | 8 repos, 12 worktrees | 1 repo, 1 worktree |
| gpu_node disk | 4.4 GB | 486 MB |

`golden/real/` on gpu_node (81 MB) was deliberately preserved — regenerating it
needs a GPU reservation and a ~90-minute capture. Cleanup used
`git worktree remove` and targeted `rm`, never `git clean -x`, precisely
because that would have taken it.

Verified after resync on gpu_node (L20X, CUDA 13.0, `sm_89`), post `make clean`:
`tapid-pyshim`, `tapid-profile-pyshim`, and `sop-gate-profile-test` all rc=0.

## Not done

**Gates were not run.** At cleanup time all 8 GPUs were reserved and
`/proc/loadavg` was 115.66 — per issue #65 the host-command gates time out
under exactly that load, so a run would have produced false failures rather
than signal. #131 rests on the `#ifdef` argument (production codegen provably
unchanged) plus the fact that the same content had already run end-to-end on
2026-08-19/20. **A gate run on an idle, reserved node is still owed.**

**The measurement harness was archived, not imported.** Bringing it into
`scripts/bench/issue122/` was considered and declined. It encodes methodology
recorded nowhere else — one-reservation comparability, `/proc/loadavg` before
every run, N=6 against the 1-in-3-flaky movement gate (issue #74), and
`fullpipe_worker.py`'s finding that the 1-step per-SOP harness understates
`InitScoreboard` ~3× and is the wrong instrument for the production regime.
It is in the tarball if that call is revisited.

**Remote branches were not pruned.** `origin` still carries the merged and
superseded branches (`perf/issue122-preissue-profiled`,
`claude/issue122-per-sop-profile`, `optimize-jobissuer-pre-issue`,
`feat/issue122-per-sop-profiler`, `docs/golden-real-provenance`,
`fix/issue127-jobpromoter-shared-probe`, `debug-vllm-branch`, and others).
Deleting them affects the shared repository, so it was left as a separate call.
