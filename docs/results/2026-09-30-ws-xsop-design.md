# ws-xsop — issue SOP n+1 before SOP n completes (DESIGN STUDY, no core change)

Branch `claude/ws-xsop` (from `origin/claude/worker-size`). Session prompt:
`docs/superpowers/prompts/2026-09-30-hplaptop-ws-xsop.txt`. Owner-decision architectural
topic: a written design + evidence for hiding the SOP boundary's serial issue cost by issuing
the successor SOP ahead of the predecessor's completion and releasing its jobs on completion.
**No scheduler/core behaviour is changed; no code ships.** Every claim about existing code is
marked `VERIFIED` (read in code) or `ASSUMED`, and carries `file:line`.

## Summary

- **status: DONE.** Design study complete; no measurement run was opened (all numbers the design
  needs already exist in read-only evidence — see "Method").
- **Q1 (dependency).** The JobIssuer's serial per-SOP work splits into a **plan half** (~80 µs, a
  pure function of pc + rows/cols, computable from the predecessor's *issue-time* extents) and a
  **publish half** (~72 µs, bound to the predecessor COMPLETION by three shared-mutable-state
  hazards: (1) the per-request `ScoreBoard`+`DynamicGraphInstance`+`NodeRuntime` are overwritten by
  `InitScoreboard`/`InitDynamicBatch`, (2) the ledger slab statuses/roles (WAR: n+1's sink reuses a
  slab n still reads), (3) the predecessor's sink is published `B_READY` only in `CleanupTail`).
  See Q1 table (scheduler_daemons.cu:2149-3558, workers.cu:216-397, graph_orchestration.cu:18-171).
- **Q2 (mechanism).** Issue ahead into **parity-swapped publish surfaces** (a 2-slot `NodeRuntime`
  + a 2nd `DynamicGraphInstance` per request, plus interval-colouring depth +1 to kill the WAR),
  park n+1's stage-0 lists behind a **cross-SOP dependency counter** initialized to n's job total;
  `CleanupTail(n)` releases it with **one `fetch_sub`** folded into the existing node-completion
  retire (workers.cu:368-370, graph_orchestration.cuh:179-185). Saving bound: **129 × (122.4 + 17.5)
  ≈ 18 ms per T=1 request (≈ 27 % of 67 ms)**.
- **Q3 (intermediate).** A correctly-keyed plan memo (fix H6's 1-entry-per-pc thrash → 2-way set keyed
  by `(pc, rows)`): hides only the plan half, ≈ **80 µs/SOP ≈ 10 ms per T=1 request**.
- **Q4.** Arithmetic, risks, and a 4-stage implementation plan with the existing gates
  (`scripts/run_gates.sh`, `sop_test`, pipeline tests) and the acceptance rules.
- **branch / final commit:** `claude/ws-xsop` (see 进度记录).
- **evidence:** none produced (measurement-free); referenced read-only evidence:
  `/data/ljy/sb-issmark/`, `/data/ljy/sb-planmemo/`, `/data/ljy/sb/h6warm/`, `/data/ljy/sb/base/ref`.

## Method, verification level, and evidence provenance

This is a design study; the numbers it consumes are already measured. **No new `gpu run` was
opened** (queue wait is hours and every number the arithmetic needs is present in the referenced
read-only evidence). Explicit provenance below; each citation gives both the doc path (readable
locally via `git show`) and the read-only gpu_node evidence dir.

- Boundary accounting 190 µs = CleanupTail 31.8 + issuer source-wait 17.5 + issuer serial 122.4 +
  pickup 4.2, T=4 ≈ 195 µs — `git show origin/claude/sb-issuer-marks:docs/results/2026-09-29-sb-issuer-marks.md`
  §"Full-boundary accounting", evidence `/data/ljy/sb-issmark/`. VERIFIED (spot-checked there).
- Per-checkpoint issuer work table (used by Q1/Q3/Q4) — same doc §"Issuer serial (thread 0)"; by-node
  class §"By node class". VERIFIED (measured).
- Issuer idle ≈ 427 µs/SOP at T=1 — `docs/results/2026-09-29-small-batch-single-card.md` §"Line 3
  recommendation"; H6 outcome (−1.9 ms warm single-T, hits 2967/258 thrash at interleaved T) —
  `git show origin/claude/sb-plan-memo:docs/results/2026-09-29-sb-plan-memo.md`. VERIFIED (measured).
- Production T=1 ≈ 67 ms, 129 SOP boundaries per request — `docs/results/2026-09-29-small-batch-single-card.md`
  §"Where T=1/T=4 time goes after v5c" (v5c T=1 67.4 ms) and §"sb-issmark" (129 SOPs).
- Code under study (read in this worktree): `src/core/device_side/daemon/scheduler_daemons.cu`
  (`JobIssuer`, `CleanupTail`, source/sink/ledger claim), `src/core/device_side/worker/workers.cu`
  (`PersistentCore`), `src/core/device_side/daemon/graph_orchestration.cu` +
  `include/core/device_side/daemon/graph_orchestration.cuh` (`InitDynamicBatch`/`AcquireDynamicJob`/
  `RetireDynamicJob`), `include/core/shared/buffer_types.cuh` (`DataBlock`/`ScoreBoard`/statuses),
  `include/core/shared/{config,capacity}.cuh`.

A note on honesty: the per-line *attribution inside* each issuer block is the sb-issmark author's own
HYPOTHESIS (unverified); the block *boundaries and totals* are VERIFIED measurements, and my design
works at the block granularity, so unverified attribution does not affect the conclusions.

---

## Q1 — exactly which JobIssuer steps for SOP n+1 depend on SOP n COMPLETED

The issuer loop is `JobIssuer()` `scheduler_daemons.cu:2069`, outer spin at `:2149`; the serial
(thread-0) work spans `:2151-3011`, the collective tail `:3029-3558`. The completion of SOP n is the
completing worker CTA's `CleanupTail` (`:3683`), entered from `PersistentCore` when
`RetireDynamicJob` reports the node-level verdict (`workers.cu:368-390`; the final retire bumps
`graph.jobs_finished_total` and returns `== jobs_expected_total`,
`graph_orchestration.cuh:193-195`).

"Can run early" means: computable as soon as **n is issued** (n's `token_row_n/token_col_n`, the
extents n produces, are stamped at n's *issue*, not n's completion — `scheduler_daemons.cu:2976-2985`),
because the successor's input rows/cols = n's output rows/cols.

| # | JobIssuer step | code (scheduler_daemons.cu unless noted) | depends on | run early? | must NOT publish early |
|---|---|---|---|---|---|
| 1 | source claim (`ClaimPipelineSource`→`FetchHighestPcReady`) | `:2268`, `:1294`, `:1353-1357`, `:1038-1148` | n's sink `B_READY` (set by `CleanupTail` at `:3912`) | **no** | n/a (it *is* the wait) |
| 2 | SOP recipe (`SopFor`+`SopTilingFor`) | `:2315-2327` | program `pc→node_kind` only | **yes** | — |
| 3 | gather count/claim (`ClaimGatherInputs`) | `:2369-2384` | source READY (completion) — trivial (`=1`) for the single-sink Qwen paths | no | — |
| 4 | pinned-source lease (`OpenPinnedSource`) | `:2398-2407` | dormant (`n_pinned==0` for Qwen) | yes | — |
| 5 | graph/colour flags + combine detect | `:2413-2497` | program (SOP fetch/fanout) | yes | — |
| 6 | budget admission (`TryReserveWorkBudget`) | `:2499-2504` | **batch-entry only** (`frontier.entry_source`); intra-batch advance holds the ledger | n/a per-SOP | — |
| 7 | sink claim (`ClaimPipelineSink`→`GraphReservedSink`) | `:2560-2572`, `:1713-1724`, `:1499-1519` | a **Spare** slab in the bound ledger = n's spare-ified source (`CleanupTail` `:3870-3879`) — **WAR** | **no** | flip to `B_FILLING` only after n drained the slab |
| 8 | sink meta copy + `StampOutputPc` + `FetchScoreBoard` | `:2594-2636` | the (parked) board is free — same request's board | no | pc_out / board handshake |
| 9 | tile-plan loop (`WorkerDescFor`/`ComputeStageExtent`/tiling/`ResolveStageShape`) | `:2673-2744` | program + **rows/cols known at n issue** | **yes** | tile choice/`RuntimeStageShape` (harmless, but see below) |
| 10 | reserved-set bind (`BindEntry/Mid`+`BindNodeWorkSlabs`+fanout claim) | `:2765-2817`, `:1746-1804`, `:1472-1494` | ledger roles/statuses = completion (n source spare-ified) | **no** | slab `Source/Sink/Scratch` roles |
| 11 | window bookkeeping + trace `Issue` + L/P sched state | `:2882-2963` | completion (trace order, mode state) | no | trace events / mode-latch |
| 12 | final rows/cols + `__threadfence_system()` | `:2964-3004` | completion | no | visibility fence |
| 13 | collective `InitScoreboard` | `:3029`, `:1994-2048` | a board that is not mid-flight | **no** | `in_use=2`, counters |
| 14 | `NodeRuntime` publish + `InitDynamicBatch` + input/recv publish | `:3044-3118`; init `graph_orchestration.cu:18-171` | **the shared board/graph is free** | **no** | frontier/lists/`proto[]` (workers read them) |
| 15 | `in_use=1` release-publish | `:3512-3515` | completion | **no** | the workers' "claimable" gate |
| 16 | per-stage prototype stamp (`DecodeStageJob`+operand/weight resolve) | `:3144-3505` | operand *pointers* = slab table (completion); ABI fields/weights = program | **partial** | `NodeRuntime.proto[]` |

### The five completion-bound hazards (all VERIFIED by reading code)

1. **Shared `DynamicGraphInstance`.** Every request's `ScoreBoard.dynamic_graph` points at one
   `DynamicGraphInstance` (`buffer_types.cuh:1077`; allocated 1:1 per board, `device_agent.cu:902-913`).
   `InitDynamicBatch(n+1)` zeroes `lists[]`/`frontier` and rewrites them (`graph_orchestration.cu:30-45,
   48-171`), while n's workers are simultaneously pulling `AcquireDynamicJob` off those very lists
   (`workers.cu:260-264`; `AcquireDynamicJob`/`RetireDynamicJob` `graph_orchestration.cuh:140-196`).
   Publishing n+1's graph into the same instance is a read-after-write race. **ASSEMBLED-FACTS derivation:
   a second instance is required.**
2. **Shared `NodeRuntime[sb_idx].proto[]`.** Workers derive each job from
   `s_j = node_rt[sb_idx].proto[group_idx]` (`workers.cu:277`); n+1's stamp fills the same `proto[]`
   (`scheduler_daemons.cu:3444-3449`) and `StageRuntime` (`:3044-3062`). n's workers would read n+1's
   operands.
3. **WAR on the source slab.** n+1's sink is `GraphReservedSink`'s colour-resolved slab = one of the
   ledger's idle `Spare` slabs (`scheduler_daemons.cu:1507-1518`, `:1423-1441`). The only slab that
   becomes `Spare` during the batch is **n's source**, spare-ified in `CleanupTail` (`:3870-3879`).
   Reusing it before n's workers finish reading it corrupts n. There is exactly one such slab in play
   at any step (`M_MAX=4` colouring, `config.cuh:240`), so two live SOPs require **colour depth +1**.
4. **Sink publication is the source claim.** n+1's source is n's sink, which is only published
   `B_READY` by `CleanupTail(n)` (`:3903-3914`). This is the direct predecessor-completion dependency
   (the "issuer source-wait 17.5 µs" and the ~427 µs idle before it).
5. **`in_use` is the single claimable gate.** Workers only touch a board whose `in_use==1`
   (`workers.cu:256-258`); `JobIssuer` sets it last (`:3512-3515`) and `CleanupTail`/`ScoreBoardParkBound`
   park it (`:3903`, `:3600-3618`). One `in_use` per board ⇒ one live SOP per board ⇒ two SOPs need two
   boards (or a second "claimable" token).

### What is NOT a per-SOP completion dependency (VERIFIED)

- **work budget**: charged once at batch admission (`frontier.entry_source` gate, `:2499-2504`) and
  returned once at terminal/left-device (`ReleaseReservedSetToCleaned`, `:1868-1896`); mid-pipeline
  `DropSurplusReserved` (`:1811-1838`) only shrinks the *held* peak. So budget does not serialize two
  SOPs of the same request.
- **scoreboard slot**: within one request the SAME board is parked/reused every SOP
  (`ScoreBoardParkBound` keeps `in_use=1`, `:3600-3618`; `FetchScoreBoard` for mid-pipeline returns
  `this_buffer_in->bound_sb`, `:2633-2635`). Scarcity only appears when a *second* board is provisioned
  per request (Q2/Q4).

*(Q2–Q4 below.)*