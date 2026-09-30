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
- **branch / final commit:** `claude/ws-xsop` @ `6f04287`.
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

---

## Q2 — concrete mechanism: issue ahead, release on completion

### Design shape (prescription, not implementation)

Keep the request's **single `ScoreBoard` + `ReservedSet`** ownership unchanged (the ledger is the
authority for which physical slabs a batch owns and how they are released — do not split it across
boards). Double-buffer only the two *immutable publish surfaces* workers read to derive jobs, and add
**one extra slab** to the interval colouring so two SOPs' sources/sinks coexist. Then SOP n+1 is fully
issued — plan, prototypes, graph lists, counters — while n is still running, but its stage-0 lists are
**parked** behind a cross-SOP dependency counter; `CleanupTail(n)` releases it with **one store**.

Concretely (all changes local to the device-side runtime + loader; `VERIFIED` anchors cited):

1. **Parity-swapped `NodeRuntime` + second `DynamicGraphInstance`.**
   - Today: one `DynamicGraphInstance` per board (`device_agent.cu:902-913`), one `NodeRuntime[sb]`
     slot (`d_config.node_rt[sb_idx]`, filled `scheduler_daemons.cu:3044-3062`, `proto[]` at `:3444-3449`).
   - Change: allocate `NodeRuntime[2]` per board and `DynamicGraphInstance[2]` per board; SOP of a
     request uses slot `parity = (pc parity / layer index) & 1`. n uses slot 0, n+1 uses slot 1, n+2
     reuses 0 (now drained). This is the only way to satisfy hazard #1/#2 of Q1 without a second full
     `ScoreBoard`.
2. **Interval-colouring depth +1 (WAR removal).** n+1's sink is a `Spare` slab (Q1 hazard #3). With the
   current colouring the *only* slab that frees up during the batch is n's source, spare-ified at n's
   `CleanupTail` (`:3870-3879`). So n+1's sink physically *is* n's source — which n is still reading.
   The loader's interval colouring (`ReadNodeSlabSlots`, `graph_orchestration.cuh:257-292`;
   `BuildGraphSlabTable` runtime half `:1403-1443`) must assign each node a sink colour whose physical
   slab is *not* the predecessor's source; that needs the per-node slab count to go from the current
   `M_MAX=4` envelope (`config.cuh:240`) to 5 for the two-live-SOP depth, with the demand calc
   (`SopWorkDemand`/`reserve_peak`, `ReadProgramReservePeak` `:462-484`) raised to match. `M_MAX=5`
   touches `ReservedSet.slab[M_MAX]` (`buffer_types.cuh:727-735`) and `graph_slabs[M_MAX]`
   (`scheduler_daemons.cu:2107`) — both are compile-time array extents, a rebuild, no ABI break.
3. **Parked lists + one cross-SOP dependency.** n+1's stage-0 lists are realized into `DynamicGraphInstance[1]`
   by `InitDynamicBatch` as today (`graph_orchestration.cu:18-171`), but their `deps` are initialized
   with a synthetic predecessor barrier instead of being published to the frontier. The existing retire
   machinery already implements exactly the needed gate: a list becomes claimable when
   `successor.deps.fetch_sub(1) == 1 && jobs_expected != 0` → `DynamicFrontierPublish`
   (`graph_orchestration.cuh:179-185`). Add, for n+1's stage-0 lists, `deps = 1` (the "SOP n complete"
   token) in addition to their intra-node deps; do **not** publish them at init. Then:
   - `CleanupTail(n)`, which already owns the single-writer completion point on the completing worker's
     thread 0 (`scheduler_daemons.cu:3707`), issues **one `fetch_sub(1, acq_rel)`** on n+1's stage-0
     `deps` token — replacing/absorbing today's `ParkPublish` store (`:3903-3914`). When it hits 0 the
     list is published to the frontier and workers (`AcquireDynamicJob`, `workers.cu:260-264`) pick n+1's
     jobs up with **no issuer on the critical path**.
   - This is a *cross-node* use of the *intra-node* dependency primitive: n+1's stage-0 jobs depend on
     "n's whole node finished", i.e. the same predicate `RetireDynamicJob` already evaluates
     (`graph_orchestration.cuh:193-195`), so the release is naturally anchored at the point where
     `s_sop_complete` is already known (`workers.cu:368-390`).
4. **Who does the issue-ahead work.** The `JobIssuer` still issues SOP n+1 — but *right after issuing n*,
   into slot 1, while n's body runs (the issuer idles ≈ 427 µs/SOP at T=1 — small-batch doc §Line 3).
   Its own source-wait for n+1 is removed because n+1's source (n's sink) is known the moment n is
   issued (n's `token_row_n/col_n` stamped at issue, `:2976-2985`). The issuer no longer blocks on
   `FetchHighestPcReady` for the *successor*; it only blocks for a *new batch* (entry), which is
   unchanged (Mode T / feed order preserved).

### The hazard checklist (each answered, not assumed)

- **Buffer lifetime / WAR on n's source.** Solved by colour-depth +1 (§2 above) *plus* an explicit rule:
  n+1's sink slab must never equal n's source or n+1's source (`BuildGraphSlabTable` already excludes
  `source`/`sink` and role==Source/Sink/active, `:1421-1432`); the +1 depth gives the allocator a slab
  that satisfies this for the doubled pipeline. n's source is spare-ified *only* at n's `CleanupTail`
  (`:3870-3879`), i.e. after n's `jobs_finished_total==expected`, so by the time it is reusable as a
  Spare for a *later* SOP its readers are gone.
- **Scoreboard/slot capacity (two SOPs live at once).** Per request we now hold two `DynamicGraphInstance`
  + two `NodeRuntime` slots, not two boards; the `ScoreBoard` counters (`n_jobs_expected/finished`,
  `buffer_types.cuh:1039-1042`) are only the watchdog's input (`SampleHealth`, `graph_orchestration.cu:208-279`)
  and are made per-parity or derived from the graph instance so a parked-vs-running pair is not
  misclassified as stalled/complete. `N_SCORE_BOARD = N_TOKEN_BUFFER = 16` (`config.cuh:125-126`) is
  unchanged; memory cost = 16 extra `DynamicGraphInstance` (~ kDynamicMaxLists × ~28 B ≈ 240 lists × 28 B
  ≈ 6.7 KB each — negligible) + `NodeRuntime[16]`.
- **K>1 interleaving.** Admission order (`feed_seq`, `tapid::ps::EntryAdmissible`/`NoteEntryAdmitted`,
  `:977-979`, `:2505-2507`) and Mode-T highest-pc frontier selection (`FetchHighestPcReady`,
  `:1038-1148`) are **unchanged**; the two-slot parity is *per request*, so two in-flight requests each
  interleave their own SOPs on their own two slots, and the frontier-scan priority across requests is
  untouched. The only cost is that a request now pins two graph slots, so the effective max concurrent
  pipelines at fixed capacity halves if slots are the binding constraint — quantified in Q4 risks.
- **TP / multi-card (must not regress).** Unchanged, by construction: `ClaimMaskedFanoutOutputs` +
  reception rings (`:1597-1650`, `:524-624`), `BoundaryLeave`/`BoundaryArrive`/`Terminal` trace + remote
  `B_READY` flips (`CleanupTail` `:3920-3937`), the combine-window consume/emit (`:626-930`), and the
  Mode-L/P traced-follow admission (`:1216-1351`) all operate on the *boundary* semantics, not on the
  intra-node SOP chain the mechanism re-times. The design must gate n+1's *device-leaving* (`STEP_FLAG_DEVICE_BOUNDARY`)
  issue exactly as today (the parked gate releases at the same point `ParkPublish` did). A multi-card
  SOP whose successor is on another device is explicitly excluded from issue-ahead in stage 1 (see Q4).
- **Failure / abort.** If n's issue or body fails (`b_exit`/`Termination`, `:3475-3487`, `:3520-3537`), the
  parked n+1 lists in slot 1 must be discarded: the failure path already releases the batch's
  `ReservedSet` and `ReleaseIssueClaims` (`:1898-1983`); extend it to clear slot-1 lists + frontier and
  drop the cross-SOP token, and mark the successor source `B_ERROR` (`SubstrateTerminalHintStore` `:1174`,
  `:2320`). A predecessor that errors must **release the gate with a poison flag** (one store), so parked
  n+1 jobs are never picked up against a dead source.
- **Trace / profiler events.** Keep `FirstJobStart`/`LastJobEnd` per-epoch (already keyed on epoch,
  `EmitEpochWorkerTrace` `:61-95`); add one `TraceEvent::GatedRelease` (append to enum, `buffer_types.cuh:346-380`,
  like `sb-issmark` did with `IssuerMark`) emitted by `CleanupTail(n)` at the `fetch_sub`, and a
  `ParkedPublish` at n+1's init. `StampComplete`/`ParkPublish` semantics shift to "parked" but the
  ordering anchors are preserved so `sb_issuer_marks.py`-style decompositions still line up.

### Why this is safe with *one* board but *two* publish surfaces

The `ScoreBoard` (ledger + counters + `in_use`) serializes the *batch lifecycle*, which we do **not**
parallelize — a batch's SOPs still execute in order. What we parallelize is the *issuer's plan+publish
work* against the *worker body* of the predecessor. The only state that must be duplicated to do that is
what workers read to derive jobs (`DynamicGraphInstance` lists/frontier + `NodeRuntime.proto[]`), which
is exactly what Q1 hazards #1/#2 name. The ledger (hazard #3) is fixed with one more slab, not with a
second board, so the release/witness invariants (`ReleaseReservedSetToCleaned`, `DropSurplusReserved`,
`FinalizeDroppedReserved`, `:1811-1896`) stay single-owner.

### Verdict on Q2 (design-level)

The mechanism is **coherent and bounded**: it reuses the existing `deps`/frontier/retire primitives and
the existing single-writer completion point, and it confines the change to (a) 2-slot publish surfaces,
(b) colour depth +1, (c) a one-line gate release in `CleanupTail`, (d) a parked-list init. Its upper
bound (arithmetic in Q4) is **≈ 18 ms saved per T=1 request**. It is an owner-decision architectural
change (issue/park ownership moves from "issuer blocks on predecessor" to "issuer issues into a parked
slot"), which is precisely the "ahead-of-time graph direction" flagged in the small-batch doc §Line 3
recommendation.

---

## Q3 — cheaper intermediate step (pre-stamp plan, publish at completion)

The Q2 mechanism needs two publish surfaces and a colour-depth change — correct, but larger than the
first move. A **cheaper intermediate** exists and is precisely the part of Q2 that does *not* touch the
ledger or the workers: precompute the **plan half** of the issuer serial (Q1 rows 2/5/9/16-partial =
everything that is a pure function of `(pc, rows, cols, program version, weight-pool epoch)`) while the
issuer idles, and on completion run only the **publish half** (Q1 rows 1/7/8/10/11/12/13/14/15).

This is H6 (`claude/sb-plan-memo`) done right. H6's own verdict was REFUTED *not* because the plan is
non-memoizable, but because its key — a single entry per pc including `grid_rows` — thrashes under
sb_bench's interleaved-T protocol (K=1 hits 0/2580) and only hits off the critical path at K=4 (46 %).
The fix is the memo's *index*, not its contents: a small **2-way set-associative table keyed by
`(pc, grid_rows)`** (two rows per pc suffices to remember the T that recurs) — the H6 doc itself names
this as its own limitation ("one entry per (pc, grid_rows), e.g. a small set-associative or 2–3-way
table").

### Estimated saving, from the sb-issmark per-checkpoint table

The plan half = sum over the early-computable blocks (sb-issmark §"Issuer serial (thread 0)", T=1,
median µs/SOP, 129 SOPs):

| block (start→end) | µs/SOP | source | early? |
|---|---:|---|---|
| got_source → sop_resolved | 4.80 | sb-issmark table | yes |
| gather_bound → pinned_opened | 1.38 | (dormant no-op) | yes |
| pinned_opened → window_recipe | 1.86 | (program flags) | yes |
| scoreboard_claimed → tile_plan_done | 15.71 | | yes |
| StampStart → stage0 (prototype stamp, ABI half) | 15.30 | | partial (~all but 2 pointer fields) |
| stage1→…→stage6 prototype stamps | 7.36+8.16+6.72+7.36+7.42+7.42 ≈ 44.44 | | partial |
| **plan half subtotal** | **≈ 83.5 µs** | | |

The prototype stamps are only *partial*: their `in[0]/output` pointers come from
`BuildGraphSlabTable` (completion-bound, `scheduler_daemons.cu:3212-3233`), so ~2 pointer stores per
stage re-resolve at publish. Net publish-half cost ≈ 122.4 − 83.5 + (small re-bind) ≈ **40 µs/SOP**
instead of 122.4. Hidden ≈ **83 µs/SOP**.

- **T=1:** 129 SOPs × 83 µs ≈ **10.7 ms** (≈ 16 % of 67 ms). Compare H6's *failed* 1-entry memo which
  measured −1.9 ms; the difference is that a 2-way `(pc, rows)` key actually hits under interleaved T.
- **T=4:** the issuer serial blocks are T-independent (sb-issmark §T=4: tile-plan 15.84, stage0 15.30,
  etc. — only `init_sb_done→graph_published` grows with T), so the same ≈ 83 µs/SOP ≈ **10.7 ms** of
  86 ms (≈ 12 %).

**Refutation bar (pre-stated):** the intermediate is worth shipping only if it clears T=1 −2 ms
(H6's own bar, small-batch doc §H6) — it predicts −10.7 ms. It does **not** require the colour change,
a second graph instance, or any worker/scheduler edit: it is a memo read/write on thread 0 plus the
re-bind, fully behind a default-off macro.

---

## Q4 — estimated savings, risks, staged implementation plan

### Savings arithmetic (shown)

Inputs (all VERIFIED measurements): boundary = 190 µs/SOP at T=1 (128 boundaries), = 195 µs at T=4;
issuer serial 122.4 µs, source-wait 17.5 µs, CleanupTail 31.8 µs, pickup 4.2 µs
(sb-issmark §"Full-boundary accounting"); 129 SOPs/request; production T=1 ≈ 67 ms, T=4 ≈ 86 ms.

**Q2 (full issue-ahead).** Hidden per boundary = issuer serial + source-wait = 122.4 + 17.5 = 139.9 µs,
minus the replacement handoff (the gate `fetch_sub` *replaces* the `ParkPublish` store at
`scheduler_daemons.cu:3903-3914`, so ≈ 0 net; the issuer's issue-ahead work runs during the ≈ 427 µs
idle, off the critical path). Remaining boundary ≈ CleanupTail 31.8 + release ~1 + pickup 4.2 ≈ **37 µs**.

- **T=1:** 129 × 139.9 ≈ **18.05 ms** saved ⇒ 67 → **≈ 49 ms** (≈ **27 %**).
- **T=4:** boundary 195 µs, issuer 125.2 + wait 18.1 = 143.3 µs/SOP ⇒ 129 × 143.3 ≈ **18.5 ms** ⇒
  86 → ≈ 67.5 ms (≈ **21 %**; smaller share because compute bodies dominate at T=4).

This matches the prompt's stated upper bound (129 × (122 + 17.5) ≈ 18 ms).

**Q3 (plan memo only).** ≈ 83 µs/SOP ⇒ **10.7 ms** at T=1 (≈ 16 %), ≈ 10.7 ms at T=4 (≈ 12 %).

### Risks (each with a mitigation)

| # | risk | severity | mitigation |
|---|---|---|---|
| 1 | colour depth +1 raises per-batch `reserve_peak` → fewer concurrent requests at fixed work-pool/slab cap | medium | bound the two-live-SOP depth to K=1–4 decode only; `SopWorkDemand`/`set_program` validation already refuse over-demand (`graph_orchestration.cu:72`, W2 `InvalidTileChoice` lesson) |
| 2 | two graph slots per request halves effective concurrency at `N_SCORE_BOARD=16` | medium | the *boards* are not duplicated (only graph instances + `NodeRuntime`), so `N_SCORE_BOARD` unchanged; worst case pin 2 graph slots/request ⇒ raise `kDynamicMaxLists` capacity headroom, not the board count |
| 3 | cross-SOP `deps` token must never double-release or be released before n's retire | high | the release is anchored at the existing single-writer `RetireDynamicJob` node verdict (`workers.cu:368-390`); poison on error path (Q2) |
| 4 | `DynamicFrontierPop`/`AcquireDynamicJob` rotation could starve a request with two live lists | low | the parked n+1 lists are *not* published until released, so the frontier never sees two lists of one request simultaneously |
| 5 | TP/multi-card regression | high | explicitly excluded from stage 1; device-boundary SOPs keep today's serial issue (Q2) |
| 6 | trace/profiler consumers (`sb_issuer_marks.py`, `prefill_core_profile.py`) rely on event order | medium | add events by append (like `IssuerMark`); keep `FirstJobStart`/`LastJobEnd`/`StampComplete` anchors |

### Staged implementation plan (gates at each stage)

- **Stage 0 — measure (already done).** The sb-issmark table and small-batch "Line 3" numbers are the
  baseline; no new run needed. Gate: none.
- **Stage 1 — Q3 plan memo, 2-way `(pc, rows)` key, default-off macro.** Build (no GPU):
  `make ARCH=sm_89 -j32 tapid-pyshim tapid-profile-pyshim op-body-bench`. Verify bit-identity and the
  −2 ms bar with an interleaved `sb_bench` A/B (memo ON vs OFF, one `gpu run`, fresh process per arm).
  Gates: `scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3"`, `sop_test`, pipeline tests; strict G1.0
  (`prefill_core_profile.py --expect-rel-rms strict`).
- **Stage 2 — Q2 mechanism, single-card, decode-only.** 2-slot `NodeRuntime`/`DynamicGraphInstance` +
  colour depth +1 + parked lists + `CleanupTail` gate release. Same A/B + gates; `all_bit_identical`
  must be true (the release order changes nothing about per-output k-order).
- **Stage 3 — K>1 and multi-card.** Enable issue-ahead for K=2–4 and the non-device-boundary multi-card
  SOPs; re-run the K=4 throughput A/B and TP2 gates; prove no regression at the boundary (movement gate).
- **Stage 4 — owner decision.** Ship only if Stage 2/3 clear the acceptance rules below.

### Acceptance rules (from `docs/superpowers/prompts/2026-09-29-worker-size-exploration.md`,
restated in the small-batch doc §"Harness"/header, since the source prompt is not in this worktree)

1. Strict G1.0 correctness: every `sb_bench` output bit-identical to `/data/ljy/sb/base/ref`
   (`all_bit_identical == true`, `max_rel_rms_relative_delta == 0.0`).
2. No deterioration at K=1 T=1/4/16/64/1024 and K=4 4/32/64/1024 beyond inter-process spread.
3. Measurable improvement (Q3: T=1 −2 ms bar; Q2: T=1 −5 ms to be worth the architectural cost).
4. Full 4-GPU `scripts/run_gates.sh` ALL PASS (20/20).

---

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-30 | branch `claude/ws-xsop` from `origin/claude/worker-size`; read JobIssuer/CleanupTail/PersistentCore/graph_orchestration/buffer_types + sb-issmark & sb-plan-memo docs | `38ff3c5` | — |
| 2026-09-30 | Q1 dependency table (5 completion-bound hazards, VERIFIED file:line) | `38ff3c5` | this doc §Q1 |
| 2026-09-30 | Q2 issue-ahead/release-on-completion mechanism (2-slot publish surfaces + colour depth +1 + one-`fetch_sub` gate) | Q2 commit | this doc §Q2 |
| 2026-09-30 | Q3 intermediate (2-way `(pc,rows)` plan memo, ≈83 µs/SOP) + Q4 savings/risks/staged plan | Q4 commit | this doc §Q3/§Q4 |
| 2026-09-30 | final Summary + 进度记录; **status DONE**; no measurement run (all numbers carried from read-only evidence) | this commit | `/data/ljy/sb-issmark/`, `/data/ljy/sb-planmemo/`, `/data/ljy/sb/h6warm/` (read-only) |


