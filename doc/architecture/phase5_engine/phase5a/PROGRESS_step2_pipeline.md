# Phase 5a · Step 2 — Pipeline (flat program) (progress)

**Status: CURRENT (updated 2026-07-07):** Step 2's small scheduling update D2.10a (issue-time
worker-queue rotation) is landed and L20X-4 verified. The current full device gate snapshot is the
2026-07-07 run under `/home/jylong/GPU_Daemon_d2_10a_verify_*`: Gate A 10/10 + Gate B 22/22 device asserts
PASS on L20X-4 (3× L20X used, `sm_89`), plus Step-1 `datablock_test` 12/12 PASS. Landed since 2026-07-01:
trace ring
(`TAPID_TEST_PIPELINE_TRACE`), Mode L traced fetch (replaces `STEP2_MODE_L_STUB`), the `B_DROPPED`
producer (mark + SBW finalize + budget shrink), the B1–B8 device harness, and D2.10a's
`worker_base_cursor` / `ScoreBoard::worker_base_ind` routing helper. Remaining Step-2 stubs are only the
Step-3 seams (`STEP3_WORKEROP_STUB`, real `SopFor`/WorkerOp ABI). Gate-B handoffs and external bookkeeping
are listed once in **Deferred / Not In The Step-2 Gate**.
Design: [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) · Impl notes:
[IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md).
**Step 1 R1–R7 is fully landed + GPU-verified on L20X-4** (`datablock_test` 12/12 PASS). The 2026-06-29
codebase pass found most reuse machinery already in code. **Step 2 itself adds the `pc` field** and makes
`block_class`/`layer_idx` caches of `program[pc]` — Step 1 ships neither `pc` nor the program.

## Deferred / Not In The Step-2 Gate

These items are intentionally deferred rather than unfinished by accident. They are kept out of the main
completed checklist so the Step-2 landed slice is readable.

| Deferred item | Why deferred |
|---|---|
| Reserve/budget backpressure under real latency | Real per-SOP block-set sizes make the `free` counter and `ReservedSet` pressure meaningful. Step 2's dummy single-sink SOPs verify event ordering, not realistic backpressure; the pressure test belongs to Step 3 M2. |
| Mode P | The leaving-boundary trigger keys on `DeviceScatter`, a 5b `node_kind` that does not exist in Step 2. No dummy-SOP test can exercise it honestly. |
| Real `SopFor` <-> WorkerOP ABI integration | D2.16 defines this as the bring-up vertical slice: pipeline plus 1-stage identity SOP via real `SopFor` plus 1 identity WorkerOP via real ABI, not the Legacy bypass. Step 2's dummy gate proves advancement machinery; Step 3 proves composition over the real TAPID shape. |
| Mode T highest-`pc` drain priority | B4-T asserts counts, budget, and values, but not that issue order prefers higher `pc`. Under `N_WORK_SLABS=3` plus entry `reserve_peak=2`, batches are budget-serialized, so two concurrently-ready frontiers at different `pc`s rarely coexist. This needs Step 3 M2 and likely a readiness-snapshot trace field. |
| B1 cached `node_kind` / `layer_idx` fields | Deferred at Gate-B review to Step 3 gate-zero, where `SopFor(node_kind)` makes the cache load-bearing. Current Step-3 docs record this debt as closed by trace fields plus Gate C2b. |
| TokenId label landing | The dummy single-op wheel never copies sidecars, so `term_out.token_id` is not populated in Step 2. This needs the real SOP data path and `MoveRow`/sidecar propagation. |
| Adversarial seqlock stress with concurrent odd-version reads | B3 proves Step 2's §6.6 quiesced-swap contract. Concurrent in-flight hot swap is explicitly outside that contract and belongs to a future true hot-swap mode with per-batch `steps[]` snapshot or program-version handle. |
| Commit-result bookkeeping | This is not an implementation or verification gate. Record it only after local changes are committed/published, and keep it outside Step-2 completion status. |

## Implementation decisions settled (2026-06-29)
- **Testing strategy.** The dummy-SOP gate tests exactly what Step 2 owns (the advancement machinery);
  it deliberately does NOT cover real `SopFor`↔WorkerOp ABI integration. Deferred limits are listed once
  in **Deferred / Not In The Step-2 Gate**.
- **Builder pulled forward (only that).** A minimal `include/tapid/pipeline.cuh` `PipelineBuilder`
  (`add_repeat_block`/`add_flat_tail`/`set_entry_pc`/`build()`) is pulled forward from Step 6 — pure host
  data (OVERVIEW §5 "Runtime API helper", no megakernel link, no recompile). **`REGISTER_SOP`/
  `REGISTER_WORKER_OP` are NOT pulled forward** (compiled `__device__` fn-ptr macros — stay Step 3/4).
- **One shared validator.** `ValidateAndUnrollProgram` is a single `__host__ __device__` function reused
  by `ApplySetProgram` (device), `set_program` (host fail-fast before `SendCommand`), and Gate A1 (host
  test, no kernel). One rule set, tested once.
- **Host accepted snapshot owns feeder entry.** `HostScheduler::set_program` updates the accepted
  snapshot and per-agent feeder `entry_pc` cache only after all devices acknowledge. Bad payloads and
  partial installs leave the previous active entry untouched.
- **Test split + trace.** Gate A = host-side unit tests (validation, unroll, payload `static_assert`s,
  builder round-trip — no GPU); Gate B = device integration (pc-stamp/advance/TERMINAL, meta-pool, seqlock,
  Mode T/L, block-conflict, regression). Mode T/L assert on a **per-issue-round trace ring** (shared
  `DeviceConfig.trace` + atomic index across JobIssuer+SBW, behind `TAPID_TEST_PIPELINE_TRACE`), NOT
  wall-clock. Oracle = MatSum with a known expert value (`out = in + expert_value`), stronger than identity.
- **ABI/correctness facts pinned.** `sizeof(Step) == 12` (`BlockClass` is `uint16_t`, not 1 byte; do not
  `#pragma pack` — would misalign `next_pc`). `SetProgramPayload` = 296 ≤ 328 (`MAX_SECTION_STEPS=7`,
  `MAX_PROGRAM_SECTIONS=3`). These ABI facts stand. The scalar-credit sentence that used to follow here
  (`fetch_sub`/`fetch_add` admit-release on `credits`) described the pre-freeze `deaa1b4` baseline and is
  **superseded 2026-06-30** by the `free` counter + `ReservedSet` model — see the RESOLVED note below and
  DESIGN §5.7.1. Do not re-add scalar credit wiring here.

## Implementation status (updated 2026-07-01, branch `tapid_core_abstraction`)

**Built + verified in docker (`nvcc 12.3.1`, local Docker, `sm_89`):** `make docker-test DOCKER_ARCH=sm_89`
completed the Dockerfile compile/contracts gate (`make all`, `datablock-test`, Phase 3/4 contract tests,
source contracts) with `=== docker compile+contracts: OK ===`. The L20X-4 login environment currently has
no `docker`/`podman`/`nerdctl` binary in `PATH`, so the server-side compile was run natively with
`/tmp/rtp_cuda_wrap/bin/nvcc`.

**2026-07-01 Docker update:** after the frozen-budget implementation slice,
`make docker-test DOCKER_ARCH=sm_89` passed again; `docker run --rm tapid-build bash -lc 'make pipeline-test
ARCH=sm_89 && ./build/pipeline_test'` built `pipeline_test` and ran Gate A **10/10 PASS**. Gate B skipped
inside Docker because no NVIDIA driver/GPU was exposed.

**Built + verified on L20X-4 (`/home/jylong/GPU_Daemon`, `ARCH=sm_89`):** source contract passed; `make clean
all pipeline-test datablock-test ARCH=sm_89` compiled clean; `./build/pipeline_test` ran Gate A 10/10 PASS
and reported Gate B as TODO; `./build/datablock_test` ran 12/12 PASS; `make phase4-e2e ARCH=sm_89 &&
timeout 60s ./build/phase4_e2e_runner 0 1 2 --all` exited 0 after defaults/round-trip/zero-reject/
hotspot-threshold PASS and clean destructor output. `./build/tapid_test 0 1 2` is an interactive/self-test
loop, not a bounded pass/fail gate; a 90s timeout smoke run started and handled SIGTERM, but it should not
be counted as B6.

**2026-07-01 native L20X-4 re-verification of the `free`+`ReservedSet` slice** (tar-sync — remote has no
`rsync`; `PATH=/tmp/rtp_cuda_wrap/bin:$PATH`; `make clean` first): `make all pipeline-test datablock-test
phase4-e2e ARCH=sm_89` compiled clean (0 errors); `./build/pipeline_test` Gate A **10/10 PASS**, Gate B
still prints TODO; `./build/datablock_test` **12/12 PASS** (Step-1 substrate intact under the
`admission_credit_held`→`bound_sb` field swap + `B_DROPPED` enum insert); `./build/phase4_e2e_runner 0 1 2
--all` **PASS** (defaults / round-trip / zero-reject / hotspot-threshold, exit 0) — Legacy regression clean,
per-field `UpdateConfig` validation intact.

> **Review caveat (2026-07-01) — RESOLVED 2026-07-03 by the Gate B run.** The reservation codepath is now
> runtime-verified on L20X-4: `BindEntryReservedSet` / `BindMidReservedSet` / `ClaimReservedSink` ping-pong /
> `ScoreBoardParkBound` / terminal budget release all execute under the B1–B8 harness with trace-ring
> assertions. Per finding: (1) `B_DROPPED` **has a producer** — JobIssuer `DropSurplusReserved` marks the
> surplus at the 2→1 terminal-entry shrink, SBW `FinalizeDroppedReserved` releases + returns budget (Gate B8
> asserts mark→finalize→release ordering and `free` restored to `N_WORK_SLABS`); (2) still true — real
> `demand>2` spare-claim pressure first exercises under Step-3 M2 (deferred, unchanged); (3) covered by
> **Gate B7** (6-batch reuse stress: values correct across slab reuse, no `B_INUSE` leak, budget restored
> after every batch); (4) Mode L is implemented (traced `BlockRef` follow + await-terminal + single-batch
> admission hold); Gate B4-L asserts no interleave from the issue trace.
> **New bug found AND fixed by the first Gate B run (2026-07-03):** `ClaimPipelineSource`'s Legacy branch
> used the blocking `FetchBuffer`, which outlives a live `SetProgram` install — the first post-install batch
> was claimed by the stale Legacy fetch and ran single-op (out = in + 1·expert, no trace, 5 Gate-B FAILs).
> Fixed with a single-pass non-blocking claim so `ProgramLoaded()` is re-checked every JobIssuer iteration.
> Exactly the class of bug the on-device Gate B existed to catch.

**DONE (control plane + install + program substrate):**
- Types/constants: `Step`(12B)/`PipelineProgram`/`reserve_peak[]`/`DataBlock.pc`/`DataBlock.bound_sb`/
  `ReservedSet[M_MAX]`/`B_DROPPED`/`SchedMode`/`ProgramSection`/`SetProgramPayload`(296≤328);
  `MAX_BLOCK_CLASS` 16→64; `MAX_PROGRAM_STEPS`/`INVALID_PC`/`M_MAX`; `TestA`/`TestB`;
  `HostCommandType::SetProgram`; `ConfigField::SchedMode`.
- `include/pipeline_validate.cuh` `ValidateAndUnrollProgram` (shared host/device); `include/tapid/
  pipeline.cuh` `PipelineBuilder`.
- Device alloc/wire (`d_program_`/`h_program_`, `cfg.program`, `work_pool_free`); `ApplySetProgram`
  (validate+unroll+`reserve_peak[]`+seqlock+free-counter reset); `DecodeHostCommand` +
  `HostCommandDecoder` guard; `ApplyUpdateConfig` per-field fix (`SchedMode::T==0` settable).
- `ReadProgramStep` (seqlock single-step) + `StampOutputPc`; JobIssuer **output-PC stamp** wired
  (additive; `program==nullptr` ⇒ Legacy unchanged); program-frontier source/sink helpers
  (`ClaimPipelineSource`, `ClaimPipelineSink`) route `term_in + work_pool` sources and
  `TERMINAL_META -> term_out` / non-terminal -> `work_pool` sinks.
- Scalar permit wiring has been removed from live Step-2 code. JobIssuer now charges `work_pool_free` at
  `term_in`, binds a scoreboard-resident `ReservedSet`, reuses the bound set for mid-pipeline sinks, parks
  the bound scoreboard across mid-pipeline completions, and returns the budget on terminal/error release.
  Gate B must still assert the event ordering with a real trace ring.
- Host `set_program` (host fail-fast → quiesce → install → publish entry after all-ack → unblock; order
  load-bearing); feeder `entry_pc` stamp via `ActiveProgramEntryPc()`; IPC `SetProgram` (0x08).

**DONE 2026-07-03 (was REMAINING — closed by the Gate B slice):**
- [x] True **Mode L** traced source selection — `ClaimPipelineSourceTraced` (traced `BlockRef` poll,
  await-terminal state, single-batch admission hold, slot-epoch stale guard). Gate B4-L green.
- [x] **Trace ring** (`DeviceConfig.trace`, behind `TAPID_TEST_PIPELINE_TRACE`) + **Gate B** device tests
  B1–B8 — `pipeline_test 0 1 2` on L20X-4: **Gate A 10/10 + Gate B 22/22 PASS** (exit 0).
- [x] Runtime **Mode T** highest-`pc` fetch, work-pool re-entry, current-step meta-pool sink routing,
  and `free` counter + `ReservedSet` budget/ledger transitions — asserted from the issue trace (B1/B2/B4).
- [x] `ClaimPipelineSource` Legacy branch converted to a single-pass non-blocking claim (bug found by
  Gate B1: the blocking `FetchBuffer` outlived a live `SetProgram` install).

**REMAINING (Step-3 seams only):**
- Replace `TODO(STEP3_WORKEROP_STUB)` once Step 3/4 real `SopFor(node_kind)` and WorkerOP ABI exist.

## Frontier buffer protocol revision (2026-06-30) — RESOLVED (frozen synthesis; history below)

> **Admission policy is FROZEN** — see the "RESOLVED 2026-06-30" block at the end of this section and
> DESIGN §5.7–§5.9 / D2.27–D2.34. The reopen/candidate narrative below is the superseded reasoning trail,
> kept for context; do not read it as an open question. The first source-level implementation slice landed
> on 2026-07-01; remaining runtime proof is Gate B.

A design review of the landed frontier refactor (commit `deaa1b4`) found the constant scalar admission
credit (`K_MAX_STUB = N_TERMINAL`) unsafe because it is decoupled from actual work-pool capacity. The
first §5.6 draft replaced it with long-lived working-set reservation. Follow-up review reopened the
admission policy: node-level SOP boundaries may be cleaner if each node starts from one `B_READY` source,
claims only its node-local block-set, publishes one sink, and releases source/scratch at node completion,
while a **dynamic suffix-credit** budget accounts the remaining worst-case demand of all visible
frontiers. Code deltas and both candidates are tracked in
**IMPLEMENT_step2 §"Frontier reservation revision"**.

**Mechanically safe patches:**
- [x] **Meta-pool fix:** sink pool keys on **current** `frontier.step.flags & TERMINAL_META`, not
  successor `program[pc_out].flags` (Finding 2 / D2.25). Source contract covers this; Gate B still must
  prove with daemon execution.
- [x] **Non-blocking claim surface:** `ClaimPipelineSink` uses a single-scan claim path and returns false
  on miss so JobIssuer can release partial claims and restart.
- [~] **Partial-acquire cleanup:** `ReleaseIssueClaims` releases claimed source/sink/scoreboard budget on
  sink miss, scoreboard miss, bind miss, and enqueue failure. Full unavailable-SOP handling waits for the
  Step 3 `SopFor(node_kind)` dispatch path.
- [x] **No-zero program intermediates:** `ShouldZeroCompletedInput` skips full-slab `BufferCleaner` for
  program-path completions; Legacy/PipelineDescriptor keeps existing zero behavior.
- [x] **Source contracts:** `phase5a_step2_source_contracts.sh` now asserts current-step meta-pool,
  non-blocking sink claim, concrete `B_DROPPED`, `DataBlock.bound_sb`, `ReservedSet`, `work_pool_free`, no
  live scalar permit symbols, no unconditional program-path zero, and explicit failed-claim cleanup.

**Policy-gated patches — RESOLVED 2026-06-30, see the frozen synthesis below.** The admission model is
decided (DESIGN §5.7–§5.9, D2.27–D2.34); these are no longer blocked. Status against the frozen model:
- [x] Delete/repurpose the scalar permit path → replace with the `work_pool_free` counter (D2.28) +
  `ReservedSet`/`bound_sb` ledger (D2.27). Live code no longer uses scalar permit fields or call sites.
- [x] Add `DataBlock.bound_sb` + `ReservedSet[M_MAX]` + `B_DROPPED` — **confirmed** by the synthesis
  (Candidate A's ledger half, kept per D2.20/D2.27).
- [x] SBW mid-pipeline private recycle, global release only at terminal/error — wired and Gate-B-verified:
  work outputs keep `bound_sb`, inputs become private `B_INUSE` spares, and terminal/error release walks
  the reserved set. The suffix-drop (`B_DROPPED`) handshake + its trace events landed 2026-07-03
  (`DropSurplusReserved`/`FinalizeDroppedReserved`, §5.6.6/§5.6.7; Gate B8 green).
- [x] `M_MAX = 4` reservation-array cap — **confirmed** for the linear single-device segment (D2.26 note);
  cross-device/combine boundaries use separate budgets (§5.8/§5.9), not `M_MAX`.

**Candidate A — long-lived reservation (drafted in DESIGN §5.6, not frozen):**
- Bind one scoreboard/reserved-set to a linear segment.
- Claim `suffix_max(entry_pc)` slabs at entry.
- Never acquire mid-flight; release only at terminal or suffix-drop.
- Strength: simple no-hold-and-wait proof for linear 1-in/1-out single-device segments.
- Weakness: awkward for user-shuffled SOP programs, N-to-M re-batching, and cross-device handoff.

**Candidate B — node-level release + dynamic suffix-credit (reopened candidate):**
- Keep Pipeline-node/SOP boundary as complete termination: one fresh `B_READY` source in, one sink out,
  all node-local source/scratch/ibufs released on completion.
- Store `suffix_max[pc]` in `PipelineProgram`, computed from SOP metadata.
- Admit an issue only if:
  `free_work_slabs - sum(reserve(pc_j) for visible in-flight frontiers j) >= reserve(k)`.
- Treat the budget as weighted credit, not fixed `K_max`: terminal entry usually reserves the max;
  mid-pipeline frontiers reserve smaller suffix demand.
- Open proof point: SBW should likely **transfer** reserved weight from old `pc` to successor `pc_out`
  before publishing non-terminal `B_READY`, so new entries cannot consume the released capacity before the
  successor frontier is protected.

**Status: first code slice landed 2026-07-01.** The `deaa1b4` scalar-permit frontier refactor has been
superseded in live code by `work_pool_free` + `ReservedSet` for the Step-2 dummy linear path. The
replacement policy remains the frozen synthesis below; device-trace proof and real Gate B are still open.

**RESOLVED 2026-06-30 (DESIGN §5.7–§5.9, D2.27–D2.34) — A and B are synthesized, not either/or.** The
frozen policy keeps **Candidate A's reserve-the-peak retention** (claim `reserve_peak(entry)` at admission,
hold the bound `ReservedSet` for the batch's whole life, release only at terminal or suffix-drop — *not*
node-level global release, which is the §5.6.7 steal hole) **and** adds **Candidate B's dynamic global
admission counter** `free = N_WORK_SLABS − Σ reserve_peak[remaining] − Σ carve-outs` (§5.7.1). The
**counter + ledger** are the two halves of one budget (D2.27). Candidate B's **open proof point** (transfer
reserved weight to the successor before publishing) is **dissolved**: a mid-pipeline frontier indexes the
*same* bound `ReservedSet` (§5.6.5), so capacity is never released-then-reacquired — there is no window for
a new entry to steal it. The N-to-M re-batch / cross-device threads (§5.6.11) are closed by **boundary
budgets** (§5.8, the `recv_blocks[]` ring depth + sender-local mirror) and **Reduction SOPs** (§5.9, combine
only). **No new `DataBlock` field** beyond §5.6.5's `bound_sb` — the rest rides reserved-inert `valid` /
`contrib_count` / `recv_blocks[]` / `pc` / `OutputPcPolicy`. Code still NOT changed; this is the frozen
linear+boundary design layer, ready to implement.

## Design decisions made (2026-06-20 .. 06-22)
- **D2.5** — pure successor model (flat `pc`, `next_pc`); boundary = issue-frontier stall; no
  boundary-kind/barrier primitive.
- **D2.7** — reuse existing seqlock + per-batch snapshot freeze (machinery already in code); Step 2
  generalizes the *object shape* (flat stage list → flat `pc`-program `steps[]`) + adds the output-PC stamp.
- **D2.8** — no collective comms in 5a (local reduce or P2P scatter/gather); verified.
- **D2.9** — HBM round-trip is universal; discriminator = job-enumerability-at-issue (HBM-trip is NOT the
  boundary signal). 4-level taxonomy: intra-op fusion / `RowStripe` stage / `FullBarrier` stage / Pipeline
  boundary.
- **D2.10** — two-level unblock: intra-SOP waitlist vs inter-SOP `B_READY`+pull (across ScoreBoards).
- **D2.10a** — issue-time worker-queue rotation: persistent per-device `worker_base_cursor`, snapshotted
  into each successfully issued SOP ScoreBoard as `worker_base_ind`, then advanced once modulo
  `effective_n_workers`. Initial enqueue and SBW promotion target `(job_id + worker_base_ind) %
  effective_n_workers`. Worker/SBW completion and failed issue retries do not advance the cursor.
- **D2.11** — scheduling modes: T = drain-priority anonymous scan (highest-`pc`, norm); L = traced
  single-batch.
- **D2.12** — **Recombine** (retained-anchor substrate dropped 2026-06-25, D1.15): contributions +
  accumulator are ordinary `DataBlock`s; combine sums into a `B_FILLING` accumulator published `B_READY`
  on scoreboard completion (`finished == expected`, M3). MoE TopK and TP are first clients. The attention
  fire signal is **per-sequence** (D3.6, deferred); 5a fires on scoreboard completion. No `JoinMeta`/
  retained lifecycle owed by Step 1. Mechanics in 5b MoE dispatch/combine.
- **D2.13** — SOP keyed by `node_kind`; `pc` is the advancement authority; `layer_idx` = weights. No
  layer-loop / `layer_delta` / `n_layers` counter.
- **D2.14** — Mode P (**Pipelined**): trace like L, but admit the next batch the moment the current one is
  **about to leave** (all remaining jobs at a device-leaving boundary, or none running) — not when data has
  physically left (too slow). Free for forward (meshed) paths + symmetric; latency cost only under partial
  disaggregation. Surfaces the device-statefulness axis (zig-zag-return vs forward program path).
- **D2.15** — flat `pc` program is the default; replay is a load-time fold (CUDA-graph imitation):
  `RepeatBlock` unrolled into `steps[]` at load; runtime sees only flat `pc`. Supersedes the `(node,layer)`
  two-axis PC + layer-loop + edge graph; **dissolves D2.1**.
- **D2.6** — cross-device PC continuity is decided: all devices load the same `PipelineProgram`; `pc` is a
  global program position, while execution is device-local and ownership-driven. The producer that fills a
  local or remote destination block owns the destination `pc` stamp and must publish it before `B_READY`.
  Runtime cross-device program swaps require quiesce/drain in 5a.
- **D2.2** — `PipelineProgram` lives in HBM, versioned on device; host keeps a CPU snapshot of the last
  accepted logical program and marks it active only after device/group acknowledgement.
- **D2.3** — terminal/output-head is a real node with a real SOP; entry is explicit program metadata
  (`entry_pc`) stamped by the feeder. Trivial single-op programs are one real terminal step.
- **D2.4** — runtime model/Pipeline swap is a group-level global quiesce/drain: no recompile and no TAPID
  service restart, but no in-flight hot swap. Stop admission, void/reject queued not-yet-admitted inputs,
  drain all old `pc`s and handoffs, upload the same new program to all devices, update host snapshot after
  acknowledgements, then resume. New user data must be submitted after the swap succeeds.
- **Open:** none at the design-decision level; remaining items are implementation choices and test gates.

## Task checklist

> Lettering mirrors IMPLEMENT (A–F); Tests/Verify are G/H. (Prior versions reused D/E for Tests/Verify and
> dropped D snapshot / E cross-device / F scheduling — restored here.)

### A. Types — DONE
- [x] `Step` + `PipelineProgram` (`steps[MAX_PROGRAM_STEPS]`) in `buffer_types.cuh`; **`uint32_t pc`**
  on `DataBlock` (default `INVALID_PC`; authoritative only once stamped).
- [x] Raise `MAX_BLOCK_CLASS` 16→64.
- [x] Track `N_WORK_SLABS` retuning: kept at Step-1 minimum `MAX_BARRIER_FREE_DEPTH + 1`; real MoE/TP
  value is Step-3 block-set sizing (noted, no change needed in Step 2).
- [x] **No MoE-specific `BlockClass` ids** — `Legacy = 0` + generic `TestA`/`TestB`. No daemon branches on id.
- [x] Recombine destination / owner-group id are load-time deployment attributes — reserved (no concrete
  encoding added; stays 5b SOP/program metadata).
- [x] `PipelineProgram.entry_pc`; feeder stamps it via `ActiveProgramEntryPc()`.
- [x] `STEP_FLAG_TERMINAL` / `STEP_FLAG_TERMINAL_META` (bit0/bit1; rest reserved).
- [x] `SetProgramPayload` folded section list (`ProgramSection` Repeat/Flat) + `static_assert`s;
  `HostCommandType::SetProgram`.

### B. Lookup + stamp
- [x] Device `program[pc]` resolve — `ReadProgramStep` (seqlock single-step).
- [x] JobIssuer resolves `steps[pc]`, computes default `pc' = next_pc`, stamps sink `pc_out` (+ cache
  node_kind/layer_idx) via `StampOutputPc` (additive into the issue; `RecirculateCurrent` is the reserved
  Step-3 policy).
- [~] **Meta-pool fetch gating** (`TERMINAL_META`→`term_out` vs `work_pool` at claim) — source-level
  helper is wired; Gate B still must prove it with real daemon execution.
- [x] TERMINAL step classified (`STEP_FLAG_TERMINAL` → not re-queued); successor `pc_out` = own pc.
- [~] Successor-advance: `pc' = next_pc` computed + stamped; intermediate sinks route to `work_pool` and
  `ClaimPipelineSource` scans `term_in + work_pool`. Source-level contract is green; Gate B must prove
  full multi-step circulation.

### C. Host load path — DONE
- [x] Host `SetProgram` command; versioned (D2.2); folded sections unrolled device-side in `ApplySetProgram`.
- [x] Host-side accepted snapshot; entry published to every `DeviceAgent` feeder only after all-device ack;
  malformed/partial leaves the previous snapshot+entry unchanged (order: publish before unblock).

### D. Snapshot generalization + validation — DONE
- [x] Program reader (resolve-single-step `program[pc]` under seqlock) — `ReadProgramStep`.
- [x] Load-time validation (active): registered `node_kind`, in-range `next_pc`, terminal-reachable,
  unroll-overflow (layer + n_steps); `K_max ≥ 1` inert stub. Shared `ValidateAndUnrollProgram`.
- [x] **Reader scope:** resolve-single-step under seqlock is torn-free and sufficient under the §6.6
  quiesced-swap contract: live `SetProgram` is allowed, but admission is blocked, queued inputs are
  voided/rejected, and old-program work drains before the new program can run. A future true hot-swap mode
  that overlaps old/new programs would need a full per-batch `steps[]` snapshot or a program-version
  handle carried with the block.
- [~] **Coexistence precedence:** `program`/`pipeline`/Legacy all present; `cfg.program` wired + decoder
  guard accepts program-only; program-loaded source path bypasses the old `PipelineDescriptor` and uses
  the single-op `TODO(STEP3_WORKEROP_STUB)` wheel until Step 3/4. Gate B still needs to prove Legacy and
  program paths side by side.

### E. Cross-device + update coherence (reserve only) — DONE
- [x] Replicated-program invariant: `set_program` installs the same `steps[]` on every device in the group.
- [x] Reserve the global-quiesce hook: `set_program` reuses `BlockInputAdmission`/`WaitAcceptedInputDrained`;
  no new drain controller built.
- [x] Record the Recombine trigger boundary: the destination-side Recombine SOP (driven by arrived
  `ContribBlock`s) sums into a `B_FILLING` accumulator and publishes a fresh stamped `B_READY` output on
  scoreboard completion; Step 2 advancement remains stamped-`pc` + `B_READY` pull, with default advance or
  SOP-declared recirculation for retry carriers. No retained/`B_RESERVED` block (D1.15).

### F. Scheduling modes + admission
- [x] Two-level unblock (D2.10): unchanged — cross-node advancement rides `B_READY` + JobIssuer pull;
  waitlist stays intra-ScoreBoard. No new cross-ScoreBoard dep structure added.
- [x] **Issue-time worker-queue rotation (D2.10a):** landed persistent `worker_base_cursor`,
  `ScoreBoard::worker_base_ind`, shared `WorkerQueueTarget`, and a source-contract guard that rejects raw
  `job_id % N_WORKERS_PER_DEVICE` / `idx % N_WORKERS_PER_DEVICE` target sites in JobIssuer/SBW promotion.
  L20X-4 verification on 2026-07-07: `./build/pipeline_test 0 1 2` → 32 passed, 0 failed.
- [x] `sched_mode ∈ {T, L, P}` in `RuntimeConfig`, default `T` + `ConfigField::SchedMode`; `ApplyUpdateConfig`
  per-field validation (blanket `value==0` reject removed; `SchedMode::T==0` accepted, mode `>2` rejected).
- [x] **Budget/ledger admission path** — GPU-proven 2026-07-03 (Gate B4/B8 trace asserts): term-in
  `BudgetAdmit` charges `reserve_peak` (`free_before/after` recorded), mid-pipeline issues emit no extra
  admit, the suffix drop restores `free` (`BudgetShrink`), terminal release ordering correct
  (drop-mark < shrink < release), `free` returns to `N_WORK_SLABS` after every batch.
- [x] **Mode T** — drain-priority highest-`pc` fetch — GPU-proven (Gate B1/B4-T).
- [x] **Mode L** — traced single-batch follow — implemented (`ClaimPipelineSourceTraced`: traced ref poll,
  await-terminal, admission hold, epoch stale-guard); GPU-proven (Gate B4-L: no interleave, second admit
  only after the first batch's terminal).
- [x] **Mode P — spec-only**: enum value reserved; no detector code, no Mode-P test (correct for Step 2).

### G. Builder + Tests
- [x] `include/tapid/pipeline.cuh` — host `PipelineBuilder` (data only, no megakernel link). NOT `REGISTER_*`.
- [x] `include/pipeline_validate.cuh` — `ValidateAndUnrollProgram` (`__host__ __device__`, pure); shared by
  device install, host fail-fast, Gate A1.
- [x] **Gate A (host, no GPU) = 10/10 PASS** (docker, CPU): A1 validation rejection (all 6 cases); A2
  folded-replay unroll == explicit; A3 payload ABI + builder round-trip; A4 seqlock odd/even/torn.
  (A5 host control-plane needs the daemon harness + GPU — folds into Gate B on L20X-4.)
- [x] **Gate B (device, `pipeline-test`) = 22/22 PASS on L20X-4 (2026-07-03)**: B1 transition (MatSum
  oracle `out == in + 4·expert` + pc 0→1→2→3 from the trace), B2 meta-pool, B3 seqlock install +
  live re-install (version += 2), B4 Mode T/L issue-trace + budget/ledger, B5 block-conflict claim
  replay, B6 Legacy regression (runs before install; bounded), B7 6-batch release-before-cleaner reuse
  stress (no `B_INUSE` leak), B8 `B_DROPPED` suffix-drop (the 2→1 terminal-entry shrink triggers a real
  drop every batch; mark→finalize→release ordering asserted). Note: B8's `reserve_peak > demand` trigger
  is inherent in the 4-step program (non-terminal demand 2 → terminal-meta demand 1) — no synthetic
  demand table needed.
- [x] **Trace instrumentation:** `DeviceConfig.trace` ring (`IssueTraceRing`, 4096 recs) + one shared
  atomic round index across JobIssuer+SBW, behind `TAPID_TEST_PIPELINE_TRACE`; `pipeline-test` Make
  target builds all sources single-shot with the flag (coord-e2e pattern). Host readback via
  `HostScheduler::ReadAgentTrace/ResetAgentTrace`.
- [x] **Source contract:** `make test-phase5a-step2-source-contracts` checks the frontier helper shape,
  current-step sink-pool decision, non-blocking sink claim, concrete ledger fields, no live scalar permit
  symbols, no unconditional program-path `BufferCleaner`, and explicit cleanup helper.
- [x] Deferred limits are extracted to **Deferred / Not In The Step-2 Gate**.
- [x] Gate-B under-assertions and handoffs are extracted to **Deferred / Not In The Step-2 Gate**.
- [x] `Makefile` target `pipeline-test`.

### H. Verify on node
- [x] Docker compile (`sm_89`, local Docker): `make docker-test DOCKER_ARCH=sm_89` green; Docker is not
  available in the L20X-4 login environment.
- [x] L20X-4 native compile (`/home/jylong/GPU_Daemon`): `PATH=/tmp/rtp_cuda_wrap/bin:$PATH make clean all
  pipeline-test datablock-test ARCH=sm_89` green.
- [x] L20X-4 source/runtime smoke: Step-2 source contract green; `pipeline_test` Gate A 10/10 PASS with
  Gate B TODO; `datablock_test` 12/12 PASS; Phase 4 E2E `--all` PASS and exited 0.
- [x] 2026-07-01 local Docker compile/contracts: `make docker-test DOCKER_ARCH=sm_89` passed; Docker
  `pipeline_test` Gate A ran 10/10 PASS with Gate B skipped because no GPU driver was exposed.
- [x] **2026-07-03 full Gate B verification on L20X-4** (tar-sync; `make clean` first; `sm_89`):
  `make docker-test DOCKER_ARCH=sm_89` green + Docker `pipeline_test` Gate A 10/10 (Gate B skips, no
  GPU); L20X-4 `make clean all pipeline-test datablock-test phase4-e2e ARCH=sm_89` compiled clean;
  `./build/pipeline_test 0 1 2` → **Gate A 10/10 + Gate B 22/22 PASS, exit 0**; `./build/datablock_test`
  **12/12 PASS**; `timeout 120s ./build/phase4_e2e_runner 0 1 2 --all` **PASS, exit 0**; Step-2 source
  contract green (updated to assert the implemented shapes: `EmitPipelineTrace`,
  `ClaimPipelineSourceTraced`, `DropSurplusReserved`/`FinalizeDroppedReserved`, `B_DROPPED` producer).
  First run surfaced + fixed the blocking-Legacy-fetch install race (see the resolved review caveat).

## Notes
- Dummy SOPs only here — real SOPs are Step 3. Keep this step about the **advancement machinery**.
- Fan-out (`route→dispatch`) is a single `next_pc` step; N-way placement is 5b inside the SOP.
