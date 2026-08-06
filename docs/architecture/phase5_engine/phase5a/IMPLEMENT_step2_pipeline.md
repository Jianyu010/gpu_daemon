# Phase 5a · Step 2 — Pipeline implementation notes

**Design:** [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md).
**Progress:** [PROGRESS_step2_pipeline.md](PROGRESS_step2_pipeline.md).

This file is the mutable implementation guide for Step 2. Architectural decisions live in the design doc;
codebase cross-checks, file-level edits, and test commands live here. Short architectural correspondence
is included so an implementer can verify each change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Historical status snapshot (2026-06-29, branch `tapid_core_abstraction`): PARTIAL IMPLEMENTATION at that checkpoint; codebase reconciled.**
> The control plane, program substrate, install path, host validation, feeder entry stamp, additive
> output-PC stamp, and first program-frontier source/sink circulation refactor are landed at source level.
> Then-remaining: true Mode L traced source selection, trace ring, Gate B device tests, bounded B6 regression,
> and replacing `TODO(STEP3_WORKEROP_STUB)` with real Step-3/4 `SopFor(node_kind)` + WorkerOP ABI dispatch.
> Step 1 R1–R7 is **fully landed and GPU-verified on L20X-4** (2026-06-29; `datablock_test` 12/12 PASS,
> Legacy daemon smoke + phase4/ipc e2e green). The central finding from the codebase pass: **most of the
> machinery Step 2 reuses is already in code, and several Step-2 prerequisites that the design doc
> described as "to be wired" are already wired** — Step 2 is now a *delta* over a richer baseline than
> the original IMPLEMENT assumed. The reconciliation table in §"Existing Code Facts" marks each item
> **[in-code]** vs **[Step-2 delta]**. The risk concentrates in (a) the JobIssuer program-path branch +
> output-PC stamp + Mode T/L fetch rewrite, (b) the `ApplySetProgram` writer + folded-replay unroll, and
> (c) the new `pipeline_test.cu` gate — not in the substrate or the seqlock machinery.
>
> **Verification status (2026-06-29).** Local Docker compile/contracts passed with
> `make docker-test DOCKER_ARCH=sm_89`. L20X-4 server verification ran from `/home/jylong/GPU_Daemon`
> using `/tmp/rtp_cuda_wrap/bin/nvcc` because no `docker`/`podman`/`nerdctl` binary is available in that
> login environment: native `make clean all pipeline-test datablock-test ARCH=sm_89` passed, `pipeline_test`
> ran Gate A 10/10 and printed the Gate B TODO, `datablock_test` passed 12/12, and Phase 4 E2E `--all`
> passed/exited 0. Treat this as compile + smoke evidence, not Gate B completion.
>
> **Testing approach settled (2026-06-29).** The dummy-SOP gate covers exactly what Step 2 owns (advancement
> machinery); real `SopFor`↔WorkerOp ABI integration is **out of scope** — it is the bring-up vertical slice
> (D2.16), Step 3's first increment. To make the gate buildable + readable, Step 2 pulls forward only the
> host-side `tapid/pipeline.cuh` builder (runtime data, no megakernel link — NOT the `REGISTER_*` SDK),
> factors validation into one shared `__host__ __device__` `ValidateAndUnrollProgram`, splits the gate into
> Gate A (host, no GPU) + Gate B (device), and adds a per-issue-round trace ring for the issue-order (not
> wall-clock) Mode T/L assertion. Deferred limits are listed once in **Deferred / Not In The Step-2 Gate**.
>
> **Implementation update (2026-07-01).** The first frozen-budget source slice is landed: `PipelineProgram`
> now carries `reserve_peak[]`; `DeviceConfig.work_pool_free` replaces the old scalar permit path;
> `DataBlock.bound_sb`, `ReservedSet[M_MAX]`, and `B_DROPPED` are concrete ABI; `ApplySetProgram` resets the
> exact free counter; JobIssuer charges only entry frontiers, binds/reuses the scoreboard ledger, claims
> sinks non-blocking, keys sink pool on the current step, and restarts through `ReleaseIssueClaims` on
> partial acquisition failure; SBW parks bound scoreboards for mid-pipeline reuse and releases the ledger at
> terminal/error. Source contracts and Docker compile pass. Still suspicious/open: this is source-level
> and Docker-compiled only; the Gate B trace ring and real device assertions must prove issue ordering,
> suffix-drop events, and no block conflict on L20X-4.
>
> **GATE COMPLETE (2026-07-03).** The remaining items above are landed and GPU-verified on L20X-4
> (3× L20X, `sm_89`): trace ring (`IssueTraceRing` behind `TAPID_TEST_PIPELINE_TRACE`; one shared atomic
> round index across JobIssuer+SBW; `pipeline-test` builds all sources single-shot with the flag), Mode L
> traced fetch (`ClaimPipelineSourceTraced`: traced-ref poll + await-terminal + admission hold +
> slot-epoch stale guard), the `B_DROPPED` producer (`DropSurplusReserved` mark at the mid-pipeline
> suffix-max shrink, `FinalizeDroppedReserved` at SBW producer completion, budget returned at finalize;
> `ReleaseReservedSetToCleaned` also settles marked-but-unfinalized drops on error paths), and the B1–B8
> device harness. Result: **Gate A 10/10 + Gate B 22/22 PASS, exit 0**; `datablock_test` 12/12; Phase 4
> E2E `--all` PASS. The run surfaced + fixed one real bug: the Legacy branch of `ClaimPipelineSource`
> blocked inside `FetchBuffer` across a live `SetProgram`, so the first post-install batch ran single-op
> Legacy — replaced with a single-pass non-blocking claim so `ProgramLoaded()` re-checks every iteration.
> Only `TODO(STEP3_WORKEROP_STUB)` (real `SopFor`/WorkerOp ABI) remains, by design (D2.16).
> Gate-B under-assertions and handoffs are listed once in **Deferred / Not In The Step-2 Gate**.

## Deferred / Not In The Step-2 Gate

These items are intentionally outside Step 2 or were handed off by the Gate-B review. They are not mixed
into the landed Step-2 checklist below.

| Deferred item | Why deferred |
|---|---|
| Reserve/budget backpressure under real latency | Real per-SOP block-set sizes make the `free` counter and `ReservedSet` pressure meaningful. Step 2's dummy single-sink SOPs verify event ordering, not realistic backpressure; the pressure test belongs to Step 3 M2. |
| Mode P | The leaving-boundary trigger keys on `DeviceScatter`, a 5b `node_kind` that does not exist in Step 2. No dummy-SOP test can exercise it honestly. |
| Real `SopFor` <-> WorkerOP ABI integration | D2.16 defines this as the bring-up vertical slice: pipeline plus 1-stage identity SOP via real `SopFor` plus 1 identity WorkerOP via real ABI, not the Legacy bypass. Step 2's dummy gate proves advancement machinery; Step 3 proves composition over the real TAPID shape. |
| Movement-policy fields for Recombine destination / owner-group ids | Recombine destination (origin device zig-zag or forward device) and owner-group ids are load-time deployment attributes, not a substrate mode. Step 2 may reserve a flag/table hook, but concrete encoding can stay 5b SOP/program metadata until a client needs it. |
| Mode T highest-`pc` drain priority | B4-T asserts counts, budget, and values, but not that issue order prefers higher `pc`. Under `N_WORK_SLABS=3` plus entry `reserve_peak=2`, batches are budget-serialized, so two concurrently-ready frontiers at different `pc`s rarely coexist. This needs Step 3 M2 and likely a readiness-snapshot trace field. |
| B1 cached `node_kind` / `layer_idx` fields | Deferred at Gate-B review to Step 3 gate-zero, where `SopFor(node_kind)` makes the cache load-bearing. Current Step-3 docs record this debt as closed by trace fields plus Gate C2b. |
| TokenId label landing | The dummy single-op wheel never copies sidecars, so `term_out.token_id` is not populated in Step 2. This needs the real SOP data path and `MoveRow`/sidecar propagation. |
| Adversarial seqlock stress with concurrent odd-version reads | B3 proves Step 2's §6.6 quiesced-swap contract. Concurrent in-flight hot swap is explicitly outside that contract and belongs to a future true hot-swap mode with per-batch `steps[]` snapshot or program-version handle. |

## Frontier reservation revision (2026-06-30) — POLICY FROZEN; patch list below

> **POLICY FROZEN 2026-06-30 (DESIGN §5.7–§5.9, D2.27–D2.34) — synthesis of A + B. This is the single
> live stance; the History subsection right below is the superseded reasoning trail, kept for context
> only — do not treat it as an open question.**

> The replacement is
> **A's reserve-the-peak retention** (claim `reserve(entry_pc)` at admission; hold the bound `ReservedSet`
> for the batch's whole life; mid-pipeline SOPs **index that set**, never re-claim; release only at terminal
> or `B_DROPPED` suffix-drop) **plus B's dynamic global admission counter**
> `free = N_WORK_SLABS − Σ reserve_peak[remaining] − Σ carve-outs`, gated **only at `term_in`**. Counter +
> `ReservedSet` are the two halves of one budget (D2.27/D2.28). **Reject B's node-level *global* release** —
> it is the §5.6.7 steal hole; "node-level boundary" survives only as the *authoring* contract (logical
> clean), with slabs kept batch-private. **5a coding surface (this doc):** replace `K_MAX_STUB` with the
> `free` counter + the `ReservedSet`/`bound_sb` ledger; keep `admission_credit_held` semantics folded into
> the counter. **Cross-device boundary budgets (§5.8) and Reduction SOPs (§5.9) are 5b-scoped** — they reuse
> the reserved `recv_blocks[]` ABI + `valid`/`contrib_count`, so the 5a delta does **not** expand beyond the
> linear counter+ledger. Candidates A/B below are retained as rationale; the frozen choice is the synthesis.

### Mechanically safe patches (can land regardless of policy — policy is now decided too, see below)
- **[landed 2026-07-01] Meta-pool fix (Finding 2 / D2.25):** select the sink pool from
  **`frontier.step.flags & TERMINAL_META`** (the current step), not `program[pc_out].flags`. This is
  independent of whether admission becomes long-lived reservation or dynamic suffix-credit.
- **[landed 2026-07-01] Non-blocking claim surface:** `ClaimPipelineSink` must have a single-scan/non-blocking variant that
  returns `false` on miss. Any all-or-nothing policy needs restart instead of blocking while holding a
  source or scoreboard.
- **[partial landed 2026-07-01] Partial-acquire cleanup helper:** add one helper path that releases whatever a failed issue round has
  already claimed (source, sink, scratch, scoreboard). This is required by both candidate policies.
- **Error-path cleanup:** `b_exit`, unavailable SOP, enqueue failure, and invalid `pc` must release every
  block acquired by the current issue round. Today the failure path can leave the output/error state
  inconsistent with future reservation work.
- **[landed 2026-07-01] No-zero on program intermediates:** remove the full-slab `BufferCleaner` from the program path once
  logical extent (`token_row_n/token_col_n`) is authoritative. Keep optional zero only for final
  `term_out` if a host consumer reads padding.
- **[landed 2026-07-01] Source contracts:** extend `tests/phase5a_step2_source_contracts.sh` to assert current-step meta-pool
  selection, non-blocking sink claim, no unconditional program-path `BufferCleaner`, and explicit cleanup
  on failed partial acquisition.

### Formerly policy-gated patches — RESOLVED 2026-06-30, now actionable

The admission model is frozen (§5.7–§5.9, D2.27–D2.34). The first source-level implementation slice landed
on 2026-07-01; Gate B still owes runtime proof:
- **[landed 2026-07-01] Delete scalar permit path.** Replace with the `free` counter (D2.28) — an exact function of
  `N_WORK_SLABS` and live reservations, not the old decoupled proxy.
- **[landed 2026-07-01] Add `DataBlock.bound_sb` + `ReservedSet[M_MAX]`** as mandatory pipeline-lifetime state — confirmed
  (Candidate A's ledger half, D2.20/D2.27), not conditional on a "long-lived reservation" branch.
- **[landed 2026-07-01] Add `B_DROPPED`.** Needed by suffix-drop (D2.21/D2.22) — confirmed, node-level global release is
  rejected as the §5.6.7 steal hole, so the drop handshake does not disappear.
- **[landed 2026-07-01] Remove carried scalar-admission field**, folded into the `free` counter (§5.7.1) — do together with the
  counter/ledger swap so no in-flight release semantics are lost.

### Candidate A — long-lived working-set reservation (history — retained as rationale for the frozen synthesis above, not a live alternative)

This is the original §5.6 draft: bind one scoreboard/reserved-set to an admitted linear segment, claim
`suffix_max(entry_pc)` slabs up front, never acquire more mid-flight, and release only at terminal or
suffix-drop. It gives a strong no-hold-and-wait proof for **linear 1-in/1-out single-device segments**,
but it complicates node-level SOP composition, cross-device handoff, and N-to-M re-batching because a
logical request may need to split into child cohorts or move ownership to another device.

Implementation if selected:
- **`include/config.cuh`:**
  - `M_MAX = 4` — reserved-set array cap (`MAX_BARRIER_FREE_DEPTH + 1` live buffers + 1 reversal spare).
    Linear-segment value; the N-to-M boundaries (deferred) will revisit.
  - Small-slab sizing tunables (Step-3 carve direction; define now, wire fully in Step 3):
    `SEQUENCE_LEN` (e.g. 100), `BATCH_LEN` (e.g. 64), `D_HIDDEN` (e.g. 2048 for a ~50 MB slab; note the
    current `EXPERT_DIM_0 = 8192` would give ~200 MB), `BYTES_PER_ELEM` (recommended name for
    bytes-per-value; alternatives `ELEM_BYTES`/`DTYPE_SIZE_BYTES`), and `SLAB_ROWS = SEQUENCE_LEN ·
    BATCH_LEN`. Slab bytes `= SLAB_ROWS · D_HIDDEN · BYTES_PER_ELEM`. These only affect efficiency, not
    correctness (a too-large slab OOMs at alloc, a too-small one rejects at load) — keep them compile-time.
- **`include/buffer_types.cuh`:**
  - `enum BufferStatus { …, B_DROPPED }` — ordered drop handshake (JobIssuer marks; finalize to
    `B_CLEANED` after producing-node completion). **Do NOT add `B_FREE`; do NOT repurpose `B_CLEANED`.**
  - `struct ReservedSet { BlockRef slab[M_MAX]; uint8_t role[M_MAX]; uint8_t active[M_MAX]; uint8_t n;
    uint8_t direction; };` on `ScoreBoard` (roles: SOURCE/IBUF/SINK/SPARE).
  - `DataBlock`: add `ScoreBoard* bound_sb{nullptr}` (back-pointer; null until bound, cleared on terminal
    release). ibuf stays `B_INUSE` + `pc = INVALID_PC`.
  - Program metadata: a `suffix_max` value per node/`pc` (parallel to `steps[]`, computed at load from
    per-SOP `demand`). Step-2 single-op stub: `demand = 2` (work source + work sink), so `suffix_max` is a
    flat `2` over the program → degenerate park/drop, but the machinery is exercised.

JobIssuer/SBW changes if selected:
- **Stateless restart:** acquire {working set + scoreboard} as a unit; on **any** miss (no source, cannot
  grab the full reserved set, no scoreboard) **release everything already acquired and restart the round**.
  Never hold a partial set.
- **All-or-nothing reserved-set claim:** at admission claim `reserve(entry_pc)` work slabs (Step-2: 2);
  mid-pipeline inherit the set via the frontier's `bound_sb` (claim nothing new — suffix-max never grows).
- **Non-blocking sink claim:** `ClaimPipelineSink` does a single scan and returns false on miss (so the
  restart fires) — **not** the current blocking `FetchBuffer` spin.
- **Suffix-max drop:** when starting a node, before issuing jobs, mark surplus slabs (`reserve(prev) −
  reserve(this)`) `B_DROPPED`; park slabs that are reserved but not in this SOP's flow (`active=0`).
- **Frontier lookup:** scan `{term_in, work_pool}` for highest-`pc` `B_READY`; `term_in` → bind a fresh
  scoreboard; non-terminal → recover the bound scoreboard via `block->bound_sb`.
- **Two-mode release:** mid-pipeline boundary → recycle source/ibufs **in place** (role-flip, keep
  `B_INUSE`, do **not** `SubstrateReleaseToCleaned`); terminal or `B_DROPPED` → global release to
  `B_CLEANED`.
- **Walk the reserved set** at terminal/error to release/account for all `n` slabs (today's path handles
  only source+sink → would leak ibufs).

### Candidate B — node-level release + dynamic suffix-credit (history — rejected; kept as rationale)

This is the reopened candidate, **rejected** by the frozen synthesis (its node-level global release is
the §5.6.7 steal hole). Keep the natural Pipeline-node/SOP boundary: JobIssuer fetches one
`B_READY` source for node `pc=k`; the node claims its local block-set all-or-nothing; SBW publishes exactly
one sink and returns all sources/scratch/ibufs to `B_CLEANED` at node completion. Deadlock prevention is
not a constant `K_max`; it is a dynamic budget:

```
free_work_slabs - sum(reserve(pc_j) for every in-flight frontier j) >= reserve(k)
```

`reserve(k)` is still the suffix maximum from the fetched block's current `pc`, but it is used as an
**admission weight**, not as a long-lived set of specific slabs. A new or mid-pipeline frontier can issue
only if the remaining capacity can cover its whole future suffix. This keeps node boundaries clean while
preventing the old bug: admission is tied to actual work-pool capacity and each in-flight frontier's
remaining worst-case demand, not to a fixed unrelated scalar.

Implementation sketch if selected:
- Replace `K_MAX_STUB` with a device-side `reserved_suffix_budget` (or equivalent) initialized from
  `N_WORK_SLABS`; keep the existing `credits` allocation only as a migration carrier if useful.
- Store `suffix_max[pc]` in loaded `PipelineProgram`, computed from SOP metadata.
- On JobIssuer issue attempt for fetched source at `pc=k`, atomically reserve weight `suffix_max[k]`
  before claiming the node-local block-set. On miss, restore source to `B_READY`, release partial claims,
  and retry later.
- On SBW completion, release the previous reserved weight and publish the sink with its own `pc_out`.
  If the sink is non-terminal, the next issue attempt will reserve `suffix_max[pc_out]`; if terminal, no
  new budget is reserved.
- Node-local block claims stay all-or-nothing and non-blocking. No mid-node hold-and-wait.

Open proof obligation: avoid a transient gap where completion releases `suffix_max(pc)` before the
successor frontier reserves `suffix_max(pc_out)`, allowing too many new entry frontiers to enter and
starve the successor. The clean form is likely an **atomic weight transfer** at SBW publish:
release old weight and, for non-terminal output, retain or install the successor weight before publishing
the sink `B_READY`. That preserves the invariant over visible frontiers.

## Pipeline is data, not a registered op (no `REGISTER_*`, no recompile)

**There is nothing to register for a Pipeline.** Unlike WorkerOP/SOP and coordination hook leaves
(`CoordTrigger`, `RequestOP`, `GrantOP`) — each a `REGISTER_*` macro that emits a `__device__` fn-ptr
symbol and must link into the megakernel (recompile), with `CoordProtocol` registered as metadata — a
**Pipeline program is pure host-authored data**: a flat `steps[]` array built with `tapid/pipeline.cuh`
and loaded at runtime via the `SetProgram` host command (task C). Building a model = author the program +
load it; **once the node_kinds it references have registered SOPs (Step 3) and WorkerOPs (Step 4), no
further registration and no recompile are needed.**

Loadable precondition (checked at load, §D.2): every referenced `node_kind` is a registered SOP, every
`next_pc` is in range, the program is terminal-reachable, and `K_max ≥ 1`.

Why data, not code:
- **Runtime-swappable under quiesce.** The host can install a new program through `SetProgram` from a
  running client (terminal / notebook / service API) without recompiling kernels and without restarting
  the TAPID service. This is **not** an in-flight hot swap: the swap protocol blocks new admission, voids
  or rejects not-yet-admitted inputs, drains all old-program work across the device group, installs the
  same new program on every device, then acknowledges success. A compiled-in `__device__` op cannot offer
  this no-recompile / no-restart control-plane swap boundary.
- **Model-agnostic core.** Changing the model (different node sequence, depth, dense-vs-MoE mix) is a data
  edit + reload — **no core file edited, no recompile** — the whole "develop around TAPID" boundary
  (OVERVIEW §0/§5).
- **Clean separation.** Pipeline answers *what node_kind next* (data); SOP/WorkerOP answer *how* (code).
  Keeping the *what* as data is what lets the *how* stay a fixed, registered, compiled set.

## Architectural Correspondence

Step 2 turns the single linear program into a **flat `pc`-indexed program** while reusing the existing
host↔device registration machinery:
- `PipelineDescriptor` (flat `stages[]`, one program for every buffer) → **`PipelineProgram`**
  (`steps[]`, each `{node_kind, layer_idx, next_pc, flags}`) + a single **`pc`** on the `DataBlock`
  (added by Step 2; Step-1 `block_class`/`layer_idx` become caches of `program[pc]`);
- the existing seqlock + per-batch snapshot freeze is **reused unchanged in mechanism**, retargeted from
  the stage list to the `steps[]` program (Step 2 uses a **lean single-step read** instead of the full
  array copy — §D.3);
- `InitOutBuffer` gains the **output-PC stamp** (default successor `pc'`, with a bounded SOP
  `RecirculateCurrent` override for retry/regroup carriers) + cached node_kind/layer_idx. The meta-pool
  (terminal vs work) selection rides the **current** `frontier.step.flags`, not successor `pc_out`.

Overview-to-code correspondence:
- OVERVIEW "Pipeline is global / injected, a program over SOP entries" → `PipelineProgram.steps[]`,
  replicated identically on every device (DESIGN §3 invariant).
- OVERVIEW `pc` program counter → `DataBlock.pc` (Step-2 field); `node_kind`/`layer_idx` derived from
  `program[pc]`, stamped as caches by JobIssuer at issue.
- OVERVIEW "host-loaded program (foldable replay)" → the existing `HostCommandQueue` +
  `HostCommandDecoder` path with a new `SetProgram` command; the loader unrolls the folded `RepeatBlock`
  form into `steps[]`.

## Existing Code Facts To Preserve (the machinery Step 2 reuses — codebase reconciled 2026-06-29)

The registration/update protocol is **already implemented** for the linear descriptor. Step 2 must reuse
it, not reinvent it. Line numbers are current as of the post-R1–R7 `tapid_core_abstraction` HEAD.

### Already in code ([in-code]) — Step 2 inherits these verbatim or with minor extension

- **[in-code] Channel.** `HostCommandQueue d_config.hcq` (ring, `CMD_QUEUE_DEPTH` slots,
  [buffer_types.cuh:165](../../../../include/buffer_types.cuh) `HostCommandQueue` /
  [buffer_types.cuh:155](../../../../include/buffer_types.cuh) `HostCommand`). Consumed by
  `HostCommandDecoder` ([coordinate_daemons.cu:129](../../../../src/coordinate_daemons.cu)) — thread 0
  polls all slots; `ready==1` → `DecodeHostCommand` → write `result`, `ready=2`. **Single consumer.**
  Step 2 adds one command type to the existing enum + decoder switch; no channel-structure change.
- **[in-code] Command enum / payloads.** `HostCommandType { None, SetPipeline, UpdateDirective, UpdateConfig }`
  ([buffer_types.cuh:125](../../../../include/buffer_types.cuh)); `SetPipelinePayload` is a fixed 324-byte
  ABI (`static_assert`, [buffer_types.cuh:150](../../../../include/buffer_types.cuh)) — **any new payload
  must keep `<= CMD_PAYLOAD_BYTES`** (328, [config.cuh:40](../../../../include/config.cuh)). Step 2 adds
  `SetProgram` + `SetProgramPayload` under the same cap (§D.1).
- **[in-code] Seqlock writer.** `ApplySetPipeline` ([coordinate_daemons.cu:5](../../../../src/coordinate_daemons.cu)):
  validate → `version` to odd → `__threadfence_system` → copy `stages[]` → fence → `version` to even.
  `ApplyUpdateDirective` ([coordinate_daemons.cu:74](../../../../src/coordinate_daemons.cu)) is the
  single-stage variant and **re-validates the whole pipeline** with the substituted stage. Step 2's
  `ApplySetProgram` mirrors this writer shape (§C).
- **[in-code] Seqlock reader.** `ReadPipelineSnapshot`
  ([scheduler_daemons.cu:224](../../../../src/scheduler_daemons.cu)): load `v1`; odd → nanosleep+retry;
  copy `n_stages` + `stages[]`; `__threadfence_system`; load `v2`; accept iff `v1==v2 && even`. Step 2
  adds a **lean single-step read** `program[pc]` under the same seqlock (§D.3) — O(1), no full-array copy.
- **[in-code] Per-batch freeze.** JobIssuer calls `ReadPipelineSnapshot` **once per batch** into
  `__shared__ pipeline_snapshot` ([scheduler_daemons.cu:352](../../../../src/scheduler_daemons.cu)), then
  `InitScoreboard` copies it into `sb->stage_snapshot[]`
  ([scheduler_daemons.cu:280](../../../../src/scheduler_daemons.cu);
  field [buffer_types.cuh:405](../../../../include/buffer_types.cuh)) and every issued job reads
  `pipeline_snapshot.stages[stage]`. **This protects one issued batch from torn descriptor reads.** For
  the program path, Step 2 replaces the full-snapshot freeze with the single-step resolve + the stamped
  `pc'` (§D.3) — the freeze is per-block-stamp, not per-batch-array.
- **[in-code] Fallback path.** `pipeline == nullptr || n_stages == 0` → JobIssuer uses the DataBlock's own
  `func_type`/`directive_type` (Legacy single-op, [scheduler_daemons.cu:357](../../../../src/scheduler_daemons.cu)).
  Preserve: an unloaded program must not break the Legacy regression path.
- **[in-code] Coexistence precedence (DESIGN §4 transition rule).** Both `program` (new) and `pipeline`
  (old) are device fields during the Step-2→3 window; JobIssuer picks **exactly one** by fixed precedence,
  never both: **(1)** `program != nullptr && program->n_steps > 0` → program path (pipeline ignored);
  **(2)** else `pipeline != nullptr && n_stages > 0` → stage-list path; **(3)** else → Legacy single-op
  fallback. A loaded program **supersedes** the descriptor; the descriptor is retained only for cases
  (2)/(3). Wire this as the first branch in the JobIssuer issue-source decision; do not let a stale
  `pipeline` shadow a loaded `program`.
- **[in-code] Validation gate.** `MAX_BARRIER_FREE_DEPTH` run-length check
  ([coordinate_daemons.cu:15](../../../../src/coordinate_daemons.cu)) runs **before** the write window
  and returns `InvalidPayload`. Generalize, don't remove.
- **[in-code] Successor write site.** `InitOutBuffer` ([scheduler_daemons.cu:204](../../../../src/scheduler_daemons.cu))
  currently propagates `func_type`/`directive_type`/`expert_id`/`request_id`/dims to the output block. The
  successor stamp `pc'` (+ cached node_kind/layer_idx) + meta-pool selection extends this function.
- **[in-code] Host side.** `host_scheduler::set_pipeline / update_directive / update_config`
  ([host_scheduler.cuh:55](../../../../include/host_scheduler.cuh)); IPC mapping in
  [ipc_server.cu:225](../../../../src/ipc_server.cu). Add a `set_program` sibling.
- **[in-code] Quiesce plumbing.** `BlockInputAdmission` / `UnblockInputAdmission` /
  `WaitAcceptedInputDrained` ([host_scheduler.cu:433](../../../../src/host_scheduler.cu)) already
  implement the stop-admission / drain precondition that DESIGN §6.6 specifies for a runtime program
  swap. `set_program` reuses them verbatim (§C); no new drain controller is built in Step 2.
- **[in-code] CAS claim.** `FetchBuffer` ([scheduler_daemons.cu:44](../../../../src/scheduler_daemons.cu))
  is already `compare_exchange_strong` (Step 1 R1). Step 2 generalizes the *source-fetch selection
  policy* (cursor scan → Mode-T drain-priority / Mode-L traced) on top of the unchanged CAS primitive.
- **[in-code] `slot_epoch` release bump.** `SubstrateReleaseToCleaned`
  ([data_substrate.cuh:65](../../../../include/data_substrate.cuh)) bumps `slot_epoch` before the
  `B_CLEANED` store; used at both release sites (SBW return + host drain). No Step-2 change.
- **[in-code] `BlockClass` enum + cache fields.** `enum class BlockClass : uint16_t { Legacy = 0 }`
  ([buffer_types.cuh:186](../../../../include/buffer_types.cuh)) and `DataBlock.block_class`/`layer_idx`
  ([buffer_types.cuh:234](../../../../include/buffer_types.cuh)) already exist from Step 1. Step 2 adds
  the authoritative `pc` field and makes `block_class`/`layer_idx` the *cached* view of `program[pc]`;
  it also adds generic dummy kinds (`TestA`, `TestB`) for the transition test — **no MoE ids**.
- **[in-code] Exact work-pool free counter.** `DeviceConfig.work_pool_free`
  ([device_config.cuh](../../../../include/device_config.cuh)) is a `cuda::atomic<uint32_t,
  thread_scope_device>*`, allocated in `device_agent.cu`, initialized to `N_WORK_SLABS`, wired through
  `HostScheduler::WireUpCrossDevicePointers`, and reset by `ApplySetProgram` after validation. This is the
  D2.28 counter half of the linear budget; the prior scalar permit allocation/call sites have been removed
  from live Step-2 code.
- **[in-code] RuntimeConfig + ConfigField + UpdateConfig path.** `RuntimeConfig`
  ([buffer_types.cuh:90](../../../../include/buffer_types.cuh)), `ConfigField`
  ([buffer_types.cuh:109](../../../../include/buffer_types.cuh)), and `ApplyUpdateConfig`
  ([coordinate_daemons.cu:51](../../../../src/coordinate_daemons.cu)) already switch on `ConfigField`.
  Step 2 adds `SchedMode` to `RuntimeConfig` + `ConfigField::SchedMode` + one case in `ApplyUpdateConfig`.
  **Important delta:** the current implementation has a blanket `payload.value == 0` rejection before the
  switch; Step 2 must replace that with field-specific validation because `SchedMode::T` is intentionally
  `0` and must be runtime-selectable.

### Step-2 delta ([Step-2 delta]) — the actual new work

- **[Step-2 delta]** `Step` + `PipelineProgram` types with `reserve_peak[]`; `uint32_t pc` +
  `ScoreBoard* bound_sb` on `DataBlock`; `ReservedSet[M_MAX]`; `B_DROPPED`; `SetProgramPayload`
  (folded section list); `HostCommandType::SetProgram`; `SchedMode` enum + `RuntimeConfig.sched_mode` +
  `ConfigField::SchedMode`; `MAX_BLOCK_CLASS` 16→64; `MAX_PROGRAM_STEPS`; `INVALID_PC = 0xFFFFFFFF`;
  `M_MAX = 4`.
- **[Step-2 delta]** `DeviceConfig.program` pointer (HBM, versioned) alongside `pipeline`; allocate in
  `device_agent.cu`; wire `cfg.program` in `host_scheduler.cu`.
- **[Step-2 delta]** `ApplySetProgram` in `coordinate_daemons.cu` (validation + folded-replay unroll +
  seqlock writer + `reserve_peak[]` table compute + `work_pool_free` init, §5.7.1/§5.6.3); `DecodeHostCommand` case; `HostCommandDecoder` guard
  extended to also accept `program != nullptr`.
- **[Step-2 delta]** JobIssuer program-path branch (precedence: program → pipeline → Legacy); program
  single-step resolve; `InitOutBuffer` output-PC stamp + meta-pool selection; terminal-step routing;
  Mode-T drain-priority fetch + Mode-L traced fetch; `free`-counter admit at `term_in` +
  `ReservedSet`/`bound_sb` claim/index/release wiring (§5.7.1 — supersedes scalar credits admit/release);
  Mode-P spec-only.
- **[Step-2 delta]** Feeder stamps `entry_pc` on newly admitted terminal-input blocks
  ([io_interface.cu](../../../../src/io_interface.cu) R7 path — currently stamps `token_id`; add the
  `pc = ActiveProgramEntryPc()` write in the same critical section, reading the host-side
  `active_entry_pc_` cache set after all-device ack, item 18).
- **[Step-2 delta]** `host_scheduler::set_program` builder + `SendCommand`; IPC `SetProgram` case +
  `IpcRequestType::SetProgram`.
- **[Step-2 delta]** `tests/pipeline_test.cu` + `make pipeline-test` target.

## New Constants (`include/config.cuh`)

| constant | meaning | init | code state |
|---|---|---|---|
| `MAX_BLOCK_CLASS` | node-kind registry / Step-3 SOP table size (distinct *kinds*) | **64** (DESIGN §4) | [in-code] = 16; **raise to 64** |
| `MAX_PROGRAM_STEPS` | unrolled program cap (Σ nodes over all layers = *positions*) | `MAX_LAYERS · nodes_per_layer`, low thousands (e.g. 512) | **[Step-2 delta] add** |
| `INVALID_PC` | sentinel for an unstamped `DataBlock.pc` (traps an erroneous fetch) | `0xFFFFFFFF` | **[Step-2 delta] add** |

`BlockClass` is already `uint16_t` (Step 1) — `MAX_BLOCK_CLASS` bounds the *kind* table; `MAX_PROGRAM_STEPS`
bounds the *position* array. Different axes (DESIGN §4). Current code starts from the Step-1 placeholder
`MAX_BLOCK_CLASS = 16`; Step 2 raises it to `64` before the Step-3 SOP table depends on it.

`N_WORK_SLABS` is also still the Step-1 legacy minimum (`MAX_BARRIER_FREE_DEPTH + 1` = 3 in current
`config.cuh`). Step 2 wires admission plumbing with a stub `K_max`; Step 3's per-SOP block-set sizes
determine whether this constant must be raised for real MoE/TP pressure.

## File-Level Edit Plan (delta over current code)

| File | Change | Code state |
|------|--------|------------|
| `include/config.cuh` | raise `MAX_BLOCK_CLASS` 16→64; add `MAX_PROGRAM_STEPS` (e.g. 512); add `INVALID_PC = 0xFFFFFFFFu` | [Step-2 delta] |
| `include/buffer_types.cuh` | add `Step` + `PipelineProgram` (with `entry_pc` and `cuda::atomic<uint32_t, thread_scope_system> version`); add `uint32_t pc` to `DataBlock` (default `INVALID_PC`); add `BlockClass::TestA/TestB` dummy kinds; add `SchedMode` enum + `RuntimeConfig.sched_mode` + `ConfigField::SchedMode`; add `SetProgramPayload` (folded section list of `RepeatBlock`/flat-tail sections, `static_assert <= CMD_PAYLOAD_BYTES`); add `HostCommandType::SetProgram`; **keep** `PipelineDescriptor` + `Legacy` path (coexistence precedence §4) | [Step-2 delta] over [in-code] base |
| `include/device_config.cuh` | add `PipelineProgram* program` (HBM, versioned — D2.2) alongside existing `pipeline` | [Step-2 delta] |
| `include/device_agent.cuh` | add `h_program_`/`d_program_` members + `GetDeviceProgram()`/`GetHostProgram()` getters | [Step-2 delta] |
| `include/pipeline_validate.cuh` (new) | `ValidateAndUnrollProgram(payload, out)` — ONE pure `__host__ __device__` validator+unroller (no `d_config`); reused by `ApplySetProgram` (device), `set_program` (host fail-fast), Gate A1 (host test). See task 7a | [Step-2 delta] |
| `src/coordinate_daemons.cu` | add `ApplySetProgram` = call `ValidateAndUnrollProgram` (task 7a) + seqlock writer mirroring `ApplySetPipeline` + write `reserve_peak[]` + reset `work_pool_free = N_WORK_SLABS` at load; add `SetProgram` case to `DecodeHostCommand`; extend `HostCommandDecoder` guard (line 134) to also accept `program != nullptr` | [Step-2 delta] |
| `src/scheduler_daemons.cu` | add program single-step reader (resolve `program[pc]` under seqlock — §D.3); program/pipeline/Legacy precedence branch (§4); in JobIssuer program path resolve `steps[pc]`, compute default successor `pc'`, stamp sink in `InitOutBuffer` (+ cache node_kind/layer_idx) + current-step meta-pool selection; terminal-step → output path; **drain-priority fetch (Mode T) / traced fetch (Mode L)** + **`work_pool_free` term-in admit / `ReservedSet` bound-ledger reuse/release** (task F); Mode P = spec-only (deferred) | [Step-2 delta] |
| `include/device_agent.cuh` / `src/io_interface.cu` | feeder stamps `pc = ActiveProgramEntryPc()` (host-side `active_entry_pc_` cache set by `HostScheduler` after all-device ack — NOT a peek into device HBM) on admitted terminal-input blocks in the R7 CAS critical section, alongside the existing `token_id` stamp; `INVALID_PC` → stay on Legacy path (item 18) | [Step-2 delta] |
| `include/host_scheduler.cuh` / `src/host_scheduler.cu` | `set_program(const SetProgramPayload&, timeout)` — host-validate via `ValidateAndUnrollProgram` (fail-fast, no device round-trip), then `SendCommand(SetProgram, …)`; reuse `BlockInputAdmission`/`WaitAcceptedInputDrained` for the quiesce boundary; keep host-side accepted-program snapshot (mark active only after **all-device** ack) and expose the active `entry_pc` to each `DeviceAgent` feeder. No `logical_id` in Step 2 (one program per device group) | [Step-2 delta] |
| `src/ipc_server.cu` + `include/ipc_protocol.h` | IPC `SetProgram` case (mirror `SetPipeline` at [ipc_server.cu:225](../../../../src/ipc_server.cu)); `IpcRequestType::SetProgram` | [Step-2 delta] |
| `src/device_agent.cu` | allocate + zero-init `PipelineProgram` (HBM `cudaMalloc`, both `h_program_` for readback and `d_program_` device pointer); allocate/init `work_pool_free`; wire `cfg.program` and `cfg.work_pool_free` in `WireUpCrossDevicePointers`; free `d_program_` and the counter in destructor | [Step-2 delta] |
| `include/tapid/pipeline.cuh` (new) | **Minimal host-side program builder** pulled forward from Step 6 — `PipelineBuilder` (`add_repeat_block(...)` / `add_flat_tail(...)` / `set_entry_pc(...)` / `build() -> SetProgramPayload`). OVERVIEW §5 lists this as "Runtime API helper → SetProgram payload (runtime data, no registration)" — pure host ergonomics, no `__device__` fn-ptr, no megakernel link, no recompile. Step 2 ships the minimal subset; Step 6 polishes the full surface. **Not** the `REGISTER_SOP`/`REGISTER_WORKER_OP` SDK (those stay Step 3/4 — compiled, link into the megakernel). | [Step-2 delta] (pulled forward from Step 6) |
| `tests/pipeline_test.cu` (new) | dummy-SOP transition test — **host-side unit tests** (validation, unroll, seqlock, payload `static_assert`s) + **device integration tests** (pc-stamping, advance, TERMINAL, meta-pool, Mode T/L issue-trace, block-conflict, regression). Includes a **per-issue-round trace buffer** (test instrumentation, behind `TAPID_TEST_PIPELINE_TRACE`) for the Mode T/L assertion. See §Test Gate. | [Step-2 delta] |
| `Makefile` | `pipeline-test` target, single-call nvcc style like `datablock-test` | [Step-2 delta] |

## Implementation Tasks

> Lettering mirrors DESIGN §6 / PROGRESS. Items marked **[pre-landed]** are already satisfied by Step 1
> R1–R7 and need no Step-2 work; they are listed so the implementer can verify the precondition holds
> rather than re-do it. Items marked **[Step-2]** are the actual delta.

### A. Types
- **[Step-2]** `Step { BlockClass node_kind; uint16_t layer_idx; uint32_t next_pc; uint8_t flags; }` in
  `buffer_types.cuh`.
  (`flags` bits: bit0 `TERMINAL`, bit1 `TERMINAL_META`, rest **reserved** — predicate-ref etc. are 5b.)
  **`sizeof(Step) == 12`** under natural alignment (`BlockClass` is `uint16_t`, not `uint8_t`; see the
  Phase-1 item-2 note for the layout math + the no-`#pragma pack` rule). This 12-byte size gates the
  `MAX_PROGRAM_STEPS` shared-mem budget and the `SetProgramPayload` section caps.
- [x] Movement-policy field encoding remains out of Step 2; see **Deferred / Not In The Step-2 Gate**.
- **[Step-2]** `PipelineProgram { atomic<uint32_t,system> version; uint32_t entry_pc; uint32_t n_steps;
  Step steps[MAX_PROGRAM_STEPS]; }`.
- **[Step-2]** Add **`uint32_t pc`** to `DataBlock` (advancement authority; the Step-1 struct's "Step 2
  adds authoritative `pc`" field — `block_class`/`layer_idx` already exist at
  [buffer_types.cuh:234](../../../../include/buffer_types.cuh)). **Default `INVALID_PC = 0xFFFFFFFF`**
  (add to `config.cuh`); zero-init to the sentinel on alloc/recycle. `pc` is authoritative only once
  **stamped** — feeder writes `entry_pc` on a terminal-input block, `InitOutBuffer` writes `pc'` on a
  sink, both **before** `B_READY`. `B_CLEANED`/scratch blocks (never fetched as a pipeline source) keep
  `INVALID_PC` → an erroneous fetch traps, not indexes garbage. Keep `block_class`/`layer_idx` as caches
  of `program[pc]`.
- **[Step-2]** **`BlockClass` (node-kind) ids — Step 2 adds NONE of the MoE-specific names** (decision:
  defer to 5b). Step 2 keeps the substrate generic: `Legacy = 0` (already shipped) plus a couple of
  **generic dummy kinds for the transition test only** (e.g. `TestA`, `TestB`). The MoE-transformer ids
  (`AttnIn/NormRoute/Dispatch/ExpertIngress/CombineIn/OutputHead`) are **SDK-registered by the first MoE
  client in 5b**, *not* hardcoded into the core enum now — that is exactly the "ready for a realization
  without changing TAPID core" boundary. No daemon branches on any id, so adding generic test kinds is
  harmless; the example program in DESIGN §4 names the MoE kinds only **illustratively**.
- **[Step-2]** `SetProgramPayload` as a small section list (`n_sections`) whose sections are folded
  `RepeatBlock`s and/or tiny flat tails (e.g. repeated body + `OutputHead` tail) +
  `static_assert(sizeof <= CMD_PAYLOAD_BYTES)`;
  add `HostCommandType::SetProgram`. **Decided: ship folded inline section list, unroll device-side**
  (§D.1) — the compact section list fits the inline payload; the pinned-staging fallback is reserved, not
  built in 5a.
- **[Step-2]** Add `TERMINAL` / `TERMINAL_META` flags. D2.3 is decided: terminal/output-head is a real
  node-kind with a real SOP; the feeder stamps newly admitted terminal input blocks with `entry_pc`.
- **[Step-2]** `SchedMode { T, L, P }` enum; `RuntimeConfig.sched_mode` (default `SchedMode::T`);
  `ConfigField::SchedMode`; one case in `ApplyUpdateConfig`.

### B. Lookup + output-PC stamp
- **[Step-2]** Device `program[pc] -> {node_kind, layer_idx, next_pc, flags}` resolve (O(1) array index).
- **[Step-2]** JobIssuer resolves `steps[pc]` for the claimed source's `pc`; `node_kind` keys `SopFor`
  (Step 3 — dummy uses the DataBlock's legacy `func_type`/`directive_type` as the stand-in compute),
  `layer_idx` binds weights.
- **[Step-2]** Extend `InitOutBuffer` ([scheduler_daemons.cu:204](../../../../src/scheduler_daemons.cu)):
  stamp `out->pc = ResolveOutputPc(src.pc, step, sop_output_policy)` (+ cache `node_kind`/`layer_idx` of
  the stamped output step). Default policy = `steps[pc].next_pc`; Step-3 regroup emit may request
  `RecirculateCurrent` to stamp a fresh retry carrier with the current `pc`. **In Step 2 the only policy
  is `DefaultNext`** (no SOP registry yet); `RecirculateCurrent` is a reserved enum value the Step-3 hook
  will select.
- **[Step-2]** Meta-pool selection rides the current `frontier.step.flags`: `TERMINAL_META` → claim sink
  from the pinned-DRAM terminal pool; else the HBM work pool (Step 1 §3c). Today JobIssuer fetches `term_out`
  ([scheduler_daemons.cu:344](../../../../src/scheduler_daemons.cu)) unconditionally — gate it on the flag
  (TERMINAL_META → `term_out`; else `work_pool`).
- **[Step-2]** `TERMINAL` step → route sink to output path (not re-queued).
- **[Step-2]** Successor-advance correctness (`pc → next_pc`, default `pc+1`; terminate on `TERMINAL`).
  **No layer counter.**

### C. Host load path
- **[Step-2]** `host_scheduler::set_program(payload)` → `SendCommand(SetProgram,…)` (folded
  section list form; one active program per device group in Step 2). Reuse `BlockInputAdmission` / `WaitAcceptedInputDrained`
  ([host_scheduler.cu:433](../../../../src/host_scheduler.cu)) for the quiesce boundary — already
  implemented for `set_pipeline`; the same drain precondition is the §6.6 contract.
- **[Step-2]** Keep a host-side accepted-program snapshot on `HostScheduler`. Mark it active only after
  every device in the group acknowledges `SetProgram`; if any device rejects/times out, leave the previous
  active snapshot/entry untouched and keep admission blocked only for the command window. The HBM
  `PipelineProgram` remains the execution authority, but the feeder uses the host snapshot's active
  `entry_pc` when stamping newly admitted terminal-input blocks.
- **[Step-2]** IPC server case mirroring `SetPipeline` ([ipc_server.cu:225](../../../../src/ipc_server.cu)),
  with size/`n_steps` bounds checks. Add `IpcRequestType::SetProgram` to `ipc_protocol.h`.
- **[Step-2]** `ApplySetProgram` in `coordinate_daemons.cu`: validation (§D.2) + **unroll** the
  `RepeatBlock` into `steps[]`, all **before** the write window, then the **same seqlock** as
  `ApplySetPipeline` ([coordinate_daemons.cu:5](../../../../src/coordinate_daemons.cu)).
  **Landed 2026-07-01 (§5.7/D2.28):** after successful validation, write `reserve_peak[]` beside
  `steps[]` and initialize `work_pool_free` to `N_WORK_SLABS − Σ carve-outs` (carve-outs are zero in the
  Step-2 dummy linear path).

### D. Snapshot generalization (the real work — DESIGN §6.3)
- **[Step-2]** **D.1 — payload transport. DECIDED: folded inline section list + device unroll** (matches
  DESIGN §6.1). Send the program as a compact `SetProgramPayload` with `n_sections`; each section is
  either a folded `RepeatBlock` or a tiny flat tail. This covers the normal repeated transformer body plus
  `OutputHead` tail while fitting `CMD_PAYLOAD_BYTES`; `ApplySetProgram` concatenates the expanded
  sections into `steps[]`. The host-pinned staging-buffer path (for a program too large to express inline)
  is **reserved, not built in 5a** — do not implement it now.
- **[Step-2]** **D.2 — generalized load-time validation** (mirror
  [coordinate_daemons.cu:15](../../../../src/coordinate_daemons.cu)). **Active Step-2 gates** (all
  computable at load, no Step-3 input — reject with `InvalidPayload`):
  - every `steps[i].next_pc < n_steps`; every `node_kind` registered (Step-2 dummy kinds `Legacy/TestA/
    TestB` count as registered; the gate is a simple `node_kind < MAX_BLOCK_CLASS` check plus an
    optional registered-id bitmap — see §"Exact work list" for the lean choice); terminal-reachable;
  - **unroll-overflow gate (new):** for each `RepeatBlock`, `base_layer + (count-1)·layer_stride ≤ 0xFFFF`
    (the unrolled `layer_idx` must fit `uint16_t` — a deep model with large `count` × `layer_stride > 1`
    would otherwise silently wrap); and the total unrolled `n_steps ≤ MAX_PROGRAM_STEPS`.
  - **Inert stub:** `K_max ≥ 1` satisfiable (Step 1 §3d — needs the per-SOP block-set from Step 3) returns
    true for now, finalized with Step 3.
- **[Step-2]** **D.3 — reader.** Resolve the single needed step `program[pc]` under one seqlock read.
  This is O(1), avoids a whole-array copy, and is sufficient because Step 2's runtime swap is
  **quiesced**, not hot: `SetProgram` may be invoked while the TAPID service is running, but the swap
  protocol first blocks admission, voids/rejects not-yet-admitted inputs, drains all old-program work,
  then installs the new program on all devices. **Scope of the guarantee:** the seqlock gives a torn-free
  read of the step being resolved; the stamped `pc'` freezes the successor index for the block; global
  quiesce guarantees that a later `SetProgram` cannot race an in-flight block and reinterpret that index
  under a different `steps[]`. A future true hot-swap mode that lets old and new programs overlap would
  need a full per-batch `steps[]` snapshot or a program-version handle carried with the block; that is
  explicitly out of Step 2.
- **[in-code / preserve]** **Fallback**: `program == nullptr` (or `n_steps == 0`) → Legacy single-op path
  ([scheduler_daemons.cu:357](../../../../src/scheduler_daemons.cu)) unchanged.

### E. Cross-device + update coherence (reserve only — DESIGN §3, §6.6)
- **[Step-2]** Document the replicated-**program** invariant; bootstrap loads the **same** `steps[]` on
  every device.
- **[Step-2]** Reserve the global-quiesce hook for runtime program swap (issue-fence control surface,
  OVERVIEW §1.4). Swap is live control-plane work (no recompile, no service restart), but it is a hard
  boundary: block new admission, void/reject not-yet-admitted inputs, drain all device-group work and
  handoffs from the old program, install the same new program everywhere, then acknowledge success and
  allow new inputs. **The drain precondition itself is already implemented** by
  `BlockInputAdmission`/`WaitAcceptedInputDrained`; no new drain controller code in Step 2.
- **[Step-2]** Cross-device PC continuity (sender-stamps-destination-PC) is **specified, realized in
  Step-5 channel + 5b dispatch work** — no Step-2 code beyond the invariant note. D2.6 is decided: all
  devices load the same program; the producer that fills a destination block owns the destination `pc`
  stamp and publishes it before `B_READY`.

### F. Advancement & scheduling modes (DESIGN §5.2–§5.4)
- **[Step-2]** **Two-level unblock (D2.10).** Confirm cross-node advancement rides `B_READY` + JobIssuer
  pull; the waitlist stays intra-ScoreBoard only. No new cross-ScoreBoard dep structure.
- **[Step-2 landed 2026-07-07]** **Issue-time worker-queue rotation (D2.10a).** A per-device
  persistent `worker_base_cursor` lives in pipeline/runtime substrate state, modulo `effective_n_workers`.
  After JobIssuer has successfully claimed one input DataBlock's SOP firing and is about to publish that
  issue's jobs, it snapshots the cursor into the SOP ScoreBoard as `worker_base_ind`, then advances the
  persistent cursor by one. Initial stage-0 enqueue and SBW promotion both target
  `(job.job_id + job.sb->worker_base_ind) % effective_n_workers`. Do not advance on failed/retried issue
  attempts, worker completion, or SBW completion. This is a scheduling-fairness tweak only; it must not
  change `job_id` semantics used by tile readiness, row/col counters, or stage dependency checks.
  **Scheduling-order note (2026-07-10, issue #64):** workers drain only their own FIFO queue, so under
  rotation a later small issue can land behind an earlier issue's long-running tile (one-tile head-of-line
  wait) even while other workers idle. Correctness/combination is unaffected; issue-ORDER properties
  (Mode-T fill, per-seq ReadyEmit precedence) are statistical, not guaranteed, for adversarial tile
  geometries. Rotation actually de-correlates the old systematic pileup of every 1-tile issue onto
  worker 0. Tests asserting inter-batch order must use rotation-aware geometry (wheel T1.3 /
  movement T3.2 do, since #64); revisit only if per-job latency SLOs (decode) ever demand work stealing.
- **[Step-2]** **`sched_mode ∈ {T, L, P}`** in `RuntimeConfig`, **default `T`** (the norm, D2.11) + a
  `ConfigField::SchedMode` entry (runtime-switchable via the existing `UpdateConfig` path,
  [coordinate_daemons.cu:51](../../../../src/coordinate_daemons.cu)).
- **[Step-2, landed 2026-07-01]** **Admission budget + ledger wiring (`work_pool_free` + `ReservedSet`).**
  JobIssuer charges `reserve_peak[entry_pc]` from `DeviceConfig.work_pool_free` only when the claimed
  source is `term_in`; mid-pipeline sources recover their bound scoreboard through `DataBlock.bound_sb` and
  never make another global claim. `ClaimPipelineSink` uses a non-blocking scan, and when a bound set
  exists it claims a private spare from that set. SBW parks bound scoreboards for mid-pipeline outputs and
  returns the reserve at terminal/error by walking the set. The trace ring still needs to record
  `BudgetAdmit`/`BudgetRelease`/`ReservedSet*` events for Gate B.
- **[Step-2]** **Mode T — drain-priority fetch.** Generalize the source fetch from the first-`B_READY`
  cursor scan ([scheduler_daemons.cu:342](../../../../src/scheduler_daemons.cu)) to **highest-`pc`
  `B_READY`** (bounded scan over the fixed pool; per-`pc` ready-lists are a later optimization).
- **[Step-2]** **Mode L — traced fetch.** Hold the just-stamped successor `BlockRef` and poll **that**
  block instead of scanning; admit no new stage-0 batch until terminal. Wire: feed
  `this_buffer_out`'s ref into the next JobIssuer iteration. At Recombine boundaries it resumes from the
  fresh `B_READY` output block the destination-side Recombine SOP publishes (an ordinary
  `B_FILLING→B_READY` accumulator); there is no retained/reserved block to avoid (D1.15).
- **[Step-2]** **Mode P — SPEC-ONLY in Step 2, implementation DEFERRED to 5b (DESIGN §5.3/§5.5).** The
  leaving-boundary trigger keys on a step flagged `DeviceScatter` — a **5b node_kind that does not exist
  in Step 2** — so there is nothing for the detector to fire on and **no dummy-SOP test can exercise
  it** (test gate covers T/L only). Step 2 reserves the `P` enum value and documents the design; the
  per-batch not-yet-at-boundary counter, the leaving-boundary detector, and the Mode-P test land with 5b.
  **Do not implement the detector against a fake boundary in Step 2.** (Design intent, for the record:
  trace like L on-device; the moment all remaining in-flight jobs sit at a device-leaving boundary or
  none run, admit + trace the next furthest-`pc` batch — not when data has physically left. Free when the
  batch's program path is **forward**; under a **zig-zag** return path the inbound batch re-enters
  normally.)
- **[Step-2]** **5b ripple — do NOT implement in Step 2, record only.** Recombine (§5.4) needs ordinary
  contribution `DataBlock`s (no retained anchor — D1.15), a `B_FILLING` accumulator whose scoreboard
  `expected` = the key's contribution count, commutative contribution accumulation, and the
  `ReadyEmitSelector` emit hook plus `OutputPcPolicy`. Step 2 only establishes the advancement framework:
  completed emit outputs are ordinary stamped `B_READY` DataBlocks. The framework supports default advance
  and SOP-declared recirculation, but not arbitrary per-row Pipeline branches in Step 2.
- **[Step-2]** **Trigger/publication boundary (record only).** The 5b Recombine SOP is triggered by
  arrived `ContribBlock`s or a window/watermark, sums them into the `B_FILLING` accumulator (validating
  `slot_epoch`), and publishes it `B_READY` on scoreboard completion. Step 2 must not bake block-granular
  all-rows advancement or unconditional `next_pc` stamping that would prevent finer (per-sequence) gating
  later (D3.6).
- **[pre-landed]** **No retained-lifecycle dependency (D1.15 dropped).** Step 1 ships **no**
  `JoinMeta`/`RetainPolicy`/`B_RESERVED` — none are needed. The `B_READY`-pull model applies unchanged;
  the per-sequence ready signal (Attention re-batch SOP) is a **phase-5b** concern (D3.6 →
  ../phase5b/DESIGN_step8_sequence_ready_rebatch.md), not a 5a substrate field.

## Step 2 Delta — Exact Work List (the precise "what we need to do")

This is the prioritized, code-reconciled work list. Each item names the file, the symbol/line, and the
delta. Do them in order — later items depend on earlier naming/fields.

### Phase 1 — Types & constants (no logic; compile-clean once done)
1. **`include/config.cuh`**: raise `MAX_BLOCK_CLASS` 16→64; add `MAX_PROGRAM_STEPS` (init 512); add
   `INVALID_PC = 0xFFFFFFFFu`.
2. **`include/buffer_types.cuh`**:
   - Add `enum class SchedMode : uint8_t { T = 0, L = 1, P = 2 };`.
   - Add `Step { BlockClass node_kind; uint16_t layer_idx; uint32_t next_pc; uint8_t flags; };` + a
     `static_assert` on `sizeof(Step)`. **`BlockClass` is `uint16_t`** (2 bytes, not 1 —
     [buffer_types.cuh:186](../../../../include/buffer_types.cuh)). Natural layout: `node_kind`(2) +
     `layer_idx`(2) + `next_pc`(4) + `flags`(1) = 9 bytes, padded to **12** for `uint32_t` alignment.
     **Do not `#pragma pack`** — packing to 9 would misalign `next_pc` (offset 5), which is bad for GPU
     loads. So `sizeof(Step) == 12`; the `static_assert(sizeof(Step)==12)` documents the ABI and gates
     the payload-budget math below. (If an 8-byte Step is ever needed, the path is to bit-pack
     `flags`+`layer_idx` into the `node_kind`/`next_pc` padding, not to misalign `next_pc`.)
   - Add `PipelineProgram { cuda::atomic<uint32_t, cuda::thread_scope_system> version{0}; uint32_t
     entry_pc; uint32_t n_steps; Step steps[MAX_PROGRAM_STEPS]; };`.
   - Add `uint32_t pc{INVALID_PC};` to `DataBlock` (after `layer_idx` at line 235; before `expert_id`).
     Document: authoritative only once stamped; default sentinel traps an erroneous fetch.
   - Add `BlockClass::TestA` and `BlockClass::TestB` to the existing enum at line 186 (generic dummy
     kinds for the transition test only — NOT MoE ids).
    - Add `SetProgramPayload` (folded section list). **Concrete caps with 12-byte `Step`** (the
      `CMD_PAYLOAD_BYTES = 328` budget is tight, so the caps are pinned, not "pick later"):
      ```cpp
      // config.cuh:
      static const size_t MAX_SECTION_STEPS   = 7;   // steps in one section body (≤ 7)
      static const size_t MAX_PROGRAM_SECTIONS = 3;  // sections per payload (≤ 3)

      // buffer_types.cuh:
      struct ProgramSection {
          uint8_t  tag;           // 1=RepeatBlock, 2=FlatTail
          uint8_t  n_steps;       // body length (≤ MAX_SECTION_STEPS)
          uint16_t base_layer;    // RepeatBlock only (0 for FlatTail)
          uint16_t layer_stride;  // RepeatBlock only (1 for FlatTail)
          uint32_t count;         // RepeatBlock only (1 for FlatTail)
          Step     steps[MAX_SECTION_STEPS];  // 12 * MAX_SECTION_STEPS = 84 bytes
      };
      // Layout: header 10 bytes (1+1+2+2+4) → padded to 12 (Step is align-4) + 84 = 96 bytes/section.
      struct SetProgramPayload {
          uint32_t       entry_pc;
          uint8_t        n_sections;   // ≤ MAX_PROGRAM_SECTIONS
          uint8_t        _pad[3];
          ProgramSection sections[MAX_PROGRAM_SECTIONS];
      };
      static_assert(sizeof(SetProgramPayload) == 8 + 3*96, "8 header + 3*96 = 296 ≤ 328");
      static_assert(sizeof(SetProgramPayload) <= CMD_PAYLOAD_BYTES, "SetProgram fits inline payload");
      ```
      **Budget check:** 8 (header) + 3 × 96 (sections) = **296 ≤ 328** ✓ (32 bytes spare). Covers the
      common MoE form (1 repeat body of ≤7 steps + 1 `OutputHead` flat tail + 1 spare for an irregular
      head/tail). `MAX_SECTION_STEPS=8` would make each section 108 bytes → 3 sections = 324+8 = 332 > 328
      (overflows); if an 8-step body is ever needed, drop `MAX_PROGRAM_SECTIONS` to 2 (216+8 = 224 ✓) or
      use the reserved pinned-staging fallback. Add `HostCommandType::SetProgram = 4`.
   - Add `SchedMode sched_mode;` to `RuntimeConfig` (line 90) + `ConfigField::SchedMode = 5` (line 109).
3. **`include/device_config.cuh`**: add `PipelineProgram* program;` alongside `pipeline` (line 47).
4. **`include/device_agent.cuh`**: add `PipelineProgram* h_program_{nullptr};` (host readback mirror) +
   `PipelineProgram* d_program_{nullptr};` (device HBM) members + `GetDeviceProgram()`/`GetHostProgram()`
   getters.

### Phase 2 — Device allocation + wiring (mechanical)
5. **`src/device_agent.cu`** `DeviceMemAlloc()`: `cudaMalloc(&d_program_, sizeof(PipelineProgram))` +
   `cudaMemset` to 0; set `h_program_` to a host-side mirror for readback (or just use
   `cudaMemcpy` D→H when needed — choose the simpler one: a `cudaMallocHost` mirror is fine for
   validation/debug). Initialize `version=0`, `n_steps=0`, `entry_pc=INVALID_PC`. Allocate
   `d_work_pool_free_` and initialize it to `N_WORK_SLABS`.
6. **`src/device_agent.cu`** destructor: `cudaFree(d_program_)` (+ `cudaFreeHost(h_program_)` if used).
7. **`src/host_scheduler.cu`** `WireUpCrossDevicePointers()`: add `cfg.program = agents_[i]->GetDeviceProgram();`
   alongside `cfg.pipeline` (line 59).

### Phase 3 — Device-side writer + decoder (the `ApplySetProgram` core)
7a. **`include/pipeline_validate.cuh`** (new): factor validation + unroll into ONE pure
    `__host__ __device__` function — the **single validation authority** reused in three places (no
    `d_config` dependency; takes a payload, emits staging + verdict):
    ```cpp
    struct ProgramUnroll { Step staging[MAX_PROGRAM_STEPS]; uint32_t n_steps; uint32_t entry_pc; };
    // Pure: depends only on the payload + compile-time caps. No globals, no kernel, no atomics.
    __host__ __device__ HostCommandResult
    ValidateAndUnrollProgram(const SetProgramPayload& p, ProgramUnroll& out);
    ```
    The three call sites: **(i)** `ApplySetProgram` on device (item 8) — call it, then only seqlock-write
    `out.staging`; **(ii)** `host_scheduler::set_program` on host (item 20) — call it BEFORE `SendCommand`
    to **fail-fast on a bad program with no device round-trip**; **(iii)** Gate A1 (item 23) — call it
    directly on the host, no kernel launch, no mock `d_config`. One function, one set of rules, tested once.
    Operates on POD (`SetProgramPayload` + `Step[]`) only — never instantiates `PipelineProgram` (which
    carries the device `cuda::atomic version`), so the host path compiles/runs GPU-free.
8. **`src/coordinate_daemons.cu`**: add `ApplySetProgram(const SetProgramPayload& payload)`:
   - **Validate + unroll:** call `ValidateAndUnrollProgram(payload, unroll)` (item 7a). On non-`Ok`,
     return the error **without** touching the live program. Active gates inside the helper: `n_sections
     <= cap`; each `RepeatBlock`/`FlatTail` well-formed; **unroll-overflow** `base_layer +
     (count-1)*layer_stride <= 0xFFFF` and running `n_steps <= MAX_PROGRAM_STEPS`; every unrolled
     `node_kind` registered (Step-2 lean check: one of `Legacy/TestA/TestB` — small `switch` or bitmap;
     real registry in Step 3); **terminal-reachable** from `entry_pc` via `next_pc` within `n_steps`
     (cycle guard); every `next_pc < n_steps`.
   - The unrolled `out.staging` is `Step[MAX_PROGRAM_STEPS]` (512·12B = 6KB — fits `__shared__`/stack on
     the `HostCommandDecoder` thread-0; else a small HBM scratch).
   - **Seqlock writer** mirroring `ApplySetPipeline` lines 32-47: `version` odd → `__threadfence_system`
     → copy `out.staging` into `d_config.program->steps[]` + set `entry_pc`/`n_steps` → fence → `version` even.
   - **Landed 2026-07-01 (§5.7/D2.28):** after a successful install, initialize `work_pool_free` to
     `N_WORK_SLABS − Σ carve-outs` and store `reserve_peak[]` in the program.
   - **Inert stub:** `K_max >= 1` check returns true unconditionally (real gate is Step 3).
9. **`src/coordinate_daemons.cu`** `DecodeHostCommand` (line 115): add
   `case HostCommandType::SetProgram: return ApplySetProgram(*reinterpret_cast<const SetProgramPayload*>(cmd.payload));`.
10. **`src/coordinate_daemons.cu`** `HostCommandDecoder` (line 134): extend the guard
    `d_config.pipeline != nullptr` to `(d_config.pipeline != nullptr || d_config.program != nullptr)` so
    the decoder runs when only a program is loaded.

### Phase 4 — JobIssuer program path + output stamp (the core logic)
11. **`src/scheduler_daemons.cu`**: add a program single-step reader
    `__device__ bool ReadProgramStep(uint32_t pc, Step& out)` — same seqlock shape as
    `ReadPipelineSnapshot` (line 224) but reads one `Step` from `d_config.program->steps[pc]` under the
    version seqlock; returns false if `program == nullptr` or `pc >= n_steps` or version torn.
12. **`src/scheduler_daemons.cu`** `InitOutBuffer` (line 204): extend to stamp
    `to->pc = pc_out` (+ cache `to->block_class`/`to->layer_idx` from `program[pc_out]`). The default
    `pc_out = steps[src.pc].next_pc`; in Step 2 the SOP-output-policy is always `DefaultNext` (no SOP
    registry), so `pc_out = program[src.pc].next_pc`. Keep the existing `func_type`/`directive_type`
    propagation for the dummy compute path.
13. **`src/scheduler_daemons.cu`** `JobIssuer` (line 313): add the **precedence branch** at the top of
    the issue loop (after fetching the source block):
    - **(1)** `program != nullptr && program->n_steps > 0` → **program path**:
      - `ReadProgramStep(src->pc, step)`.
      - Compute `pc_out = step.next_pc` (default); read `program[pc_out]` only for cached
        node_kind/layer_idx on the output stamp.
      - **Meta-pool selection:** if `frontier.step.flags & TERMINAL_META` → fetch sink from `term_out`
        (pinned-DRAM); else → `work_pool` (HBM). (Generalizes the unconditional `term_out` fetch at
        line 344.)
      - `InitOutBuffer` stamps `sink.pc = pc_out` + caches.
      - Issue the dummy single-op job (MatSum-identity) — same as the Legacy path but driven by `step`.
      - If `step.flags & TERMINAL` → route sink to output path (not re-queued into the program).
    - **(2)** else `pipeline != nullptr && n_stages > 0` → **stage-list path** (current code, unchanged).
    - **(3)** else → **Legacy single-op fallback** (current code, unchanged).
14. **`src/scheduler_daemons.cu`** `JobIssuer`: add **Mode-T drain-priority fetch** — replace the
    cursor-based `FetchBuffer` call at line 342 with a highest-`pc` scan over `term_in` (and, in the
    program path, over `work_pool` sources too once intermediate blocks circulate). Bounded scan over the
    fixed pool; per-`pc` ready-lists are a later optimization.
15. **`src/scheduler_daemons.cu`** `JobIssuer`: add **Mode-L traced fetch** — when `sched_mode == L`,
    hold the just-stamped successor `BlockRef` and poll **that** block instead of scanning; admit no new
    stage-0 batch until the current one terminates. **Wire (landed 2026-07-03, refined from the original
    `__shared__` 2-state prescription):** `__device__` globals `g_mode_l_state`/`g_mode_l_block`/
    `g_mode_l_epoch` + a 3-state machine (`MODE_L_IDLE`/`MODE_L_TRACING`/`MODE_L_AWAIT_TERMINAL`).
    `TRACING` polls the stamped successor (mid-pipeline, `TryClaimReadyBlock`); `AWAIT_TERMINAL` waits
    for the terminal sink to leave `B_FILLING` (SBW publishes `B_READY` on batch completion); a
    `slot_epoch` stale guard drops the trace if the slot was recycled. State is written only by the
    JobIssuer block's thread 0, so plain `__device__` globals suffice (one JobIssuer per device).
16. **Landed 2026-07-01 (§5.7.1/D2.28):** JobIssuer `term_in` admit reserves `reserve_peak[entry_pc]`
    from the `free` counter (only at `term_in`, never mid-pipeline); SBW terminal/error completion returns
    `reserve_peak` to `free`. Mid-pipeline advance indexes the batch's `ReservedSet` and never touches
    `free`. **Landed 2026-07-03:** the `B_DROPPED` suffix-drop handshake (`DropSurplusReserved` mark at
    the mid-pipeline suffix-max shrink + `FinalizeDroppedReserved` at SBW producer completion, §5.6.6/§5.6.7)
    and its trace events (`BudgetShrink`/`ReservedSetDrop`) are wired and asserted by Gate B8.
16a. **Landed 2026-07-07 (D2.10a):** issue-time worker-base rotation. Concrete edit surface:
    `src/scheduler_daemons.cu` persistent per-device `worker_base_cursor`, `include/buffer_types.cuh`
    `ScoreBoard::worker_base_ind` snapshot, shared `WorkerQueueTarget` for initial enqueue and
    `PromoteReadyWaitingJobs`, plus source-contract checks that no raw `job_id % N_WORKERS_PER_DEVICE`
    target remains in JobIssuer/SBW promotion paths. `job_id` remains unchanged because it is still the
    tile identity for `TileLocal`, row/col completion counters, and `stage_tile_done`.
17. **`src/coordinate_daemons.cu`** `ApplyUpdateConfig` (line 51): replace the current blanket
    `if (payload.value == 0u) return InvalidPayload;` with per-field validation, then add
    `case ConfigField::SchedMode: if (payload.value > 2u) return InvalidPayload; rc->sched_mode = (SchedMode)payload.value; break;`.
    Existing positive-only numeric knobs keep their `value != 0` guard inside their cases. This is
    required because `SchedMode::T == 0` is the default and must be accepted by `UpdateConfig`.

### Phase 5 — Feeder entry stamp + host API + IPC + builder
18. **`include/device_agent.cuh` / `src/io_interface.cu`**: give each `DeviceAgent` feeder a host-side
    active-entry cache set by `HostScheduler::set_program` only after all devices acknowledge:
    `std::atomic<uint32_t> active_entry_pc_{INVALID_PC};` plus
    `void SetActiveProgramEntryPc(uint32_t pc)` / `uint32_t ActiveProgramEntryPc() const`. In
    `DrainTokenQueue` (the R7 CAS critical section around line 134), after the `compare_exchange` claim
    succeeds and before `B_READY`, stamp `ti->pc = ActiveProgramEntryPc()`. If the value is
    `INVALID_PC`, leave the block on the Legacy path and keep the existing `func_type`/`directive_type`
    semantics. Do not make the feeder peek into device HBM or the command payload; the host scheduler owns
    accepted-program state.
19. **`include/tapid/pipeline.cuh`** (new file): minimal `PipelineBuilder` — host-side ergonomics for
    composing a `SetProgramPayload` from sections. API surface:
    ```cpp
    class PipelineBuilder {
      public:
        PipelineBuilder& set_entry_pc(uint32_t entry_pc);
        PipelineBuilder& add_repeat_block(const Step* body, uint8_t period,
                                          uint32_t count, uint16_t base_layer,
                                          uint16_t layer_stride);
        PipelineBuilder& add_flat_tail(const Step* tail, uint8_t n);
        SetProgramPayload build() const;   // validates n_sections <= MAX_PROGRAM_SECTIONS
      private:
        uint32_t entry_pc_{INVALID_PC};
        uint8_t  n_sections_{0};
        ProgramSection sections_[MAX_PROGRAM_SECTIONS]{};
    };
    ```
    Pure host code (no `__device__`, no megakernel link). This is the "Runtime API helper" from OVERVIEW
    §5 pulled forward from Step 6 because Step 2's test needs it and Step 3/5b will reuse it. **Do NOT
    pull `REGISTER_SOP`/`REGISTER_WORKER_OP` forward** — those are compiled `__device__` fn-ptr macros
    (Step 3/4) that require Steps 3–4 design frozen.
20. **`include/host_scheduler.cuh` / `src/host_scheduler.cu`**: add
    `HostCommandResult set_program(const SetProgramPayload& payload,
    std::chrono::milliseconds timeout = 1000ms);` — takes a built payload (from `PipelineBuilder::build()`
    or hand-constructed). **First call `ValidateAndUnrollProgram` (item 7a) on the host and return its
    error immediately on non-`Ok`** — reject a malformed program before any device round-trip or admission
    block. Only on `Ok`, in this exact order: **(1)** `BlockInputAdmission` / `WaitAcceptedInputDrained`
    (reuse the existing helpers); **(2)** `SendCommand` to each device and collect acks; **(3)** on full
    ack, mark the host accepted-program snapshot active **and** `SetActiveProgramEntryPc(payload.entry_pc)`
    on every agent; **(4)** *then* `UnblockInputAdmission`. **Order is load-bearing:** the entry-cache
    update (3) must precede the unblock (4) — if the feeder resumes first it would stamp blocks with the
    stale/`INVALID_PC` entry. On partial failure, do **not** update the snapshot or feeder entry cache;
    `UnblockInputAdmission` (the old program is still active) and return the first non-`Ok` result. (No
    `logical_id` arg in Step 2 — one program is installed on every device in the group; a per-group
    selector is a later multi-program concern.)
21. **`include/ipc_protocol.h`**: add `IpcRequestType::SetProgram = 0x08`.
22. **`src/ipc_server.cu`** `HandleClient` (line 225 area): add
    `case IpcRequestType::SetProgram: { ... memcpy payload, call sched_->set_program, WriteResult }`.

### Phase 6 — Test gate (host-side unit tests + device integration tests + trace instrumentation)
23. **`tests/pipeline_test.cu`** (new) — **host-side unit tests** (no GPU, fast):
    - `ApplySetProgram` validation logic: out-of-range `next_pc`, unregistered `node_kind`,
      non-terminal cycle, unroll-overflow (`base_layer + (count-1)*layer_stride > 0xFFFF`, expanded
      `n_steps > MAX_PROGRAM_STEPS`) → `InvalidPayload`; live program untouched. (Test the validation
      function directly with a mock `d_config`, or factor the validation into a `__host__ __device__`
      helper so the host test calls it without a kernel launch.)
    - Folded-replay unroll: a `RepeatBlock` (body × count, `layer_stride=1`) produces the identical
      flat `steps[]` an explicit unrolled program would.
    - `SetProgramPayload` / `ProgramSection` / `Step` `static_assert`s (compile-time — no runtime).
    - `PipelineBuilder::build()` round-trip: builder output matches a hand-constructed payload.
24. **`tests/pipeline_test.cu`** (cont.) — **device integration tests** (GPU, `pipeline-test` target):
    pc-stamping + advance + TERMINAL, meta-pool selection, seqlock install/read safety,
    Mode T/L issue-trace accuracy, block-conflict freedom, Legacy regression. See §Test Gate for the
    full assertion classes.
25. **Per-issue-round trace buffer** (test instrumentation, behind `#ifdef TAPID_TEST_PIPELINE_TRACE`):
    a small HBM ring the JobIssuer writes one record per issue round and the test reads back. Needed
    because Mode T/L are distinguished by *issue order*, not wall-clock (identity ops are ~instant).
    ```cpp
    enum class TraceEvent : uint8_t {
        Issue = 0,          // JobIssuer selected a B_READY frontier and issued a SOP
        BudgetAdmit,        // term_in admission decremented the free counter
        BudgetShrink,       // suffix drop returned capacity while the ReservedSet stayed bound
        BudgetRelease,      // terminal/error released the bound ReservedSet
        ReservedSetClaim,   // bound ReservedSet was claimed at admission
        ReservedSetDrop     // one or more reserved slabs entered B_DROPPED/final release
    };

    struct IssueTraceRecord {
        uint32_t round;          // monotonic cross-daemon trace counter
        TraceEvent event;        // issue vs budget/ledger transition
        uint8_t  source_pool;    // source pool for Issue; 0xFF if not applicable
        uint8_t  sink_pool;      // sink pool for Issue; proves current-step meta-pool selection
        uint8_t  reserved_n;     // current ReservedSet bound after this event
        uint32_t source_dblock;  // claimed source block id, or 0xFFFFFFFF
        uint32_t sink_dblock;    // claimed sink block id, or 0xFFFFFFFF
        uint32_t pc;             // source pc / budget owner pc
        uint32_t pc_out;         // stamped successor pc, or INVALID_PC
        uint32_t batch_id;       // batch correlation (from request_id / token_id.seq_id)
        uint32_t reserve_peak;   // suffix-max peak charged/released for this batch/frontier
        uint32_t free_before;    // work-pool free counter before budget event; 0xFFFFFFFF for pure Issue
        uint32_t free_after;     // work-pool free counter after budget event; 0xFFFFFFFF for pure Issue
    };
    ```
    Home: a **dedicated shared ring**, NOT `DaemonStatus` — JobIssuer and SBW both append, so the round
    index must be one atomic shared across both daemons (`DaemonStatus` is per-daemon and can't give a
    single monotonic order). Pin it to `DeviceConfig` behind the flag:
    ```cpp
    struct IssueTraceRing {                 // behind #ifdef TAPID_TEST_PIPELINE_TRACE
        IssueTraceRecord recs[N_TRACE];
        cuda::atomic<uint32_t, cuda::thread_scope_device> idx{0};
    };
    // DeviceConfig: IssueTraceRing* trace{nullptr};
    ```
    Each writer does `uint32_t r = trace->idx.fetch_add(1); trace->recs[r % N_TRACE] = rec;` — the
    `fetch_add` gives the cross-daemon issue/complete/budget ORDER the Mode T/L assertion needs. Test does
    `cudaMemcpy` D→H and replays `recs[0..min(idx,N_TRACE))`. **Not a production API** — the field, the
    ring alloc, and the write sites all compile out unless `TAPID_TEST_PIPELINE_TRACE` is defined.
26. **`Makefile`**: add
    `pipeline-test: $(PIPELINE_TEST_TARGET)` +
    `$(PIPELINE_TEST_TARGET): tests/pipeline_test.cu | $(BUILD_DIR)` + `$(NVCC) $(NVCC_FLAGS) $< -o $@`
    (single-call nvcc style like `datablock-test` at line 90). The host-side unit tests run as part of
    the same binary (no separate target); they gate-out early if `nvcc`/GPU is absent.

## Test Gate

> **Testing strategy — why the dummy-SOP gate is sufficient for Step 2, and what it deliberately does
> NOT cover.** Step 2 owns the *advancement machinery* (pc-stamping, `next_pc` resolution, meta-pool
> selection, Mode T/L fetch policy, budget/ledger trace points, seqlock install, validation). The
> dummy-SOP gate tests exactly that machinery — the program path resolves `steps[pc]` for the stamp,
> and the existing single-op path (MatSum) does the compute; `node_kind` is a label the test asserts on.
> No `SopFor`, no SOP registry, no WorkerOp ABI (those are Step 3/4). The items this gate deliberately
> does not cover are listed once in **Deferred / Not In The Step-2 Gate**.
>
> **What a "dummy SOP" is (D2.16).** A **value-preserving op** — identity / MatSum-identity / copy-out —
> issued through the existing single-op path driven by the program. **No `SopFor`, no SOP registry** (that
> is Step 3). Value-preservation makes correctness trivially checkable, and labeled `seq_id`/`pos` let the
> test assert result-tracing accuracy. **Stronger variant (recommended):** use MatSum with a *known
> non-zero expert value* (`out = in + expert_value`) — still the Legacy path, still trivially checkable,
> but `out != in` catches pc-stamp-misroute bugs that pure identity would mask (a wrong pc with identity
> still gives `out == in`; with a non-zero expert, a misroute produces the wrong expert's value).
>
> **Three assertion classes — only one is value-based; do not skip 2 and 3.** (1) **correctness/trace** =
> value check + label-to-home/output match; (2) **block-conflict** = CAS claim exclusivity (no two
> issue rounds hold the same `dblock_id` in `B_FILLING`); (3) **Mode L/T accuracy** = assert on the
> **issue/admission trace, NOT wall-clock** — identity ops are ~instant, so modes are distinguished only
> by *issue order*. This requires the **per-issue-round trace buffer** (Phase-6 item 25) the test reads
> back; the qualitative perf read rides this same trace.

### Gate A — Host-side unit tests (no GPU; fast; run first)

These catch logic bugs without device integration. Factor the validation + unroll logic into
`__host__ __device__` helpers so the host test calls them directly (no kernel launch), or test against
a mock `d_config`.

- **A1. Validation rejection.** A program with an out-of-range `next_pc` / an unregistered `node_kind`
  / a non-terminal cycle / an unroll overflow (`base_layer + (count-1)·layer_stride > 0xFFFF` or
  expanded `n_steps > MAX_PROGRAM_STEPS`) is rejected with `InvalidPayload`; the live program is
  untouched.
- **A2. Folded-replay unroll.** A `RepeatBlock` (body × count, `layer_stride=1`) produces the identical
  flat `steps[]` an explicit unrolled program would.
- **A3. Payload/builder ABI.** `sizeof(Step)==12`, `sizeof(SetProgramPayload) <= CMD_PAYLOAD_BYTES`,
  `PipelineBuilder::build()` round-trips a hand-constructed payload (section caps, `n_sections` bounds).
- **A4. Seqlock odd/even logic.** The writer's odd→fence→even sequence and the reader's v1==v2 && even
  check behave correctly under interleaved write/read (host-side simulation; the device-side fence
  ordering is covered by Gate B4).
- **A5. Host control-plane state.** `set_program` host-fail-fast rejects bad payloads without blocking
  admission or sending a command; a partial all-device ack leaves the previous accepted snapshot and
  feeder `active_entry_pc` unchanged; a full ack updates both. `update_config(SchedMode::T)` accepts
  value `0`, while invalid mode `3` rejects.

### Gate B — Device integration tests (GPU; `pipeline-test` target)

- **B1. Transition test.** A small `steps[]` program (`A→B→A→…→TERMINAL`, `next_pc` chain, one `B` step
  at a higher `layer_idx`) over dummy SOPs (MatSum with known expert value): drive several rounds;
  assert the feeder stamps the source with `entry_pc`, each sink is stamped with the correct `pc'` (and
  cached `node_kind`/`layer_idx`), `pc` advances via `next_pc`, it terminates on the `TERMINAL` step,
  **and per-token `out == in + expected_expert` with labels landing at the right slot**.
- **B2. Meta-pool selection.** A `TERMINAL_META` step routes the sink to the DRAM terminal pool; an
  internal step keeps it in the HBM work pool (assert `pool_id` from the trace record).
- **B3. Seqlock install/read safety.** Exercise `SetProgram` install while no old-program work is in
  flight (the Step-2 quiesced-swap precondition); assert the reader never observes an odd version's
  contents and the accepted program becomes visible only after the even-version publish / command
  acknowledgement. Do **not** test concurrent in-flight hot swaps in Step 2; that mode is out of contract.
- **B4. Mode T/L advancement + budget/ledger admission (assert on the issue trace, not timing).** Over a
  multi-step program with ≥2 batches: Mode T keeps the JobQueue non-empty and drains highest-`pc` first;
  term-in admission emits `BudgetAdmit` with `free_before >= reserve_peak` and
  `free_after == free_before - reserve_peak`; mid-pipeline `Issue` records reuse the bound
  `ReservedSet` (`reserved_n > 0`) and **do not** emit another `BudgetAdmit`; suffix drops and terminal
  completion emit `BudgetShrink`/`BudgetRelease` events that monotonically restore `free`. Mode L traces
  one batch to terminal before admitting the next (assert — from the trace — that the second batch's
  `BudgetAdmit` / stage-0 `Issue` does not occur until the first batch's terminal `BudgetRelease`).
- **B5. Block-conflict freedom.** Across all rounds, no two issue rounds ever hold the same
  `dblock_id` in `B_FILLING` (CAS claim exclusivity); replay the claim log (from the trace) and assert
  no overlap. This is the substrate-CAS guarantee under pipeline pressure, distinct from value
  correctness.
- **B6. Regression.** Legacy single-op flow still runs (`program == nullptr` fallback; Legacy node-kind
  has a single TERMINAL step; the program/pipeline/Legacy precedence §4 resolves to Legacy).
  Use a bounded regression harness such as Phase 4 E2E or a future non-interactive Legacy runner; the
  current `./build/tapid_test 0 1 2` binary is an interactive/self-test loop and is not a pass/fail gate.
- **B7. Release-before-cleaner stress.** Terminal `ReleaseReservedSetToCleaned` returns the input work
  slab to `B_CLEANED` *before* the `BufferCleaner` phase; safety rides `ShouldZeroCompletedInput` skipping
  the cleaner on program-path completions (PROGRESS review caveat 3). Stress: many program-path terminals
  under pipeline pressure while Legacy/descriptor traffic keeps the cleaner active; assert (trace + slab
  audit) that the cleaner never zeroes/touches a released program-path slab after release, and that a full
  drain leaves no `B_INUSE` leak (error paths must walk the entire `ReservedSet`, all `n` slabs — not just
  source+sink).
- **B8. `B_DROPPED` suffix-drop stress.** A dedicated test program forcing `reserve_peak > demand` (the
  suffix-max shrinks mid-pipeline) — the only gate that exercises the drop path, since Step-2 flat stub
  demand (`reserve_peak == demand`) leaves it inert. Assert the ordered handshake (§5.6.6): JobIssuer marks
  surplus reserved slabs `B_DROPPED` (`reserve(prev) − reserve(this)` arithmetic over the bound
  `ReservedSet`), SBW finalizes them to `B_CLEANED` at producing-node completion, `BudgetShrink` events
  monotonically restore `free`, and a dropped slab never re-enters the batch's flow. Covers the "suffix
  drops emit `BudgetShrink`" clause that B4 states but cannot trigger under flat demand.

Deferred items are listed once near the top in **Deferred / Not In The Step-2 Gate**.

Command gate:
```bash
make pipeline-test ARCH=sm_89 && ./build/pipeline_test   # Gate A (host) + Gate B (device)
make phase4-e2e ARCH=sm_89 && timeout 60s ./build/phase4_e2e_runner 0 1 2 --all  # bounded Legacy regression
```

Record actual GPU model/topology and node name in the progress doc after node verification. Correct node
is **L20X-4** and the intended workspace is `/home/jylong/GPU_Daemon` — not `/root/...` and not Node_H200.
