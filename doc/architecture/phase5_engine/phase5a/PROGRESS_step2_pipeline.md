# Phase 5a · Step 2 — Pipeline (flat program) (progress)

**Status: PARTIAL IMPLEMENTATION (2026-06-29, branch `tapid_core_abstraction`): control plane,
program substrate, install path, host validation, feeder entry stamp, output-PC stamp, and the first
program-frontier source/sink circulation refactor are landed at source level and compile/run-smoke on
L20X-4; GPU Gate B's real device harness remains open.**
Design: [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) · Impl notes:
[IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md).
**Step 1 R1–R7 is fully landed + GPU-verified on L20X-4** (`datablock_test` 12/12 PASS). The 2026-06-29
codebase pass found most reuse machinery already in code, and several "to-be-wired" prerequisites already
wired (notably `credits` allocated+initialized in R1–R7). **Step 2 itself adds the `pc` field** and makes
`block_class`/`layer_idx` caches of `program[pc]` — Step 1 ships neither `pc` nor the program.

## Implementation decisions settled (2026-06-29)
- **Testing strategy.** The dummy-SOP gate tests exactly what Step 2 owns (the advancement machinery);
  it deliberately does NOT cover real `SopFor`↔WorkerOp ABI integration. Three limits are **deferred, not
  patched**: (a) real ABI integration → **bring-up vertical slice = Step 3's first increment** (D2.16);
  (b) credit *bounding* under real latency → **Step 3 M2**; (c) **Mode P** → **5b** (`DeviceScatter`).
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
  `MAX_PROGRAM_SECTIONS=3`). Credit admit uses `uint32_t prev = fetch_sub(1); if (prev == 0) undo + yield`;
  the scalar credit is carried across intermediate `pc` outputs and released only when a terminal output
  is produced. Real per-SOP/per-pool credit sizing remains Step 3.

## Implementation status (2026-06-29, branch `tapid_core_abstraction`)

**Built + verified in docker (`nvcc 12.3.1`, local Docker, `sm_89`):** `make docker-test DOCKER_ARCH=sm_89`
completed the Dockerfile compile/contracts gate (`make all`, `datablock-test`, Phase 3/4 contract tests,
source contracts) with `=== docker compile+contracts: OK ===`. The L20X-4 login environment currently has
no `docker`/`podman`/`nerdctl` binary in `PATH`, so the server-side compile was run natively with
`/tmp/rtp_cuda_wrap/bin/nvcc`.

**Built + verified on L20X-4 (`/home/jylong/GPU_Daemon`, `ARCH=sm_89`):** source contract passed; `make clean
all pipeline-test datablock-test ARCH=sm_89` compiled clean; `./build/pipeline_test` ran Gate A 10/10 PASS
and reported Gate B as TODO; `./build/datablock_test` ran 12/12 PASS; `make phase4-e2e ARCH=sm_89 &&
timeout 60s ./build/phase4_e2e_runner 0 1 2 --all` exited 0 after defaults/round-trip/zero-reject/
hotspot-threshold PASS and clean destructor output. `./build/tapid_test 0 1 2` is an interactive/self-test
loop, not a bounded pass/fail gate; a 90s timeout smoke run started and handled SIGTERM, but it should not
be counted as B6.

**DONE (control plane + install + program substrate):**
- Types/constants: `Step`(12B)/`PipelineProgram`/`DataBlock.pc`/`SchedMode`/`ProgramSection`/
  `SetProgramPayload`(296≤328); `MAX_BLOCK_CLASS` 16→64; `MAX_PROGRAM_STEPS`/`INVALID_PC`/`K_MAX_STUB`;
  `TestA`/`TestB`; `HostCommandType::SetProgram`; `ConfigField::SchedMode`.
- `include/pipeline_validate.cuh` `ValidateAndUnrollProgram` (shared host/device); `include/tapid/
  pipeline.cuh` `PipelineBuilder`.
- Device alloc/wire (`d_program_`/`h_program_`, `cfg.program`); `ApplySetProgram` (validate+unroll+seqlock
  +credits reset); `DecodeHostCommand` + `HostCommandDecoder` guard; `ApplyUpdateConfig` per-field fix
  (`SchedMode::T==0` settable).
- `ReadProgramStep` (seqlock single-step) + `StampOutputPc`; JobIssuer **output-PC stamp** wired
  (additive; `program==nullptr` ⇒ Legacy unchanged); program-frontier source/sink helpers
  (`ClaimPipelineSource`, `ClaimPipelineSink`) route `term_in + work_pool` sources and
  `TERMINAL_META -> term_out` / non-terminal -> `work_pool` sinks.
- `credits` decrement/undo-on-zero + terminal-output release wiring; `admission_credit_held` carries the
  scalar Step-2 bootstrap credit across intermediate `pc` blocks.
- Host `set_program` (host fail-fast → quiesce → install → publish entry after all-ack → unblock; order
  load-bearing); feeder `entry_pc` stamp via `ActiveProgramEntryPc()`; IPC `SetProgram` (0x08).

**REMAINING — needs real Gate B implementation, not just node access:**
- True **Mode L** traced source selection. Current code has a throughput-compatible
  `TODO(STEP2_MODE_L_STUB)` fallback.
- **Trace ring** (`DeviceConfig.trace`, behind `TAPID_TEST_PIPELINE_TRACE`) + **Gate B** device tests.
  The current `pipeline_test` binary runs on L20X-4 but still prints the Gate B TODO.
- Replace `TODO(STEP3_WORKEROP_STUB)` once Step 3/4 real `SopFor(node_kind)` and WorkerOP ABI exist.
- Validate source-level **Mode T** highest-`pc` fetch, work-pool re-entry, meta-pool sink routing, and
  credit carry/release under Gate B.

## Frontier buffer protocol revision (2026-06-30) — supersedes the credit machinery

A design review of the landed frontier refactor (commit `deaa1b4`) found the scalar admission credit
(`K_max`) admits a reachable deadlock and is an unclean arithmetic proxy. Agreed to replace it with
**structural working-set reservation**. Full rationale (reason/decision/impact) in **DESIGN_step2 §5.6**
and **D2.17–D2.26**; code deltas in **IMPLEMENT_step2 §"Working-set reservation revision"**.

**Agreed (to implement after docs freeze):**
- Remove `credits`/`K_MAX_STUB`/`admission_credit_held` + admit/release call sites (D2.17).
- **All-or-nothing working-set reservation** at admission; never acquire mid-flight → deadlock-free
  structurally; `K_max` emergent (D2.17).
- **Suffix-max** reserve per node (monotone down, check-free Banker's-degenerate); park vs drop (D2.18).
- Load-time floor `N_WORK_SLABS ≥ M_pipeline`, else config error (D2.19).
- **Bound scoreboard** + `ReservedSet[M_MAX]` authoritative array; drop the on-block `src/dst` chain
  (orphans skipped slabs); `DataBlock.bound_sb` back-pointer (D2.20).
- Add **`B_DROPPED`** only; keep `B_CLEANED`=free; ibuf locked `B_INUSE` + `pc=INVALID` (D2.21).
- Global release only at terminal/suffix-drop; mid-pipeline recycles in place; error walks the set (D2.22).
- **No-zero overwrite** on the program path (D2.23).
- Modes = pick-policy; `N_SCORE_BOARD = N_TERMINAL` = concurrency ceiling; Mode T = highest-`pc`, wait when
  busy (D2.24).
- Per-SOP demand = SOP-registry metadata; meta-pool keys on **current** step (Finding 2 fix) (D2.25).
- Constants: `M_MAX = 4`; small-slab tunables `SEQUENCE_LEN/BATCH_LEN/D_HIDDEN/BYTES_PER_ELEM/SLAB_ROWS`.

**Deferred to next session (NOT in this revision):**
- **N-to-M re-batching** (MoE dispatch/combine, Attention re-batch) — fan-out/in breaks reserve-and-pingpong.
- **Cross-device** boundaries — reserved-set/bound-SB is single-device.
- Proposed framing: typed boundaries `{term_in, term_out, device_out, device_in}` with per-type protocols,
  merging re-batch + cross-device (D2.26 / §5.6.11).

**Status: docs updated 2026-06-30; code NOT yet changed.** The `deaa1b4` frontier refactor (credit-based)
is the current code; this revision supersedes its admission model and reworks JobIssuer/SBW per the above.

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
- [x] `sched_mode ∈ {T, L, P}` in `RuntimeConfig`, default `T` + `ConfigField::SchedMode`; `ApplyUpdateConfig`
  per-field validation (blanket `value==0` reject removed; `SchedMode::T==0` accepted, mode `>2` rejected).
- [~] **Credit admit/release wiring**: JobIssuer decrements on entry-source admit, undoes/yields when
  `prev == 0`, carries `admission_credit_held` across intermediate blocks, and releases on terminal
  output. Source-level wiring is in; Gate B still needs to prove the runtime sequence. Real `K_max` is Step 3.
- [~] **Mode T** — drain-priority highest-`pc` fetch — source-level helper is wired; Gate B still needed.
- [ ] **Mode L** — traced single-batch follow — REMAINING (execution loop).
- [x] **Mode P — spec-only**: enum value reserved; no detector code, no Mode-P test (correct for Step 2).

### G. Builder + Tests
- [x] `include/tapid/pipeline.cuh` — host `PipelineBuilder` (data only, no megakernel link). NOT `REGISTER_*`.
- [x] `include/pipeline_validate.cuh` — `ValidateAndUnrollProgram` (`__host__ __device__`, pure); shared by
  device install, host fail-fast, Gate A1.
- [x] **Gate A (host, no GPU) = 10/10 PASS** (docker, CPU): A1 validation rejection (all 6 cases); A2
  folded-replay unroll == explicit; A3 payload ABI + builder round-trip; A4 seqlock odd/even/torn.
  (A5 host control-plane needs the daemon harness + GPU — folds into Gate B on L20X-4.)
- [ ] **Gate B (device, `pipeline-test`)** — REMAINING (harness not implemented yet): B1 transition,
  B2 meta-pool, B3
  seqlock install/read, B4 Mode T/L issue-trace, B5 block-conflict, B6 Legacy regression. Harness currently
  prints TODO even on L20X-4.
- [ ] **Trace instrumentation:** `DeviceConfig.trace` ring + atomic index — REMAINING (with Gate B).
- [x] **Source contract:** `make test-phase5a-step2-source-contracts` checks the frontier helper shape,
  sink-pool decision, and explicit TODO stubs.
- [x] **Deferred (correctly NOT patched):** credit bounding → Step 3 M2; Mode P → 5b; real ABI integration
  → bring-up vertical slice (Step 3 gate-zero).
- [x] `Makefile` target `pipeline-test`.

### H. Verify on node
- [x] Docker compile (`sm_89`, local Docker): `make docker-test DOCKER_ARCH=sm_89` green; Docker is not
  available in the L20X-4 login environment.
- [x] L20X-4 native compile (`/home/jylong/GPU_Daemon`): `PATH=/tmp/rtp_cuda_wrap/bin:$PATH make clean all
  pipeline-test datablock-test ARCH=sm_89` green.
- [x] L20X-4 source/runtime smoke: Step-2 source contract green; `pipeline_test` Gate A 10/10 PASS with
  Gate B TODO; `datablock_test` 12/12 PASS; Phase 4 E2E `--all` PASS and exited 0.
- [ ] Gate B real device harness and bounded B6 regression remain to implement.
- [ ] Record commit result after local changes are committed (correct node = **L20X-4**).

## Notes
- Dummy SOPs only here — real SOPs are Step 3. Keep this step about the **advancement machinery**.
- Fan-out (`route→dispatch`) is a single `next_pc` step; N-way placement is 5b inside the SOP.
