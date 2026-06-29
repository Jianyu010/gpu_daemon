# Phase 5a · Step 2 — Pipeline (flat program) (progress)

**Status: DESIGN CAPTURED (branch `phase5a_step2`), implementation not started.**
Design: [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) · Impl notes:
[IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md).
**Step 1's consumed surface (DataBlock pools + CAS + sidecars) is in place; Step 1 itself is NOT yet frozen**
(reserved `ContribCount` ABI not in code, docs-first). **Step 2 itself adds the `pc` field** and makes
`block_class`/`layer_idx` caches of `program[pc]` — Step 1 ships neither `pc` nor the program.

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

### A. Types
- [ ] `Step` + `PipelineProgram` (`steps[MAX_PROGRAM_STEPS]`) in `buffer_types.cuh`; add **`uint32_t pc`**
  to `DataBlock` (default `INVALID_PC = 0xFFFFFFFF`; authoritative only once stamped).
- [ ] Raise `MAX_BLOCK_CLASS` from the Step-1 placeholder (`16` in current `config.cuh`) to the Step-2
  design value `64`; Step 3's SOP table depends on this cap.
- [ ] Track `N_WORK_SLABS` retuning: current code uses the Step-1 legacy minimum
  `MAX_BARRIER_FREE_DEPTH + 1`; Step 3 block-set sizing decides the real MoE/TP value.
- [ ] **No MoE-specific `BlockClass` ids in Step 2** — keep the substrate generic: `Legacy = 0` plus a
  couple of generic dummy kinds for the transition test. The MoE-transformer node-kinds
  (AttnIn/NormRoute/Dispatch/ExpertIngress/CombineIn/OutputHead) are **SDK-registered by the 5b MoE
  client**, not hardcoded into the core enum now (decision: Step 2 = generic pipeline substrate, ready for
  a realization without editing TAPID core). No daemon branches on any id.
- [ ] Recombine destination (origin=zig-zag / forward device) and owner-group id are load-time deployment
  attributes (`DestRoute` addressing), not a substrate mode. Step 2 may reserve a flag/table hook; concrete
  encoding can stay 5b SOP/program metadata until needed.
- [ ] Add `PipelineProgram.entry_pc`; feeder stamps admitted terminal input blocks with it.
- [ ] Add `TERMINAL` / `TERMINAL_META` flags (bit0/bit1; rest reserved); terminal/output-head is a real
  node-kind with a real SOP.
- [ ] `SetProgramPayload` as a small section list (`RepeatBlock` sections and/or tiny flat-tail sections);
  `static_assert(<= CMD_PAYLOAD_BYTES)`;
  `HostCommandType::SetProgram`.

### B. Lookup + stamp
- [ ] Device `program[pc] -> {node_kind, layer_idx, next_pc, flags}` resolve.
- [ ] JobIssuer: resolve `steps[pc]`, compute default `pc' = next_pc`, apply SOP output-PC policy
  (`DefaultNext` or `RecirculateCurrent`), and stamp sink `pc_out` in `InitOutBuffer` (+ cache
  node_kind/layer_idx).
- [ ] **Meta-pool selection rides `steps[pc_out].flags`:** `TERMINAL_META` → claim sink from the pinned-DRAM
  terminal pool; else the HBM work pool (Step 1 §3c). Gate the unconditional `term_out` fetch on the flag.
- [ ] TERMINAL step → route sink to output path (not re-queued).
- [ ] Successor-advance correctness (`pc → next_pc`; terminate on TERMINAL). No layer counter.

### C. Host load path
- [ ] Host `SetProgram` command (extend `HostCommandType`); versioned (D2.2); folded `RepeatBlock` unrolled
  at load (folded inline payload + device unroll — decided).
- [ ] Maintain host-side accepted-program snapshot; mark active only after device/group `SetProgram`
  acknowledgement.

### D. Snapshot generalization + validation
- [ ] Program snapshot reader (resolve-single-step `program[pc]` under the seqlock; mirror `ReadPipelineSnapshot`).
- [ ] Load-time validation (active): registered `node_kind`, in-range `next_pc`, terminal-reachable,
  **unroll-overflow** (`base_layer + (count-1)·layer_stride ≤ 0xFFFF`; unrolled `n_steps ≤ MAX_PROGRAM_STEPS`);
  `K_max ≥ 1` is an **inert stub** (real gate needs Step-3 block-sets).
- [ ] **Reader scope:** resolve-single-step under seqlock is torn-free and sufficient under the §6.6
  quiesced-swap contract: live `SetProgram` is allowed, but admission is blocked, queued inputs are
  voided/rejected, and old-program work drains before the new program can run. A future true hot-swap mode
  that overlaps old/new programs would need a full per-batch `steps[]` snapshot or a program-version
  handle carried with the block.
- [ ] **Coexistence precedence:** `program` non-null wins → else `pipeline` stage-list → else Legacy
  fallback; preserve the Legacy regression path.

### E. Cross-device + update coherence (reserve only)
- [ ] Document the replicated-program invariant; every bootstrap load or quiesced runtime install loads the
  same `steps[]` on every device in the group.
- [ ] Reserve the global-quiesce hook for runtime swap. Swap is live control-plane work (no recompile, no
  service restart), but Step 2 does not implement the full drain controller.
- [ ] Record the Recombine trigger boundary: the destination-side Recombine SOP (driven by arrived
  `ContribBlock`s) sums into a `B_FILLING` accumulator and publishes a fresh stamped `B_READY` output on
  scoreboard completion; Step 2 advancement remains stamped-`pc` + `B_READY` pull, with default advance or
  SOP-declared recirculation for retry carriers. No retained/`B_RESERVED` block (D1.15).

### F. Scheduling modes + admission
- [ ] Two-level unblock (D2.10): cross-node advancement rides `B_READY` + JobIssuer pull; waitlist stays
  intra-ScoreBoard. No new cross-ScoreBoard dep structure.
- [ ] `sched_mode ∈ {T, L, P}` in `RuntimeConfig`, **default `T`** + `ConfigField` entry (runtime-switchable
  via `UpdateConfig`).
- [ ] **Credit admit/release wiring** (Step 1 §3d): home is the **already-declared** `DeviceConfig.credits`
  (device_config.cuh:101, reserved inert in Step 1) — Step 2 backs + initializes it to nonzero
  `K_MAX_STUB = N_TERMINAL` at bootstrap so Legacy fallback admits before `SetProgram`; `ApplySetProgram`
  resets it to the program-specific `K_max` stub at load (same `K_MAX_STUB` until Step 3 computes the real
  value). JobIssuer admits stage-0 via
  `credits->fetch_sub`; SBW `fetch_add` on batch-complete. Real `K_max` compute waits for Step-3
  block-sets; the atom + plumbing are real so Modes T/L are bounded.
- [ ] **Mode T** — drain-priority fetch (highest-`pc` `B_READY`); inflight ≤ `K_max`.
- [ ] **Mode L** — traced single-batch follow; admit no second batch until terminal.
- [ ] **Mode P — spec-only; implementation deferred to 5b** (leaving boundary `DeviceScatter` does not
  exist in Step 2). Reserve the enum value; no detector code, no Mode-P test here.

### G. Tests
- [ ] `tests/pipeline_test.cu` — dummy-SOP `steps[]` program; assert `pc'` stamping + advance + TERMINAL;
  folded-replay unroll matches an explicit unrolled program; meta-pool selection; seqlock install/read
  safety under the quiesced-swap precondition; validation rejects malformed `next_pc`, unregistered
  `node_kind`, non-terminal cycles, and unroll-overflow; Mode T/L advancement + credit bounding.
- [ ] Regression: Legacy single-op (single TERMINAL step, precedence → Legacy) green.
- [ ] `Makefile` target `pipeline-test`.

### H. Verify on node
- [ ] `make pipeline-test ARCH=sm_89 && ./build/pipeline_test` → PASS.
- [ ] Record commit + node result (correct node = **L20X-4**).

## Notes
- Dummy SOPs only here — real SOPs are Step 3. Keep this step about the **advancement machinery**.
- Fan-out (`route→dispatch`) is a single `next_pc` step; N-way placement is 5b inside the SOP.
