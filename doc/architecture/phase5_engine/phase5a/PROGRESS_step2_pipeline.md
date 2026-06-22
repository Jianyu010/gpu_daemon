# Phase 5a · Step 2 — Pipeline (flat program) (progress)

**Status: DESIGN CAPTURED (branch `phase5a_step2`), implementation not started.**
Design: [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) · Impl notes:
[IMPLEMENT_step2_pipeline.md](IMPLEMENT_step2_pipeline.md).
**Step 1 dependency satisfied** (DataBlock carries the program counter; Step 2 adds the `pc` field +
makes `block_class`/`layer_idx` caches of `program[pc]`).

## Design decisions made (2026-06-20 .. 06-22)
- **D2.5** — pure successor model (flat `pc`, `next_pc`); boundary = issue-frontier stall; no
  boundary-kind/barrier primitive.
- **D2.7** — reuse existing seqlock + per-batch snapshot freeze (machinery already in code); Step 2
  generalizes the *object shape* (flat stage list → flat `pc`-program `steps[]`) + adds the successor stamp.
- **D2.8** — no collective comms in 5a (local reduce or P2P scatter/gather); verified.
- **D2.9** — HBM round-trip is universal; discriminator = job-enumerability-at-issue (HBM-trip is NOT the
  boundary signal). 4-level taxonomy: intra-op fusion / `RowStripe` stage / `FullBarrier` stage / Pipeline
  boundary.
- **D2.10** — two-level unblock: intra-SOP waitlist vs inter-SOP `B_READY`+pull (across ScoreBoards).
- **D2.11** — scheduling modes: T = drain-priority anonymous scan (highest-`pc`, norm); L = traced
  single-batch.
- **D2.12** — MoE TopK join is per-token at the PINNED home slot (commutative accumulate + counter==top_k);
  "second re-batching" = home re-gather; dissolves the re-batch deadlock. Needs a per-home-row counter
  (Step 1 gap → Step 8).
- **D2.13** — SOP keyed by `node_kind`; `pc` is the advancement authority; `layer_idx` = weights. No
  layer-loop / `layer_delta` / `n_layers` counter.
- **D2.14** — Mode P (**Pipelined**): trace like L, but admit the next batch the moment the current one is
  **about to leave** (all remaining jobs at a device-leaving boundary, or none running) — not when data has
  physically left (too slow). Free for meshed/AFD (stateless device) + symmetric; latency cost only under
  partial disaggregation. Surfaces the device-statefulness axis (stateful only under `ResidentHome`).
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
- **D2.4** — runtime model/Pipeline swap is a group-level global quiesce/drain: stop admission, drain all
  old `pc`s and handoffs, upload the same new program to all devices, update host snapshot, resume. 5a
  reserves this path.
- **Open:** none at the design-decision level; remaining items are implementation choices and test gates.

## Task checklist

### A. Types
- [ ] `Step` + `PipelineProgram` (`steps[MAX_PROGRAM_STEPS]`) in `buffer_types.cuh`; add `pc` to `DataBlock`.
- [ ] `BlockClass` (node-kind) values for the MoE-transformer program (AttnIn, NormRoute, Dispatch,
  ExpertIngress, CombineIn, OutputHead) — SDK-registered; no daemon branch.
- [ ] Add `PipelineProgram.entry_pc`; feeder stamps admitted terminal input blocks with it.
- [ ] Add `TERMINAL` / `TERMINAL_META` flags; terminal/output-head is represented as a real node-kind
  with a real SOP.

### B. Lookup + stamp
- [ ] Device `program[pc] -> {node_kind, layer_idx, next_pc, flags}` resolve.
- [ ] JobIssuer: resolve `steps[pc]`, stamp sink `pc' = next_pc` in `InitOutBuffer`.
- [ ] TERMINAL step → route sink to output path (not re-queued).
- [ ] Successor-advance correctness (`pc → next_pc`; terminate on TERMINAL). No layer counter.

### C. Host load path
- [ ] Host `SetProgram` command (extend `HostCommandType`); versioned (D2.2); folded `RepeatBlock` unrolled
  at load.
- [ ] Maintain host-side accepted-program snapshot; mark active only after device/group `SetProgram`
  acknowledgement.

### D. Tests
- [ ] `tests/pipeline_test.cu` — dummy-SOP `steps[]` program; assert `pc'` stamping + advance + TERMINAL;
  folded-replay unroll matches an explicit unrolled program.
- [ ] Regression: Legacy single-op (single TERMINAL step) green.
- [ ] `Makefile` target `pipeline-test`.

### E. Verify on node
- [ ] `make pipeline-test ARCH=sm_89 && ./build/pipeline_test` → PASS.
- [ ] Record commit + node result (correct node = **L20X-4**).

## Notes
- Dummy SOPs only here — real SOPs are Step 3. Keep this step about the **advancement machinery**.
- Fan-out (`route→dispatch`) is a single `next_pc` step; N-way placement is Step 8 inside the SOP.
