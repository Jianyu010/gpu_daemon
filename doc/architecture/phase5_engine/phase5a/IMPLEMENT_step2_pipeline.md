# Phase 5a · Step 2 — Pipeline implementation notes

**Design:** [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md).
**Progress:** [PROGRESS_step2_pipeline.md](PROGRESS_step2_pipeline.md).

This file is the mutable implementation guide for Step 2. Architectural decisions live in the design doc;
codebase cross-checks, file-level edits, and test commands live here. Short architectural correspondence
is included so an implementer can verify each change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs*; reconciling OVERVIEW itself is a separate later doc-sync pass.

> **Status (2026-06-20, branch `phase5a_step2`): DESIGN captured, implementation not started.** The
> central finding: the registration/update protocol (channel + seqlock + per-batch snapshot freeze)
> **already exists** for the linear `PipelineDescriptor`; Step 2 generalizes the *object shape* and adds
> the successor stamp. Most of the risk is in §D (snapshot generalization) and the successor-stamp wiring,
> not in new infrastructure.

## Pipeline is data, not a registered op (no `REGISTER_*`, no recompile)

**There is nothing to register for a Pipeline.** Unlike WorkerOP / SOP / Coord ops — each a `REGISTER_*`
macro that emits a `__device__` fn-ptr symbol and must link into the megakernel (recompile) — a
**Pipeline program is pure host-authored data**: a flat `steps[]` array built with `tapid/pipeline.cuh`
and loaded at runtime via the `SetProgram` host command (task C). Building a model = author the program +
load it; **once the node_kinds it references have registered SOPs (Step 3) and WorkerOPs (Step 4), no
further registration and no recompile are needed.**

Loadable precondition (checked at load, §D.2): every referenced `node_kind` is a registered SOP, every
`next_pc` is in range, the program is terminal-reachable, and `K_max ≥ 1`.

Why data, not code:
- **Runtime-swappable.** The program is read by the daemons through the seqlock + per-batch snapshot
  (§6), so the host can swap it live; a compiled-in `__device__` op cannot be hot-swapped.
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
  the stage list to the `steps[]` program;
- `InitOutBuffer` gains the **successor stamp** `pc'` (+ cached node_kind/layer_idx) + the meta-pool
  (terminal vs work) selection that rides `steps[pc'].flags`.

Overview-to-code correspondence:
- OVERVIEW "Pipeline is global / injected, a program over SOP entries" → `PipelineProgram.steps[]`,
  replicated identically on every device (DESIGN §3 invariant).
- OVERVIEW `pc` program counter → `DataBlock.pc` (Step-2 field); `node_kind`/`layer_idx` derived from
  `program[pc]`, stamped as caches by JobIssuer at issue.
- OVERVIEW "host-loaded program (foldable replay)" → the existing `HostCommandQueue` +
  `HostCommandDecoder` path with a new `SetProgram` command; the loader unrolls the folded `RepeatBlock`
  form into `steps[]`.

## Existing Code Facts To Preserve (the machinery Step 2 reuses)

The registration/update protocol is **already implemented** for the linear descriptor. Step 2 must reuse
it, not reinvent it:

- **Channel.** `HostCommandQueue d_config.hcq` (ring, `CMD_QUEUE_DEPTH` slots,
  [buffer_types.cuh:155](../../../../include/buffer_types.cuh) `HostCommand` /
  [buffer_types.cuh:165](../../../../include/buffer_types.cuh) `HostCommandQueue`). Consumed by
  `HostCommandDecoder` ([coordinate_daemons.cu:129](../../../../src/coordinate_daemons.cu:129)) — thread 0
  polls all slots; `ready==1` → `DecodeHostCommand` → write `result`, `ready=2`. **Single consumer.**
- **Command enum / payloads.** `HostCommandType { None, SetPipeline, UpdateDirective, UpdateConfig }`
  ([buffer_types.cuh:125](../../../../include/buffer_types.cuh)); `SetPipelinePayload` is a fixed 324-byte
  ABI (`static_assert`, [buffer_types.cuh:150](../../../../include/buffer_types.cuh)) — **any new payload
  must keep `<= CMD_PAYLOAD_BYTES`**.
- **Seqlock writer.** `ApplySetPipeline` ([coordinate_daemons.cu:5](../../../../src/coordinate_daemons.cu:5)):
  validate → `version` to odd → `__threadfence_system` → copy `stages[]` → fence → `version` to even.
  `ApplyUpdateDirective` ([coordinate_daemons.cu:74](../../../../src/coordinate_daemons.cu:74)) is the
  single-stage variant and **re-validates the whole pipeline** with the substituted stage.
- **Seqlock reader.** `ReadPipelineSnapshot`
  ([scheduler_daemons.cu:223](../../../../src/scheduler_daemons.cu:223)): load `v1`; odd → nanosleep+retry;
  copy `n_stages` + `stages[]`; `__threadfence_system`; load `v2`; accept iff `v1==v2 && even`.
- **Per-batch freeze.** JobIssuer calls `ReadPipelineSnapshot` **once per batch** into
  `__shared__ pipeline_snapshot` ([scheduler_daemons.cu:351](../../../../src/scheduler_daemons.cu:351)),
  then `InitScoreboard` copies it into `sb->stage_snapshot[]`
  ([scheduler_daemons.cu:278](../../../../src/scheduler_daemons.cu:278);
  field [buffer_types.cuh:388](../../../../include/buffer_types.cuh)) and every issued job reads
  `pipeline_snapshot.stages[stage]`. **This is the "in-flight batch is immune to a swap" property — keep
  it.**
- **Fallback path.** `pipeline == nullptr || n_stages == 0` → JobIssuer uses the DataBlock's own
  `func_type`/`directive_type` (Legacy single-op, [scheduler_daemons.cu:356](../../../../src/scheduler_daemons.cu:356)).
  Preserve: an unloaded graph must not break the Legacy regression path.
- **Validation gate.** `MAX_BARRIER_FREE_DEPTH` run-length check
  ([coordinate_daemons.cu:18](../../../../src/coordinate_daemons.cu:18)) runs **before** the write window
  and returns `InvalidPayload`. Generalize, don't remove.
- **Successor write site.** `InitOutBuffer` ([scheduler_daemons.cu:203](../../../../src/scheduler_daemons.cu:203))
  currently propagates `func_type`/`directive_type`/`expert_id`/dims to the output block. The successor
  stamp `pc'` (+ cached node_kind/layer_idx) + meta-pool selection extends this function.
- **Host side.** `host_scheduler::set_pipeline / update_directive / update_config`
  ([host_scheduler.cuh:55](../../../../include/host_scheduler.cuh)); IPC mapping in
  [ipc_server.cu:225](../../../../src/ipc_server.cu:225). Add a `set_program` sibling.

## New Constants (`include/config.cuh`)

| constant | meaning | init |
|---|---|---|
| `MAX_BLOCK_CLASS` | node-kind registry / Step-3 SOP table size (distinct *kinds*) | **64** (DESIGN §4) |
| `MAX_PROGRAM_STEPS` | unrolled program cap (Σ nodes over all layers = *positions*) | `MAX_LAYERS · nodes_per_layer`, low thousands |

`BlockClass` is already `uint16_t` (Step 1) — `MAX_BLOCK_CLASS` bounds the *kind* table; `MAX_PROGRAM_STEPS`
bounds the *position* array. Different axes (DESIGN §4).

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/config.cuh` | add `MAX_BLOCK_CLASS = 64` and `MAX_PROGRAM_STEPS` |
| `include/buffer_types.cuh` | add `Step`, `PipelineProgram` (with `entry_pc` and `cuda::atomic<uint32_t, thread_scope_system> version`); add `pc` to `DataBlock`; add `SetProgramPayload`/`RepeatBlock` (assert `<= CMD_PAYLOAD_BYTES` or stage via pinned buffer, §D.1); add `HostCommandType::SetProgram`; keep `PipelineDescriptor` and the `Legacy` path |
| `include/device_config.cuh` | add `PipelineProgram* program` (HBM, versioned) alongside existing `pipeline`; allocate in `device_agent` |
| `src/coordinate_daemons.cu` | add `ApplySetProgram` (validation + folded-replay unroll + seqlock writer mirroring `ApplySetPipeline`); add the case to `DecodeHostCommand` |
| `src/scheduler_daemons.cu` | program snapshot reader (resolve `program[pc]`, mirror `ReadPipelineSnapshot`); in JobIssuer resolve `steps[pc]` + successor `pc'`; extend `InitOutBuffer` with the successor stamp + meta-pool selection; terminal-step → output path; drain-priority/traced fetch (Mode T/L/P, task F) |
| `include/host_scheduler.cuh` / `src/host_scheduler.cu` | `set_program(...)` builder + `SendCommand` |
| `src/ipc_server.cu` | IPC request → `set_program` (mirror the `SetPipeline` case at [ipc_server.cu:225](../../../../src/ipc_server.cu:225)) |
| `src/device_agent.cu` | allocate + zero-init `program`; wire into `d_config` |
| `tests/pipeline_test.cu` (new) | dummy-SOP transition test |
| `Makefile` | `pipeline-test` target, single-call nvcc style like `datablock-test` |

## Implementation Tasks

### A. Types
- [ ] `Step { BlockClass node_kind; uint16_t layer_idx; uint32_t next_pc; uint8_t flags; }` in `buffer_types.cuh`.
- [ ] `PipelineProgram { atomic<uint32_t,system> version; uint32_t entry_pc; uint32_t n_steps; Step steps[MAX_PROGRAM_STEPS]; }`.
- [ ] Add `pc` to `DataBlock` (advancement authority); keep `block_class`/`layer_idx` as caches of `program[pc]`.
- [ ] `BlockClass` (node-kind) values for the MoE-transformer program: `AttnIn, NormRoute, Dispatch,
  ExpertIngress, CombineIn, OutputHead` (extend the Step-1 `BlockClass` enum; `Legacy = 0` stays). These
  are **SDK-registered kinds**; no daemon branches on them.
- [ ] `SetProgramPayload` (+ `RepeatBlock` folded form) + `static_assert(sizeof <= CMD_PAYLOAD_BYTES)` or
  stage via a pinned buffer (§D.1); add `HostCommandType::SetProgram`.
- [ ] Add `TERMINAL` / `TERMINAL_META` flags. D2.3 is decided: terminal/output-head is a real node-kind
  with a real SOP; the feeder stamps newly admitted terminal input blocks with `entry_pc`.

### B. Lookup + successor stamp
- [ ] Device `program[pc] -> {node_kind, layer_idx, next_pc, flags}` resolve (O(1) array index).
- [ ] JobIssuer resolves `steps[pc]` for the claimed source's `pc`; `node_kind` keys `SopFor`, `layer_idx` binds weights.
- [ ] Extend `InitOutBuffer` ([scheduler_daemons.cu:203](../../../../src/scheduler_daemons.cu:203)):
  stamp `out->pc = steps[pc].next_pc` (+ cache `node_kind`/`layer_idx` of the successor step).
- [ ] Meta-pool selection rides `steps[pc'].flags`: `TERMINAL_META` → claim sink from the pinned-DRAM
  terminal pool; else the HBM work pool (Step 1 §3c). Today JobIssuer fetches `term_out`
  ([scheduler_daemons.cu:343](../../../../src/scheduler_daemons.cu:343)) unconditionally — gate it on the flag.
- [ ] `TERMINAL` step → route sink to output path (not re-queued).
- [ ] Successor-advance correctness (`pc → next_pc`, default `pc+1`; terminate on `TERMINAL`). **No layer counter.**

### C. Host load path
- [ ] `host_scheduler::set_program(logical_id, program)` → `SendCommand(SetProgram,…)` (folded-replay form).
- [ ] Keep a host-side accepted-program snapshot. Mark it active only after the target device or device
  group acknowledges `SetProgram`; the HBM `PipelineProgram` remains the execution authority.
- [ ] IPC server case mirroring `SetPipeline` ([ipc_server.cu:225](../../../../src/ipc_server.cu:225)),
  with size/`n_steps` bounds checks.
- [ ] `ApplySetProgram` in `coordinate_daemons.cu`: validation (§D.2) + **unroll** the `RepeatBlock` into
  `steps[]`, all **before** the write window, then the **same seqlock** as `ApplySetPipeline`
  ([coordinate_daemons.cu:33](../../../../src/coordinate_daemons.cu:33)).

### D. Snapshot generalization (the real work — DESIGN §6.3)
- [ ] **D.1 — payload transport.** Send the program in the **folded `RepeatBlock`** form (tiny: one body
  + count + layer-stride) so it fits `CMD_PAYLOAD_BYTES`; the loader unrolls device-side into `steps[]`. If
  even the unrolled `steps[]` must be staged, point the command at a host-pinned staging buffer the decoder
  copies from. *Lean: folded payload + device unroll.*
- [ ] **D.2 — generalized load-time validation** (mirror [coordinate_daemons.cu:15](../../../../src/coordinate_daemons.cu:15)):
  every `steps[i].next_pc < n_steps`; every `node_kind` registered; terminal-reachable; `K_max ≥ 1`
  satisfiable (Step 1 §3d — needs the per-SOP block-set from Step 3, so a **placeholder/inert check** in
  Step 2, finalized with Step 3). Reject with `InvalidPayload`.
- [ ] **D.3 — reader.** Either snapshot the whole `steps[]` per batch (mirror `ReadPipelineSnapshot`) or
  resolve the single needed step `program[pc]` under one seqlock read. *Lean: resolve-single-step under
  the seqlock — O(1), no array copy; the frozen-at-issue contract (§6.3) holds because `pc'` is stamped
  onto the buffer immediately.* The stamped `pc'` is the authority; later bumps cannot re-touch an
  already-stamped buffer.
- [ ] Preserve the **fallback**: `program == nullptr` → Legacy single-op path
  ([scheduler_daemons.cu:356](../../../../src/scheduler_daemons.cu:356)) unchanged.

### E. Cross-device + update coherence (reserve only — DESIGN §3, §6.6)
- [ ] Document the replicated-**program** invariant; bootstrap loads the **same** `steps[]` on every device.
- [ ] Reserve the global-quiesce hook for runtime program swap (issue-fence control surface, OVERVIEW §1.4);
  **not exercised in 5a**. No drain code in this step.
- [ ] Cross-device PC continuity (sender-stamps-destination-PC) is **specified, realized in Step 8** — no
  Step-2 code beyond the invariant note. D2.6 is decided: all devices load the same program; the producer
  that fills a destination block owns the destination `pc` stamp and publishes it before `B_READY`.

### F. Advancement & scheduling modes (DESIGN §5.2–§5.4)
- [ ] **Two-level unblock (D2.10).** Confirm cross-node advancement rides `B_READY` + JobIssuer pull;
  the waitlist stays intra-ScoreBoard only. No new cross-ScoreBoard dep structure.
- [ ] **`sched_mode ∈ {T, L, P}`** in `RuntimeConfig` + a `ConfigField` entry (runtime-switchable via the
  existing `UpdateConfig` path, [coordinate_daemons.cu:51](../../../../src/coordinate_daemons.cu:51)).
- [ ] **Mode T — drain-priority fetch.** Generalize the source fetch from the first-`B_READY` cursor scan
  ([scheduler_daemons.cu:341](../../../../src/scheduler_daemons.cu:341)) to **highest-`pc` `B_READY`**
  (bounded scan over the fixed pool; per-`pc` ready-lists are a later optimization).
- [ ] **Mode L — traced fetch.** Hold the just-stamped successor `BlockRef` and poll **that** block
  instead of scanning; admit no new stage-0 batch until terminal. Wire: feed `this_buffer_out`'s ref into
  the next JobIssuer iteration. Falls back to the §5.4 home-join block at fan-out boundaries.
- [ ] **Mode P — traced + leaving-boundary trigger (DESIGN §5.3/§5.5).** Trace as in Mode L, but the
  moment the current batch is **about to leave** — **all its remaining in-flight jobs sit at a device-leaving
  boundary (`DeviceScatter`), or none are running** (a per-batch counter of not-yet-at-boundary jobs hits 0)
  — release the trace and admit + trace the next furthest-`pc` batch; returns re-enter via the Mode-T drain
  pull. **Do not wait for the data to physically leave** (too slow) — the leaving boundary is sufficient.
  Correctness of "leaving-boundary = local-finish" holds when the device is stateless (`TravellingIdentity`);
  under `ResidentHome` the PINNED home slot is the retained state and the return re-enters normally. No new
  mechanism beyond the leaving-boundary detector + reusing Modes L/T.
- [ ] **Step-8 ripple — do NOT implement in Step 2, record only.** MoE TopK join (§5.4) needs: a
  per-home-row **completion counter + accumulator** (Step 1 `BackRoute` lacks it — add in Step 8's sidecar
  work), commutative-accumulate Combine (× gate weight), and a home re-gather `FetchRule`. Step 2 only
  establishes the advancement framework + the two fetch policies.

## Test Gate

Green = all of:
1. **Transition test** — a small `steps[]` program (`A→B→A→…→TERMINAL`, `next_pc` chain, one `B` step at a
   higher `layer_idx`) over **dummy SOPs**: drive several rounds; assert each sink is stamped with the
   correct `pc'` (and cached `node_kind`/`layer_idx`), `pc` advances via `next_pc`, and it terminates on
   the `TERMINAL` step.
2. **Folded-replay unroll** — register a `RepeatBlock` (body × count, `layer_stride=1`); assert the loader
   produces the identical flat `steps[]` an explicit unrolled program would, and a run matches.
3. **Meta-pool selection** — a `TERMINAL_META` step routes the sink to the DRAM terminal pool; an internal
   step keeps it in the HBM work pool (assert pool id).
4. **Seqlock under load** — host issues `SetProgram` swaps while JobIssuer issues; assert no torn read
   (reader never observes an odd version's contents) and in-flight batches finish on their frozen program.
5. **Validation** — a program with an out-of-range `next_pc` / an unregistered `node_kind` / a
   non-terminal cycle is rejected with `InvalidPayload`; the live program is untouched.
6. **Mode T/L advancement** — over a multi-step program with ≥2 batches: Mode T keeps the JobQueue
   non-empty and drains highest-`pc` first; Mode L traces one batch to terminal before admitting the
   next (assert the second batch's stage-0 is not issued until the first terminates).
7. **Regression** — Legacy single-op flow still runs (`program == nullptr` fallback; Legacy node-kind
   has a single TERMINAL step). `make tapid-test` passes.

Command gate:
```bash
make pipeline-test ARCH=sm_89 && ./build/pipeline_test
make tapid-test ARCH=sm_89
```

Record actual GPU model/topology and node name in the progress doc after node verification. (Correct node
is **L20X-4**, per Step-1 verification — not Node_H200.)
