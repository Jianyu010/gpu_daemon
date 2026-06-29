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
> the output-PC stamp. Most of the risk is in §D (snapshot generalization) and the output-stamp wiring,
> not in new infrastructure.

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
  the stage list to the `steps[]` program;
- `InitOutBuffer` gains the **output-PC stamp** (default successor `pc'`, with a bounded SOP
  `RecirculateCurrent` override for retry/regroup carriers) + cached node_kind/layer_idx + the meta-pool
  (terminal vs work) selection that rides `steps[pc_out].flags`.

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
  `pipeline_snapshot.stages[stage]`. **This protects one issued batch from torn descriptor reads.** It is
  not the Step-2 program-swap policy; program replacement is a global quiesce/drain boundary (§E /
  DESIGN §6.6), not a concurrent in-flight hot swap.
- **Fallback path.** `pipeline == nullptr || n_stages == 0` → JobIssuer uses the DataBlock's own
  `func_type`/`directive_type` (Legacy single-op, [scheduler_daemons.cu:356](../../../../src/scheduler_daemons.cu:356)).
  Preserve: an unloaded graph must not break the Legacy regression path.
- **Coexistence precedence (DESIGN §4 transition rule).** Both `program` (new) and `pipeline` (old) are
  device fields during the Step-2→3 window; JobIssuer picks **exactly one** by fixed precedence, never both:
  **(1)** `program != nullptr && program->n_steps > 0` → program path (pipeline ignored); **(2)** else
  `pipeline != nullptr && n_stages > 0` → stage-list path; **(3)** else → Legacy single-op fallback. A
  loaded program **supersedes** the descriptor; the descriptor is retained only for cases (2)/(3). Wire
  this as the first branch in the JobIssuer issue-source decision; do not let a stale `pipeline` shadow a
  loaded `program`.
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
| `INVALID_PC` | sentinel for an unstamped `DataBlock.pc` (traps an erroneous fetch) | `0xFFFFFFFF` |

`BlockClass` is already `uint16_t` (Step 1) — `MAX_BLOCK_CLASS` bounds the *kind* table; `MAX_PROGRAM_STEPS`
bounds the *position* array. Different axes (DESIGN §4). Current code starts from the Step-1 placeholder
`MAX_BLOCK_CLASS = 16`; Step 2 raises it to `64` before the Step-3 SOP table depends on it.

`N_WORK_SLABS` is also still the Step-1 legacy minimum (`MAX_BARRIER_FREE_DEPTH + 1` = 3 in current
`config.cuh`). Step 2 wires admission plumbing with a stub `K_max`; Step 3's per-SOP block-set sizes
determine whether this constant must be raised for real MoE/TP pressure.

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/config.cuh` | add `MAX_BLOCK_CLASS = 64`, `MAX_PROGRAM_STEPS`, and `INVALID_PC = 0xFFFFFFFF` |
| `include/buffer_types.cuh` | add `Step`, `PipelineProgram` (with `entry_pc` and `cuda::atomic<uint32_t, thread_scope_system> version`); add `uint32_t pc` to `DataBlock` (default `INVALID_PC`); add `SetProgramPayload` as a compact section list of `RepeatBlock` and/or flat-tail sections (`static_assert <= CMD_PAYLOAD_BYTES`, folded form §D.1); add `HostCommandType::SetProgram`; add `sched_mode` to `RuntimeConfig` + `ConfigField` entry; keep `PipelineDescriptor` and the `Legacy` path (coexistence precedence §4) |
| `include/device_config.cuh` | add `PipelineProgram* program` (HBM, versioned) alongside existing `pipeline`; allocate in `device_agent` |
| `src/coordinate_daemons.cu` | add `ApplySetProgram` (validation incl. unroll-overflow §D.2 + folded-replay unroll + seqlock writer mirroring `ApplySetPipeline`); reset `DeviceConfig.credits` to the program-specific `K_max` stub at load (same `K_MAX_STUB` until Step 3 computes the real value); add the case to `DecodeHostCommand` |
| `src/scheduler_daemons.cu` | program snapshot reader (resolve `program[pc]`, mirror `ReadPipelineSnapshot`); program/pipeline/Legacy precedence branch (§4); in JobIssuer resolve `steps[pc]`, compute default successor `pc'`, apply SOP output-PC policy, and extend `InitOutBuffer` with the resolved output stamp + meta-pool selection; terminal-step → output path; drain-priority (Mode T) / traced (Mode L) fetch + **`credits` admit/release wiring** (task F); Mode P spec-only (deferred) |
| `include/host_scheduler.cuh` / `src/host_scheduler.cu` | `set_program(...)` builder + `SendCommand` |
| `src/ipc_server.cu` | IPC request → `set_program` (mirror the `SetPipeline` case at [ipc_server.cu:225](../../../../src/ipc_server.cu:225)) |
| `src/device_agent.cu` | allocate + zero-init `program`; allocate the `DeviceConfig.credits` atom (Step-1 reserved the field) and initialize it to nonzero `K_MAX_STUB = N_TERMINAL` at bootstrap so Legacy fallback admits work before `SetProgram`; wire into `d_config` |
| `tests/pipeline_test.cu` (new) | dummy-SOP transition test |
| `Makefile` | `pipeline-test` target, single-call nvcc style like `datablock-test` |

## Implementation Tasks

### A. Types
- [ ] `Step { BlockClass node_kind; uint16_t layer_idx; uint32_t next_pc; uint8_t flags; }` in `buffer_types.cuh`.
  (`flags` bits: bit0 `TERMINAL`, bit1 `TERMINAL_META`, rest **reserved** — predicate-ref etc. are 5b.)
- [ ] Do **not** add movement-policy fields blindly. The Recombine destination (origin device = zig-zag,
  or a forward device) and owner-group ids are **load-time deployment attributes**, not a substrate mode.
  Step 2 may reserve a flag/table hook if needed, but the concrete encoding can stay 5b SOP/program
  metadata until a client needs it.
- [ ] `PipelineProgram { atomic<uint32_t,system> version; uint32_t entry_pc; uint32_t n_steps; Step steps[MAX_PROGRAM_STEPS]; }`.
- [ ] Add **`uint32_t pc`** to `DataBlock` (advancement authority; the Step-1 struct's "Step 2 adds
  authoritative `pc`" field). **Default `INVALID_PC = 0xFFFFFFFF`** (add to `config.cuh`); zero-init to the
  sentinel on alloc/recycle. `pc` is authoritative only once **stamped** — feeder writes `entry_pc` on a
  terminal-input block, `InitOutBuffer` writes `pc'` on a sink, both **before** `B_READY`. `B_CLEANED`/scratch
  blocks (never fetched as a pipeline source) keep `INVALID_PC` → an erroneous fetch traps, not indexes
  garbage. Keep `block_class`/`layer_idx` as caches of `program[pc]`.
- [ ] **`BlockClass` (node-kind) ids — Step 2 adds NONE of the MoE-specific names** (decision: defer to
  5b). Step 2 keeps the substrate generic: `Legacy = 0` (shipped) plus a couple of **generic dummy
  kinds for the transition test only** (e.g. `TestA`, `TestB`). The MoE-transformer ids
  (`AttnIn/NormRoute/Dispatch/ExpertIngress/CombineIn/OutputHead`) are **SDK-registered by the first MoE
  client in 5b**, *not* hardcoded into the core enum now — that is exactly the "ready for a realization
  without changing TAPID core" boundary. No daemon branches on any id, so adding generic test kinds is
  harmless; the example program in DESIGN §4 names the MoE kinds only **illustratively**.
- [ ] `SetProgramPayload` as a small section list (`n_sections`) whose sections are folded
  `RepeatBlock`s and/or tiny flat tails (e.g. repeated body + `OutputHead` tail) +
  `static_assert(sizeof <= CMD_PAYLOAD_BYTES)`;
  add `HostCommandType::SetProgram`. **Decided: ship folded inline section list, unroll device-side**
  (§D.1) — the compact section list fits the inline payload; the pinned-staging fallback is reserved, not
  built in 5a.
- [ ] Add `TERMINAL` / `TERMINAL_META` flags. D2.3 is decided: terminal/output-head is a real node-kind
  with a real SOP; the feeder stamps newly admitted terminal input blocks with `entry_pc`.

### B. Lookup + output-PC stamp
- [ ] Device `program[pc] -> {node_kind, layer_idx, next_pc, flags}` resolve (O(1) array index).
- [ ] JobIssuer resolves `steps[pc]` for the claimed source's `pc`; `node_kind` keys `SopFor`, `layer_idx` binds weights.
- [ ] Extend `InitOutBuffer` ([scheduler_daemons.cu:203](../../../../src/scheduler_daemons.cu:203)):
  stamp `out->pc = ResolveOutputPc(src.pc, step, sop_output_policy)` (+ cache `node_kind`/`layer_idx` of
  the stamped output step). Default policy = `steps[pc].next_pc`; Step-3 regroup emit may request
  `RecirculateCurrent` to stamp a fresh retry carrier with the current `pc`.
- [ ] Meta-pool selection rides `steps[pc_out].flags`: `TERMINAL_META` → claim sink from the pinned-DRAM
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
- [ ] **D.1 — payload transport. DECIDED: folded inline section list + device unroll** (matches DESIGN
  §6.1). Send the program as a compact `SetProgramPayload` with `n_sections`; each section is either a
  folded `RepeatBlock` or a tiny flat tail. This covers the normal repeated transformer body plus
  `OutputHead` tail while fitting `CMD_PAYLOAD_BYTES`; `ApplySetProgram` concatenates the expanded
  sections into `steps[]`. The host-pinned staging-buffer path (for a program too large to express inline)
  is **reserved, not built in 5a** — do not implement it now.
- [ ] **D.2 — generalized load-time validation** (mirror [coordinate_daemons.cu:15](../../../../src/coordinate_daemons.cu:15)).
  **Active Step-2 gates** (all computable at load, no Step-3 input — reject with `InvalidPayload`):
  - every `steps[i].next_pc < n_steps`; every `node_kind` registered; terminal-reachable;
  - **unroll-overflow gate (new):** for each `RepeatBlock`, `base_layer + (count-1)·layer_stride ≤ 0xFFFF`
    (the unrolled `layer_idx` must fit `uint16_t` — a deep model with large `count` × `layer_stride > 1`
    would otherwise silently wrap); and the total unrolled `n_steps ≤ MAX_PROGRAM_STEPS`.
  - **Inert stub:** `K_max ≥ 1` satisfiable (Step 1 §3d — needs the per-SOP block-set from Step 3) returns
    true for now, finalized with Step 3.
- [ ] **D.3 — reader.** Resolve the single needed step `program[pc]` under one seqlock read. This is O(1),
  avoids a whole-array copy, and is sufficient because Step 2's runtime swap is **quiesced**, not hot:
  `SetProgram` may be invoked while the TAPID service is running, but the swap protocol first blocks
  admission, voids/rejects not-yet-admitted inputs, drains all old-program work, then installs the new
  program on all devices. **Scope of the guarantee:** the seqlock gives a torn-free read of the step being
  resolved; the stamped `pc'` freezes the successor index for the block; global quiesce guarantees that a
  later `SetProgram` cannot race an in-flight block and reinterpret that index under a different
  `steps[]`. A future true hot-swap mode that lets old and new programs overlap would need a full
  per-batch `steps[]` snapshot or a program-version handle carried with the block; that is explicitly out
  of Step 2.
- [ ] Preserve the **fallback**: `program == nullptr` → Legacy single-op path
  ([scheduler_daemons.cu:356](../../../../src/scheduler_daemons.cu:356)) unchanged.

### E. Cross-device + update coherence (reserve only — DESIGN §3, §6.6)
- [ ] Document the replicated-**program** invariant; bootstrap loads the **same** `steps[]` on every device.
- [ ] Reserve the global-quiesce hook for runtime program swap (issue-fence control surface, OVERVIEW §1.4).
  Swap is live control-plane work (no recompile, no service restart), but it is a hard boundary: block new
  admission, void/reject not-yet-admitted inputs, drain all device-group work and handoffs from the old
  program, install the same new program everywhere, then acknowledge success and allow new inputs. No
  drain implementation code in Step 2.
- [ ] Cross-device PC continuity (sender-stamps-destination-PC) is **specified, realized in Step-5 channel + 5b dispatch work** — no
  Step-2 code beyond the invariant note. D2.6 is decided: all devices load the same program; the producer
  that fills a destination block owns the destination `pc` stamp and publishes it before `B_READY`.

### F. Advancement & scheduling modes (DESIGN §5.2–§5.4)
- [ ] **Two-level unblock (D2.10).** Confirm cross-node advancement rides `B_READY` + JobIssuer pull;
  the waitlist stays intra-ScoreBoard only. No new cross-ScoreBoard dep structure.
- [ ] **`sched_mode ∈ {T, L, P}`** in `RuntimeConfig`, **default `T`** (the norm, D2.11) + a `ConfigField`
  entry (runtime-switchable via the existing `UpdateConfig` path,
  [coordinate_daemons.cu:51](../../../../src/coordinate_daemons.cu:51)).
- [ ] **Admission credit wiring (`credits{K_max}`, Step 1 §3d — Step-1 deferred this to "Step 2/3"; do it
  here).** **Home (already in code):** the atomic is `DeviceConfig.credits` —
  `cuda::atomic<uint32_t, thread_scope_device>*` at [device_config.cuh:101](../../../../include/device_config.cuh),
  device-allocated, **reserved inert in Step 1**. Step 2: allocate + initialize it to a nonzero bootstrap
  default **`K_MAX_STUB = N_TERMINAL`** in `device_agent` so the Legacy fallback path can admit work before
  any program is loaded; `ApplySetProgram` resets it to the program-specific `K_max` stub at load (same
  `K_MAX_STUB` until Step 3 computes the real value).
  Then wire the
  admit/release. JobIssuer admits a **stage-0 source** only on `credits->fetch_sub` (>0); SBW does
  `credits->fetch_add(1)` on **batch-complete**. This is the shared safety floor under **all** modes; the
  per-mode inflight ceiling rides on top: **L** holds inflight at **1** (admit no second batch until
  terminal), **T** admits up to **`K_max`**, **P** = 1 on-device + off-device set (Mode-P enforcement
  itself is deferred, see below). The `K_max` **value** is the inert ≥1 stub (real compute needs Step-3
  block-sets, §D.2); the **atom + admit/release plumbing is real in Step 2** so Modes T/L are correctly bounded.
  **Credit granularity (per-batch scalar vs per-pool per-block budget) is Step-3 M2, not Step 2:** the scalar
  `fetch_sub(1)`/`fetch_add(1)` here is the bootstrap stub — exact for the dummy single-sink SOPs (block-set =
  one block), and Step 3 refines it to a per-block budget **without touching this Pipeline plumbing**
  (DESIGN_step3 §8 M2). Step 2 stays agnostic to credit granularity.
- [ ] **Mode T — drain-priority fetch.** Generalize the source fetch from the first-`B_READY` cursor scan
  ([scheduler_daemons.cu:341](../../../../src/scheduler_daemons.cu:341)) to **highest-`pc` `B_READY`**
  (bounded scan over the fixed pool; per-`pc` ready-lists are a later optimization).
- [ ] **Mode L — traced fetch.** Hold the just-stamped successor `BlockRef` and poll **that** block
  instead of scanning; admit no new stage-0 batch until terminal. Wire: feed `this_buffer_out`'s ref into
  the next JobIssuer iteration. At Recombine boundaries it resumes from the fresh `B_READY` output block
  the destination-side Recombine SOP publishes (an ordinary `B_FILLING→B_READY` accumulator); there is no
  retained/reserved block to avoid (D1.15).
- [ ] **Mode P — SPEC-ONLY in Step 2, implementation DEFERRED to 5b (DESIGN §5.3/§5.5).** The
  leaving-boundary trigger keys on a step flagged `DeviceScatter` — a **5b node_kind that does not
  exist in Step 2** — so there is nothing for the detector to fire on and **no dummy-SOP test can exercise
  it** (test gate covers T/L only). Step 2 reserves the `P` enum value and documents the design; the
  per-batch not-yet-at-boundary counter, the leaving-boundary detector, and the Mode-P test land with 5b.
  **Do not implement the detector against a fake boundary in Step 2.** (Design intent, for the record: trace
  like L on-device; the moment all remaining in-flight jobs sit at a device-leaving boundary or none run,
  admit + trace the next furthest-`pc` batch — not when data has physically left. Free when the batch's
  program path is **forward**; under a **zig-zag** return path the inbound batch re-enters normally.)
- [ ] **5b ripple — do NOT implement in Step 2, record only.** Recombine (§5.4) needs ordinary
  contribution `DataBlock`s (no retained anchor — D1.15), a `B_FILLING` accumulator whose scoreboard
  `expected` = the key's contribution count, commutative contribution accumulation, and the
  `ReadyEmitSelector` emit hook plus `OutputPcPolicy`. Step 2 only establishes the advancement framework:
  completed emit outputs are ordinary stamped `B_READY` DataBlocks. The framework supports default advance
  and SOP-declared recirculation, but not arbitrary per-row Pipeline branches in Step 2.
- [ ] **Trigger/publication boundary (record only).** The 5b Recombine SOP is triggered by arrived
  `ContribBlock`s or a window/watermark, sums them into the `B_FILLING` accumulator (validating
  `slot_epoch`), and publishes it `B_READY` on scoreboard completion. Step 2 must not bake block-granular
  all-rows advancement or unconditional `next_pc` stamping that would prevent finer (per-sequence) gating
  later (D3.6).
- [ ] **No retained-lifecycle dependency (D1.15 dropped).** Step 1 ships **no** `JoinMeta`/`RetainPolicy`/
  `B_RESERVED` — none are needed. The `B_READY`-pull model applies unchanged; the per-sequence ready signal
  (Attention re-batch SOP) is a **phase-5b** concern (D3.6 → ../phase5b/README.md), not a 5a substrate field.

## Test Gate

> **What a "dummy SOP" is (D2.16).** A **value-preserving op** — identity / MatSum-identity / copy-out —
> issued through the existing single-op path driven by the program. **No `SopFor`, no SOP registry** (that
> is Step 3). Value-preservation makes correctness trivially checkable (per-token `out == in`), and
> labeled `seq_id`/`pos` let the test assert result-tracing accuracy.
>
> **Three assertion classes — only one is value-based; do not skip 2 and 3.** (1) **correctness/trace** =
> value identity + label-to-home/output match; (2) **block-conflict** = CAS claim exclusivity (no two
> issue rounds hold the same `dblock_id` in `B_FILLING`); (3) **Mode L/T accuracy** = assert on the
> **issue/admission trace, NOT wall-clock** — identity ops are ~instant, so modes are distinguished only by
> *issue order*. This requires a **per-issue-round trace record** (round → block, `pc`, batch, admit/release)
> the test reads back; the qualitative perf read rides this same trace. **Intrinsic limits:** `credits`
> *release timing* is degenerate with 1-job identity batches (real timing needs Step-3 M2), and Mode P is
> untestable here (no `DeviceScatter`) — both validated later, not patched in.

Green = all of:
1. **Transition test** — a small `steps[]` program (`A→B→A→…→TERMINAL`, `next_pc` chain, one `B` step at a
   higher `layer_idx`) over **dummy SOPs** (value-preserving): drive several rounds; assert each sink is
   stamped with the correct `pc'` (and cached `node_kind`/`layer_idx`), `pc` advances via `next_pc`, it
   terminates on the `TERMINAL` step, **and per-token `out == in` with labels landing at the right slot**.
2. **Folded-replay unroll** — register a `RepeatBlock` (body × count, `layer_stride=1`); assert the loader
   produces the identical flat `steps[]` an explicit unrolled program would, and a run matches.
3. **Meta-pool selection** — a `TERMINAL_META` step routes the sink to the DRAM terminal pool; an internal
   step keeps it in the HBM work pool (assert pool id).
4. **Seqlock install/read safety** — exercise `SetProgram` install while no old-program work is in flight
   (the Step-2 quiesced-swap precondition); assert the reader never observes an odd version's contents and
   the accepted program becomes visible only after the even-version publish / command acknowledgement. Do
   **not** test concurrent in-flight hot swaps in Step 2; that mode is out of contract.
5. **Validation** — a program with an out-of-range `next_pc` / an unregistered `node_kind` / a
   non-terminal cycle / an unroll overflow (`base_layer + (count-1)·layer_stride > 0xFFFF` or expanded
   `n_steps > MAX_PROGRAM_STEPS`) is rejected with `InvalidPayload`; the live program is untouched.
6. **Mode T/L advancement + admission (assert on the issue trace, not timing).** Over a multi-step program
   with ≥2 batches: Mode T keeps the JobQueue non-empty and drains highest-`pc` first, with inflight bounded
   by `credits` (`fetch_sub`/`add` plumbing exercised, even though the stub `K_max` is large); Mode L traces
   one batch to terminal before admitting the next (assert — from the per-issue-round trace — that the second
   batch's stage-0 is not issued until the first terminates). **Mode P is NOT tested in Step 2** — its
   leaving boundary (`DeviceScatter`) is a 5b node_kind that does not exist here; the Mode-P test lands
   with 5b (task F).
7. **Block-conflict freedom** — across all rounds, no two issue rounds ever hold the same `dblock_id` in
   `B_FILLING` (CAS claim exclusivity); replay the claim log and assert no overlap. This is the
   substrate-CAS guarantee under pipeline pressure, distinct from value correctness.
8. **Regression** — Legacy single-op flow still runs (`program == nullptr` fallback; Legacy node-kind
   has a single TERMINAL step; the program/pipeline/Legacy precedence §4 resolves to Legacy). `make
   tapid-test` passes.

Command gate:
```bash
make pipeline-test ARCH=sm_89 && ./build/pipeline_test
make tapid-test ARCH=sm_89
```

Record actual GPU model/topology and node name in the progress doc after node verification. (Correct node
is **L20X-4**, per Step-1 verification — not Node_H200.)
