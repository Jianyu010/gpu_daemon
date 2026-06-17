# Phase 5a — Runtime spine (overview)

**What 5a is.** The set of abstractions that turn TAPID from "one global pipeline over fixed
TokenIn/TokenOut buffers" into a substrate where a **multi-layer transformer with MoE expert
parallelism** runs over the *same* scheduler core. After 5a, building a model = **register SOPs +
author a Pipeline graph**. No scheduler edits. This is the "develop **around** TAPID, not inside
it" boundary (the CUDA analogy: you write kernels + a launch graph; you never edit the driver).

**What 5a is not.** Not a scheduler rewrite. The core —
`JobIssuer → JobQueue → WaitList → ScoreBoardWatcher` and the invariant **one Job = one independent
tile** — is preserved. 5a changes the structures *around* it.

**Scope: prefill only, stateless.** 5a runs the **prefill** path only — TAPID holds **no
per-sequence state** (no KV-cache, no decode). A capability demo wires the forward loop to
**recompute prefill-style** (re-run the prefill path per step), not to decode. KV-cache and decode
are **out of 5a** and revisited later; the only forward-hook is the (currently unused) `kv_loc`
field reserved in the back-route record. Because there is no decode, every buffer is short-lived and
the whole data substrate is **fixed-size** (compile-time pool sizes, tunable by constant — see Step 1).

---

## 1. The two-layer program model

The central correction that drives 5a: **"what to run" and "how to run one stage" are different
layers.** Conflating them means that after finishing one stage the runtime doesn't know what comes
next.

- **Pipeline (program).** The model graph as a state machine over stages:
  `attention → route → dispatch → ffn → combine → attention(L+1) → …`. Edges = "stage done → next
  stage-class (+ layer advance)." Loaded once. Answers **what next.** (Step 2.)
- **SOP / procedure (per-buffer-class).** The execution recipe for *one* stage: its op list,
  tiling, dependencies, weight-binding rule. Keyed by buffer-class. Answers **how to schedule.**
  (Step 3.)
- **WorkerOp (per-op).** The pure compute body for one tile. Answers **how to compute.** (Step 4.)

**Scheduling and computation come in pairs.** Each op id selects *both* a **SOP** (how `JobIssuer`
tiles/issues + deps) and a **WorkerOp** (what `PersistentCore` computes) — two parallel device-resident
registries, one entry-pair per op. The two daemons become **thin dumb dispatchers**: `JobIssuer`
decodes a buffer → `SopFor(class)` → issue; `PersistentCore` decodes a job → `WorkerOp[op]` → compute
→ route output. Neither daemon holds op-specific logic; the registries do. **Adding an op = register
one `{SOP, WorkerOp}` pair — touch no daemon.** This is the "develop around TAPID" boundary made
concrete (Steps 3+4).

A buffer carries a **program counter `(class, layer)`**. JobIssuer reads the buffer's class, runs
`SOP(class)`, and consults `Pipeline(class, layer)` to **stamp the successor class onto the output
buffer at issue-time**. ScoreBoardWatcher's existing completion→`B_READY` flip is unchanged — the
output buffer is never an orphan because it already carries its next-class.

Data-dependent **fan-out (routing) lives inside the SOP**, not the Pipeline graph. The Pipeline
edge `route → dispatch` is single; the dispatch SOP does the N-way placement. The graph stays
per-stage-simple.

---

## 2. The substrate pieces

### Unified DataBlock pool (Step 1)
`TokenInBuffer`, `TokenOutBuffer`, **and the intermediate scratch ring (`d_config.ibuf`)** collapse
into one **`DataBlock`** type. In/Out/scratch is a *role at a point in time*
(`SOURCE/SINK/SCRATCH/PINNED`), not a type. A round claims a `B_READY` source + a `B_CLEANED` sink
(+ the SOP's scratch/pinned blocks, Step 3); on completion source→`B_CLEANED`, sink→`B_READY` +
stamped `(class', layer')`. Pure ping-pong over one pool → flexible HBM, one fetch path. **Scratch is
merged in:** the old `ibuf[stage%3]` device-global ring becomes per-SOP **claimed** scratch
(`claimed_scratch[stage % n_pingpong]`) — same modulo mechanism, isolated per scoreboard (no
cross-SOP collision), sized by `dim_rule`. The **residual** (original token vector into Combine) is a
**PINNED** role: the source held, not recycled, until Combine reads it. `FetchBuffer` becomes a
**CAS** so multi-source remote claims are safe. DataBlock also carries the **back-route map**
(`request_id, src_device, src_row`, + reserved `kv_loc`) and an **`expert_id` tag** for
receiver-side gather.

### WorkerOp ABI — two contracts (Step 4)
The worker splits into **two contracts**, not one:
- **Compute body** (the WorkerOp ABI) = a *pure* `(TileCtx) -> done` + a declared **descriptor**
  (`n_inputs, n_weights, produces_dep, dim_rule`). It knows nothing about where inputs come from or
  where the result lands. Intra-op kernel fusion + L1 ping-pong live *inside* the body. Bodies include
  only the ABI header, never scheduler headers.
- **Wrapper I/O** (PersistentCore) = **input-resolve** + **output-route**, *around* the body. Today's
  hardcoded `FindExpertById` becomes one resolve mode; output-writing moves **out of the compute func
  into the wrapper** (today `MatrixSum` writes `job->output` itself — that comes out). Two output
  modes selected by a job label: **`WriteLocal`** (local tile) and **`WriteRemote`** (resolve dst from
  a table → scatter). The scheduler reads the descriptor → stays dim-agnostic and weight-count-agnostic
  (kills the hardcoded square-dim / one-weight assumptions).

**Output routing is table-driven.** `WriteRemote` resolves a dst pointer from a table; the dst may be
**peer device HBM** (a CAS-claimed reception block, bulk-send/local-regroup dispatch) *or* **pinned+mapped host DRAM** — same
store path, the table entry decides (`kind: DEVICE_HBM | HOST_DRAM`). Host dst = flexibility/fallback
(PCIe-bandwidth-bound). Dispatch writes are **bulk** (whole dest-device chunk per send); no per-token
remote atomic.

Dispatch is a `switch` for now (Tier 1); a device function-pointer registry is a later option
(Tier 2). The **fused 2-stage** `ExpertFFN` is the ABI's **first client** — the *scheduler* sees two
stages (`GateUpSwiGLU` then `Down`, `RowStripe` dep); the SwiGLU fan-in is fused *inside* stage-0's
body, invisible to the scheduler. (`fused` = fused-within-stage, not collapsed-to-one-stage.)

### Channel — device↔device comms (Step 5)
The host↔device pipeline generalizes to one **Channel**: producer fills a region + flips status;
consumer CAS-claims it. Device↔device uses **worker-direct-write**: a worker writes its output tile
straight to a peer-mapped DataBlock (saves the local-HBM round trip); SBW's existing completion flip
targets the **remote** status word (already `thread_scope_system`). Requires: `FetchBuffer` CAS
(Step 1), a **system-scope fence** on the completion path, a **peer address map**, and
`cudaDeviceEnablePeerAccess`. Non-P2P device pairs fall back to host-staged copy.

### Dispatch / Aggregate / Combine (Step 6 — bulk-send/local-regroup dispatch, locked 2026-06-16)
MoE routing has a **logical barrier** — a token's destination is unknown until its top-k completes —
resolved **in the routing job's wrapper at output time, not by a second issue round** (the planner
round-trip has no gain). The routing WorkerOp computes `expert_ids`; the wrapper groups the source
batch **by destination device** (coarse — `N_DEVICES` buckets) and **bulk-sends** each device's chunk:
a remote CAS-claim of one **reception block** on the owner device + a bulk `WriteRemote` + a clean
per-block `B_READY` flip. **No per-token remote atomic** — skew-robust (a hot expert can't serialize
cross-device atomics, the failure mode of the dropped per-expert-bump *per-expert-bump dispatch*).

Receiver **gather-and-group SOP** locally regroups: read each reception row's `expert_id`, scatter it
(`LocalScatter`, local `atomicAdd`) into that expert's **uniform `max_batch` slab**, packing sparse
rows dense → amortizes the 34 MB expert weight load (the EPLB lever). FFN runs **in-place** on each
slab `[0, count)`. **Combine** scatters results home via the back-route map (bulk `WriteRemote` by
dest device). **Backpressure** = reception/slab free-list exhaustion (claim fails → defer);
`max_batch` is a hard cap, overflow spills to the next window. (D6.1 resolved → bulk-send/local-regroup dispatch.)

---

## 3. Step DAG (each step depends at most on previous; each fully testable when done)

```
  Step 1  Unified DataBlock pool ........... (foundation)
     │
     ▼
  Step 2  Pipeline (program) .............. needs 1   (PC on DataBlock)
     │
     ▼
  Step 3  SOP (per-class procedure) ....... needs 1,2 (class→SOP select)
     │
     ▼
  Step 4  WorkerOp ABI .................... needs 1,3 (SOP references ops; FFN first client)
     │
     ▼
  Step 5  Channel (worker-direct-write) ... needs 1,4 (remote claim + remote output ptr)
     │
     ▼
  Step 6  Dispatch / Aggregate / Combine .. needs 1,3,5 (routing barrier + gather + back-route)
```

Test gate per step (full detail in each `DESIGN_step<N>_*.md` / `PROGRESS_step<N>_*.md`):

| Step | Test gate (green = done) |
|------|--------------------------|
| 1 | DataBlock pool: concurrent CAS claim is race-free; role-flip ping-pong over one pool drives N rounds; existing single-op flow still passes on DataBlock. |
| 2 | A multi-class transition (dummy SOPs A→B→A) advances `(class,layer)` correctly; output buffer always stamped with the right successor. |
| 3 | Per-class SOP issues the correct stage set + deps for ≥2 classes; intermediate scratch never enters the pool. |
| 4 | `ExpertFFN` via the ABI matches the numpy golden (reuses `expert_ffn` cores); scheduler reads dims/weights from the descriptor (no hardcoded `EXPERT_DIM`). |
| 5 | 2-device P2P deposit: worker-direct-write + system-scope fence + remote flip; consumer reads correct bytes; CAS prevents double-claim. |
| 6 | Multi-source gather-by-expert packs sparse blocks into a dense FFN batch; back-route returns each row home; window + backpressure behave under saturation. |

---

## 4. Old structures touched (summary; per-step docs carry the exact diffs)

| Structure | Today | 5a change | Step |
|-----------|-------|-----------|------|
| `TokenInBuffer` / `TokenOutBuffer` ([buffer_types.cuh:178,190](../../../../include/buffer_types.cuh)) | two types, In/Out fixed | unify → `DataBlock` (+ `class`, `layer`, `expert_id`, back-route) | 1 |
| `FetchBuffer` ([scheduler_daemons.cu:44](../../../../src/scheduler_daemons.cu)) | load-then-store (single-writer) | `compare_exchange` (multi-writer safe) | 1 |
| `PipelineDescriptor` ([buffer_types.cuh:83](../../../../include/buffer_types.cuh)) | one global pipeline | split: **Pipeline** graph + **SOP** keyed by class | 2,3 |
| `JobIssuer` snapshot read ([scheduler_daemons.cu:345](../../../../src/scheduler_daemons.cu)) | global snapshot | select SOP by buffer class; stamp successor via Pipeline | 2,3 |
| Op dispatch `switch` ([func_registry.cuh:24](../../../../include/func_registry.cuh)) | `switch(FuncType)` | **paired** SOP + WorkerOp registries; WorkerOp body+descriptor; Tier-1 switch behind the ABI | 3,4 |
| Output write (inside compute func, e.g. `MatrixSum` `job->output=...` [matrix_sum.cu:29](../../../../src/kernels/matrix_sum.cu)) | written by the compute func | moved into the **wrapper**: `WriteLocal` / `WriteRemote` (table-driven dst ∈ device HBM \| mapped host DRAM) | 4,5,6 |
| Hardcoded dims (`EXPERT_DIM_0`/`EXPERT_DIM_1`, square) ([gemm.cu:23](../../../../src/kernels/gemm.cu) `K=EXPERT_DIM_0; N=EXPERT_DIM_1`; scoreboard col arrays sized `EXPERT_DIM_1/COL`) | compile-time square | runtime *used extent* from descriptor `dim_rule` (arrays stay upper-bound-sized) | 4 |
| `Job` ([buffer_types.cuh:223](../../../../include/buffer_types.cuh)) | single `input`, square coords | per-op `TileCtx`; `out_mode` label (`WriteLocal`/`WriteRemote`); output ptr may be peer-mapped | 4,5 |
| `MonitorAndMoveData` host feeder ([io_interface.cu](../../../../src/io_interface.cu)) | host DataFeeder | device Sender mirror = worker-direct-write (host path kept as PCIe fallback) | 5 |

**Invariants preserved:** one Job = one independent tile; JobIssuer/WaitList/SBW promotion core;
the scoreboard dependency kinds (`TileLocal/RowStripe/CrossStripe/FullBarrier`); SBW's
completion→`B_READY` flip.

**Target models (model-neutral core).** The 5a spine is **dim-agnostic** — all dims flow at runtime
via `dim_rule`/`ModelConfig`, never compiled in. Concrete model/dtype/server specifics live in the
**milestone** plan, not here (that is the `doc/architecture` ↔ `doc/milestone` split: rationale vs
evidence/ops). Per
[vllm_comparison_plan.md](../../../milestone/2026-07-31-eplb-comparison-evidence-pack/vllm_comparison_plan.md):
- **DeepSeek-V2-Lite is dropped** as a comparison target (too old). Any DeepSeek-based scripts —
  including the current default dims in `scripts/eplb_sim/ffn_reference.py` — are **scaffolding /
  reference only**.
- **Debug target: `Qwen/Qwen3.6-35B-A3B`** (fast bring-up, kernel/trace validation). **Main target:
  `Qwen/Qwen3.5-122B-A10B`** (EP/EPLB evidence).

**Decision D0 (revised):** the FFN/Combine golden is **parameterized**; run it with the **active
target's** dims — **Qwen3.6** for kernel-correctness bring-up, **Qwen3.5** for the main path — sourced
from the model adapter/manifest at the 5b loader. The architectural docs name **no** concrete dims;
the testbed model is Qwen, not DeepSeek-V2-Lite. (`ffn_reference.py` must be re-parameterized to the
Qwen config — tracked on the milestone side.)

**Decisions D1–D5 (2026-06-17 design session).**
- **D1 — Dual paired registries.** SOP (scheduling) and WorkerOp (compute) are registered as a pair
  per op; `JobIssuer` and `PersistentCore` are thin dispatchers. (§1; Steps 3+4.)
- **D2 — Two-contract worker.** Compute body is pure; the **wrapper** (PersistentCore) owns
  input-resolve + output-route. Output-writing moves out of the compute func into the wrapper. (Step 4.)
- **D3 — Output routing modes.** `WriteLocal` / `WriteRemote` (+ bulk-send/local-regroup `LocalScatter` regroup),
  table-driven; dst ∈ {peer device HBM, pinned+mapped host DRAM}. Host dst = fallback. (Steps 4–6.)
- **D4 — Dynamic dispatch in the wrapper, not a planner round.** Routing's logical barrier is resolved
  at the routing job's output time. Supersedes the earlier "second issue round." (Step 6.)
- **D6.1 — Dispatch = bulk-send/local-regroup dispatch (locked 2026-06-16).** Per-sender **bulk send to a reception block** +
  **local regroup** into uniform `max_batch` `ExpertGrouped` slabs. Skew-robust (no per-token remote
  atomic), uniform-slab allocator (Step 1, no buddy/paging/thread). Drops per-expert-bump dispatch (per-expert remote
  bump + paged region). (Step 6 §1b.)
- **D5 — Order: ABI-extract first.** Build the clean spine (Steps 1–4 incl. the WorkerOp ABI) before
  the FFN feature work; the fused `ExpertFFN` is the ABI's **first client**, not a pre-ABI hardcode.
- **D0 (allocator) — slab now, buddy/paging later.** DataBlocks use a contiguous **slab allocator**
  (`Claim/Release`, uniform sizes via `max_batch` cap + short lifetime → no fragmentation, no thread);
  true scattered-paging is reserved for **KV-cache (5b)**. (Step 1 §3b.)

---

## 5. Doc map

- This overview — spine architecture + step DAG.
- `DESIGN_step<N>_*.md` — scope, struct/file diffs, contract, test gate, open questions (per step).
- `PROGRESS_step<N>_*.md` — fine-grained task checklist + status (per step).
- [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) — MoE compute design; input to step 4.
- [../GOVERNANCE.md](../GOVERNANCE.md) / [../PROGRESS.md](../PROGRESS.md) — phase-level.
