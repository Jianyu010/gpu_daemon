# Phase 5a — Runtime spine (overview)

**What 5a is.** The set of abstractions that turn TAPID from "one global pipeline over fixed
TokenIn/TokenOut buffers" into a substrate where a **multi-layer transformer with MoE expert
parallelism** runs over the *same* scheduler core. After 5a, building a model = **register SOPs +
author a Pipeline graph**. No scheduler edits. This is the "develop **around** TAPID, not inside
it" boundary (the CUDA analogy: you write kernels + a launch graph; you never edit the driver).

**What 5a is not.** Not a scheduler rewrite. The core —
`JobIssuer → JobQueue → WaitList → ScoreBoardWatcher` and the invariant **one Job = one independent
tile** — is preserved. 5a changes the structures *around* it.

---

## 1. The two-layer program model

The central correction that drives 5a: **"what to run" and "how to run one stage" are different
layers.** Conflating them means that after finishing one stage the runtime doesn't know what comes
next.

- **Pipeline (program).** The model graph as a state machine over stages:
  `attention → route → dispatch → ffn → combine → attention(L+1) → …`. Edges = "stage done → next
  stage-class (+ layer advance)." Loaded once. Answers **what next.** (Step 2.)
- **SOP / procedure (per-buffer-class).** The execution recipe for *one* stage: its op list,
  tiling, dependencies, weight-binding rule. Keyed by buffer-class. Answers **how.** (Step 3.)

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
`TokenInBuffer` and `TokenOutBuffer` collapse into one **`DataBlock`** type. In/Out is a *role at a
point in time*, not a type. A round claims a `B_READY` source + a `B_CLEANED` sink; on completion
source→`B_CLEANED`, sink→`B_READY` + stamped `(class', layer')`. Pure ping-pong over one pool →
flexible HBM, one fetch path. SOP-internal scratch (intermediates like FFN `H`) stays separate (in
the scoreboard, never triggers a round). `FetchBuffer` becomes a **CAS** so multi-source remote
claims are safe. DataBlock also carries the **back-route map** (`request_id, src_device, src_row`,
+ reserved `kv_loc`) and an **`expert_id` tag** for receiver-side gather.

### WorkerOp ABI (Step 4)
A worker op = a pure **body** `(TileCtx) -> done` + a declared **descriptor**
(`n_inputs, n_weights, produces_dep, dim_rule`). The scheduler reads the descriptor → stays
dim-agnostic and weight-count-agnostic (kills the hardcoded square-dim / one-weight assumptions).
Bodies include only the ABI header, never scheduler headers. Dispatch is a `switch` for now
(Tier 1); a device function-pointer registry is a later option (Tier 2). The fused `ExpertFFN`
(`GateUpSwiGLU` + `Down`) is the ABI's **first client**.

### Channel — device↔device comms (Step 5)
The host↔device pipeline generalizes to one **Channel**: producer fills a region + flips status;
consumer CAS-claims it. Device↔device uses **worker-direct-write**: a worker writes its output tile
straight to a peer-mapped DataBlock (saves the local-HBM round trip); SBW's existing completion flip
targets the **remote** status word (already `thread_scope_system`). Requires: `FetchBuffer` CAS
(Step 1), a **system-scope fence** on the completion path, a **peer address map**, and
`cudaDeviceEnablePeerAccess`. Non-P2P device pairs fall back to host-staged copy.

### Dispatch / Aggregate / Combine (Step 6)
MoE routing is a **barrier that produces data**: everything up to top-k is statically issued;
past it, a **second issue round** reads the routing table (now plain data) and issues with known
destinations. **No worker-side dynamic dispatch.** Sparse same-expert arrivals are batched:
**per-sender-block dispatch** (each sender CAS-claims its own DataBlock on the owner device, fills,
flips — self-completing, no multi-writer coordination) + **receiver gather-by-expert** (a time-window
Aggregator packs same-`expert_id` blocks into one dense FFN batch → amortizes the 34 MB expert weight
load, the EPLB lever). Combine scatters results home via the back-route map. Backpressure falls out
of the bounded pool + CAS claim (claim fails → defer).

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
| `TokenInBuffer` / `TokenOutBuffer` ([buffer_types.cuh:178,190](../../../include/buffer_types.cuh)) | two types, In/Out fixed | unify → `DataBlock` (+ `class`, `layer`, `expert_id`, back-route) | 1 |
| `FetchBuffer` ([scheduler_daemons.cu:44](../../../src/scheduler_daemons.cu)) | load-then-store (single-writer) | `compare_exchange` (multi-writer safe) | 1 |
| `PipelineDescriptor` ([buffer_types.cuh:83](../../../include/buffer_types.cuh)) | one global pipeline | split: **Pipeline** graph + **SOP** keyed by class | 2,3 |
| `JobIssuer` snapshot read ([scheduler_daemons.cu:345](../../../src/scheduler_daemons.cu)) | global snapshot | select SOP by buffer class; stamp successor via Pipeline | 2,3 |
| Op dispatch `switch` ([func_registry.cuh:24](../../../include/func_registry.cuh)) | `switch(FuncType)` | WorkerOp body+descriptor; Tier-1 switch behind the ABI | 4 |
| Hardcoded dims (`EXPERT_DIM`, square) ([gemm.cu:23](../../../src/kernels/gemm.cu), scoreboard col arrays) | compile-time square | runtime dims from descriptor `dim_rule` | 4 |
| `Job` ([buffer_types.cuh:223](../../../include/buffer_types.cuh)) | single `input`, square coords | per-op `TileCtx`; output ptr may be peer-mapped | 4,5 |
| `MonitorAndMoveData` host feeder ([io_interface.cu](../../../src/io_interface.cu)) | host DataFeeder | device Sender mirror = worker-direct-write (host path kept as PCIe fallback) | 5 |

**Invariants preserved:** one Job = one independent tile; JobIssuer/WaitList/SBW promotion core;
the scoreboard dependency kinds (`TileLocal/RowStripe/CrossStripe/FullBarrier`); SBW's
completion→`B_READY` flip.

---

## 5. Doc map

- This overview — spine architecture + step DAG.
- `DESIGN_step<N>_*.md` — scope, struct/file diffs, contract, test gate, open questions (per step).
- `PROGRESS_step<N>_*.md` — fine-grained task checklist + status (per step).
- [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) — MoE compute design; input to step 4.
- [../GOVERNANCE.md](../GOVERNANCE.md) / [../PROGRESS.md](../PROGRESS.md) — phase-level.
