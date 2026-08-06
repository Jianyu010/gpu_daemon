# TAPID Phase 5a — Overview

## 0. Purpose

Phase 5a turns TAPID from ad-hoc scheduler/runtime pieces into a **registry-driven runtime
architecture**: **one data substrate** + **three cooperating runtime modules** ("wheels"). After 5a,
building a model = **register ops + author a Pipeline program**. No core/daemon edits. This is the
"develop **around** TAPID, not inside it" boundary.

Two orthogonal axes — never conflate:
- **Module map** (§1) = **runtime ownership**. Which wheel owns which structure at runtime.
- **Step DAG** (§7) = **implementation / verification order**. Build and test gates.

Step files are implementation gates, **not** architectural ownership boundaries.

The five runtime extension contracts — **Pipeline, SOP, WorkerOP, RequestOP, GrantOP** — are extension
points (§2), not modules. Step 6 also exposes `CoordTrigger`, `CoordProtocol`, and compile-time config as
SDK/API surfaces.

**Scope: prefill only, stateless** — no KV-cache, no decode in 5a; every buffer short-lived, the
substrate fixed-size. KV/decode are reserved hooks, realized in 5b.

---

## 1. One substrate, three wheels

```
                      ┌───────────────────────────────────────────────┐
   Wheel 1            │              DATA SUBSTRATE                     │
   Job Handling  ───▶ │  DataBlock pool · slab alloc · descriptors ·   │ ◀─── Wheel 3
   Wheel 2            │  route maps · token identity · move primitives │      Coordination
   Computation   ───▶ │  (physical storage + data identity only)       │
                      └───────────────────────────────────────────────┘
```

All wheels operate **on** the substrate. The substrate decides **no** policy — not job, not compute,
not coordination. Split of state: **wheels own runtime *control* state** (queues, scoreboards,
request/grant lifecycle); **the substrate owns physical *data/storage* state**. Wheels are policy
dispatchers over substrate-held data, not holders of the data itself.

**Job Handling vs Coordination — scheduled vs negotiated.** The two policy-driving wheels differ by *how a
movement is decided*, not by what moves:
- **Wheel 1 / Job Handling — scheduled.** The route is fixed by the program: every batch follows it, the
  destination is *assigned*, and a stage simply *waits* on its inputs (a WaitList data dependency).
  Examples: a compute stage advancing X→H→Y along the Pipeline; a KV block shipped prefill→decode to the
  *assigned* decode card (a blocking migration SOP — no negotiation).
- **Wheel 3 / Coordination — negotiated.** The need is demand-driven and *contended*: a peer must agree to
  grant, or a victim must be chosen, before anything moves. Examples: a hot expert migrated to whichever
  device offers a free slot (request→grant→claim); evicting *some* sequence's KV under HBM pressure to make
  room (quiesce via `FENCE_COMPUTE`, then move).

Same bytes can fall on either side: an *assigned* decode card is Job Handling; *steal-at-ready* (whoever is
free takes the KV) is Coordination. The transport substrate (`PeerWrite` / `CoordTransportService`) is
shared; the plane is decided by contention, not link type.

### 1.1 Data substrate (foundation)

Owns:
- `DataBlock` pool — In/Out/scratch is a **role at a point in time** (`SOURCE / SINK / SCRATCH /
  PINNED`), not a type. Short-lived *activations* only.
- Slab allocator (`Claim/Release`, uniform sizes, short lifetime → no fragmentation).
- **Persistent weight storage** — model parameters (attention, expert FFN matrices) are long-lived,
  *not* in the role-flipped pool. The substrate owns the persistent weight region; Wheel 2 reads it via
  the WorkerOP descriptor weight-source; Wheel 3 migrates entries (EPLB). (Was `local_expert_matrices`.)
- **Expert-location map (versioned)** — the EPLB router map naming which device hosts which expert.
  **Mutable shared state:** Wheel 3 *writes* it on migration; Wheel 1/2 *read* it every dispatch for
  dest resolution. Substrate owns storage **and the consistency contract**: W3 mutates via a
  **versioned, retractable** update; W1/W2 reads are version-checked so a dispatch in flight never
  scatters to a just-migrated expert. (E.g. a batch/dispatch context version + a retraction contract.)
- Block descriptors, per-token route maps, location metadata.
- **Per-token identity** (§1.1.1).
- Movement primitives (raw substrate ops; *managed* transport is Wheel 3, §4). One **`PeerWrite`
  primitive** (resolve peer address from the peer map → system-scope fenced store → flip remote status)
  written **once** here; both the data plane (a compute worker, dispatch `WriteRemote`) and the control
  plane (the Grant daemon's `CG_*` lifecycle execution, expert migration) are **callers** of it — never
  re-implementations.
- Physical storage + data identity.

A round claims a `B_READY` source + a `B_CLEANED` sink (+ the SOP's scratch/pinned blocks); on
completion source→`B_CLEANED`, sink→`B_READY` + stamped successor `pc'`. `FetchBuffer` is
a CAS so multi-source remote claims are safe.

#### 1.1.1 Per-token identity — two classes that move differently

TAPID keeps no fixed batch: tokens flow and rebatch inside the pipeline (dispatched per-expert, regrouped
across devices, returned + reassembled). A per-*buffer* correlation key can't track one token. Identity
splits by **how it moves**:

**A. Logical identity — TRAVELS with the token (`TokenId` sidecar)**
```
seq_id   : which sequence
pos      : position within the sequence
```
Set once by the feeder at ingest. **Updated 2026-06-25 (disaggregated deployment):** identity **travels
with the row** as a packing-preserved per-row sidecar (sibling to the dest-route arena) — because under
attention↔FFN disaggregation the **next attention runs on a different device than the home slot**, so
identity cannot be left resident at home. Read by **attention** (RoPE position + intra-sequence mask),
the **Recombine / re-batch SOP** (`seq_id` = contribution gather key + per-sequence fire signal), and
**final output** (reassembly). *(Earlier model: resident-at-home / never-travels — correct only when the
next attention is co-located with the home slot; disaggregation breaks that, so identity joins the wire.)*

**B. Travelling return address — rides dispatch, consumed by Combine (`DestRoute` sidecar)**
```
home_device : originating device
home_row    : slot to write the result back to
expert_id   : receiver-side gather tag
```
Per-token physical routing; bulk-send stays tiny and skew-robust.

**Reassembly.** Combine sums each token's contributions into its `seq_id`/`DestRoute`-keyed accumulator;
output reads completed rows sorted by the travelled `(seq_id,pos)`. The home slot still anchors a
zig-zag-return layout, but the **travelled identity** is what lets a **forward / disaggregated** layout
re-batch by sequence on whatever device runs the next attention.

**Daemon law (unchanged):** daemons move rows by **physical address only** — identity-agnostic. `TokenId`
rides as an **opaque passenger** (copied under packing, exactly like `DestRoute`); no daemon **interprets**
or threads `seq_id`/`pos` — only attention / re-batch / output read it.

### 1.2 Wheel 1 — Job Handling

Owns: host feeder threads · Pipeline setup route · Pipeline program · SOP registry · `JobIssuer` ·
ScoreBoard daemons / progress tracking · job queues, waitlists, dependency labels · **Job Handling SDK**.

```
Pipeline program ─▶ SOP registry entry ─▶ issued jobs ─▶ scoreboard progress
```
- Pipeline is **global / injected** — a program over SOP entries, not a per-block object. Data enters with
  an incrementing **program-counter index `pc`** and treads the program. **node_kind** (the SOP key, =
  the old `BlockClass`) says *what* a step is; **`pc`** says *where* in the program it is.
- **The default Pipeline is a flat, fully dynamic end-to-end program — NOT a graph.**
  `program[pc] → {node_kind, layer_idx (weight binding), next_pc}`; advance `pc → next_pc` (default
  `pc+1`), terminate on a TERMINAL step. Any step may differ from any other (dense vs MoE layers,
  irregular head/tail) with **no** special-casing — there is no layer-loop and no layer-band keying.
- **Replay is a load-time fast path, a direct CUDA-graph imitation — not the structure.** LLM stacks are
  mostly repeated layers (same node_kind sequence, weights differ by `layer_idx`), so the host may
  register the program **folded** (a repeated block + count + layer-stride); the loader **unrolls** it to
  the flat `program[]` (5a default), or keeps it folded with O(1) decode for very deep models. Repetition
  is a *compression of identical structure* — instantiate-once / replay, exactly like a CUDA graph —
  **never** a constraint on the runtime, which only ever sees the flat `pc`.
- `JobIssuer` reads a buffer's `pc` → runs `SOP(program[pc].node_kind)` → consults the program for the
  **successor `pc'`** and **stamps it onto the output at issue-time**. The output is never an orphan.
- SOP = **how a stage issues**: what enters JobQueue, what enters Waitlist, dependency labels,
  scoreboard expectations, the WorkerOP id per job, stage-local routing/fanout. Data-dependent fan-out
  (routing) lives **inside the SOP**, keeping the Pipeline program per-stage-simple.

### 1.3 Wheel 2 — Computation

Owns: `PersistentCore` · WorkerOP registry · WorkerOP ABI · function registry · worker-side payload
contract · completion signaling · **Computation SDK**.

```
issued job ─▶ WorkerOP id ─▶ worker registry ─▶ PersistentCore executes
```
**Two contracts:**
- **Compute body** (the WorkerOP ABI) = a *pure* `(TileCtx) -> done` + a **descriptor**
  (`n_inputs, n_weights, produces_dep, dim_rule`). Knows nothing of where inputs come from or where the
  result lands. Intra-op fusion + L1 ping-pong live *inside*. Bodies include only the ABI header.
- **JobDecoder + Wrapper I/O.** `JobDecoder` resolves every knowable input, weight, and output target;
  `PersistentCore` performs only mechanical execution around the body. Output-writing lives in the wrapper,
  not the body. Output modes by job label: **`WriteLocal`** / **`WriteRemote`** (materialize the
  pre-stamped target and invoke the transport). Scheduler reads the descriptor → dim- and
  weight-count-agnostic.

SOP (Wheel 1) and WorkerOP (Wheel 2) are **coupled by user design** but **owned by different wheels**.
TAPID provides registry/ABI substrate, not fixed kernels. The **completion signal** is the Wheel 2 →
Wheel 1 handoff (worker emits; SBW consumes to flip `B_READY`).

### 1.4 Wheel 3 — Coordination

**Service-level, not task-level.** Coordination moves resources/data and runs help/grant lifecycle. Two
levels of awareness, kept distinct:
- **Compute-body-agnostic** — it never knows *what* a kernel computes (no op semantics, no math).
- **Resource-type-aware** — it *does* know the kind of thing it moves: expert weights, KV blocks, slots,
  reception buffers. Migration is resource-typed (EPLB expert-weight move, §1.1; KV-block move, §4), not
  compute-typed.

So EPLB weight migration and KV migration are not exceptions — both are **resource-type-aware,
compute-body-agnostic** realizations.

The request/grant substrate supports two lifecycle classes: **persistent leases** (a provider keeps
serving until an explicit retract/drain, as in EPLB expert sharing) and **one-shot commands** (a bounded
move publishes its result and self-reclaims, as in future KV-block migration).

Owns: Request registry · Grant registry · RequestOP registry · GrantOP registry · request/grant
state-machine executors · retraction/drain/failure contracts · **CoordTransportService** · transport
abstraction (intra/inter-node) · **Coordination SDK**.

```
RequestRecord + RequestOP hooks               (requester half)
GrantRecord   + GrantOP hooks                 (provider half)
TransportAction descriptors ─▶ CoordTransportService
```

Two coordination ops, **not one**: RequestOP (requester-side hooks) + GrantOP (provider-side hooks),
paired by user design. A **trigger table** keeps *when to ask* separate from *the protocol* (not 1:1):
```
CoordTrigger : ConditionType → CoordType
```

The coordination plane owns **all** lifecycle + the `CR_*`/`CG_*` state machines across distinct runtime
roles (trigger/post, request-track, provider-seek, grant-track). Step 5 keeps these as the **four cooperative
daemon loops** the phase-2 realization already runs, now registry-driven — a symmetric 2×2 of
`{requester, provider} × {originate, track}`: a **Trigger daemon** (scan enabled coordinations by urgency
layer, evaluate conditions, post ordinary requests), a **Request daemon** (`CR_*` lifecycle: permit, observe,
retract, clean), a **Provider daemon** (seek/claim peer requests, post grant), and a **Grant daemon** (`CG_*`
lifecycle: conduct, publish, drain), each one resident block/warp. The Trigger and Provider daemons (origination)
have no lifecycle ownership past posting; the Request and Grant daemons (tracking) advance selected active
records through legal actions according to urgency/segment policy and never block indefinitely. The four loops are an
**ownership-boundary** decision (§9.3) inherited from the realization, not a new topology: origination is
separated from tracking on each side, so an enablement/peer-request scan cannot starve `CR_*`/`CG_*` progress.
RequestOP/GrantOP hooks are **state-aware but not state-owning**: they instruct the runtime when/how a
state can advance, what actions to propose, and when to retract/drain. The refactor only moves the
per-type policy leaves into the registry; it does not add per-protocol daemons.

**Two cross-wheel surfaces onto Job Handling (distinct):**
- **Observation (read-only).** The canonical trigger ("scoreboards-in-use > threshold → post request")
  means Coordination **reads** Wheel-1 scheduling pressure. Explicit, not incidental.
- **Control (write).** KV-migration must **pause/resume** issue for a slot-set (`FENCE_COMPUTE`/
  `RESUME`, §4) — coordination *controlling* Job Handling, not observing it. Wheel 1 exposes an
  **issue-fence control point** (fence/resume a slot-set). **Reserved now** (like `kv_loc`): the hook
  exists in the W1 design from Step 2/3 so 5b KV-migration is additive, not a W1 redesign. Unused in 5a.

**Identity taxonomy (no overloaded `request_id`):**
```
batch_id          external / client batch identity
seq_id, pos       per-token logical identity (travelling — `TokenId` sidecar; §1.1.1)
home_dev, row     per-token return address (travelling; §1.1.1)
job_id            issued-job identity
coord_req_id      coordination request demand identity
grant_id          provider-side grant identity
action_id         transport / host action identity
```

### 1.5 Cross-cutting runtime contracts

Not a wheel — three contracts every wheel relies on.

**Host Runtime / bootstrap.** A host-side launcher (not a wheel; runtime/device wheels start *after*
it) owns the **init order**, once, pre-launch: alloc per-regime pools + weight region → load weights →
`InitRegistries()` (§5) → compute + assert `K_max` (Step-1 §3d) → launch daemons + feeder threads.
Shares the host process with the Wheel-1 feeder threads. A bad config (`K_max < 1`) fails **here**, not
as a runtime hang.

**Flow control (who throttles whom).** Five throttle points; two are **independent backpressure
domains** (1 and 3) carved apart so they cannot deadlock against each other (Step-1 §3d):

| # | Throttle | Blocks | Protects | Signal |
|---|----------|--------|----------|--------|
| 1 | Admission credit (`K_max`) | JobIssuer admitting a new stage-0 batch | pipeline HBM pool (deadlock) | `credits` atomic |
| 2 | Data dependency (WaitList) | a job until deps satisfied | correctness / ordering | scoreboard |
| 3 | Dispatch free-list | remote sender's claim → defer | reception / expert-slab pools (skew) | CAS-claim fail |
| 4 | Coord fence (`FENCE_COMPUTE`) | JobIssuer issue for a slot-set | KV migration (5b) | control surface (§1.4) |
| 5 | Host I/O rate | feeder / drain claim | PCIe entry / exit | block status |

**Fault model — 5a is fail-stop.** No mid-pipeline fault recovery in 5a: any fault (hung tile,
never-completing worker, partial bulk-send whose sender dies) → **abort the run**. Recovery policy is
deferred because it needs steady-state timings to separate a long stall from a hang. **Two hooks
reserved now** so recovery is additive, not a redesign: (a) each daemon exposes a **liveness signal**
(progress counter / last-advance epoch); (b) daemons honor a **global abort** (existing
`stop_flag`/`drain_sig`). The future **HealthMonitor** is a **coordination-plane daemon** (service-level;
reads liveness, sets abort, later drives recovery actions over the transport service) — **not built in
5a**.

---

## 2. Extension contracts: Pipeline · SOP · WorkerOP · RequestOP · GrantOP

Five ops, two planes, **one shape**: thin wrappers own lifecycle; a device-resident registry owns the
per-op leaves.

```
DATA plane :  Pipeline ─▶ JobIssuer + PersistentCore ─registry─▶ {SOP, WorkerOP}
CTRL plane :  Enabled Trigger ─▶ Trigger daemon + Request daemon + Provider daemon + Grant daemon ─registry─▶ {RequestOP, GrantOP}
```

- **Pipeline** — host-loaded **flat end-to-end program** over registered SOPs (graph/replay is a
  load-time fold of repeated layers, §1.2). Answers: which step (node_kind) next (`pc → next_pc`); legal
  transitions; how data advances. Does NOT answer: how jobs issue, how kernels run, how coordination
  happens.
- **SOP** — stage issuing policy (keyed by `BlockClass`): JobQueue/Waitlist membership, dependency
  labels, scoreboard expectations, WorkerOP id per job, stage-local fanout.
- **WorkerOP** — computation execution contract (keyed by op id): worker fn, payload ABI, tile/block
  interpretation, compute-side I/O, completion semantics. Pure body + descriptor.
- **RequestOP** — requester-side policy hooks: when help is needed (via the trigger), what
  `RequestRecord` to publish, how to interpret observed grants, when to retract, and what state-aware
  advancement conditions hold. It does **not** own the `CR_*` state machine.
- **GrantOP** — provider-side policy hooks: which `RequestRecord`s are eligible, whether the provider can
  satisfy, what to claim, what `TransportAction`s or direct-write intents to propose, how to
  drain/revoke/finalize, and what state-aware advancement conditions hold. It does **not** own the `CG_*`
  state machine or transport (§4).

---

## 3. Coordination state machines

Trackers are **runtime executors**. They own the durable state machines and advance each active record
through legal actions selected by urgency/segment policy. "Legal" means the runtime-owned state machine
has enabled the next action for the current record state, owner, generation, readiness bit, lifecycle class,
and segment policy. RequestOP/GrantOP hooks are state-aware policy leaves that tell the runtime whether a
step is enabled, which payload/action to propose, and whether retraction/drain should start.

Trigger daemon:
```
scan enabled coordination entries by urgency layer
evaluate CoordTrigger condition
if needed, post RequestRecord / coord_req_id through RequestOP.build_request
repeat
```

Request daemon:
```
scan active local RequestRecords / consume request-ready refs
advance runtime-owned CR_* state by legal step(s) allowed by segment policy
permit grants / observe fulfillment or cancellation
apply RequestOP retraction contract where applicable
clean requester-owned records
repeat
```

Provider daemon:
```
scan open peer RequestRecords across devices
evaluate GrantOP eligibility / can-take hook
claim/take if possible
post GrantRecord and arm grant-ready ref
repeat
```

Grant daemon:
```
scan active local GrantRecords / consume grant-ready refs
invoke GrantOP conduct hook for the current CG_* state
advance runtime-owned CG_* state by legal step(s) allowed by segment policy
apply GrantOP retraction/drain contract where applicable
repeat
```

The state transition itself is runtime-defined:
```
(state, record, hook_result, action_completion) -> next_state
```

The hook shape is narrower:
```
(runtime_state, record, observed_context) -> decision / action proposal / retraction signal
```

**Adding a coordination protocol = register one RequestOP + one GrantOP + one CoordProtocol metadata entry
(+ a CoordTrigger for a new condition) — touch no daemon.**

**Asymmetry vs the data plane is deliberate.** A data-plane SOP genuinely *is* its stage's issuing
policy (rich); a buggy SOP only mis-schedules its own stage (local blast radius). A buggy coordination
*state machine* could corrupt cross-device state (global blast radius). So coordination keeps the SM
**runtime-owned** and narrows the OPs to hooks — deadlock/drain/retraction correctness is guaranteed by
the runtime, never delegated to a user op.

---

## 4. CoordTransportService — managed-transport executor

A coordination-owned executor for transports needing a **managed channel** (a host runtime call or a
device-side queue). The fork is **driver, not link type**: can the runtime select a direct peer write that
the worker/wrapper performs inline, or does it need a managed runtime call?

| Transport | Driver | Executor | Service? |
|---|---|---|---|
| Intra-node P2P **direct access** | raw device store | data plane: compute **worker**; control plane: **Grant daemon** (`CG_*` lifecycle execution) — both call the substrate `PeerWrite` (§1.1) | **No** — direct |
| Intra-node P2P **host-init** (`cudaMemcpyAsync`) | host runtime call | CoordTransportService | **Yes** |
| Inter-node **RDMA** (host- or device-triggered) | managed queue | CoordTransportService | **Yes** |
| **Host-staged** copy | host thread | CoordTransportService | **Yes** |

The fork is **driver, not link type**: a raw device store the caller does inline, vs a managed runtime
call/queue. The store **primitive** is single (substrate `PeerWrite`); only the **caller** differs —
data-plane dispatch uses the compute worker, control-plane migration uses the Grant daemon (which runs the
`CG_*` lifecycle, including transport execution). Neither re-implements the fence/peer-map.

```
GrantOP either proposes:
  (a) DirectWriteIntent(...)           // runtime validates → Grant daemon (CG_* exec) calls substrate PeerWrite (direct P2P)
  (b) TransportAction(...)             // host-init P2P | RDMA | host-staged
       → CoordTransportService selects transport (by peer reachability) + executes + publishes completion
```
The service owns: device-visible HBM/mailbox queues; host worker thread(s); `TransportAction`
descriptors; completion publication; failure/retraction interaction; transport selection. Direct-access
P2P never enters it. GrantOP owns neither managed transport nor the direct store; it proposes the legal
movement intent for the current grant state.

**Plane-isolated host transport (data-plane sibling, reserved).** The host-action mechanism above
(device→host queue + host worker thread + async DMA + status flip) is a substrate primitive **instanced per
plane**. Coordination owns the `CoordTransportService` instance (negotiated moves). **Job Handling owns a
separate, isolated instance** for *scheduled* host-initiated migrations (KV prefill→decode handoff,
offload/reload — `DESIGN_step3` §D3.7, selected by a node's `JobHandlerMode::HOST`), so scheduled and
negotiated transports never share a FIFO. Same mechanism, two instances + two host threads, both under
throttle #5 (§1.5). The data-plane instance is **decoupled**: it flips `B_READY`/`B_CLEANED` on the moved
blocks (the consumer waits on block status, no coupled handshake). **Reserved in 5a, wired in 5b.**

**KV-migration realization** (compute-aware coordination, absorbed here — not a special case):
```
GrantOP emits: [ FENCE_COMPUTE(slot_set),   // quiesce: pause JobIssuer for the slot-set
                 MIGRATE(kv, src, dst),
                 RESUME(slot_set) ]
executor runs them in order
```
Requires the Wheel-1 observation **and** control surfaces (§1.4) — `FENCE_COMPUTE` is the control action the
executor enforces against Wheel 1. KV-awareness lives in this realization's action vocabulary, **not**
in the service layer. (5b.)

---

## 5. SDK model — not a fourth wheel

Each wheel exposes its own surface; one shared subsection carries the registry plumbing.
```
Job Handling SDK:   REGISTER_SOP
Runtime API helper: tapid/pipeline.cuh builder -> SetProgram payload (runtime data, no registration)
Computation SDK:    REGISTER_WORKER_OP ; worker payload ABI helpers
Coordination SDK:   REGISTER_COORD_TRIGGER ; REGISTER_REQUEST_OP ; REGISTER_GRANT_OP ; REGISTER_COORD_PROTOCOL
Config SDK surface: compile-time capacity/namespace constants (include/config.cuh) — separate from runtime UpdateConfig

Shared registry plumbing (one mechanism):
   hook macros (SOP/WorkerOP/Request/Grant/Trigger) → __device__ fn-ptr symbol + host registrar
   protocol/config metadata (REGISTER_COORD_PROTOCOL, config caps) → descriptor registrar (no fn-ptr)
   host discovery → cudaMemcpyFromSymbol → InitRegistries() device upload (once, pre-launch)
```
No central file lists the ops. Adding an op = author a `.cu` against published `tapid/*.cuh` headers +
one `REGISTER_*` line + recompile; **no core file is edited** (CI rejects a TU that includes a core
header). Recompile is the floor — a `__device__` fn must link into the megakernel; no runtime `.so`.

---

## 6. Realizations — first clients on the substrate

Not wheels — first clients that **cross** wheels and prove the substrate.

- **Channel — device↔device comms.** Producer fills + flips status; consumer CAS-claims. Device↔device
  uses **worker-direct-write** (a worker writes its output tile straight to a peer-mapped DataBlock; SBW
  flips the **remote** status word). Forces two core primitives: a **system-scope completion fence** + a
  **peer address map**. Non-P2P pairs fall back to host-staged. *Uses Computation + Coordination + Data
  substrate.*
- **Dispatch / Aggregate / Combine.** MoE's routing barrier (destination unknown until top-k) is handled
  by a pre-claimed per-device reception table plus worker-direct writes, not by a second issue round.
  JobIssuer stamps `recv_blocks[]`; routing workers write rows to static offsets in the selected reception
  block and mark the byte-per-row `valid` occupancy sidecar; SBW publishes the used blocks with a clean
  `B_READY` flip. **No per-token remote atomic** → skew-robust. Receiver gather-and-group SOP consumes
  `valid`, calls core `MoveRow`, and regroups into each expert's uniform `max_batch` slab (packs sparse
  dense — the EPLB lever); FFN runs in-place; Combine scatters results via `DestRoute`. Backpressure =
  reception/slab free-list exhaustion. *Uses Job Handling + Computation + Data substrate.*

---

## 7. Step DAG — build / verification order

The module map (§1) is runtime ownership. The step DAG is build order. Each step depends at most on
previous steps and is fully testable when done.

```
  Step 1  Data substrate (unified DataBlock pool) .......... (foundation)  [v1 GPU-verified; ContribCount ABI pending]
     ▼
  Step 2  Pipeline setup route / program .................. Job Handling   (needs 1)
     ▼
  Step 3  SOP registry ..................................... Job Handling   (needs 1,2)
     ▼
  Step 4  WorkerOP ABI ..................................... Computation    (needs 1,3; ExpertFFN first client)
     ▼
  Step 5  RequestOP + GrantOP .............................. Coordination   (needs 4)
     ▼
  Step 6  SDKs + runtime APIs .............................. all wheels     (needs 1,2,3,4,5)
     ▼
  Step-5 PeerWrite/channel revision ........................ (needs 1,4; +5 for managed transport)
     ▼
  5b MoE dispatch / aggregate / combine realization ........ (needs 1,3,+channel)
```

PeerWrite/channel dep nuance: **direct-P2P worker-direct-write needs only `1,4`** (substrate `PeerWrite` + the
peer map — no coordination). The **managed-transport path** (host-staged fallback, host-init P2P, RDMA
via `CoordTransportService`) additionally **needs `5`** (RequestOP/GrantOP + the service). Split channel work
accordingly if direct-P2P lands first.

`CoordTransportService` abstraction lands with Step 5 (Coordination owns it); its first managed-transport
realization lands with the Step-5 PeerWrite/channel revision.

---

## 8. Non-goals / boundaries (anti-drift)

- Pipeline is **not** per-block (one global program over SOP entries).
- Pipeline's default is a **flat end-to-end program** (single incrementing `pc`), **not** a graph. The
  graph/replay form is a **load-time compression** of repeated layers (CUDA-graph-style instantiate-once/
  replay), never the runtime structure — the runtime only ever sees the flat `pc` (§1.2).
- SOP is **not** compute execution.
- WorkerOP is **not** issuing policy.
- RequestRecord is **not** a batch request (`coord_req_id` ≠ `batch_id`).
- GrantOP does **not** own transport (proposes `TransportAction`s or `DirectWriteIntent`s).
- CoordTransportService scope = **managed** transports only; direct-access P2P is caller-inline via
  substrate `PeerWrite` (worker/wrapper for the data plane's `WriteRemote`; the Grant daemon's `CG_*`
  lifecycle for the control plane, after a validated `DirectWriteIntent`).
- Per-token `(seq_id,pos)` **travels** as the `TokenId` sidecar (disaggregation needs identity on the
  device that runs the next attention; §1.1.1) — but daemons still never **interpret** it (opaque passenger).
- Daemons are **identity-agnostic** (physical rows only).
- Coordination is **service-level**: **compute-body-agnostic** but **resource-type-aware** (expert
  weights / KV blocks / slots); EPLB + KV migration are realizations, not exceptions.
- SDK is **not** a fourth runtime subsystem.
- Step files are **not** architectural modules.
- Model **weights** are **not** in the role-flipped DataBlock pool (substrate persistent region, §1.1).
- The expert-location map is **not** lock-free-read-uncontrolled — reads are **version-checked** against
  W3 migration writes (§1.1).
- The `PeerWrite` primitive is **not** re-implemented per caller (one substrate fn; §1.1, §4).
- The W3→W1 coupling is **not** purely read-only — a reserved **issue-fence control** surface exists (§1.4).
- 5a does **not** recover from faults — **fail-stop**; HealthMonitor is deferred (§1.5).

---

## 9. Open design points

1. Exact `RequestRecord` / `GrantRecord` state enum (beyond the existing `CR_*` / `CG_*`).
2. `TransportAction` descriptor vocabulary (`MIGRATE_EXPERT`, `FENCE_COMPUTE`, `RESUME`, …).
3. Coord executor layout: one warp per `CoordType`, or configurable lanes? (Caps max concurrent
   coordinations — acceptable if stated.) **Daemon count is decided (Step 5): four roles**, inherited from the
   phase-2 realization and made registry-driven — a Trigger daemon for enabled-coordination scans and request
   posting, a Request daemon for `CR_*` lifecycle, a Provider daemon for peer-request seek + grant posting,
   and a Grant daemon for `CG_*` lifecycle. The split is **origination vs tracking on each side** (a symmetric
   2×2): origination scans a not-yet-owned table (enabled-coordination table / peer request lists), tracking
   marches already-owned records. Safe because trackers are cooperative (bounded legal segment, never block),
   and an origination scan cannot gate the matching tracker. Motivation is access-pattern separation (and
   per-loop SIMT layout); it does not change the §1.4 role ownership. Still open: lanes-per-`CoordType` for
   concurrency within each loop.
4. RequestOP/GrantOP pairing: allow one-sided registrations (ask-only / grant-only roles)?
5. First `CoordTransportService` realization: serial host thread vs host worker pool.
6. Window/round id for backpressure scoping, or is free-list exhaustion sufficient?
   *Lean: free-list is enough; skip a window id.*
7. `seq_id` width / source — client-assigned 64-bit vs TAPID-internal monotonic at ingest?
   *Lean: client-assigned, monotonic fallback at ingest.*
8. Expert-location map **versioning mechanism** — epoch counter vs seqlock vs double-buffer for the
   W3-write / W1-W2-read consistency contract (§1.1). (Detail; the *contract* is decided, the mechanism is not.)
9. **Weight region** layout + how migration rewrites it in place vs into a shadow slot (§1.1).
10. `PeerWrite` signature + where the system-scope fence sits relative to the remote status flip
    (§1.1; pinned down in the Step-5 PeerWrite/channel revision).
11. HealthMonitor (5b): liveness-signal granularity (per-daemon vs per-job) + timeout policy (§1.5).

---

## 10. Doc map

- This overview — module map + extension contracts + step DAG (source of truth for the three-wheel model).
- `DESIGN_step<N>_*.md` — scope, struct/file diffs, contract, test gate, open questions (per step).
- `PROGRESS_step<N>_*.md` — task checklist + status (per step).
- [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) — MoE compute design; input to Step 4.
- [../GOVERNANCE.md](../GOVERNANCE.md) / [../PROGRESS.md](../PROGRESS.md) — phase-level.

> **Per-step files partially reconciled (updated 2026-06-29).** Steps 1–5 are reconciled on the substrate,
> identity (TokenId **travels**), terminology, D1.15 Recombine, WorkerOP output ownership, and
> `RequestOP`/`GrantOP` control-plane split. Old channel/dispatch realization names are superseded by the
> Step-5 PeerWrite/channel revision and the 5b MoE dispatch/combine realization docs.
