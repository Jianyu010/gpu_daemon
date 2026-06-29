# Phase 5a · Step 5 — RequestOP + GrantOP (control-plane registries)

**Depends on:** Step 4 (the paired-registry pattern + two-contract split — same shape, applied to the
control plane). **Status:** not started.
**Implementation notes:** [IMPLEMENT_step5_coordop.md](IMPLEMENT_step5_coordop.md).
**Progress:** [PROGRESS_step5_coordop.md](PROGRESS_step5_coordop.md).
**Sibling of:** the data-plane registry family `{Pipeline (2), SOP (3), WorkerOP (4)}`. These are the
**fourth and fifth** extension contracts, on the **coordination** plane. The drop-in registration
*mechanism* (macros + device-upload + SDK headers) is **Step 6**; this step defines the Tier-1 runtime
tables and state-machine contract behind that future SDK boundary.

**OVERVIEW.md is the architectural source of truth** (§1.4, §2, §3, §4). This step is the design *under*
that freeze.

## 0. Two axes: lifecycle and urgency

Coordination is a **substrate**: it must support more than the MoE expert-sharing demo that produced the
first request/grant state machine. A developer-provided `RequestOP`/`GrantOP` pair therefore declares two
orthogonal runtime dimensions through `CoordProtocol`:

| Dimension | Developer declares | Runtime uses it to decide |
|---|---|---|
| **Lifecycle** | `Persistent` vs `OneShot` | what `ACTIVE` means, whether teardown states are legal, and who reclaims request/grant slots |
| **Urgency / emergency level** | `High` vs `Low`, per segment | whether progress bursts toward a milestone or yields after bounded ready-step progress |

These dimensions answer different questions. Lifecycle defines the **shape** of the protocol: does it
establish a retained relationship, or does it perform a bounded command and disappear? Urgency defines the
**scheduling pressure**: should the runtime stick with this coordination briefly because delay directly
hurts the running workload, or should it interleave it with other background work?

They compose. `ExpertShare` is persistent, but only its establishment path is high urgency; its steady and
retraction path can be low urgency. A future KV migration may be one-shot and high urgency when it gates
decode issue, or one-shot and low urgency when it is background relocation.

Conceptually:

```
LIFECYCLE AXIS

Persistent lease                         One-shot command
request -> transfer -> ACTIVE            request -> transfer -> ACTIVE
                    |                                        |
                    v                                        v
              serve until retract                       publish + reclaim


URGENCY AXIS

High emergency                           Low emergency
selected record gets bounded             selected record gets one/few ready
burst toward a declared milestone         steps, then yields by budget

stop when: milestone reached,             stop when: ready-step budget used,
external input unready, timeout,          unready input, or ordinary turn end
or fault exit
```

The reason for making both axes explicit is to keep scheduling policy inside the coordination substrate,
not hidden inside user op code. `RequestOP` and `GrantOP` provide type-specific leaves; the substrate owns
state-machine legality, lifecycle interpretation, urgency handling, and fairness.

## 1. Lifecycle: persistent vs one-shot

Persistent and one-shot protocols share the same request/grant spine. They diverge at the meaning of
`ACTIVE`.

```
PERSISTENT   (e.g. ExpertShare — MoE expert migration; provider keeps serving the migrated expert)

  requester   CR_PENDING -> CR_CLAIMED -> CR_GRANTED -> CR_FULFILLED --park--> CR_STALED -> CR_CANCELED
  provider    CG_PENDING ---------------> CG_GRANTED -> CG_ACTIVE   --park--> CG_REVOKED -> clean
              <---------------- transfer / publish ----------------> <serve>  <--- teardown --->

  ACTIVE = retained serving relationship. Exit requires an external retraction event.


ONE-SHOT     (e.g. KVMigrate — KV-block migration; data lands once)

  requester   CR_PENDING -> CR_CLAIMED -> CR_GRANTED -> CR_FULFILLED --reclaim--> CR_EMPTY
  provider    CG_PENDING ---------------> CG_GRANTED -> CG_ACTIVE   --reclaim--> CG_EMPTY
              <---------------- transfer / publish ----------------> <--- no parked serve phase --->

  ACTIVE = completion point. Once the effect is published, records can be reclaimed.
```

The persistent character lives in the second phase: *serve + teardown*. Strip that phase and the same
machine becomes one-shot. This is why one-shot is **not a second design**; it is a prefix of the persistent
shape with a different ACTIVE-exit contract.

```cpp
enum class CoordLifecycle : uint8_t { Persistent, OneShot };
```

The runtime reads `CoordLifecycle` to choose the ACTIVE-exit contract:

| Runtime question | `Persistent` | `OneShot` |
|---|---|---|
| What does `ACTIVE` mean? | provider is serving an ongoing lease | effect has been published |
| Is `should_retract` used? | yes, unless explicitly non-retractable | no on the happy path |
| Is `retract_drain` used? | yes for teardown | no on the happy path |
| Who cleans records? | provider finishes drain, requester observes cancel | provider cleans local grant after publish; requester cleans local request after observing completion |
| Happy-path teardown states | `CR_STALED`, `CG_REVOKED`, `CR_CANCELED` | skipped |

**Publish-before-reclaim.** For one-shot protocols, `finalize` must publish the landed effect before either
side reclaims records. Examples: a KV-page location bit, a block-ready status, or another resource map
entry. Provider-side cleanup must use fields cached in the grant record; it must not depend on
requester-side fields that may disappear after the requester observes completion.

**Hook validation.** Persistent protocols must provide the retained-service hooks (`should_retract`,
`retract_drain`) unless the protocol explicitly declares that no legal retraction exists. One-shot
protocols leave those hooks null or ignored on the happy path. `finalize` and `propose_transport` remain
part of the shared spine unless a protocol explicitly declares a no-op transport.

## 2. Urgency: high vs low emergency

Urgency is the second axis. It does not change which state transitions are legal; it changes how
aggressively the substrate runs a selected record through legal transitions.

The design distinction is:

```
State transition  = legality boundary
Iteration segment = scheduling boundary
Ready target      = discovery boundary
```

A raw `CR_*` or `CG_*` transition is often too small to be a good scheduling unit. In `ExpertShare`, after
the provider sees `CR_PENDING`, claims it, allocates local receive space, publishes the grant, and starts
or polls transport, several consecutive legal actions may still be provider-owned. Yielding merely because
one status changed would add artificial latency. The natural unit is a **protocol-defined iteration
segment**.

```cpp
enum class CoordUrgency : uint8_t { Low, High };
enum class CoordRunMode : uint8_t { OneReadyStep, BurstToMilestone };
enum class CoordMilestone : uint8_t { None, HelpInPlace, EffectPublished, ReclaimDone };

struct CoordSegmentPolicy {
    CoordUrgency urgency;
    CoordRunMode run_mode;
    CoordMilestone stop_at;
    uint32_t max_steps;
    uint64_t timeout_ns;
};

struct CoordProtocol {
    CoordLifecycle lifecycle;
    CoordSegmentPolicy establish;
    CoordSegmentPolicy steady_or_retract;
};
```

**High emergency.** High urgency means bounded `BurstToMilestone`: once a high-urgency record is selected,
the daemon should keep progressing same-owner legal actions until one of these boundaries appears:

- the declared milestone is reached;
- the next input is owned by a peer or transport and is not ready;
- the segment exceeds its step or time budget;
- the record enters a fault-suspect or invalid state.

This is allowed to be briefly blocking in the practical sense: for example, the provider can poll a
DMA-completion signal for a bounded emergency window when that transfer is expected to finish quickly. It
is **not** indefinite blocking. A missed deadline exits the segment and allows other urgent work to run.

**Legal action.** "Legal" is not a fixed synonym for "one enum transition." It means the runtime-owned
state machine says the next action is enabled for the current record state, owner, generation, readiness
bit, lifecycle class, and segment policy. Urgency then decides how many legal same-owner actions the daemon
may take after selecting the record: `High` may run a bounded `BurstToMilestone`; `Low` normally takes
`OneReadyStep` or a small fixed budget.

**Low emergency.** Low urgency means budgeted `OneReadyStep`: the daemon advances one ready legal action
or a small fixed budget of actions and yields. This is appropriate for background migration, health
maintenance, steady ACTIVE monitoring, and ordinary retraction/drain work unless a protocol declares a
stronger reason.

**Fairness consequence.** High urgency may preempt low urgency, but only within a segment budget. Multiple
high-urgency records compete at segment boundaries, not inside an indefinite wait. Low-urgency records are
not promised immediate service, but the audit/ready mechanism must prevent starvation.

**Fault consequence.** Timeouts are part of the segment contract. They are not full recovery policy. A
timeout exits the urgent burst as waiting/fault-suspect; later health or abort machinery decides whether
to retry, retract, abort the run, or escalate.

## 3. Targeted readiness substrate

The substrate should not depend on full-list scans for normal progress. Scans are still useful for audit
and repair, but latency-critical progress should be driven by explicit readiness.

State changes produce targeted readiness:

```
write record fields -> release fence / release status store -> set ready target for next owner/action
```

Consumers take a ready target, validate the record is still in the expected state and generation, then run
the proper segment policy. Stale readiness is harmless: if status or generation no longer matches, the
consumer drops it.

**Ownership contract — baton passing.** Readiness is not a shared scoreboard; it is a **baton**. The owner
that completes a transition arms **exactly one** successor ready-bit (the next owner's); the consumer
**disarms itself** when it acts. The round-robin then falls out for free: consuming a record clears its own
bit, so the record leaves the actionable set on the same pass — a daemon cannot double-advance a record,
and no "visited-this-pass" bookkeeping is needed. Creation arms the first bit; retraction arms a retract
bit; both are the same primitive. This is also why a cross-daemon "stale view" is a non-issue: a record the
counterparty has not yet handed off simply has no armed bit for you -> not actionable -> skipped.

Three commitments make the baton safe under cooperating daemons and a reused slot ring:

1. **Retraction is a separate baton channel.** Forward progress and retraction can be live on the same
   record at once (a requester asserts `CR_STALED` while the provider is mid-transport). Keep the retract
   signal (`cr_retract` / `cg_revoke`) distinct from the forward bits so neither overwrites the other; the
   consumer's state machine prioritizes (retract short-circuits forward). The priority is SM policy, not a
   readiness defect.
2. **Ready-bits are generation-qualified.** Records live in a reused slot ring, so a stale baton from a
   prior occupant must not mark a refilled slot actionable. Each slot carries an epoch; the consumer
   validates state **and generation** before acting and drops a mismatch. The generation check is
   load-bearing, not optional — it is what makes "stale readiness is harmless" true under slot reuse.
3. **Arm exactly one successor.** Every non-terminal transition completion arms exactly one successor
   baton; every terminal transition arms none (reclaim). Hold this and no record is ever stranded — exactly
   one side holds the baton, or it is terminal. A dropped baton (bug/fault) leaves a wedged record in *no*
   actionable set; the **bounded audit scan** is precisely the backstop that re-derives its ready target.

Ordering: arm-successor is a **release** after the record's field/state write; consume is an **acquire**
before reading state. With release/acquire plus the generation check, a bit observed without its state
write cannot mis-fire.

One conceptual shape is a set of ready bitmaps:

```cpp
struct CoordReadyBits {
    uint64_t cr_pending;          // provider should try claim
    uint64_t cr_claimed;          // requester should permit / validate back-pointers
    uint64_t cr_fulfilled;        // requester should finalize/clean/retract decision
    uint64_t cr_retract;          // requester has asked provider to revoke
    uint64_t cg_pending;          // requester can permit grant
    uint64_t cg_granted;          // provider can start or poll transport
    uint64_t cg_transport_done;   // provider can finalize/publish effect
    uint64_t cg_revoke;           // provider can drain/reclaim
};
```

The exact storage can be bitmap, ring, or another ready-index structure; the architectural requirement is
the same: normal daemon turns consume targeted ready records instead of discovering all progress through
whole-list scans.

```
Trigger daemon:
  scan enabled coordination entries by urgency layer
  evaluate enabled conditions
  post ordinary CoordRequest records when conditions fire

Request daemon:
  consume high-urgency ready request records by segment policy
  consume low-urgency ready request records by budget
  permit grants, observe completion, request retraction, clean local request records
  audit a bounded request-list slice if budget remains

Provider daemon:
  consume pending peer-request readiness and claim legal requests
  post grants and arm grant readiness

Grant daemon:
  consume high-urgency ready grant records by segment policy
  consume low-urgency ready grant records by budget
  conduct transport, publish effects, drain/reclaim local grant records
  audit bounded local-grant slices if budget remains
```

These are the **four coordination roles**, one daemon each — a symmetric 2×2 of `{requester-side,
provider-side} × {originate, track}`:

| | originate | track |
|---|---|---|
| **requester-side** | **Trigger daemon** — evaluate enabled conditions, post `CoordRequest` | **Request daemon** — drive `CR_*`: permit, observe completion, request retraction, clean local request records |
| **provider-side** | **Provider daemon** — seek/claim legal peer requests, post `CoordGrant` | **Grant daemon** — drive `CG_*`: conduct transport, publish effects, drain/reclaim local grant records |

The split is by **access pattern**, applied uniformly. Origination is supply-driven and scans a table the
device does not yet own records in — the Trigger daemon walks the enabled-coordination table; the Provider
daemon walks *peer* request lists across devices (a warp-parallel remote scan + claim). Tracking is
lifecycle-driven over records this device already owns — the Request and Grant daemons march `CR_*` / `CG_*`
through legal actions according to the selected segment policy. Keeping origination separate from tracking
on each side means a supply scan can never starve lifecycle progress (and vice versa), and lets each daemon
shape its threads for its own work: the Provider daemon's cross-device parallel scan is a different SIMT
layout than the Grant daemon's per-record state marching. Four roles, four loops.

The scan path becomes a correctness backstop: rebuild missed ready targets, detect wedged records, and
support debugging. It is not the primary progress mechanism for hot coordination.

## 4. Conceptual example: ExpertShare

`ExpertShare` is persistent: it establishes a temporary serving lease. Its two natural segments have
different urgency:

| Segment | Path | Policy | Boundary |
|---|---|---|---|
| **establish-help** | hotspot request -> provider claim -> grant permit -> transfer -> router-map publish | `High` / `BurstToMilestone` | stop at `HelpInPlace` (`CR_FULFILLED` + `CG_ACTIVE`) or fault/budget exit |
| **steady-or-retract** | active serving -> revoke -> drain pending jobs -> requester canceled/clean | `Low` / `OneReadyStep` by default | bounded eventual progress |

The establish segment is high urgency because delay directly harms traffic balance. Once a device commits
to the provider-side help path, the coordination substrate should not claim the request, publish only half
the grant path, and then wander into unrelated low-priority work while the next same-owner legal actions
are ready. Provider-side progress may hand off between the Provider daemon (seek/claim/post grant) and the
Grant daemon (`CG_*` transport/publish), but each daemon follows the same segment policy when it owns a
ready step. The burst stops when help is in place, the next owner/input is unready, or the segment hits its
budget/fault boundary.

The steady/retract segment is different. Once help is active, occasional monitoring and eventual retraction
matter, but they usually do not need a one-go burst. Retraction can run as low urgency unless a future
policy declares high-urgency teardown.

This example also shows why lifecycle and urgency must be separate. `ExpertShare` is persistent for the
whole protocol, but its urgency changes across segments. A one-shot protocol can make the opposite choice:
low-urgency setup for background relocation, or high-urgency setup when a stalled decode step depends on
the move.

## 5. Runtime-controlled triggering

Registration installs *mechanism*; triggering is *policy*, and policy must be mutable on a **live**
instance. A user must be able to decide **what to coordinate, and when** — arm a protocol, retune its
firing threshold, or inject a one-off request — **without recompiling or restarting**. This is the
control-plane mirror of the data plane's Pipeline: the `SOP`/`WorkerOP` registries are compiled, but the
**Pipeline program** that sequences them is host-loaded data the host can swap at runtime (the existing
`SetPipeline` host command). Coordination takes the same split:

| | Compiled / registered (fixed at load) | Runtime-mutable policy (host-writable, live) |
|---|---|---|
| Data plane | `SOP`, `WorkerOP` leaves | the **Pipeline program** (`pc` sequence; `SetPipeline`) |
| Control plane | `CoordTrigger.condition`, `RequestOP`/`GrantOP`, `CoordProtocol` | the **trigger control**: which conditions are *armed*, their *parameters*, and *injected* one-off requests |

Three runtime control axes over the already-registered triggers:
- **Arm / disarm** — enable or silence a registered `ConditionType` live (e.g. pause `ExpertShare`
  migration during a sensitive phase). This is the primary user-facing TAPID coordination command surface:
  a user enables the coordinations they want this instance to run; a disarmed condition is not evaluated,
  but its leaves stay registered.
- **Retune** — change the parameters a `condition` reads (hotspot threshold, cooldown, retract-idle
  iterations) without touching the compiled condition body. `RuntimeConfig` already carries
  `hotspot_sb_threshold` and is already live-tunable via `UpdateConfig`; this names it as the trigger's
  parameter surface.
- **Inject** — post a specific `CoordType` request directly, bypassing the autonomous condition. This is a
  typed operator/debug command shape for force-migrate, scripted tests, or a future external scheduler; it
  generalizes the existing test-only `test_coord_inject` flag, but it is not the normal user model for
  running TAPID coordinations.

The substrate holds a small **device-resident, host-writable trigger-control block** (enabled coordination
entries + the `RuntimeConfig` / per-entry parameter surface + optional debug injection). The Trigger daemon
reads it **every pass**: scan enabled entries by urgency layer, evaluate each enabled condition against its
current parameters, and post an ordinary request only when the condition fires. The host writes it through
the **existing host-command channel** — the same release/acquire `ready`-state discipline
`SetPipeline`/`UpdateConfig` already use — so it is single-writer (host) / single-reader (Trigger daemon),
no new synchronization primitive. Stale or superseded control is harmless: enable/disable/update takes
effect on the next evaluation; debug injection, if present, is consumed once and acknowledged.

**Boundary — triggering only.** The host steers *which* legal coordinations happen, never *how* they
advance. It cannot inject an illegal transition or a `CoordType` that was never registered; it can only
arm/retune/inject within the compiled vocabulary. The registered leaves, the `CR_*`/`CG_*` state machines,
and the urgency/lifecycle contracts stay runtime-owned (OVERVIEW §3).

## 6. Decisions log

This log records design questions that are now closed for Step 5. "Closed" means the architecture has a
chosen answer; it does **not** mean the current code has already implemented that answer.

- **D5.1 — `req_finalize` needed?**
  **Question.** Does requester-side completion need a type-specific callback, or can `CR_FULFILLED`
  handling stay generic?
  **Decision.** Closed: keep `RequestOP.req_finalize` as a nullable optional hook. `ExpertShare` and
  `TestEcho` leave it null.
  **Reasoning / implication.** Current Step-5 types do not need requester-local completion side effects:
  provider-side `GrantOP.finalize` publishes the type-specific effect, while the request tracker can handle
  `CR_FULFILLED` cleanup through the shared `CR_*` lifecycle. Keeping a nullable hook answers the
  extensibility concern without forcing every protocol to provide dead code. It also makes missing
  `req_finalize` non-fatal for protocols whose completion is fully represented by shared state.
- **D5.2 — trigger/protocol split.**
  **Question.** Should "when to ask" live inside the coordination protocol, or should triggers be a separate
  table from `RequestOP` / `GrantOP`?
  **Decision.** Closed by the freeze: `CoordTrigger` remains a separate table
  (`ConditionType -> CoordType`) as committed by OVERVIEW §1.4.
  **Reasoning / implication.** Triggers answer *when to ask*; `RequestOP` / `GrantOP` answer *how that
  protocol advances once requested*. This directly handles the non-1:1 caveat: multiple conditions may
  raise the same protocol, and one protocol can be enabled or disabled without changing its leaves. It keeps
  runtime trigger policy mutable while keeping the compiled protocol mechanism stable.
- **D5.3 — table home.**
  **Question.** Should coordination registries live as `__device__` globals or be reached through `d_config`?
  **Decision.** Closed: use device-resident registry globals (`g_request_ops`, `g_grant_ops`,
  `g_coord_proto`, `g_coord_triggers`) populated at init.
  **Reasoning / implication.** Registry tables are compiled/load-time mechanism, closer to the WorkerOP
  table shape than to mutable runtime config. Keeping them as device globals avoids turning `d_config` into
  an owner of registry storage; `d_config` stays for runtime state and pointers. This determines how Step 6
  upload/registration will wire the tables and avoids per-protocol edits to daemon config structures.
- **D5.4 — `HostCommandDecoder`.**
  **Question.** Should Step 5 also convert `HostCommandDecoder` into a registered `HostCommandOp` table?
  **Decision.** Closed: defer the `HostCommandOp` table. Step 5 may add command arms, but does not turn the
  decoder into a registry.
  **Reasoning / implication.** The decoder has the same switch-to-table smell, but it is host-control-plane
  plumbing, not part of the coordination protocol registry. Pulling it into Step 5 would add churn without
  proving the `RequestOP` / `GrantOP` substrate. This decision narrows Step 5's behavior change to
  coordination semantics and keeps host-command extensibility as a later cleanup.
- **D5.5 — daemon topology.**
  **Question.** Step 5 turns the fixed per-`CoordType` `switch` structure into a registry-driven skeleton.
  Which physical coordination loops carry that skeleton, and how do their boundaries keep supply scans from
  starving lifecycle progress?
  **Decision.** Closed: keep the **four** coordination daemons the phase-2 realization already runs
  (`CoordRequester`, `CoordRequestTracker`, `CoordProvider`, `CoordGrantTracker`), now expressed as the
  registry-driven **Trigger**, **Request**, **Provider**, and **Grant** daemons. The abstraction registry-izes
  the leaves behind each loop; it does **not** change the topology. The four are a symmetric 2×2 of
  `{requester-side, provider-side} × {originate, track}` (§3):
  - **Trigger** (← `CoordRequester`): evaluate enabled conditions, post `CoordRequest`.
  - **Request** (← `CoordRequestTracker`): own `CR_*` lifecycle.
  - **Provider** (← `CoordProvider`): seek/claim peer requests, post `CoordGrant`.
  - **Grant** (← `CoordGrantTracker`): own `CG_*` lifecycle.
  **Reasoning / implication.** The boundary that matters is **origination vs tracking**, drawn the same way on
  both sides. Origination is supply-driven and scans a table the device does not yet own records in — the
  Trigger daemon walks the enabled-coordination table; the Provider daemon walks *peer* request lists across
  devices (warp-parallel remote scan + claim). Tracking is lifecycle-driven over already-owned records — the
  Request and Grant daemons march `CR_*` / `CG_*`. Keeping origination separate from tracking on each side is
  what makes the invariant hold uniformly: an enablement scan cannot starve `CR_*` tracking, and a peer-request
  seek cannot starve `CG_*` tracking. It also lets each daemon shape its threads for its own access pattern
  (cross-device parallel scan vs per-record state marching). Blocking waits still must become
  readiness-signaled, bounded segment waits, or fault exits so that — within each loop — a draining grant does
  not stall, and tracking is never gated behind a supply scan. The abstraction inherits these four boundaries
  from the current realization rather than inventing a new topology.
- **D5.6 — `propose_transport` shape.**
  **Question.** Should a `GrantOP` execute or choose transport inside `finalize`, or should it only propose a
  movement intent?
  **Decision.** Closed: keep a separate `GrantOP.propose_transport` hook that emits a `TransportIntent`
  union (`DirectWriteIntent | TransportAction`).
  **Reasoning / implication.** This decision keeps `GrantOP` a state-aware proposer while TAPID runtime owns
  transport execution. Direct writes are validated and executed by the runtime/provider path; managed
  transports go through `CoordTransportService` (OVERVIEW §4). This directly prevents user protocol code
  from owning P2P fences, host/RDMA queues, completion publication, or transport failure interaction.
- **D5.7 — lifecycle class.**
  **Question.** Is every coordination a retained serving lease, or does the substrate need one-shot commands
  too?
  **Decision.** Closed: adopt `CoordLifecycle{Persistent, OneShot}` as per-`CoordType` metadata consumed by
  the runtime.
  **Reasoning / implication.** `ExpertShare` and `TestEcho` are persistent in 5a: `ACTIVE` means a retained
  relationship that exits through retraction/drain. Future KV migration is one-shot: `ACTIVE` means the
  effect is published and records can reclaim. This decision determines the `ACTIVE` exit behavior of TAPID
  coordination records and solves the hidden caveat that a one-shot movement should not park in retained
  `CG_ACTIVE` state forever.
- **D5.8 — urgency / segment scheduling.**
  **Question.** Should scheduling advance one raw state transition at a time, or can a selected record run a
  bounded segment of same-owner work?
  **Decision.** Closed: adopt protocol-defined segment policy. `High` uses bounded `BurstToMilestone`;
  `Low` uses budgeted `OneReadyStep`.
  **Reasoning / implication.** Raw `CR_*` / `CG_*` transitions are often too small to express useful
  scheduling pressure. A provider may legally own several consecutive actions before waiting on a peer or
  transport; yielding after every tiny transition would add avoidable latency. Segment policy determines
  observable runtime behavior: high-urgency records can progress aggressively but only within max-step /
  timeout bounds, so performance-critical work is fast without becoming an infinite blocker.
- **D5.9 — targeted readiness.**
  **Question.** Should normal progress be discovered by full-list scans, or by explicit ready targets?
  **Decision.** Closed: ready targets drive normal progress; whole-list scans are bounded audit/repair only.
  **Reasoning / implication.** Full scans are a poor hot path once multiple coordination types and urgency
  layers exist. Targeted readiness gives daemons actionable record refs and lets urgency/fairness scheduling
  operate on ready work. The scan path remains load-bearing as a correctness backstop: it can recover
  dropped batons, detect wedged records, and support debug visibility without defining normal latency.
- **D5.10 — runtime-controlled triggering (§5).**
  **Question.** Are registered coordination ops automatically active, or does a user/runtime configuration
  choose which compiled coordinations run in this TAPID instance?
  **Decision.** Closed at the architectural level: triggering is runtime-mutable policy over compiled
  registries, analogous to `SetPipeline`. Registered coordination surfaces (`CoordTrigger`, `RequestOP`,
  `GrantOP`, and `CoordProtocol` metadata) are available mechanism; they do **not** run merely because they exist.
  **Reasoning / implication.** This answers the Pipeline analogy directly: SOP/WorkerOP code can be
  registered, but the loaded Pipeline decides what is used. Likewise, RequestOP/GrantOP pairs plus protocol
  metadata can be compiled, but runtime enablement decides which conditions are evaluated. Host writes use the existing
  `HostCommand` channel, and device code reads the enabled-control surface on its scan path. This controls
  triggering only; it does not hand the host ownership of `CR_*` / `CG_*` transitions or protocol leaves.
- **D5.10a — arm granularity.**
  **Question.** Should live enablement target `ConditionType` or `CoordType`?
  **Decision.** Closed: arm/enable by `ConditionType` / enabled coordination entry, with each entry raising
  a `CoordType`.
  **Reasoning / implication.** `CoordTrigger` is the unit that decides whether a condition is evaluated. A
  condition raises a protocol, but protocol identity alone cannot distinguish two conditions that raise the
  same `CoordType`. This preserves trigger-policy independence from protocol mechanics and prevents a later
  multi-trigger protocol from needing duplicate `RequestOP` / `GrantOP` registrations.
- **D5.10b — enabled-coordination control table shape.**
  **Question.** Is host control primarily a one-shot "post this request now" path, or a user-facing
  enablement table that tells the Trigger daemon which registered coordinations to monitor continuously?
  **Decision.** Closed: use a bounded HBM enabled-coordination table as the primary control surface, not
  request injection. Capacity is compile-time bounded (`MAX_ENABLED_COORDS`). Host-facing APIs follow the
  existing Pipeline naming style (`enable_coord`, `disable_coord`, `update_coord_params`; exact API surface
  lands in Step 6). These enablement/retune calls are the main user-facing TAPID coordination commands.
  **Reasoning / implication.** This decision changes the mental model from "host asks once, device executes
  once" to "user enables a coordination capability for this running TAPID instance." Each enabled entry
  identifies a registered `ConditionType` / raised `CoordType`, carries or references runtime parameters,
  and maps to one urgency layer (D5.12). The Trigger daemon evaluates enabled entries and posts
  ordinary `CoordRequest` records only when their conditions fire. One-off typed injection remains only as a
  debug/operator escape hatch and `test_coord_inject` replacement; it must not become the normal API.
- **D5.11 — readiness ownership (baton passing, §3).**
  **Question.** Who owns setting and clearing ready bits, and how do we avoid lost wakeups or stale ready
  refs under slot reuse?
  **Decision.** Closed: adopt baton ownership. The transition owner arms exactly one successor ready-bit
  after writing record state; the consumer disarms itself before acting.
  **Reasoning / implication.** Readiness is a handoff, not a shared scoreboard. Retraction uses a separate
  baton channel so forward progress and revoke signals do not overwrite each other. Ready refs are
  generation-qualified against slot reuse, and bounded audit scans recover dropped batons. This decision
  handles the hidden ABA/lost-wakeup caveat and defines the memory-ordering contract: release after state
  write, acquire before consuming state.
- **D5.12 — urgency-layer count and queue partitioning.**
  **Question.** How many urgency classes should coordination scheduling expose, and should urgency be
  represented by multiple durable request/grant lists or by scheduler indexes?
  **Decision.** Closed: make urgency layers compile-time configurable (`COORD_URGENCY_LEVELS`), with default
  three. Use shared durable `CoordRequest` / `CoordGrant` pools and per-layer enabled/ready indexes; do
  **not** create multiple durable `RequestList`s / `GrantList`s.
  **Reasoning / implication.** The default architecture instance uses three layers:
  `0 = fault/control` (abort, fail-stop, future recovery control, critical revoke signals),
  `1 = efficiency-critical coordination` (hot-expert migration and similar "faster is better, but delay is
  not correctness failure" work), and `2 = background health/monitoring` (heartbeat, KV-size/pressure
  monitors, slow maintenance checks). Keeping durable records shared centralizes lifecycle ownership,
  generation checks, `coord_req_id` identity, and reclaim behavior. The urgency layering lives in scheduler
  indexes: enabled entries are grouped by layer for trigger scans, and ready refs for active request/grant
  records are queued or indexed per layer. The scheduler walks layers in priority/fairness order, consumes
  ready refs from the chosen layer, then applies segment policy (`OneReadyStep`, `BurstToMilestone`,
  budgets, timeout). This makes urgency/fairness generic over the compile-time layer count while preserving
  one canonical lifecycle store.

## 6.1 Open decisions

No open decisions remain in this section after D5.10b and D5.12.

## 7. Two-plane symmetry

Step 5 completes the registry-driven symmetry between data-plane execution and control-plane coordination:

```
DATA plane:
  Pipeline program -> JobIssuer / PersistentCore -> {SOP, WorkerOP}

CTRL plane:
  Enabled CoordTrigger -> Trigger / Request / Provider / Grant daemons -> {RequestOP, GrantOP} + CoordProtocol
```

The symmetry is structural:

| Plane | Runtime owns | Developer registers | Runtime consumes |
|---|---|---|---|
| Data | Pipeline advancement, block claims, scoreboard completion, worker scheduling | `Pipeline`, `SOP`, `WorkerOP` | data-ready blocks and issued jobs |
| Control | request/grant records, legal `CR_*`/`CG_*` transitions, readiness, urgency/fairness, transport execution | `CoordTrigger`, `RequestOP`, `GrantOP`, `CoordProtocol` | condition events and ready coordination records |

The asymmetry is deliberate. Data-plane ops can be relatively local: a bad `WorkerOP` usually corrupts one
stage or one block-set. Coordination changes cross-device resource ownership and routing maps, so the
state machine cannot be delegated to plugins. `RequestOP` and `GrantOP` are state-aware policy leaves;
they do not own next-state choice, cleanup ownership, scheduling loops, or transport execution.

`CoordTransportService` is the control-plane facility the data plane does not have. A `GrantOP` proposes a
legal `DirectWriteIntent` or managed `TransportAction`; the runtime executes it and publishes readiness
back into the request/grant state machine. Direct substrate `PeerWrite` remains a substrate primitive, not
a per-op transport implementation.

The final extension contract for adding a coordination protocol is therefore:

```
CoordTrigger     : when to ask, and which CoordType to raise
RequestOP        : how to build/request-side interpret that protocol
GrantOP          : how a provider checks, claims, proposes movement, finalizes, and drains
CoordProtocol    : lifecycle + urgency segment metadata consumed by the substrate
```

Contract sketch:

```cpp
struct CoordTrigger {
    bool (*condition)(const RequesterCooldownState&, CoordTriggerEvent& out);
    CoordType raises;
};

struct RequestOP {
    void (*build_request)(CoordRequest& out, const CoordTriggerEvent& ev);
    bool (*should_retract)(const CoordRequest&);  // Persistent only; OneShot = null/ignored
    void (*req_finalize)(CoordRequest&);          // optional completion hook
};

struct GrantOP {
    bool     (*can_take)(const CoordRequest& req);
    uint32_t (*claim)(CoordRequest& req);
    void     (*propose_transport)(const CoordGrant&, TransportIntent& out);
    void     (*finalize)(CoordGrant&, CoordRequest&, uint32_t resource_slot);
    bool     (*retract_drain)(CoordGrant&);       // Persistent only; OneShot = null/ignored
};

struct CoordProtocol {
    CoordLifecycle lifecycle;
    CoordSegmentPolicy establish;
    CoordSegmentPolicy steady_or_retract;
};
```

Adding a `CoordType` should mean registering those pieces, not editing daemon loops.
