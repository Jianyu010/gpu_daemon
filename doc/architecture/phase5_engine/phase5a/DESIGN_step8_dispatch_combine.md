# Phase 5a · Step 8 — Dispatch / Aggregate / Combine

**Depends on:** Steps 1 (DataBlock + back-route), 3 (SOP), 7 (Channel). **Status:** not started.

## 1. Scope

The MoE data-reorg layer: turn router output into per-expert dense batches across devices, run the
expert FFN, and scatter results home. **bulk-send/local-regroup dispatch (locked 2026-06-16):** senders **bulk-send** mixed-expert
tokens to **reception blocks** on the owner device; a local **gather-and-group SOP** regroups them into
per-expert dense slabs. (This supersedes the earlier per-expert-bump dispatch "sender per-expert remote `atomicAdd`
bump" — see §1b for why.)

- **Routing produces data, consumed by the dispatch wrapper.** Routing WorkerOp computes
  `expert_ids`/`gate_weights` (trace-fed until the on-device router lands, 5b). The wrapper groups a
  source batch **by destination device** (coarse — `N_DEVICES` buckets, not `N_experts`) and bulk-sends
  each device's chunk.
- **Per-sender bulk send → reception block.** The wrapper claims **one reception DataBlock** on the
  dest device (Step-7 remote CAS-claim, bucketed to the chunk size), bulk-writes its dest-bound rows
  (`WriteRemote`, contiguous) + per-row `{expert_id, gate, back-route}`, flips it `B_READY`.
  **Clean per-block flip, self-completing, no per-token remote atomic** → skew-robust.
- **Receiver gather-and-group SOP.** A time-window/watermark Aggregator reads arriving reception
  blocks and **locally scatters** each row into its per-expert **grouped slab** (uniform `max_batch`),
  packing sparse rows dense → amortizes the 34 MB expert weight load (the EPLB lever). Local atomics,
  local-HBM bandwidth.
- **Combine** scatters each output row home via the per-row **BackRoute** sidecar
  (`batch_id + BlockRef{device,pool,dblock,row,epoch}`) — grouped by dest device, `WriteRemote` bulk
  (symmetric to dispatch).
- **Backpressure** = reception/grouped free-list exhaustion (claim fails → defer). `max_batch` is a
  hard per-batch cap; **overflow spills to the next window** (not dropped, not residual).

### 1b. Why bulk-send/local-regroup dispatch (skew-robustness + allocator simplicity)
per-expert-bump dispatch had every sender `atomicAdd` the **same remote per-expert cursor** → under **heavy-skew**
routing (the milestone's core case) the hottest expert serializes the cross-device atomics — the
bottleneck precisely where EPLB should win. bulk-send/local-regroup dispatch uses **bulk contiguous remote writes** (NVLink-
efficient) + a **local** regroup (local atomics ≫ remote-atomic latency). It is the per-sender-block
CAS-claim path (clean flip), with the **local regroup** fixing that path's only weakness (sparse
experts fragmented across blocks → weak amortization). Resolves D8.1.

### In scope
- **Routing+dispatch fused job**: routing WorkerOp (softmax+top-k, trace-fed) + wrapper bulk
  `WriteRemote` to per-dest-device reception blocks.
- **Gather-and-group SOP**: window/watermark Aggregator + **local per-row scatter** (regroup) into
  per-expert `max_batch` grouped slabs; preserve/copy the BackRoute sidecar for scattered rows; FFN
  **in-place**.
- **Combine WorkerOp**: weighted scatter-add (top_k gates + shared expert + residual) → out rows;
  return cross-device via back-route (bulk by dest device).
- `dispatch_remaining` on the source block → defer `B_STALED` until all rows sent.

### Out of scope
- On-device router/top-k kernel (trace-first per [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D1;
  5b/later). Routing result fed from trace here.
- Dynamic replication / EPLB win measurement (uses this; later milestone — ties to
  `scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).

> **Abstraction note (light — settle at this step).** Step 8 is a **concrete client SOP set** authored
> against the Step-3 SOP contract + Step-7 Channel — **not** new "SOP substrate." Dispatch / gather-and-group
> / ExpertGrouped-FFN / Combine are all registered node-kinds; nothing here belongs in the core daemons.
> **The one residue that is NOT client-local:** the per-home-row **completion counter + accumulator**
> sidecar the home re-gather predicate (`completion == top_k`) needs — Step-1 `BackRoute`
> (`{batch_id, home, expert_id, kv_loc}`) does not carry it (the **D2.12 gap**). That is a **substrate**
> row-parallel sidecar, not an SOP-local structure. **Freeze action:** reserve its field/layout in the
> Step-1 substrate contract at the architecture-freeze (inert now, wired here) — same reserve-early/wire-late
> discipline as `pc`/`credits` — so 3–6 freeze against a known sidecar shape and Step 8 carries zero
> upstream debt.

## 2. Flow

```
Routing (one job): X → RMSNorm → Router GEMM → top-k            [compute body, pure]
   wrapper (per source batch, at output time):
      group rows by dest device d = ExpertRouterMap[expert_id]   (N_DEVICES buckets, coarse)
      for each dest device d:
         blk = remote-claim a reception DataBlock on d (Step-7 CAS, bucketed)   [per-sender block]
         bulk WriteRemote rows[d] (+ per-row {expert_id, gate, back-route}) → blk ; __threadfence_system()
         flip blk.status = B_READY                                              [clean per-block flip]
   (X kept PINNED on the source = the residual source for Combine)

Receiver gather-and-group SOP (BlockClass::Reception → ExpertGrouped):
   window: start timer; for each arriving Reception block (B_READY):
      for each row r: e = blk.expert_id[r]
         slab = grouped_slab[e]  (lazily Claim a max_batch slab on first touch of e)
         pos  = atomicAdd(slab.count, 1)   [LOCAL atomic]
         if pos < max_batch: copy X[r] (+gate, back-route) → slab[pos]   [local move]
         else: spill r to next window
   close on (T_window | max_rows | routing-epoch watermark)
   → issue ExpertFFN SOP (Step 4) IN-PLACE on each slab[0, count)

Combine (per-token home accumulate — Step 2 D2.12, §2c): each expert's output × gate → CONTRIBUTE to
        BackRoute.home accumulator + mark completion (one of top_k); shared + residual contribute too;
        a home row is ready only when completion == top_k. NOT a single WriteRemote-final.
        Correctness-first transport: bulk-write contribution blocks home → home-side Combine/Gather SOP
        accumulates locally + advances completion (remote atomic-add = later optimization).
        Row readiness is owned by the HOME RE-GATHER (issues the next AttnIn from completed rows).
```

The Pipeline edge (Step 2) `route→ffn→combine` is single; the N-way fan-out is the wrapper's
by-dest-device send + the local regroup, invisible to the graph. The gather side uses the
**`GatherByExpertWindow` fetch strategy** (Step 3 §3); its `n_in` = the accumulated reception blocks.

## 2b. Reception block contract + readiness

**Reception DataBlock** (`BlockClass::Reception`): a sender's bulk-sent chunk for one dest device.
Holds, for its rows: `X` rows (`float[n][d_model]`) + per-row `expert_id` (`int32[n]`) +
`gate_weight` (`float[n]`) + `back_route` (`BackRoute[n]`, Step 1). Mixed experts (all experts the
dest device owns), grouped only by dest device. Bucketed size (Step 1 allocator). Trace-first: until
the on-device router lands (5b), `expert_id`/`gate` may be fed from trace and the sender still does
the bulk send.

**Readiness is clean (bulk-send/local-regroup advantage).** Each reception block flips its own `B_READY` on arrival —
a real per-block status flip, no watermark needed for *arrival*. The **window close** is the only
soft part: end the gather on `T_window` **or** `max_rows` **or** a **routing-epoch-done watermark**
(all source devices' routing jobs for this epoch complete — SBW completion broadcast as an epoch
counter). Watermark avoids cutting off a straggler's late-but-valid rows; the time-window is the
safety cap. (**D8.8**.)

## 2c. Combine + home re-gather — per-token TopK join (Step 2 D2.12)

A token is routed to **`top_k`** experts, so its home row receives **`top_k` weighted contributions**,
not one final result. The join is **per-token at the home slot, never per-block** — this is what makes the
re-batched MoE flow deadlock-free (Step 2 §5.4). Two pieces:

**Home accumulator (per home row).** Each home row carries an `acc` (running `Σ gate·expert_out`) + a
**completion counter/mask** (`done`/`mask` reaching `top_k`). Combine **contributes** into `acc` and
advances completion; shared-expert output + residual contribute too. A home row is **ready iff
completion == top_k**. (This is the D2.12 sidecar Step-1 `BackRoute` lacks; added here.)

**Transport — correctness-first, atomic later (D8.2 resolved).** A remote contribution reaches the home
device by the **safe path by default**:
- **Baseline (correctness-first):** the remote Combine worker **bulk-writes a contribution block** home
  (`WriteRemote` of `{gate·expert_out, back-route, expert slot}`); a **home-side Combine/Gather SOP**
  reads arrived contribution blocks and **accumulates locally** into `acc` + advances completion. All
  cross-token state mutation happens **on the owning (home) device** → no remote read-modify-write race;
  the home side **owns validation + publish** (token/`slot_epoch` check before accumulate).
- **Optimization (later):** a **direct remote atomic-add** into the home row (system-scope atomic + strict
  token/`slot_epoch` check). Faster but the risky path — gated behind a measured win, not the baseline.

**Home re-gather (owns row readiness).** A gather SOP on the home lane forms the next `AttnIn` batch from
home rows whose **completion == top_k**; stragglers stay **PINNED** at home. This is a Pipeline boundary
(Step 2 §2.1 — next batch not enumerable until counters reach `top_k`). Readiness is **not** owned by any
single Combine write; it is owned here. Identical for traditional (home = attention device) and AFD
(home = next attention device under `TravellingIdentity`).

**Deadlock-freedom (the re-batch hazard this dissolves).** Block-granular advancement (a block advances
only when *all* its rows are ready) head-of-line-blocks under re-batching: a block bundling token-1-piece-2
(needs experts 2,3) with a 1-expert token waits on the slow one, and if that expert is queued behind this
block's own resources the wait-for graph cycles → deadlock. Per-token home-join breaks it: the wait-for
graph is acyclic — `home → waits-for → expert-jobs → write-to → home`, but expert jobs never wait for the
home slot. Token 2 (one expert) hits `completion == top_k` and advances **without** waiting for token 1's
experts 2,3 — they live in different slabs, joined at distinct home rows. Same-device experts serialize and
each frees its slab (W = 1 floor, Step 1 §3d) → guaranteed progress. (This is the realization of the
Pipeline-layer generic capability in Step 2 §5.4 / D2.12.)

## 3. Structures

- **`BlockClass::Reception`** — mixed-expert ingress, bucketed; flips `B_READY` per arrival.
- **`BlockClass::ExpertGrouped`** — uniform `max_batch` slab per active expert; the regroup target +
  FFN input; carries a `count` (local bump cursor). FFN runs `[0, count)`; whole slab freed after.
- **Back-route map** (Step 1 `BackRoute`): set by the wrapper at send time; carried through regroup;
  consumed by Combine.
- **Home accumulator + completion (§2c, D2.12 sidecar)** — per home row: `acc` (`Σ gate·expert_out`) +
  completion counter/mask; advanced by the home-side Combine/Gather SOP; `== top_k` ⇒ row ready.
- **`BlockClass::ContribBlock`** — a remote Combine worker's bulk-written contribution chunk for a home
  device (correctness-first transport); consumed by the home-side Combine/Gather SOP.
- **Home re-gather SOP** — fetches home rows with `completion == top_k` into the next `AttnIn`; a
  `FetchRule` (Step 3) for "completed home rows"; stragglers stay PINNED.
- **Aggregator window policy**: `(T_window, max_rows)` + routing-epoch watermark, tunable on the SOP
  (prefill → large; decode → small, ties to the cold-replicate insight). Logged, not a constant.
- **`dispatch_remaining`**: per source block; decremented as rows send; recycle at 0.
- `BatchContext.n_tokens_per_expert` ([buffer_types.cuh:321](../../../../include/buffer_types.cuh))
  is **optional** (EPLB stats / receiver pre-sizing only — D8.7), not the dispatch driver.

**Shared-expert placement.** The shared expert FFN over **all T rows** is a **separate ExpertFFN
batch** (`weight_src = SharedExpert`, Step 3 §5) alongside the routed batches; Combine adds its
output. D8.3 decides *where the shared weights live* (replicated vs owned+broadcast); the **issue
mechanism** is fixed — a normal ExpertFFN SOP, no routing/gather (it is dense over all T already).

## 4. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | `Reception` + `ExpertGrouped` + `ContribBlock` classes; `ExpertGrouped.count`; **per-home-row `acc` + completion counter/mask (D2.12 sidecar)**; Aggregator policy fields; `dispatch_remaining` |
| `src/kernels/` | routing (trace-fed) + combine WorkerOps (Step-4 ABI bodies): combine body emits a **weighted contribution** (× gate), not a final write; local regroup-scatter pack |
| `src/workers.cu` | dispatch wrapper: group-by-dest-device + bulk `WriteRemote` to reception block (Step-4 I/O); local regroup-scatter into grouped slabs; combine wrapper **bulk-writes a `ContribBlock` home** (correctness-first; not a final WriteRemote) |
| `src/scheduler_daemons.cu` | gather-and-group SOP: window/watermark; lazy `Claim` of grouped slabs; regroup move jobs; FFN-in-place issue; **home-side Combine/Gather SOP** (accumulate `ContribBlock`s into `acc` + advance completion, local) + **home re-gather SOP** (issue next `AttnIn` from `completion == top_k` rows) |
| allocator (Step 1) | bucketed Reception slabs + uniform `max_batch` ExpertGrouped slabs via `Claim/Release` |
| trace path | feed routing result (trace-first) |
| `tests/` | multi-source bulk-send → regroup → back-route round-trip |

## 5. Test gate

- **Regroup correctness** — sparse mixed-expert reception blocks from multiple senders regroup into
  dense per-expert slabs; FFN output matches a single-batch reference; no row lost/duplicated; spill
  beyond `max_batch` lands in the next window (not dropped).
- **Back-route round-trip** — each output row returns to its `BlockRef{device,pool,dblock,row,epoch}`;
  full layer `out` matches the numpy golden (`scripts/eplb_sim/ffn_reference.py`, run with the **active target's**
  routing config — Qwen3.6 debug per the milestone plan; parameterized, DeepSeek-V2-Lite dropped —
  OVERVIEW Decision D0) including top_k weights + shared + residual.
- **TopK home-join (D2.12, §2c)** — a token routed to `top_k` experts accumulates exactly `top_k`
  weighted contributions at its home row; `acc` equals the reference weighted sum; the row is gathered
  into the next `AttnIn` **only** after `completion == top_k` (a row with `< top_k` contributions stays
  PINNED and is **not** advanced). Contributions arriving in any order (incl. same-device serialized
  experts) yield the same `acc`. Correctness-first transport: contributions go via `ContribBlock` +
  home-side local accumulate (no remote read-modify-write).
- **Skew robustness** — heavy-skew routing (one hot expert): bulk sends + local regroup hold up; no
  cross-device atomic hot spot (the per-expert-bump failure mode).
- **Window/backpressure** — under saturation, claims defer (not drop); late arrivals → next window;
  `dispatch_remaining` recycles the source.
- **Multi-device** — experts spread across ≥2 GPUs; all-to-all via independent bulk P2P sends;
  correct `out`.

`make moe-layer-test ARCH=sm_89` (multi-GPU) → PASS (= the full single MoE layer, TAPID-native).

## 6. Open questions

- **D8.1 — RESOLVED → bulk-send/local-regroup dispatch** (per-sender bulk send + local regroup). Skew-robust; uniform-slab
  allocator (Step 1); no per-token remote atomic; clean per-block flip. per-expert-bump dispatch (per-expert remote
  bump) dropped.
- **D8.2 — RESOLVED → per-token home accumulate (Step 2 D2.12, §2c).** Combine **contributes** weighted
  expert output into the per-home-row accumulator + completion counter; a row is ready at
  `completion == top_k`; readiness owned by the **home re-gather**, not any single write. **Transport is
  correctness-first:** remote workers bulk-write contribution blocks → a home-side Combine/Gather SOP
  accumulates **locally** (home owns validation/publish). Direct remote atomic-add (system-scope +
  token/`slot_epoch` check) is a **later optimization**, not the baseline. (Supersedes the old
  "atomic scatter-add vs gather, decide with the round-trip test.")
- **D8.3 — shared-expert placement.** replicated per device vs owned+broadcast
  ([../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D8).
- **D8.4 — window policy default.** starting `(T_window, max_rows)` for prefill; log on truncation.
  No industry fixed-timer analog — closest is continuous/iteration-level batching (vLLM/SGLang);
  treat as a measured tunable. *No silent caps.*
- **D8.6 — trace-fed routing-result format.** how the wrapper reads `expert_ids`/`gate_weights`:
  inline per-row in the reception block (chosen) vs a side buffer. *Lean: per-row fields on the
  Reception block (§2b).*
- **D8.7 — keep the histogram op?** Optional EPLB-stats / receiver pre-sizing aid behind a measurement
  flag — not the dispatch driver, not on the hot path.
- **D8.8 — window close: watermark vs time-window.** routing-epoch watermark (correct under
  stragglers) + a time-window safety cap. *Lean: both, watermark primary.*
- **D8.9 — regroup copy vs segment-index.** bulk-send/local-regroup dispatch pays one local regroup copy to get dense tiles;
  the no-copy segment-index alternative wastes partial tiles on sparse experts. *Lean: copy (the
  weight-amortization win dominates the local-HBM copy cost).*
