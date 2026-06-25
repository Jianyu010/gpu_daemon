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
- **Combine / Recombine WorkerOp**: emit contributions (`value`, `scale`, `branch_id`, `key`,
  `slice`) for destination-side gather+sum; MoE uses gate-weighted expert/shared/residual contributions.
- `dispatch_remaining` on the source block → defer `B_STALED` until all rows sent.

### Out of scope
- On-device router/top-k kernel (trace-first per [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D1;
  5b/later). Routing result fed from trace here.
- Dynamic replication / EPLB win measurement (uses this; later milestone — ties to
  `scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).

> **Abstraction note (light — settle at this step).** Step 8 is a **concrete client SOP set** authored
> against the Step-3 SOP contract + Step-7 Channel — **not** new "SOP substrate." Dispatch / gather-and-group
> / ExpertGrouped-FFN / Combine are all registered node-kinds; nothing here belongs in the core daemons.
> **No substrate residue (D1.15).** Recombine carries **no** retained-anchor substrate: contributions and
> the accumulator are ordinary `DataBlock`s, and completion rides the scoreboard `expected` (Step-3 M3) on
> an ordinary `B_FILLING→B_READY` sink. So there is no `JoinMeta`/`RetainPolicy`/`B_RESERVED` to reserve in
> Step 1 — the earlier D2.12 "substrate sidecar" gap is dissolved. The **one** deferred item is the
> **per-sequence ready signal** (D3.6): the attention boundary must fire per-sequence, and 5a fires on plain
> scoreboard completion until that signal is designed. That is an SOP/M3 concern, not a substrate field.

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

Recombine (Step 2 D2.12, §2c): each branch emits contribution blocks keyed by seq_id/BackRoute or tile
        key. Destination-side Recombine SOP sums them locally into an ordinary B_FILLING accumulator
        (scoreboard expected = the key's contribution count), published B_READY on completion. No retained
        Join block, no JoinMeta (D1.15). MoE sets expected=top_k/shared/residual; TP sets
        expected=tp_degree/coverage mask. NOT a single WriteRemote-final.
        Correctness-first transport: bulk-write contribution blocks → destination-side SOP sums locally
        (remote atomic-add = later optimization). Per-sequence attention fire signal is deferred (D3.6).
```

The Pipeline edge (Step 2) `route→ffn→combine` is single; the N-way fan-out is the wrapper's
by-dest-device send + the local regroup, invisible to the graph. The gather side uses the
**`GatherByKeyWindow` fetch strategy** (Step 3 §3); its `n_in` = the accumulated reception blocks.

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

## 2c. Recombine — contribution blocks gathered + summed (Step 2 D2.12)

Combine is a generic **Recombine** substrate client, not a MoE-TopK-only mechanism. A branch emits a
**contribution** (`value`, `scale`, `branch_id`, `slice`, and a key — `seq_id`/`BackRoute` or tile id). A
Recombine SOP gathers the contributions for a key and **sums** them into an output `DataBlock`, then
publishes it `B_READY`. **There is no retained anchor and no reserved status (D1.15).**

**No separate payload substrate, no retained lifecycle.** `ContribBlock` and the accumulator are ordinary
`DataBlock`s:
- A producer SOP claims a normal cleaned output block, stamps it as a contribution carrier, workers fill
  it, SBW publishes it `B_READY`. Later JobIssuer fetches it as an ordinary source for the Recombine SOP.
- The **accumulator** is an ordinary `B_FILLING` sink: `B_FILLING` already means "in-write, not claimable",
  so it lingers safely across the gather window while contributions sum in. Its scoreboard `expected` = the
  key's contribution count (data-dependent, stamped from the routing histogram — Step 3 M3); SBW flips it
  `B_READY` on `finished == expected` (or window-close). No `B_RESERVED`/`B_JOINING`, no `JoinMeta`.

**Generic rule fields (SOP-owned).**

| Field | MoE example | TP example |
|---|---|---|
| key | `seq_id` / `BackRoute` | output tile key |
| expected | `top_k` + optional shared/residual branches | `tp_degree` or partition coverage mask |
| branch id | expert id / shared / residual | TP partition id |
| op | `weighted_sum` (`gate * expert_out`) + residual/shared add | `sum` or slice-assemble+sum |
| destination | origin device (zig-zag) or forward device — `BackRoute` addressing | forward |

`top_k` is therefore an `expected` value for one SOP, not a substrate concept. TP, shared-expert, residual,
and future branchy SOPs use the same contribution-gather-and-sum path.

**Transport — correctness-first, atomic later (D8.2 resolved).** A remote contribution reaches the
destination device by the **safe path by default**:
- **Baseline (correctness-first):** the remote worker **bulk-writes a contribution block** to the
  destination (`WriteRemote` of `{value, scale, branch_id, key, slice}`); a destination-side Recombine SOP
  reads arrived contribution blocks and **sums locally** into the accumulator. All cross-token state
  mutation happens on the destination device → no remote read-modify-write race; it validates `slot_epoch`
  before accumulation and owns publish.
- **Optimization (later):** a **direct remote atomic-add** into the accumulator (system-scope atomic +
  strict token/epoch check). Faster but riskier — gated behind a measured win, not the baseline.

**Destination is addressing, not a mode.** "Return home" = the Recombine output addressed back to the
origin device (a program zig-zag, `BackRoute.home` = origin); "forward" = a downstream device. Same SOP,
same substrate.

**Firing granularity — per-sequence re-batch is PHASE 5b, not 5a.** Contributions are **per-token**, and
the next attention fires **per-sequence** (a sequence enters attention only when all its tokens completed
Recombine; a per-`DataBlock` "all rows ready" fire is wrong — mixed/partial sequences). But **5a does not
need it**: the MoE layer is verified by injecting **independent post-attention token vectors** (raw
matrices, e.g. from `transformers`) and checking the **per-token** combined output — no sequence to
reassemble. Split by the substrate-vs-realization rule: **5a reserves** the per-token `ContribCount`
counter (Step 1) + the SOP-capability hooks; the **running** per-sequence **Attention re-batch SOP**
(regroup-recirculate) is **phase 5b** ([../phase5b/README.md](../phase5b/README.md), D3.6). 5a combine
publishes on plain scoreboard completion (batch-cohesive); `seq_id` + the reserved `ContribCount` let 5b
build the signal with no Step-1 change.

**Order-independence + deadlock-freedom.** Summing is commutative, so contributions arriving in any order
yield the same accumulator value. The `B_FILLING` accumulator never blocks source/sink claims; admission
credit bounds in-flight batches; window-close + an abort policy (D8.4) bound a never-arriving contribution.

## 3. Structures

- **`BlockClass::Reception`** — mixed-expert ingress, bucketed; flips `B_READY` per arrival.
- **`BlockClass::ExpertGrouped`** — uniform `max_batch` slab per active expert; the regroup target +
  FFN input; carries a `count` (local bump cursor). FFN runs `[0, count)`; whole slab freed after.
- **Back-route map** (Step 1 `BackRoute`): set by the wrapper at send time; carried through regroup;
  consumed by Combine.
- **Recombine accumulator (§2c)** — an ordinary `B_FILLING` sink that contributions sum into; scoreboard
  `expected` = the key's contribution count (M3); published `B_READY` on completion. **No** `JoinMeta`,
  **no** retained/reserved status (D1.15).
- **`BlockClass::ContribBlock`** — a Step-8 SDK-registered node_kind / logical DataBlock class for a
  bulk-written contribution carrier block (correctness-first transport); consumed by a destination-side
  Recombine SOP. It is not part of the Step-1 `BlockClass` seed enum beyond reserved namespace.
- **Recombine emit / re-gather SOP** — publishes the completed accumulator output as the next pipeline
  block; destination (origin=zig-zag / forward) is `BackRoute` addressing. The per-sequence ready rule is
  deferred (D3.6); 5a publishes on scoreboard completion.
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
| `include/buffer_types.cuh` | `Reception` + `ExpertGrouped` + `ContribBlock` classes; `ExpertGrouped.count`; Aggregator policy fields; `dispatch_remaining`. **No** `JoinMeta`/retained-lifecycle fields (D1.15 — accumulator is an ordinary `B_FILLING` sink) |
| `src/kernels/` | routing (trace-fed) + combine WorkerOps (Step-4 ABI bodies): combine body emits a **weighted contribution** (× gate), not a final write; local regroup-scatter pack |
| `src/workers.cu` | dispatch wrapper: group-by-dest-device + bulk `WriteRemote` to reception block (Step-4 I/O); local regroup-scatter into grouped slabs; combine wrapper **bulk-writes contribution carrier blocks** (correctness-first; not a final WriteRemote) |
| `src/scheduler_daemons.cu` | gather-and-group SOP: window/watermark; lazy `Claim` of grouped slabs; regroup move jobs; FFN-in-place issue; **destination-side Recombine SOP** (sum `ContribBlock`s into a `B_FILLING` accumulator, local; publish `B_READY` on scoreboard completion) + emit/re-gather (next block from the completed accumulator) |
| allocator (Step 1) | bucketed Reception slabs + uniform `max_batch` ExpertGrouped slabs via `Claim/Release` |
| trace path | feed routing result (trace-first) |
| `tests/` | multi-source bulk-send → regroup → back-route round-trip |

## 5. Test gate

**Input model:** the MoE-layer test injects **independent post-attention token vectors** as raw matrices
(e.g. produced by the `transformers` library and fed straight into TAPID). Each token is checked
**independently** against the reference — there is **no sequence reassembly / attention re-batch in 5a**
(that is phase 5b, [../phase5b/README.md](../phase5b/README.md)). Combine is batch-cohesive: read the
per-token output once all contributions for the injected batch are in (scoreboard completion).

- **Regroup correctness** — sparse mixed-expert reception blocks from multiple senders regroup into
  dense per-expert slabs; FFN output matches a single-batch reference; no row lost/duplicated; spill
  beyond `max_batch` lands in the next window (not dropped).
- **Back-route round-trip** — each output row returns to its `BlockRef{device,pool,dblock,row,epoch}`;
  full layer `out` matches the numpy golden (`scripts/eplb_sim/ffn_reference.py`, run with the **active target's**
  routing config — Qwen3.6 debug per the milestone plan; parameterized, DeepSeek-V2-Lite dropped —
  OVERVIEW Decision D0) including top_k weights + shared + residual.
- **Recombine sum (D2.12, §2c)** — MoE: a token routed to `top_k` experts accumulates exactly the expected
  weighted contributions plus shared/residual; TP: a tile accumulates `tp_degree` partitions or a coverage
  mask. The accumulator output matches the reference combine result and publishes only on scoreboard
  completion (`finished == expected`). Contributions arriving in any order yield the same accumulator value.
  Correctness-first transport: contributions go via `ContribBlock` + destination-side local sum (no remote
  read-modify-write). No retained/reserved status exercised (D1.15).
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
- **D8.2 — RESOLVED → generic Recombine, no retained-anchor substrate (Step 2 D2.12, §2c; D1.15
  2026-06-25).** Combine gathers contributions and **sums** them into an ordinary `B_FILLING` accumulator
  whose scoreboard `expected` = the key's contribution count (M3), published `B_READY` on completion. MoE
  TopK is one instantiation (`expected = top_k + optional shared/residual`, op = weighted sum); TP is
  another (`expected = tp_degree` or coverage mask, op = sum/slice assemble). **No `JoinMeta`, no
  `B_RESERVED`/`B_JOINING`, no retained lifecycle.** **Transport is correctness-first:** remote workers
  bulk-write contribution blocks → a destination-side SOP sums **locally** (validates `slot_epoch`,
  publishes). Direct remote atomic-add (system-scope + token/`slot_epoch` check) is a **later
  optimization**. The **per-sequence** attention fire signal is the correct unit but is **deferred**
  (D3.6); 5a fires on scoreboard completion. (Supersedes the old "atomic scatter-add vs gather" and the
  2026-06-23 retained-Join framing.)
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
