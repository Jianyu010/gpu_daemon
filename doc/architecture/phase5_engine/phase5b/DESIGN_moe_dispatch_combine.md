# Phase 5b — MoE Dispatch / Aggregate / Combine

**Moved from the old phase-5a dispatch/aggregate/combine branch → 5b on 2026-06-26** (LLM-inference component, not core substrate).
**Builds on frozen 5a:** Step 1 (DataBlock + dest-route sidecar), Step 3 (SOP). **Transport:** the
substrate `PeerWrite` primitive (relocated to the Step-5 revision — [../phase5a/DESIGN_step7_channel.md](../phase5a/DESIGN_step7_channel.md))
for direct P2P, **or** the host-staged device→host→DMA path. *The dispatch transport choice (direct
`WriteRemote` vs host-staged DMA) is a 5b decision — the body below assumes `WriteRemote`; revisit
against the actual demo path.* **Status:** not started.

## 1. Scope

The MoE data-reorg layer: turn router output into per-expert dense batches across devices, run the
expert FFN, and scatter results home. **bulk-send/local-regroup dispatch (locked 2026-06-16):** senders **bulk-send** mixed-expert
tokens to **reception blocks** on the owner device; a local **gather-and-group SOP** regroups them into
per-expert dense slabs. (This supersedes the earlier per-expert-bump dispatch "sender per-expert remote `atomicAdd`
bump" — see §1b for why.)

- **JobIssuer pre-claims the destination table; workers only write.** *(Converged 2026-06-26 — replaces
  the earlier "wrapper claims at output time", which is impossible: routing destinations are computed
  inside the routing body, **after** issue. Workers claiming their own output is also broken — hundreds of
  isolated workers would each reserve a one-tile block on every remote device.)* Routing WorkerOp computes
  `expert_ids`/`gate_weights` (trace-fed until the on-device router lands, 5b). **JobIssuer creates the
  SOP-declared destination table, claims only the used reception `DataBlock`s** (`|used_dests|` ≤
  `N_DEVICES`; self+remote or remote-only per deployment), leaves unused destinations as explicit
  null/unused refs, and stamps the `{device → BlockRef}` table onto the batch
  **`ScoreBoard.recv_blocks[]`** (§3; the one Step-1 reserved field). One claimer per sending device →
  CAS contention is `O(|used_dests|)`, not `O(workers)`.
- **Worker = route-then-write-to-table.** A dispatch worker job is "compute routing, **then `WriteRemote`
  to the table's addresses**." After routing, per row: `d = ExpertLocationMap[expert_id]` →
  `sb->recv_blocks[d]` → **static designated offset** (placed as if all tokens land → the reception block
  has **holes**, compacted by the receiver regroup) → `FencedPeerStore` (decode + store +
  `__threadfence_system`, **no flip**). The worker never claims a block and never picks placement
  dynamically — **static offset, no per-token remote atomic** → skew-robust. Finishing the job =
  **one local** `n_jobs_finished++` on the one SOP scoreboard — **not** `|dests|` remote bumps.
- **Sender-local completion (SBW as usual).** The sending device's SBW flips each
  `recv_blocks[d].status = B_READY` once its local `n_jobs_finished == expected` (`expected` = the
  sender's own job count, locally known). **Zero remote atomics; SBW never scans remote scoreboards.**
  Empty destinations (no rows routed) keep explicit null/unused refs and are skipped at flip.
- **Receiver gather-and-group SOP.** A time-window/watermark Aggregator reads arriving reception
  blocks and **locally scatters** each row into its per-expert **grouped slab** (uniform `max_batch`),
  packing sparse rows dense → amortizes the 34 MB expert weight load (the EPLB lever). Local atomics,
  local-HBM bandwidth.
- **Combine** scatters each output row home via the per-row **DestRoute** sidecar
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

> **Refinement (2026-06-26 — converged claim/completion model).** Placement is **static designated
> offsets** (holes in the reception block, compacted by the receiver regroup), **not** a sender-side
> pre-grouped contiguous pack. Skew-robustness is preserved by the **static (non-atomic) offset** — the
> §1b failure mode was the per-expert remote `atomicAdd` *cursor*, which static offsets eliminate. Writes
> are per-tile contiguous (tile = `BM` rows) placed at static offsets; NVLink efficiency is tile-granular,
> holes absorbed downstream. The claim moves to **JobIssuer** (issue time, `O(|dests|)`) and completion is
> **sender-local** (the sender's SBW flips the remote `recv_blocks[]` — zero remote atomics). See §1/§2.

### In scope
- **Routing+dispatch fused job**: routing WorkerOp (softmax+top-k, trace-fed) + worker `WriteRemote` to
  the JobIssuer-claimed `ScoreBoard.recv_blocks[]` table (static offsets, holes); sender-local SBW flip.
- **Gather-and-group SOP**: window/watermark Aggregator + **local per-row scatter** (regroup) into
  per-expert `max_batch` grouped slabs; preserve/copy the DestRoute sidecar for scattered rows; FFN
  **in-place**.
- **Combine / Recombine WorkerOp**: emit contributions (`value`, `scale`, `branch_id`, `key`,
  `slice`) for destination-side gather+sum; MoE uses gate-weighted expert/shared/residual contributions.
- `dispatch_remaining` on the source block → defer `B_STALED` until all rows sent.

### Out of scope
- On-device router/top-k kernel (trace-first per [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D1;
  5b/later). Routing result fed from trace here.
- Dynamic replication / EPLB win measurement (uses this; later milestone — ties to
  `scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).

> **Abstraction note (light — settle here).** This is a **concrete client SOP set** authored
> against the Step-3 SOP contract + Step-5 `PeerWrite` channel — **not** new "SOP substrate." Dispatch / gather-and-group
> / ExpertGrouped-FFN / Combine are all registered node-kinds; nothing here belongs in the core daemons.
> **No substrate residue (D1.15).** Recombine carries **no** retained-anchor substrate: contributions and
> the accumulator are ordinary `DataBlock`s, and completion rides the scoreboard `expected` (Step-3 M3) on
> an ordinary `B_FILLING→B_READY` sink. So there is no `JoinMeta`/`RetainPolicy`/`B_RESERVED` to reserve in
> Step 1 — the earlier D2.12 "substrate sidecar" gap is dissolved. The **one** deferred item is the
> **per-sequence ready signal** (D3.6): the attention boundary must fire per-sequence, and 5a fires on plain
> scoreboard completion until that signal is designed. That is an SOP/M3 concern, not a substrate field.

## 2. Flow

```
JobIssuer (issue time, BEFORE routing destinations are known):
   for each SOP-declared dest device d:  claim one reception DataBlock on d (Step-1 remote CAS)
   stamp the {device → BlockRef} table → ScoreBoard.recv_blocks[d]
   issue the routing+dispatch jobs (each carries sb)

Routing+dispatch job (pure body, THEN write-to-table):
   body:  X → RMSNorm → Router GEMM → top-k   →   expert_id / gate per row   [compute body, pure]
   write: for each row r:  d = ExpertLocationMap[expert_id[r]]
             ptr = ResolveBlockMatrix(sb->recv_blocks[d]) + STATIC offset(r)        [holes; no bump]
             store row + {expert_id, gate, dest-route} + valid[r]=1 ; __threadfence_system()  [FencedPeerStore, NO flip]
   finish: n_jobs_finished++          [ONE local scoreboard bump — NOT |dests| remote ones]
   (X kept PINNED on the source = the residual source for Combine)

Sender SBW (as usual — local count, remote flip):
   when n_jobs_finished == expected:   for each used d:  flip recv_blocks[d].status = B_READY
                                       (skip null/unused dests; ZERO remote atomics)

Receiver gather-and-group SOP (BlockClass::Reception → ExpertGrouped):
   window: start timer; for each arriving Reception block (B_READY):
      for each row r:  if (!blk.valid[r]) continue            [skip hole — sparse Reception]
         e    = blk.expert_id[r]
         slab = grouped_slab[e]  (lazily Claim a max_batch slab on first touch of e)
         pos  = atomicAdd(slab.count, 1)   [LOCAL atomic]
         if pos < max_batch: MoveRow(slab, pos, blk, r)   [core carry: X + all sidecars; valid NOT carried]
         else: spill r to next window
   (post-pack: slab.token_row_n = slab.count = popcount(valid))
   close on (T_window | max_rows | routing-epoch watermark)
   → issue ExpertFFN SOP (Step 4) IN-PLACE on each slab[0, count)

Recombine (Step 2 D2.12, §2c): each branch emits contribution blocks keyed by seq_id/DestRoute or tile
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
`gate_weight` (`float[n]`) + `dest_route` (`DestRoute[n]`, Step 1). Mixed experts (all experts the
dest device owns), grouped only by dest device. Bucketed size (Step 1 allocator). Trace-first: until
the on-device router lands (5b), `expert_id`/`gate` may be fed from trace and the sender still does
the bulk send.

**Reception is the sole SPARSE block class — the `valid` occupancy marker (Step 1).** The dispatch
writer places row `r` at a **static offset** (no per-token remote cursor; §1), so the reception block
has **holes**: most slots are unoccupied. To let the regroup pack without scanning null payload, the
substrate carries a per-row `valid` sidecar (`uint8_t[n]`, Step 1): **zero-init at claim**; the dispatch
worker sets `valid[r]=1` in the **same `FencedPeerStore`** as the row (free — one writer per static slot,
**no CAS**, **byte-per-row not packed bits** so adjacent writers never share a word). The regroup reads
`valid[]` to select occupied rows and **consumes** it — `valid` does **not** travel; after the pack the
dense `ExpertGrouped` slab carries no occupancy marker (`slab.token_row_n = slab.count = popcount(valid)`,
dense-prefix invariant restored). It is the *driver* of the permutation, deliberately absent from the
`MoveRow` sidecar registry (Step 1 §"Permutation"). (Cheaper alternative — derive validity from
`expert_id == INVALID` — is rejected: an explicit `valid` byte decouples occupancy from expert semantics.)

**Readiness is clean (bulk-send/local-regroup advantage).** Each reception block is flipped `B_READY` by
its **sending device's SBW** once that sender's dispatch jobs complete (sender-local; §1) — a real
per-block status flip, no watermark needed for *arrival*. The **window close** is the only
soft part: end the gather on `T_window` **or** `max_rows` **or** a **routing-epoch-done watermark**
(all source devices' routing jobs for this epoch complete — SBW completion broadcast as an epoch
counter). Watermark avoids cutting off a straggler's late-but-valid rows; the time-window is the
safety cap. (**D8.8**.)

## 2c. Recombine — contribution blocks gathered + summed (Step 2 D2.12)

Combine is a generic **Recombine** substrate client, not a MoE-TopK-only mechanism. A branch emits a
**contribution** (`value`, `scale`, `branch_id`, `slice`, and a key — `seq_id`/`DestRoute` or tile id). A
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
| key | `seq_id` / `DestRoute` | output tile key |
| expected | `top_k` + optional shared/residual branches | `tp_degree` or partition coverage mask |
| branch id | expert id / shared / residual | TP partition id |
| op | `weighted_sum` (`gate * expert_out`) + residual/shared add | `sum` or slice-assemble+sum |
| destination | origin device (zig-zag) or forward device — `DestRoute` addressing | forward |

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
origin device (a program zig-zag, `DestRoute.dest` = origin); "forward" = a downstream device. Same SOP,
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

- **`ScoreBoard.recv_blocks[N_DEVICES]` + `n_recv`** (Step-1 reserved field, inert until 5b) — the
  per-batch `{device → reception BlockRef}` table. **JobIssuer** creates the destination table, claims
  only used destination blocks, stamps those refs at issue, and leaves unused destinations explicit
  null/unused refs; **workers** index it by `lookup(expert→device)` and write at a static offset; the
  **sender's SBW** flips each used entry `B_READY` on local completion. Batch-scoped (one per dispatch
  `ScoreBoard`), **not** a per-`Job` field — workers reach it via `j.sb`.
- **`BlockClass::Reception`** — mixed-expert ingress, bucketed; sender-SBW flips `B_READY` on completion.
- **`BlockClass::ExpertGrouped`** — uniform `max_batch` slab per active expert; the regroup target +
  FFN input; carries a `count` (local bump cursor). FFN runs `[0, count)`; whole slab freed after.
- **Dest-route map** (Step 1 `DestRoute`): set by the dispatch writer at send time; carried through regroup;
  consumed by Combine.
- **Recombine accumulator (§2c)** — an ordinary `B_FILLING` sink that contributions sum into; scoreboard
  `expected` = the key's contribution count (M3); published `B_READY` on completion. **No** `JoinMeta`,
  **no** retained/reserved status (D1.15).
- **`BlockClass::ContribBlock`** — a 5b SDK-registered node_kind / logical DataBlock class for a
  bulk-written contribution carrier block (correctness-first transport); consumed by a destination-side
  Recombine SOP. It is not part of the Step-1 `BlockClass` seed enum beyond reserved namespace.
- **Recombine emit / re-gather SOP** — publishes the completed accumulator output as the next pipeline
  block; destination (origin=zig-zag / forward) is `DestRoute` addressing. The per-sequence ready rule is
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

## 3b. SDK functions this layer needs (core vs SDK — layering)

MoE and Attention are **built on the SDK, not the core**. Core (Step 1/3/4) provides only the irreducible
primitives; the functions below are the **SDK realizations** 5b must implement — shipped as high-perf
exemplars, replaceable by the community. (Common ≠ core: membership is by irreducibility, not frequency.)

**Core primitives used (do NOT reimplement):**
- `WriteRemote` — dispatch transport (intra-node P2P through the Step-5 channel; inter-node behind the same port).
- `WriteLocal`, **`MoveRow` + sidecar registry** — the sidecar-complete row carry (Step 1 §"Permutation").
- CAS `Claim`/`Release`, scoreboard SBW.

**SDK functions to build (tier 2 = reusable helper; tier 3 = policy WorkerOp):**
- **`LocalScatter(src, dst, selector)`** *(tier 2)* — the reusable regroup mechanism: loop rows, skip
  `!valid[r]`, `pos = atomicAdd(dst.count)`, call core `MoveRow`. Selector-injected so every regroup reuses it.
- **`RegroupByExpert`** *(tier 3, MoE)* — `LocalScatter` with `selector = expert_id[r] → ExpertGrouped slab`.
  The `Reception → ExpertGrouped` GatherGroup body.
- **Dispatch wrapper (`BulkByDevice`)** *(tier 3, MoE)* — per-row `lookup(expert→device)` → `WriteRemote`
  at static offset **+ set `valid[r]`**; sender-local SBW flip.
- **Combine / Recombine** *(tier 3)* — weighted-sum contributions into a `B_FILLING` accumulator.
- **`RegroupBySeq` / attention re-batch** *(tier 3, Attn — phase-5b running SOP, D3.6)* — `LocalScatter` with
  `selector = seq_id/pos`; the per-sequence regroup that gates the attention boundary. **Reuses the same
  tier-2 `LocalScatter` + core `MoveRow`** as the MoE regroup — that reuse is the payoff of the layering.

Both this MoE layer and the Attention re-batch SOP ([README.md](README.md), D3.6) compose these, and both
bottom out at the same core carry.

## 4. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | wire the **reserved** `ScoreBoard.recv_blocks[N_DEVICES]` + `n_recv` (Step-1 ABI, §3); `Reception` + `ExpertGrouped` + `ContribBlock` classes; `ExpertGrouped.count`; wire the reserved **`DataBlock.valid`** occupancy sidecar (Step-1) for `Reception`; Aggregator policy fields; `dispatch_remaining`. **No** `JoinMeta`/retained-lifecycle fields (D1.15 — accumulator is an ordinary `B_FILLING` sink) |
| `src/kernels/` | routing (trace-fed) + combine WorkerOps (Step-4 ABI bodies): combine body emits a **weighted contribution** (× gate), not a final write; local regroup-scatter pack |
| `src/workers.cu` | dispatch wrapper: per-row `lookup(expert→device)` → `WriteRemote` to `sb->recv_blocks[d]` at a **static offset** (holes; **set `valid[r]`**; no claim, no group/bulk — the body is pure routing); local regroup-scatter (tier-2 `LocalScatter` + core `MoveRow`, skip `!valid`) into grouped slabs; combine wrapper **bulk-writes contribution carrier blocks** (correctness-first; not a final WriteRemote) |
| `src/scheduler_daemons.cu` | **JobIssuer**: create SOP-declared destination table, pre-claim only used reception blocks, stamp `recv_blocks[]` at issue, and leave unused destinations as explicit null/unused refs; **SBW**: sender-local flip of each used `recv_blocks[d]` `B_READY` on `n_jobs_finished == expected` (zero remote atomics); gather-and-group SOP: window/watermark; lazy `Claim` of grouped slabs; regroup move jobs; FFN-in-place issue; **destination-side Recombine SOP** (sum `ContribBlock`s into a `B_FILLING` accumulator, local; publish `B_READY` on scoreboard completion) + emit/re-gather (next block from the completed accumulator) |
| allocator (Step 1) | bucketed Reception slabs + uniform `max_batch` ExpertGrouped slabs via `Claim/Release`; zero-init the `valid` occupancy arena at claim |
| trace path | feed routing result (trace-first) |
| `tests/` | multi-source bulk-send → regroup → dest-route round-trip |

## 5. Test gate

**Input model:** the MoE-layer test injects **independent post-attention token vectors** as raw matrices
(e.g. produced by the `transformers` library and fed straight into TAPID). Each token is checked
**independently** against the reference — there is **no sequence reassembly / attention re-batch in 5a**
(that is phase 5b, [../phase5b/README.md](../phase5b/README.md)). Combine is batch-cohesive: read the
per-token output once all contributions for the injected batch are in (scoreboard completion).

- **Regroup correctness** — sparse mixed-expert reception blocks from multiple senders regroup into
  dense per-expert slabs; FFN output matches a single-batch reference; no row lost/duplicated; spill
  beyond `max_batch` lands in the next window (not dropped).
- **Dest-route round-trip** — each output row returns to its `BlockRef{device,pool,dblock,row,epoch}`;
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
