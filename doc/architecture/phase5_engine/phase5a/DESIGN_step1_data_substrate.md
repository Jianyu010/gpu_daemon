# Phase 5a · Step 1 — Data substrate

**Depends on:** nothing (foundation). **Implementation status:** tracked in
[PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md).
**Implementation notes:** [IMPLEMENT_step1_data_substrate.md](IMPLEMENT_step1_data_substrate.md).

## 1. Scope

Step 1 defines the **data substrate** named by the Overview: activation blocks, persistent weight
storage handles, routing/location maps, token identity sidecars, and the minimal movement/claim
contracts that every wheel will use. The design boundary is deliberately narrow: storage identity,
sidecar shape, address resolution, and claim/release semantics live here; model loading, SOP meaning,
and dispatch policy live in their owning steps.

**Overview correspondence.** The Overview is the architectural north star and intentionally uses
conceptual names such as `home_device/home_row`, "weight region", and "expert-location map". This
Step-1 design realizes those concepts into actionable substrate structures:
- `home_device/home_row` becomes `BlockRef{device_id,pool_id,dblock_id,row_id,slot_epoch}` when a
  concrete, recycled, pre-allocated slot must be named.
- the "weight region" becomes `WeightPool` + `WeightRef` + `TensorDesc`, with compile-time capacity
  caps and runtime descriptors.
- the "expert-location map" becomes per-layer/per-expert entries with single-writer availability bits
  and local epochs.

The substrate has one rule: **physical storage + data identity live here; policy lives in the wheels**.
Job Handling chooses which stage to issue, Computation chooses which WorkerOP body to run, and
Coordination chooses when to migrate resources. They all name storage through substrate-owned logical
references instead of raw model-specific globals.

Collapse `TokenInBuffer` + `TokenOutBuffer` **and the intermediate scratch ring (`ibuf`)** into one
**`DataBlock`** type, managed as a single per-device pool, claimed by status, with **roles**
(SOURCE / SINK / SCRATCH / PINNED) assigned per issue round rather than baked into the type. Make the
claim **CAS** so multiple writers (later: remote senders) are race-free. Add the fields the rest of
5a needs: the program-counter fields (`block_class`, `layer_idx`), the `expert_id` tag, the per-row
**dest-route** sidecar (travelling physical return/next-hop address), and the per-row **token-identity**
side array (logical positioning — globally unique `seq_id` + `pos`).

> **Step-2 reconciliation (flat-`pc` model).** Step 2 makes the program counter a single flat-program
> index **`pc`** (added to `DataBlock`) and reframes `block_class`/`layer_idx` as **caches of
> `program[pc]`** (node_kind + layer). This design treats `block_class`/`layer_idx` as compatibility
> caches and makes `pc` + `steps[]` the authoritative pipeline model (see
> [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §4).

**Layout law — Struct-of-Arrays.** `matrix` is the *only* contiguous data plane: row `r` = token `r`'s
vector, packed dense from 0, so a batch is a real matrix `[token_row_n × token_col_n]` for one GEMM
(`matrix[r*C + c]`, stride `C = token_col_cap` — the fixed allocated width, §3 Address resolution).
**Per-token metadata stays out of `matrix`** because interleaving it would break
the leading dimension. All per-token meta lives in **row-parallel side arrays keyed by `r`**: the
dest-route entry (travelling) and the token-identity entry (travelling — D1.8). "Dynamic batch" = a dense valid
prefix `[0, token_row_n)` of a fixed-capacity slab; contiguity is re-established at each regroup by
**packing** (a regroup WorkerOp pops a dense slot via the `count` cursor, carrying the row's side
arrays under the same permutation). The carry is a **core substrate primitive** — see §"Permutation —
`MoveRow` + the sidecar registry".

This step is **structures + the fetch/claim mechanism only** for activations, plus the substrate
vocabulary for weights and maps. Pipeline/SOP semantics (who sets `class`, the block-set an SOP
claims, the transitions) arrive in Steps 2–3; here `class`/`layer` are inert carried fields with a
`Legacy` default so the *existing* single-op flow keeps working.

### Why merge `ibuf` in (decided 2026-06-16)
`ibuf` is currently a device-global scratch ring. Keeping it separate would force a second sizing
scheme and make concurrent SOPs share one scratch namespace. Merging fixes both: scratch becomes
DataBlocks an SOP **claims per-batch** (sized by `dim_rule`, Step 4), isolated per scoreboard.
Ping-pong is unchanged in mechanism: the modulo index runs over the **claimed** scratch blocks instead
of a global ring. The **residual** case (original token vector survives MoE into Combine) becomes a
**PINNED** role: the SOURCE block is held until Combine reads it.

The per-SOP block-set sizing + claim discipline lives in **Step 3** (it needs the SOP). Step 1 only
makes the pool + roles + CAS exist.

### In scope
- `DataBlock` struct (replaces the two buffer structs **and** the role of `ibuf`).
- **One struct + one state-machine, in two pools** (§3c): a pinned-mapped-DRAM-meta **terminal pool**
  (host I/O) + a single **HBM work pool** (internal + `Reception`; HBM is globally P2P-enabled, so a
  peer flips status the same as a local writer — no separate P2P regime). Data `matrix` always HBM.
  Replaces `ti[]`/`to[]`/`ibuf[]`.
- `FetchBuffer` → `compare_exchange` claim.
- Role-flip on completion via status transitions (within a regime's pool, §5).
- `BlockRole` tag (SOURCE/SINK/SCRATCH/PINNED) carried on the claim wiring (the *roles* exist;
  the *block-set computation* is Step 3).
- `credits` field semantics (§3d). Admission is a **pipeline phenomenon, not a buffer one**:
  the admit/release mechanism, admission-budget / `K_max` compute, and load-time assert wire with the
  Pipeline/SOP + bootstrap (Step 2/3, OVERVIEW §1.5). The data substrate must be sized so a nonzero
  budget (`K_max ≥ 1` in the uniform-demand view) is satisfiable. **The live admission mechanism is now
  the frozen counter+ledger budget** — see [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §5.7
  (`free` counter + `ReservedSet`); the scalar `K_max`/`credits` sketch below (§3d, D1.7, D1.12) is
  superseded, kept for allocation-sizing rationale.
- Dest-route sidecar arena: row-parallel physical return/next-hop metadata carried with rows.
- Token-id sidecar arena: row-parallel logical identity metadata carried with rows.
- ContribCount sidecar arena: row-parallel per-token Recombine completion counter. It is a plain
  counter, **not** a retained anchor.
- Valid (occupancy) sidecar arena: row-parallel per-row occupancy marker (`uint8_t`, **byte-per-row —
  NOT packed bits**, so static-offset dispatch writers never CAS-contend). **Reserved inert in 5a**
  (like ContribCount); wired by the 5b dispatch/regroup. Marks which rows of a **sparse** `Reception`
  block are occupied; **consumed** by the regroup (does not travel). See §"Permutation".
- **Recombine** (contribution gather + sum) needs **no retained-anchor substrate**: contributions are
  ordinary `DataBlock`s; the combine output is an ordinary sink published `B_READY` via scoreboard
  completion (Step 3). No `RetainPolicy`, no `BlockRole::Join`, no reserved status — see "Recombine" below.
  The substrate defines the `ContribCount` counter + the SOP-capability hooks needed by a running
  per-sequence re-batch SOP.
- **Weight substrate vocabulary** (§3e): compile-time-capacity `WeightPool`, `WeightRef`,
  `TensorDesc`, `WeightRole`, and `ResourceSlot` descriptors. This step defines the interface; Phase 5.2
  builds the safetensors loader and adapter manifest.
- **Location/routing map vocabulary** (§3f): `ExpertLocationMap` with per `(layer, expert)` epoch,
  plus short-lived dispatch plans. Step 1 documents ownership and consistency; the Step-5 PeerWrite/channel
  revision plus 5b dispatch realization wire the readers/writers.
- Codebase migration/disposition details live in the implementation notes.
- Keep the existing single-op e2e green on the new type.

### Out of scope (later steps)
- Block-set sizing + all-or-nothing claim per SOP (Step 3).
- Meaning of `class`/`layer` transitions (Step 2).
- Real model adapter + safetensors loading + tensor-name parsing (Phase 5.2).
- Dynamic weight paging / KV-cache buddy allocation (5b+). Step 1 keeps the allocation interfaces
  narrow so these can replace pool internals later.
- Remote/peer claim + system-scope fence (Step-5 PeerWrite/channel revision — the CAS lands here; the fence does not).
- Dispatch populating the dest-route sidecars (5b MoE dispatch/combine realization).
- Sizing the scoreboard finished-arrays from `dim_rule` (Step 4).

## 2. The `DataBlock` type (proposed)

```cpp
enum class BlockClass : uint16_t { Legacy = 0 /* 5b MoE client SDK-registers AttnIn, NormRoute, Dispatch, ExpertIngress, CombineIn, OutputHead; Step 2 keeps the enum generic — see DESIGN_step2 §1.1 */ };
enum class BlockRole  : uint8_t  { Source, Sink, Scratch, Pinned };

// Claim-time role only: Source=read input, Sink=write output, Scratch=temp workspace,
// Pinned=retained input/residual held past normal Source cleanup.

struct BlockRef {                    // logical substrate slot; address decoded by substrate
    uint32_t device_id;
    uint32_t pool_id;                // PoolId enum {ModelIO terminal, Work}; block ids are per-pool
    uint32_t dblock_id;
    uint32_t row_id;
    uint32_t slot_epoch;             // protects against stale return to a recycled DataBlock
};

struct DestRoute {                   // per-row TRAVELLING physical route sidecar (5b)
    uint64_t batch_id;               // client/correlation key (was per-buffer request_id; renamed per taxonomy)
    BlockRef dest;                   // Recombine destination ref: origin device (zig-zag return) or forward device
    uint32_t expert_id;              // receiver-side gather tag / combine grouping key
    uint32_t kv_loc;                 // reserved for decode (5b+); 0 in prefill
};

struct TokenId {                     // per-row logical identity — TRAVELS with the row (disaggregation/AFD; D1.8)
    uint64_t seq_id;                 // globally unique sequence id
    uint32_t pos;                    // position within the sequence (RoPE / mask / reassembly)
    uint32_t seq_rows;               // D1.8 amendment (2026-07-05, Step-4.5 #34): rows this sequence
                                     //   contributes in THIS submission window — the per-sequence
                                     //   re-gather gate unit (seq ready ⟺ ready_rows == seq_rows). NOT
                                     //   the logical conversation length (`pos` serves that axis; decode
                                     //   is degenerate at 1 row/step). Fills the pre-existing align-8
                                     //   pad: sizeof(TokenId) stays 16 — arenas and strides unchanged.
};

struct ContribCount {                // per-row (per-token) Recombine completion counter. NOT a retained
    uint16_t expected;               //   anchor: just a counter. token done ⟺ arrived==expected.
    uint16_t arrived;
};                                   //   (no join_epoch — slot_epoch suffices; no B_RESERVED lifecycle.)

struct DataBlock {
    float*   matrix;                 // optional local cached pointer; not wire/meta authority
    uint32_t pool_id;                // terminal / work pool; matches BlockRef.pool_id
    uint32_t dblock_id;              // descriptor index inside that pool
    uint64_t matrix_offset_bytes;    // offset from the pool's HBM arena base
    uint32_t token_col_cap;          // FIXED physical row stride (allocated width); token_col_n ≤ this
    uint32_t slot_epoch;             // recycle generation; bumped on Release; BlockRef stale-check target
    int32_t  epoch_id;
    uint32_t token_row_n;            // current logical rows  — updated at claim/stamp (§5)
    uint32_t token_col_n;            // current logical cols  — updated at claim/stamp (§5)

    BlockClass block_class{BlockClass::Legacy};   // node-kind cache; Step 2 adds authoritative `uint32_t pc` (flat program index, default INVALID_PC) + makes this a cache of program[pc].node_kind
    uint16_t   layer_idx{0};                       // layer cache (weight binding); Step 2: cache of program[pc].layer_idx

    uint32_t   expert_id;            // gather key on the receiver (5b)
    cuda::atomic<uint32_t, cuda::thread_scope_device> count{0};  // local bump cursor for local regroup/fill; cross-device bump cursors require a system-scope variant at the channel/dispatch layer.
    DestRoute*    dest_route;        // per-row TRAVELLING physical route; into the dest-route arena; nullptr in Legacy
    TokenId*      token_id;          // per-row logical identity; into the token-id arena; nullptr in Legacy (D1.8)
    ContribCount* contrib_count;     // per-row Recombine counter; into the contrib-count arena
    uint8_t*      valid;             // per-row OCCUPANCY marker (byte-per-row, contention-free); Reception-only,
                                     // nullptr elsewhere; reserved inert in 5a, wired 5b; CONSUMED by regroup (does not travel)
    uint32_t      n_rows_meta;       // valid length for row-parallel dest_route/token_id/contrib_count/valid arrays

    // legacy single-op compatibility (drives BlockClass::Legacy until Step 3)
    FuncType      func_type{FuncType::MatrixSum};
    DirectiveType directive_type{DirectiveType::Standard2D};
    uint64_t request_id{0};

    cuda::atomic<BufferStatus, cuda::thread_scope_system> status{B_STALED};
};
```

`ScoreBoard.input` / `.output` become `DataBlock*` (was `TokenInBuffer*` / `TokenOutBuffer*`).
`BlockRole` is not stored on the block; it is how a **claim** wires the block into a stage (Step 3).

> **Reserved (inert) — dispatch destination table.** The ABI reserves a batch-scoped
> `ScoreBoard.recv_blocks[N_DEVICES]` + `n_recv` — the `{device → reception BlockRef}` table for the MoE
> dispatch SOP. **JobIssuer** creates the SOP-declared destination table, claims only the used reception
> `DataBlock`s (unused destinations are explicit null/unused refs), and stamps the table here at issue;
> **workers** index it by `lookup(expert→device)` and `WriteRemote` at a static offset; the **sending
> device's SBW** flips each used entry `B_READY` on local completion (sender-local; zero remote atomics).
> It is **batch-scoped (on `ScoreBoard`), not a per-`Job` field** — a per-`Job` table would duplicate
> `|dests|` refs across every JobQueue slot; workers reach it via `j.sb`. Inert (`nullptr`/`0`)
> until **5b** wires the dispatch SOP — see
> [../phase5b/DESIGN_step3_token_mixer_dispatch_simple.md](../phase5b/DESIGN_step3_token_mixer_dispatch_simple.md)
> and [../phase5b/DESIGN_step4_expert_regroup_ffn_simple.md](../phase5b/DESIGN_step4_expert_regroup_ffn_simple.md).
> This is the
> **only** dispatch-driven addition to the frozen Step-1/3 ABI; everything else is 5b SOP logic or the
> freeze-gate `FencedPeerStore` comms primitive.

### Concise layout

```
DeviceSubstrate
  ├─ Pool[terminal]
  │   ├─ DataBlock descriptors[N_TERMINAL]
  │   ├─ matrix_arena: one big HBM allocation
  │   ├─ DestRoute sidecar arena
  │   ├─ TokenId sidecar arena
  │   └─ ContribCount sidecar arena
  │
  └─ Pool[work]
      ├─ DataBlock descriptors[N_WORK_SLABS]
      ├─ matrix_arena: one big HBM allocation
      ├─ DestRoute sidecar arena
      ├─ TokenId sidecar arena
      └─ ContribCount sidecar arena
```

> **Terminal-pool regime.** The terminal regime has two claimable roles — model entry and model exit.
> Model-entry rows carry travelling sidecars stamped by the feeder; model-exit rows need only the
> sidecars required by the program edge that consumes them. The diagram shows the uniform substrate
> shape; implementation notes track any legacy in/out split used while the flat program is being wired.

Ownership vocabulary:
```
Pool.matrix_arena = whole allocation
DataBlock         = per-slot descriptor over one arena slice
BlockRef          = travelling/logical reference to one slot/row
```

`BlockRef` is the implementation form of the Overview's travelling return address. `DestRoute.dest` is the
Recombine destination ref (origin device for a zig-zag return, or a forward device); the type is generic
because the same reference shape is also useful for peer writes, host staging, future next-hop routes, and
stale-recycle checks.

## 3. Allocation strategy

- **One `DataBlock` type, two physical pools** (D1.1): a small **terminal pool** (pinned-mapped-DRAM
  meta, host I/O) and a **HBM work pool** (everything internal + `Reception`). Each pool is its own
  descriptor array `DataBlock <pool>_blocks[N]` + `pool[]` pointer array; `BlockRef.pool_id` selects the
  pool. The HBM payload is allocated as one contiguous arena per pool, then each `DataBlock` descriptor
  is hand-initialized with `{pool_id, dblock_id, matrix_offset_bytes, matrix = arena + offset}`. The
  stable arena base + offset satisfies the Step-5 peer address map without requiring one `cudaMalloc` per
  block. **Terminal** descriptors are **batch-sized** (`BUFFER_SIZE`; the host delivers a whole batch);
  **work** descriptors are **slab-sized** (`SLAB_ROWS`, §3b) so MoE per-expert regroup is the common
  case and re-batching is exercised continuously.
- **All pool sizes are compile-time constants (decided 2026-06-18).** Prefill-only + stateless →
  every block is short-lived, so the substrate is **fixed-size**, not dynamically grown. In
  particular the **pipeline-terminal pool** (host-facing model input/output, pinned-DRAM meta) has a
  **fixed compile-time count** — exactly like today's `N_TOKEN_BUFFER` — which *defines the max
  concurrent pipeline terminals*. Tune by changing the constant, not at runtime.
- **HBM work-pool size** is governed by the admission budget (§3d): in the uniform-demand view,
  `N_WORK_SLABS ≥ K_max × per_batch_demand` is the original sizing intuition; the **live formula is the
  frozen `free = N_WORK_SLABS − Σ reserve_peak[remaining] − Σ carve-outs`** (Step-2 §5.7.1, D2.28) —
  `K_max × per_batch_demand` is its uniform-demand degenerate case. Size for the **MoE** profile (the
  first client) so a useful number of expert-FFNs run concurrently, with the load-time "≥1 expert-FFN
  fits" floor (now `cap_work ≥ combine_M_sop + one local reserve_peak`, §5.9.4). Dense then under-utilizes
  (idle HBM, acceptable). Implementation notes carry the concrete constants.
- **Dest-route arena** (per pool): allocate `DestRoute[N_blocks * rows_cap]` where `rows_cap` is the
  pool's block row capacity (`N_BATCH_ROW` terminal, `SLAB_ROWS` work); `block.dest_route` points at
  `arena + dblock_id * rows_cap`. Writers stamp entries on the movement edges that create or regroup
  rows. **D1.2** resolved → side arena.
- **Token-id arena** (D1.8, per pool): sibling allocation `TokenId[N_blocks * rows_cap]`;
  `block.token_id` points at `arena + dblock_id * rows_cap`. Same SoA shape as the dest-route arena
  (row-parallel to `matrix`). The feeder stamps globally unique `seq_id` + `pos` at model ingest;
  Recombine sums each token's contributions and the next attention reads identity from `seq_id`. Internal
  FFN slabs (`ExpertGrouped`) carry `dest_route` (the Recombine destination ref) and `token_id` (so the
  per-sequence fire signal is computable).
- **ContribCount arena** (D1.15, per pool): sibling allocation `ContribCount[N_blocks * rows_cap]`
  (row-parallel, same shape as the dest-route/token-id arenas); `block.contrib_count` points at
  `arena + dblock_id * rows_cap`; `n_rows_meta` is its length too. It is a per-token completion counter,
  **not** a retained-anchor — there is no `JoinMeta`/`B_RESERVED`/`RetainPolicy`.
- **Valid (occupancy) arena** (per pool): sibling allocation `uint8_t[N_blocks * rows_cap]`;
  `block.valid` points at `arena + dblock_id * rows_cap`; `n_rows_meta` is its length too. Zero-init at
  claim. **Reserved inert in 5a**; the 5b dispatch writer sets `valid[r]=1` as it stores row `r` (one
  writer per static slot → no CAS), and the regroup reads it to pack. **Byte-per-row, not packed bits**,
  so adjacent-row writers never share a word.

### Permutation — `MoveRow` + the sidecar registry (core primitive)

Any regroup/pack moves a row from one slot to another. The **carry is core-owned**, not per-op: the
substrate provides `MoveRow(dst, dst_pos, src, src_pos)`, which copies the `matrix` row **and every
registered travelling sidecar** under one index. The sidecar set is a substrate-owned **registry**
(`{ptr-offset-in-DataBlock, elem_size}` per sidecar: `dest_route`, `token_id`, `contrib_count`, …),
so adding a travelling sidecar later auto-participates with **no WorkerOp edit**. This generalizes the
earlier per-op "sidecar preservation" convention into one primitive.

- **One index, all arrays.** Misaligning matrix vs sidecars would pair a row's payload with the wrong
  metadata; `MoveRow` makes that impossible.
- **`valid` does not travel.** It is the *driver* of the permutation (which source rows to pack), not a
  passenger — deliberately **absent** from the registry. After a pack the dense destination needs no
  occupancy marker: `dst.token_row_n = dst.count = popcount(src.valid)` (dense-prefix invariant
  restored). `Reception` is the **sole sparse block class** (the static-offset dispatch target); every
  other block obeys the dense-prefix invariant.
- **Layering.** `MoveRow` + the registry are **TAPID core** — they read core-owned sidecar layout, so no
  SDK composition could keep the carry sidecar-complete across future sidecar additions. The regroup
  *policy* that calls it (key extraction, slab selection, the row loop) is an **SDK WorkerOp**, not core
  — e.g. the MoE `LocalScatter`/`RegroupByExpert` exemplars (Step 4; phase 5b).

### Address resolution — slot refs are the public currency

Wheels pass **logical substrate references**, not arena bases, offsets, or raw pointers. The substrate
owns address decoding for every path:
```cpp
DataBlock* ResolveBlockMeta(BlockRef ref);
void*      ResolveBlockMatrix(BlockRef ref);
float*     ResolveRowPtr(BlockRef ref, uint32_t col = 0);
```

Resolution is uniform:
- **local device**: `ref.device_id == this_device` → local pool descriptor + local arena base;
- **P2P**: `ref.device_id == peer` → peer pool descriptor + peer-mapped arena base;
- **host I/O**: the host/device-agent resolves the same `{device,pool,block,row,epoch}` against its
  per-device table before copying.

`DataBlock.matrix` may exist as a local cached pointer for convenience, but it is never the durable
wire/meta authority. `BlockRef + substrate resolver` is the authority. This keeps policy code modelled
in slots while the substrate hides whether the final address is local HBM, peer-mapped HBM, or a
host-staged path.

**Stale-ref + stride rules (the two things the resolver depends on).**
- **Recycle guard:** `Release` bumps the descriptor's `slot_epoch`. Every resolve/return compares
  `ref.slot_epoch` against `block.slot_epoch` and **rejects a mismatch** — a logical ref to a since-recycled
  slot resolves to nothing, not to whoever now holds the slab (this is why a travelling `DestRoute.dest`
  is safe against in-flight recycling).
- **Row stride:** addressing uses the slab's **fixed physical column width** `token_col_cap` (allocated
  stride, constant per pool / size-class), never the dynamic `token_col_n`:
  `ResolveRowPtr = arena_base + matrix_offset_bytes + row_id·token_col_cap·elem + col·elem`.
  `token_col_n` is only the valid logical extent (`≤ token_col_cap`); kernels iterate `[0, token_col_n)` but
  stride by `token_col_cap`. (`token_col_cap = BUFFER_SIZE / (rows_cap · elem)`.)
- **Single-shot peer decode (no remote descriptor read).** Because work slabs are **uniform compile-time
  size** (`SLAB_BYTES = SLAB_ROWS · token_col_cap · elem`), a peer address is pure arithmetic from the
  `BlockRef` alone: `peer_arena_base[dev,pool] + dblock_id·SLAB_BYTES + row_id·token_col_cap·elem`. The
  direct-P2P write path needs **one** decode — a per-`(dev,pool)` arena-base table lookup + the
  arithmetic — and **never reads the remote descriptor**. `matrix_offset_bytes` on the descriptor is just
  a local cache of `dblock_id·SLAB_BYTES`; the canonical compute uses the constant, so no chained lookups.

## 3b. Sizing & the slab allocator (decided 2026-06-16)

The acquisition interface — **not** addressing — is the only indirection installed now. All
acquisition goes through:
```cpp
DataBlock* Claim(BlockClass c, uint32_t rows);   // uniform small slab (SLAB_ROWS); bucketed multi-class later
void       Release(DataBlock*);                  // → free-list of its size-class
```
Because `Claim` always returns a **contiguous** `matrix`, swapping the allocator later is a pure
allocator change with **zero kernel/gather/comms impact** (no resolver, no page table — the addressing
surface never moves). Kernels keep flat `matrix[row*N+col]`.

**Why slab, not buddy/paging (refactor-risk answer).** The MoE gather's two design rules make slabs
**uniform**, which removes all allocator dynamism:
- **`max_batch` hard cap + overflow→next-window** (5b MoE dispatch/combine realization) → every `ExpertGrouped` slab is the same
  size → a plain **free-list, atomic pop/push, zero external fragmentation**. No grow → no paging.
- **Short slab lifetime** (gather→FFN→free, one pass) → **free the whole slab**; the unfilled tail
  `[count, max_batch)` is held briefly then released wholesale → **no partial-page return**, no bitmap,
  no coalescing.

So **buddy buys nothing here** (sizes are uniform); keep buddy / true scattered-paging for **KV-cache
(5b)**, where growth is genuinely unbounded. The free-list *is* the distributor: `Claim`/`Release`
are atomic pop/push by any worker/JobIssuer, **local**. A thread/daemon is
only warranted for buddy-coalescing or partial-return — both deferred.

**v1 has no separate free-list structure.** A "free" block is simply one in `B_CLEANED`; `Claim(c, rows)`
= `FetchBuffer` scanning the pool for `B_CLEANED` and CAS→`B_FILLING`, and `Release` flips back to
`B_CLEANED`. That status-CAS-scan **is** the distributor for local claims; no central allocator or daemon.
An explicit index free-list is only the later bucketed-slab optimization (the `Claim`/`Release` signature
is unchanged when it lands).

**Cross-device ingress is NOT generic peer-CAS-scan (superseded 2026-06-30).** The two parenthetical
remarks above ("a remote sender pops from the peer's free-list" / "a peer scans + CAS-claims the peer
pool = the Step-5 cross-device claim") described the original device-edge model and are **superseded** by
Step-2 §5.8 (D2.29–D2.31): the receiver **pre-claims** a pinned `recv_blocks[]` ring slot per
`(sender, receiver)` lane; the sender writes into that reserved slot (`FencedPeerStore`) and decrements a
**sender-local mirror** credit — the sender never scans or CAS-claims a slot in the peer's pool, and there
is no remote atomic. See [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §5.8.1.

**Step-1 slab size — start SMALL on purpose (decided 2026-06-18, D1.6).** The uniform work-slab is
sized `SLAB_ROWS = N_BATCH_ROW / N_EXPERTS` — the per-expert row count under *perfectly balanced*
routing — with a **sufficient slab count** to hold the working set (a dense batch then spans
`N_EXPERTS` slabs; a balanced MoE expert ≈ 1 slab). Deliberately small: it makes **re-batching real and
frequent from day one**, stress-testing regroup / packing / sidecar-preservation instead of hiding it
behind large blocks. `SLAB_ROWS` rides the chosen batch size — pick a reasonably large `N_BATCH_ROW` and
each slab stays GEMM-efficient; the exact `SLAB_ROWS` / slab-count is settled by **robustness sweeps**,
not a fixed guess. Bucketed multi-class slabs stay a free, later swap (the `Claim`/`Release` interface is
unchanged).

### Token sidecar policies + Recombine (contribution gather)

TAPID keeps physical placement and logical identity separate:
- `TokenId{seq_id,pos}` answers "which token is this?" `seq_id` is globally unique; `pos` is logical
  sequence position for RoPE, masking, and output order.
- `DestRoute{BlockRef,...}` answers "where should this physical row go next?" `BlockRef` includes
  `device_id`, `pool_id`, `dblock_id`, `row_id`, and `slot_epoch`, because a fixed pre-allocated block can
  be recycled while an old remote result is still in flight.

**Recombine** is the generic substrate mechanism (formerly "DataCombination / home-return"). A branch does
not produce "the final row"; it produces a **contribution** carrying `{value, scale, branch_id, key, slice}`
where `key` is a `seq_id`/`DestRoute`/tile id. A **Recombine SOP** gathers the contributions for a key and
**sums** them into an output `DataBlock`, then publishes it `B_READY`. There is **no retained-anchor
substrate** — no `JoinMeta`, no `RetainPolicy`, no reserved status:
```
contribution carrier:  B_CLEANED --claim sink--> B_FILLING --SBW publish--> B_READY  (an ordinary block)
recombine accumulator: B_CLEANED --claim sink--> B_FILLING (sums arriving contributions over the gather
                       window; invisible to source/sink claims while filling) --SBW publish--> B_READY
```
The accumulator is an ordinary `B_FILLING` sink: `B_FILLING` already means "in-write, not claimable", so it
lingers safely across the gather window with **no new status**. Its scoreboard `expected` = the key's
contribution count (data-dependent, stamped from the routing histogram — Step 3 M3); SBW flips it `B_READY`
when `finished == expected` (or window-close). `slot_epoch` guards stale returns to a recycled slot; the
window-close abort policy for a contribution that never arrives is owned by the Recombine SOP (Step 3).

**One mode; "return home" vs "forward" is destination addressing only.** The combine producer stamps the
output device from `DestRoute`: origin device = a program **zig-zag** path (`A→FFN→A`), a downstream device
= forward flow. Same SOP, same substrate; the deployment program picks the destination. So the substrate
carries **no** `ResidentHome`/`TravellingIdentity` distinction and **no** retained lifecycle.

**Firing granularity.** Contributions are **per-token** (a token's top-k expert outputs). The
**attention boundary fires per-sequence** — a sequence enters the next attention only when **all its
tokens** have completed Recombine; a per-`DataBlock` "all rows `B_READY`" fire is *wrong*
(partial/mixed sequences). The substrate support for this is the per-token `ContribCount{expected,
arrived}` counter sidecar (+ arena) and the SOP-capability hooks (`CombineRule`, `ReadyEmitSelector`,
gather/scatter/`OutputPcPolicy`). The per-sequence `remaining` counter is routing-derived BatchContext
state owned by the re-batch SOP, not persistent `DataBlock` state.

> **Reduction (Windowed) combine hooks (Step-2 §5.9, 2026-06-30).** The windowed Attn-combine SOP rides
> these **existing reserved-inert** sidecars — **no new `DataBlock` field**: `valid` drives **real-time
> source drain** (combine clears `valid[r]` as it places row `r`; `popcount(valid)==0` ⇒ SBW `CLEAN`s the
> source **and restores the sender's cross-device recv-budget**), extending `valid` from "consumed wholesale
> by the GatherGroup regroup" to "decremented per-row under partial consume"; `contrib_count` drives **sink
> completion** (`arrived==expected` → emit `B_READY`); a partial source at window-close rolls back via
> `OutputPcPolicy::RecirculateCurrent` while a partial sink **stays a retained `B_FILLING` sink**. Combine
> is **lossless** — never `B_DROPPED`. See [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §5.9.

MoE TopK is the first Recombine client: `key = seq_id`/`DestRoute`, `expected = top_k (+ shared/residual)`,
op = weighted sum (`gate * expert_out` + residual/shared). TP uses the same path: `expected = tp_degree`,
`branch_id = partition id`, op = sum or slice-assemble+sum. The substrate never names `top_k` or TP; those
are Step-3 `CombineRule`/deployment parameters.

**Transport — correctness-first (5b MoE dispatch/combine).** A remote contribution reaches the destination by the
remote worker **bulk-writing a contribution block** that the destination-side Recombine SOP **sums
locally**; a direct **remote atomic-add** is a **later optimization**, not the baseline. All cross-token
state mutation happens on the owning device.

### MoE-layer DataBlock classes (bulk-send/local-regroup dispatch, 5b)

Vocabulary note: Step 1 seeds only the substrate enum/namespace (`BlockClass::Legacy` today). Step 2/3 + 5b
register concrete node kinds and logical DataBlock classes such as `Reception`, `ExpertGrouped`, and
`ContribBlock` in that reserved namespace. Pipeline node kinds (`Route+Dispatch`, `GatherGroup`,
`ExpertFFN`, `Recombine`) and logical carrier classes (`Reception`, `ExpertGrouped`,
`ContribBlock`) are different axes even when both are encoded with the same `BlockClass` value space.

| class | size | role | lifetime |
|---|---|---|---|
| `Reception` | **bucketed** to the bulk-send count | mixed-expert ingress (one per sender→device send); flips `B_READY` per arrival | short (until regroup) |
| `ExpertGrouped` | **uniform `SLAB_ROWS` = N_BATCH_ROW/N_EXPERTS** (`max_batch` fill cap) | per-active-expert regroup target + FFN input; `count` = local fill | short (until FFN done) |
| boundary / scratch / pinned | per `dim_rule` | the Step-1/3 roles | per pass |

(**D1.6 resolved 2026-06-18:** at `SLAB_ROWS = N_BATCH_ROW/N_EXPERTS`, `N_LOCAL_EXPERT_PER_DEVICE` (=32)
slabs cost ≈ one batch of HBM, so pre-allocating one slab per local expert and resetting `count` per
window is affordable — skips the free-list for the grouped stage. Revisit only if routing imbalance
forces many overflow windows.)

## 3c. Meta location — unified type, per-pool placement (decided 2026-06-17)

The unification keeps **one `DataBlock` struct + one state-machine**, but the **meta struct array is
allocated per pool** in the right memory. The boundary follows participation in the status handshake:

| pool | meta struct | data `matrix` | who flips status |
|---|---|---|---|
| **terminal** (model entry/exit: layer-0 input, final output) | **pinned-mapped DRAM** (`cudaHostAllocMapped`) | HBM | **host** + device |
| **work** (per-layer intermediates, scratch, pinned residual, `Reception`, `ExpertGrouped`) | **HBM** (globally P2P-enabled) | HBM | local **or peer** device (system-scope atomic over NVLink) |

Rule: **meta in pinned DRAM iff the host participates in that block's status handshake; else HBM**.
That keeps host-boundary status zero-copy and keeps internal GPU-only metadata off PCIe. **Data is
always HBM.** Since all HBM is globally P2P-enabled cluster-wide, `Reception` needs **no distinct meta
regime** — a peer device CAS-claims/flips an HBM block's `thread_scope_system` status over NVLink
exactly as a local writer does. So there are **two physical pools, not three**: terminal (DRAM meta)
and work (HBM meta).

**The DRAM pool is tiny.** SOP outputs are normally internal intermediates (HBM); the host only
touches the **model entry** and **model exit**. So **meta-location = terminal-vs-internal**, which the
**Pipeline already knows**: the successor edge is `TERMINAL` (→ claim sink from the small DRAM output
pool) or internal (→ HBM work pool). Meta-pool selection **rides the Step-2 output-PC stamp** — no new
decision point; layer L→L+1 stays HBM, only the final layer crosses to DRAM. The status atomic stays
`thread_scope_system` for both boundary regimes; scratch may use device-scope (it is touched only at
claim/release — the per-tile ping-pong dependency runs on scoreboard stage-counters, not block status).

## 3d. Admission credit — pipeline-wide deadlock-freedom (decided 2026-06-17)

Serialized claims (§4) stop the concurrent-claim race, **not** the pipeline-wide deadlock: each
in-flight batch holds ≥1 **pinned** residual (whole life, to Combine) + a transient block-set; under
unbounded admission, in-flight batches exhaust the pool → no batch can claim a sink to advance →
deadlock, and drain-priority is helpless (nothing completes to free anything). The fix is **admission
credit** (don't start what you can't finish):

```
K_max = min over pools p:  floor( (cap_p − reserve_p) / per_batch_demand_on_p )

dense:  per_batch_demand = n_pinned + (n_pingpong scratch + sink)
MoE:    per_batch_demand = n_pinned + E·grouped_in + W·(n_pingpong scratch + sink)
```
`E` = active local experts per batch (≤ `N_LOCAL_EXPERT_PER_DEVICE`); `W` = experts run concurrently
(≤ E). **An expert is a full FFN**, so it carries the *same* ping-pong depth as a dense layer — that
per-expert scratch is the `W·(…)` term (do **not** count an expert as one storage slot). All `E`
regrouped inputs coexist (regroup produces them together), then FFNs run `W`-at-a-time; balanced routing
makes `E·grouped_in` ≈ one batch of rows.
- **Binding pool = the HBM work pool** (holds the pinned residual + intermediates). `Reception` /
  `ExpertGrouped` are **separate size-classes (reserve carve-outs) inside that pool with their own
  backpressure** → as `reserve` they don't fight the credit. So admission governs only the per-batch
  **pipeline** blocks.
- The admission budget is **computable from the loaded program** (Pipeline path × SOP block-sets), not
  guessed; the scalar `K_max` is the uniform-demand summary of that budget.
- **Two mechanisms, two jobs:** admission credit = **safety** (deadlock-freedom); PC drain-priority =
  **liveness/latency** (push completions so credits free fast). Distinct.
- **Mechanics:** a device atomic `credits` budget. In the uniform-demand bootstrap, JobIssuer admits a
  **stage-0 source** only on `credits.fetch_sub` (>0), and SBW on **batch-complete**
  `credits.fetch_add(1)`. Step-3 M2 refines this to the actual per-SOP block-set decrement
  (`credits -= n_pingpong + n_pinned + n_sink`) and batch-complete return. Self-balancing:
  completion → free budget → admit/claim more work. Single admitter (JobIssuer) → no admit race beyond
  the atomic.
- **Load-time assertion:** `cap_p − reserve_p ≥ per_batch_demand_p` for every pool, else `K_max = 0`
  → the program can't fit this HBM → **config error at Pipeline load**, not a runtime hang.
- **Deadlock floor (MoE).** Liveness needs ≥ **one** full expert-FFN set to fit alongside the batch's
  held state: `cap_work − reserve ≥ n_pinned + E·grouped_in + 1·(n_pingpong + sink)`. If it fits,
  experts drain serially (`W = 1` worst case) → batch completes → frees → next admitted. The
  `K_max ≥ 1` assert turns a too-small pool into a config error, not a hang.
- **The admission budget is the mode knob.** Dense paths claim fewer pipeline blocks → the budget admits
  more concurrent batches; MoE paths claim ~`E×` more block capacity → the budget admits fewer concurrent
  batches = **throughput drop, not deadlock**. In the uniform-demand shorthand this appears as high/low
  `K_max`; the implementation contract is the per-pool block-set budget. Switching dense↔MoE never
  repartitions memory. More MoE concurrency = a bigger compile-time `cap_work`, nothing else.

> **Refined 2026-06-25 (Step-3 M2).** The credit is realized as a **per-pool free-pipeline-block budget**
> decremented by the **actual SOP block-set size** at the all-or-nothing claim
> (`credits −= n_pingpong + n_pinned + n_sink`), returned on batch-complete — **not** a per-batch scalar.
> This handles **heterogeneous per-SOP demand** (attention vs FFN nodes) exactly; the scalar `K_max` above
> is the uniform-demand special case, and the load-time floor becomes "`cap−reserve ≥ the largest single
> SOP block-set`". Step-2 may wire a scalar stub as bootstrap; Step-3 wires the per-block budget. See
> [DESIGN_step3_sop.md](DESIGN_step3_sop.md) §8 M2.

> **Superseded 2026-06-30 (Step-2 §5.6 + §5.7).** The scalar admission credit (`credits` / `K_max` /
> `K_MAX_STUB`) is replaced by **all-or-nothing working-set reservation** (Step-2 §5.6.2) plus a **dynamic
> work-pool budget** `free = N_WORK_SLABS − Σ reserve_peak[remaining] − Σ carve-outs`, decremented **once at
> `term_in` admission** by the suffix-max peak and returned at terminal — *not* a per-SOP scalar (D2.17,
> D2.28). The "decrement by block-set at each claim" wording above is reconciled to **reserve-the-peak at
> entry; mid-pipeline SOPs index the pre-reserved `ReservedSet`, never a new global claim**. The load-time
> floor holds but **gains a combine carve-out term**: `cap_work ≥ combine_M_sop + one local reserve_peak`
> (Step-2 §5.9.4). Cross-device receive buffers are a **separate** budget (the `recv_blocks[]` ring depth,
> Step-2 §5.8), not part of this work-pool credit. See [DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md)
> §5.7–§5.9, D2.27–D2.34.

This makes stage-0 starvation a non-issue: stage-0 only competes for a credit, which only a completion
frees — no separate "don't starve stage-0" rule needed.

**Step-1 scope.** Admission is a **pipeline phenomenon, not a buffer one** — nothing is admitted until a
Pipeline issues batches. So Step 1 only (a) sizes pools so a nonzero admission budget (`K_max ≥ 1` in the
uniform-demand view) is satisfiable and (b) reserves the inert `credits` field. The admit/release wiring
(`fetch_sub`/`fetch_add`), the budget / `K_max` compute, and the load-time assert land with the
Pipeline/SOP + bootstrap (Step 2/3, OVERVIEW §1.5). **No
admission/deadlock test at Step 1** — the Step-1 gate proves only malloc + claim/CAS + read/write
correctness. (Extreme sanity check: oversize the pools and the problem vanishes, confirming it is a
sizing/scheduling property, not a substrate-correctness one.)

## 3e. Persistent weights — logical refs over fixed capacity

Weights use the same substrate principle as activations: compile-time constants are **capacity caps**,
while the loaded model instance is described by runtime metadata. The naive v1 allocator is one large
contiguous HBM reservation plus offset/length descriptors; the ABI leaves room for multiple regions,
shards, and later paged placement.

```cpp
enum class WeightRole : uint16_t {
    AttnQ, AttnK, AttnV, AttnO,
    MlpGate, MlpUp, MlpDown,
    ExpertGate, ExpertUp, ExpertDown,
    NormScale,
};

struct WeightRef {
    uint16_t layer_idx;
    WeightRole role;
    uint16_t expert_id;     // INVALID for dense tensors
    uint16_t shard_id;      // 0 in 5a; reserves TP / sharded dense weights
};

struct TensorDesc {
    uint64_t offset_bytes;  // from WeightPool base
    uint64_t nbytes;
    DType    dtype;
    Shape    shape;
    Stride   stride;
    uint32_t owner_device;
    uint32_t desc_epoch;
};

struct WeightPool {
    void*    base;
    uint64_t capacity_bytes;
    uint64_t used_bytes;    // bump allocator in v1
};
```

The conversion surface is one substrate resolver:
```cpp
TensorDesc ResolveWeight(WeightRef ref);
```

WorkerOP wrappers and Coordination hooks pass `WeightRef`/`TensorDesc`, not checkpoint tensor names or
hardcoded `local_expert_matrices[layer][expert]` arrays. Model adapters own checkpoint-specific naming
and layout interpretation. A model is loadable when:
- required WorkerOPs are compiled and registered;
- required SOPs are registered and the Pipeline program references only registered node_kinds;
- the adapter manifest maps every required `WeightRef` to a valid `TensorDesc`;
- tensor shapes/dtypes satisfy each WorkerOP descriptor;
- `WeightPool` capacity and per-device placement constraints fit.

This is the model-agnostic boundary. Qwen3.6 can be the bring-up target without making Qwen's tensor
layout part of the runtime spine. Changing to another compatible transformer is then a manifest +
Pipeline/SOP/WorkerOP availability question; changing to an unsupported structure requires registering
new ops, not rewriting the daemons.

### Resource slots — migration foundation

Expert migration needs a provider-side place to receive weights before the routing bit is published.
Call that place a **resource slot**, not a swap slot, because the same lifecycle vocabulary can later
cover dense-weight shards or KV blocks while still allowing different allocator policies.

```cpp
enum class ResourceType : uint16_t { ExpertWeight, DenseWeightShard, KVBlock };
enum class ResourceState : uint8_t { Free, Loading, Ready, Retracting, Draining };

struct ResourceSlot {
    ResourceType type;
    ResourceState state;
    uint32_t owner_device;
    uint32_t slot_id;
    uint64_t offset_bytes;
    uint64_t capacity_bytes;
    WeightRef bound_weight;   // valid for weight resources
    uint32_t slot_epoch;
};
```

Expert migration then becomes:
```
claim Free ResourceSlot on provider
copy expert weights into slot
bind WeightRef -> slot / TensorDesc
publish ExpertLocationMap bit + epoch
```

KV cache can reuse the state names and `slot_epoch`, while using a buddy/paged allocator behind the
slot table. That avoids making the expert-specific "swap" idea the permanent substrate ABI.

## 3f. Routing/location maps — single-writer bits + minimal epochs

The current `ExpertRouterMap` idea remains the base protocol: an `expert × device` availability bitmap,
where each grant handler owns its corresponding bit. Single-writer ownership removes write conflicts
without locks. Ordered publish/retract makes the bit meaningful:
```
grant:
  copy/migrate weight
  fence/publish TensorDesc + ResourceSlot state
  set availability bit
  increment epoch(layer, expert)

retract:
  clear availability bit
  increment epoch(layer, expert)
  wait for local/inbound/issued work that targeted the old placement to drain
  reclaim ResourceSlot
```

5a adds a small consistency guard around the dynamic map: **per `(layer, expert)` epoch**, not a global
version. TAPID is designed for frequent routing changes; validating only the touched expert keeps the
stability window minimal.

```cpp
struct ExpertLocationEntry {
    uint64_t availability_bits;     // device bitset, or index into wider bitset storage
    uint32_t epoch;                 // bumped on publish/retract for this layer/expert
};

struct ExpertLocationMap {
    ExpertLocationEntry entries[MAX_LAYERS * MAX_EXPERTS_PER_LAYER];
};
```

Dispatch builds a short-lived plan from the map:
```
e0 = epoch(layer, expert)
read availability bits / choose destination
build DispatchPlan entries for this batch/window
e1 = epoch(layer, expert)
if e0 != e1: retry this expert's plan or defer those rows
```

The epoch is a snapshot-validation aid, not the primary safety mechanism. Correctness still comes from
the publish/retract order and drain contract. Safe reclaim requires: bit cleared, no not-yet-issued
local jobs for that expert, no issued local worker jobs for that expert, no inbound reception writes
for the expert, and no dispatch plan from the old epoch that can still enqueue new work.

Map taxonomy:
- `ExpertLocationMap`: persistent mutable substrate table. Coordination writes; Job Handling /
  Computation read for destination resolution.
- `DispatchPlan`: short-lived per-batch/window output of routing + histogram. SOP-owned, populated in
  5b MoE dispatch/combine realization.
- `DestRoute`: travelling per-row physical return/next-hop sidecar carrying a `BlockRef`, preserved
  under packing.
- `TokenId`: per-row logical identity sidecar (`seq_id`/`pos`); travels with the row, and `seq_id` is the
  Recombine gather key + the per-sequence fire-signal input.
- `valid`: per-row occupancy marker (`uint8_t`, byte-per-row); marks occupied rows of a **sparse**
  `Reception` block; **consumed** by the regroup, not travelling. Reserved inert in 5a.
- `MoveRow` + sidecar registry: **core** primitive carrying `matrix` + all registered travelling sidecars
  under one permutation index (§"Permutation") — the canonical sidecar-complete row move.

## 3g. Pool usage modes — one substrate, the admission-credit budget as the only knob

The work pool is **mode-agnostic storage**: fixed-size slabs + CAS claim + the `count` bump cursor.
"Dense" vs "MoE" is **not** pool state — it is a runtime *claim/fill pattern* an SOP runs over the same
slabs, and its only substrate-visible effect is the admission credit (the per-pool **block-set budget**,
§3d; the scalar `K_max` is the uniform-demand special case):
- **dense** — large-partition use: claim {source, sink, ping-pong scratch}, fill ~full slabs; **few blocks
  per batch → high concurrency** (the budget admits more batches).
- **MoE (sparse)** — many-small-slab use: regroup into `E` per-expert slabs, run each as a full FFN with
  its own ping-pong; **many blocks per batch → low concurrency** (the budget admits fewer).

Total HBM is a **compile-time constant**; slab size + slab count are compile-time; concurrency is
runtime (credits, `rt_cfg`). No mode flag lives on the block — the substrate never branches on mode.

**Pipeline advancement is out of scope here (Step 2/3).** Small slabs split one logical batch across
slabs, so a sequence can be split mid-flight and stragglers left behind — marching the pipeline only
when the *first* per-expert slab fills would add a whole batch of latency. The recovery (ready slab/batch
advances, not all; staggered steps; or better) is a **Pipeline/SOP** decision and can only be designed
once this substrate is fixed. Default placeholder: *the ready batch advances, not all batches*. Step 1
just guarantees the slabs, claims, sidecars, and `count` cursor that any such strategy needs.

## 4. CAS claim

The unified pool and future remote senders need a real CAS claim surface:
`FetchBuffer/Claim(want,set)` atomically changes a block from free/ready status to in-use/filling
status and returns exactly one claimant. Existing single-writer call sites keep the same behavior; the
CAS establishes the multi-writer contract that the Step-5 PeerWrite/channel revision relies on.

Claim serialization inside JobIssuer prevents two issue rounds from taking the same block and prevents
partial claims within one batch's all-or-nothing block-set. Admission credit (§3d) handles the separate
pipeline-wide deadlock risk caused by too many in-flight batches holding pinned/transient blocks.

## 5. Role-flip + dim update over one pool

A round:
1. Claim a **source**: CAS `B_READY → B_INUSE`.
2. Claim a **sink**: CAS `B_CLEANED → B_FILLING`.
3. Workers fill the sink (+ scratch, Step 3).
4. Scoreboard completion flips sink `B_FILLING → B_READY` and returns the source to `B_CLEANED`.
5. The sink (now `B_READY`) is the next round's source. Ping-pong within the regime's HBM work pool
   (§3c — role-flip-in-place is a *same-regime* optimization; host I/O crosses to the DRAM pool only
   at model entry/exit).

**Recombine uses no exception to this wheel.** A Recombine accumulator is an ordinary `B_CLEANED → B_FILLING`
sink that stays `B_FILLING` across the gather window (summing arriving contributions) and is published
`B_READY` by SBW on scoreboard completion (§"Recombine"). No retained/reserved status exists: JobIssuer
still fetches only `B_READY` sources and claims only `B_CLEANED` sinks, and `B_FILLING` is already invisible
to both, so the accumulator needs no special protection.

**`token_row_n`/`token_col_n` update timing (reviewer gap):** non-square, stage-varying stages mean
the same block carries different row/col counts as it changes role across rounds. **JobIssuer sets
them on the SINK at claim time** from the SOP's output shape (Step 3/`dim_rule`, Step 4); the SOURCE
keeps the counts stamped when it was a sink. In Legacy they are set once as today.

## 5b. Host channel — no new atomicity

Host↔device I/O is another coarse producer/consumer on the unified pool: claim a host-boundary block,
copy a whole matrix, and flip status. The host operates at whole-block granularity; device-side
packing/regroup handles per-token movement in the 5b MoE dispatch/combine realization. PCIe / no-P2P
device pairs reuse this host-staged path as the Step-5 channel fallback.

## 6. Implementation Boundary

File-level migration tables, current-code cross-checks, and test commands live in
[IMPLEMENT_step1_data_substrate.md](IMPLEMENT_step1_data_substrate.md). This design doc should change
when the substrate contract changes; the implementation doc can evolve as code facts or migration
ordering change before Step 1 coding starts.

## 7. Decisions Log

- **D1.1 — one type, two physical pools.** The substrate keeps one `DataBlock` type and one status
  state-machine, split into a terminal pool (pinned-mapped meta, host I/O) and a work pool (HBM meta,
  internal + reception). `BlockRef.pool_id` selects the pool; policy still comes from Pipeline/SOP.
- **D1.2 — dest_route allocation.** *Resolved: side arena (§3).*
- **D1.3 — `BlockClass` width / namespace.** *`uint16_t` reserves room; the node_kind→SOP registry is
  Step 3; `MAX_BLOCK_CLASS` is fixed in Step 2 (§ Step-2 doc).*
- **D1.4 — distinct remote-fill status** (`B_REMOTE_FILLING`)? *Defer to the Step-5 PeerWrite/channel revision.*
- **D1.5 — pool sizing.** All pool sizes are compile-time constants (prefill-only + stateless →
  fixed-size substrate). `N_WORK_SLABS` is sized for the MoE profile (§3/§3d) and finalized with Step 3's
  per-SOP block-set; Step 1 picks a safe lower bound. Terminal count = max concurrent pipelines.
- **D1.6 — work-slab size & `ExpertGrouped` allocation (resolved 2026-06-18).** Step 1 uses a **uniform
  SMALL slab** `SLAB_ROWS = N_BATCH_ROW / N_EXPERTS` (balanced-routing per-expert rows) with a
  sufficient slab count — deliberately small so re-batching is frequent and the regroup/packing path is
  stress-tested from day one (§3b). At that size, pre-allocating one slab per local expert
  (`N_LOCAL_EXPERT_PER_DEVICE`) is affordable. Bucketed multi-class slabs stay a free, later swap.
- **D1.7 — admission credit (resolved 2026-06-17; refined 2026-06-25 by Step-3 M2; superseded 2026-06-30
  by Step-2 D2.27/D2.28).**
  Pipeline-wide deadlock-freedom needs an admission budget (§3d); claim serialization + all-or-nothing
  block-set claim alone are **insufficient** against held-pinned accumulation. The device `credits` atom is
  computed from the loaded program; scalar `K_max` is only the uniform-demand shorthand. **Live mechanism:**
  the `free` counter + `ReservedSet` ledger ([DESIGN_step2_pipeline.md](DESIGN_step2_pipeline.md) §5.7) —
  this entry's insight (an admission budget is required) stands, the scalar-credit realization does not.
- **D1.15 — Recombine: drop the retained anchor, keep the completion counter (resolved 2026-06-25;
  supersedes the 2026-06-23 retained-Join reservation).** Combine = gather + sum into an ordinary
  `B_FILLING→B_READY` sink whose scoreboard `expected` = the key's contribution count (Step-3 M3).
  **Removed from the substrate (retention machinery):** `BlockRole::Join`, `RetainPolicy`, `JoinMeta` (the
  retained-accumulator-with-status form), `join_epoch`, and the `B_RESERVED`/`B_JOINING` statuses.
  **Kept in the substrate (counter + SOP-capability):** the per-token `ContribCount{expected, arrived}`
  sidecar (+ field + arena), and the SOP hooks `CombineRule` / `ReadyEmitSelector` /
  gather-scatter-`OutputPcPolicy`. "Return home" vs "forward" is destination addressing (`DestRoute`),
  not a substrate mode — `ResidentHome`/`TravellingIdentity` leave the substrate.
- **D1.12 — dense/MoE = admission-budget demand, not pool state (resolved 2026-06-18; refined
  2026-06-25 by Step-3 M2; the "per-pool block-set budget" mechanism below is superseded 2026-06-30 by
  Step-2 D2.27/D2.28's `free` counter + `ReservedSet`, reserved-at-peak rather than decremented-per-claim).**
  An expert is a full FFN, so MoE per-batch demand carries an expert fan-out ×
  ping-pong term (§3d), ~`E×` dense. The substrate stays mode-agnostic (fixed slabs + `count`); mode's only
  runtime effect is how much of the per-pool block-set budget each SOP claim consumes. Fixed compile-time
  total → dense admits more concurrent work, MoE admits less (throughput drop, not deadlock); in the
  uniform-demand shorthand this is high/low `K_max`. The load-time floor remains "≥1 expert-FFN fits."
  Throughput recovery (advancement strategy) is Step 2/3.
- **D1.13 — HBM arena + logical descriptors (resolved 2026-06-18).** Matrix payloads are allocated as
  one contiguous HBM arena per pool. Each `DataBlock` is a logical descriptor over a stable arena slice
  (`pool_id`, `dblock_id`, `matrix_offset_bytes`, `matrix = arena + offset`), hand-initialized during
  bootstrap. This avoids N independent matrix allocations while preserving flat contiguous GEMM input
  per claimed block.
- **D1.14 — substrate-owned address decoding (resolved 2026-06-18).** Wheels and sidecars carry
  `BlockRef`, not raw arena bases/pointers. The substrate resolver maps `BlockRef` to local, peer, or
  host-staged addresses. `DataBlock.matrix` is an optional local cache, not the authoritative address.
- **D1.8 — per-token identity side array (resolved 2026-06-18).** Add `TokenId{seq_id, pos}` as a
  row-parallel logical-identity side array (sibling to the dest-route arena). `TokenId` travels with the
  row; `seq_id` is the Recombine gather key and the input to the per-sequence attention fire signal
  (Step 3). Feeder and regroup/dispatch edges populate it. (Per OVERVIEW §1.1.1 / D12.)
- **D1.9 — weight substrate boundary (resolved 2026-06-18).** Core uses compile-time capacity caps plus
  runtime `WeightRef -> TensorDesc` manifest resolution. Qwen specifics live in the adapter/manifest,
  not daemon code. `shard_id` reserves TP without implementing TP in 5a.
- **D1.10 — resource slots (resolved 2026-06-18).** Expert migration receives weights into a typed
  `ResourceSlot` (`Free/Loading/Ready/Retracting/Draining`) before publishing the route bit. The name is
  broader than swap slot so dense shards and KV blocks can reuse the lifecycle vocabulary later.
- **D1.11 — expert-map consistency (resolved 2026-06-18).** Use single-writer availability bits with
  ordered publish/retract, plus per `(layer, expert)` epoch for minimal dispatch snapshot validation.
