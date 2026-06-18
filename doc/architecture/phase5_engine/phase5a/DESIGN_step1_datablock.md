# Phase 5a · Step 1 — Unified DataBlock pool

**Depends on:** nothing (foundation). **Status:** not started.

## 1. Scope

Collapse `TokenInBuffer` + `TokenOutBuffer` **and the intermediate scratch ring (`ibuf`)** into one
**`DataBlock`** type, managed as a single per-device pool, claimed by status, with **roles**
(SOURCE / SINK / SCRATCH / PINNED) assigned per issue round rather than baked into the type. Make the
claim **CAS** so multiple writers (later: remote senders) are race-free. Add the fields the rest of
5a needs: the program counter `(class, layer)`, the `expert_id` tag, the per-row **back-route map**
pointer (travelling return address), and the per-row **token-identity** side array (resident
positioning — `seq_id`/`pos`).

**Layout law — Struct-of-Arrays.** `matrix` is the *only* contiguous data plane: row `r` = token `r`'s
vector, packed dense from 0, so a batch is a real matrix `[token_row_n × token_col_n]` for one GEMM
(`matrix[r*C + c]`). **No per-token metadata is interleaved into `matrix`** (that would break the
leading dimension). All per-token meta lives in **row-parallel side arrays keyed by `r`**: the
back-route entry (travelling) and the token-identity entry (resident). "Dynamic batch" = a dense valid
prefix `[0, token_row_n)` of a fixed-capacity slab; contiguity is re-established at each regroup by
**packing** (Step 8 `LocalScatter` pops a dense slot via the `count` cursor, carrying the row's side
arrays under the same permutation).

This step is **structures + the fetch/claim mechanism only.** Pipeline/SOP semantics (who sets
`class`, the block-set an SOP claims, the transitions) arrive in Steps 2–3; here `class`/`layer` are
inert carried fields with a `Legacy` default so the *existing* single-op flow keeps working.

### Why merge `ibuf` in (decided 2026-06-16)
`ibuf` ([device_config.cuh:59](../../../../include/device_config.cuh)) is today a **device-global ring
of `MAX_BARRIER_FREE_DEPTH+1 = 3`** scratch buffers, modulo-indexed by stage
([scheduler_daemons.cu:408,413](../../../../src/scheduler_daemons.cu)). Keeping it separate forces a
second sizing scheme (it is fixed `MATRIX_BYTES` square) and **collides across concurrent SOPs**
(one global ring). Merging fixes both: scratch becomes DataBlocks an SOP **claims per-batch** (sized
by `dim_rule`, Step 4), isolated per scoreboard. Ping-pong is unchanged in mechanism — the modulo
index just runs over the **claimed** scratch blocks instead of the global ring
(`ibuf[stage%3]` → `claimed_scratch[stage % n_pingpong]`). The **residual** case (original token
vector survives MoE into Combine) becomes a **PINNED** role: the SOURCE block held, not recycled,
until Combine reads it — a lifetime flag, no new mechanism.

The per-SOP block-set sizing + claim discipline lives in **Step 3** (it needs the SOP). Step 1 only
makes the pool + roles + CAS exist.

### In scope
- `DataBlock` struct (replaces the two buffer structs **and** the role of `ibuf`).
- **One struct + one state-machine, allocated as per-regime pools** (§3c): pinned-mapped-DRAM meta for
  the host-I/O pool, HBM for internal + `Reception`; data `matrix` always HBM. Replaces `ti[]`/`to[]`/`ibuf[]`.
- `FetchBuffer` → `compare_exchange` claim.
- Role-flip on completion via status transitions (within a regime's pool, §5).
- `BlockRole` tag (SOURCE/SINK/SCRATCH/PINNED) carried on the claim wiring (the *roles* exist;
  the *block-set computation* is Step 3).
- **Admission-credit atomic** (§3d) — `K_max` gate so the unified pool can't pipeline-deadlock.
- Back-route arena reserved + allocated; field on the block (`nullptr` in Legacy; Step 8 populates).
- `DeviceConfig` migration (see §6) + `BatchContext` disposition (see §7).
- Keep the existing single-op e2e green on the new type.

### Out of scope (later steps)
- Block-set sizing + all-or-nothing claim per SOP (Step 3).
- Meaning of `class`/`layer` transitions (Step 2).
- Remote/peer claim + system-scope fence (Step 7 — the CAS lands here; the fence does not).
- Dispatch populating the back-route map (Step 8).
- Sizing the scoreboard finished-arrays from `dim_rule` (Step 4 — see §8 for why 1–3 don't break).

## 2. The `DataBlock` type (proposed)

```cpp
enum class BlockClass : uint16_t { Legacy = 0 /* 5b/5c add AttnIn, NormRoute, ExpertIngress, ... */ };
enum class BlockRole  : uint8_t  { Source, Sink, Scratch, Pinned };

struct BackRoute {                   // per-row TRAVELLING return address, for Combine scatter-home (Step 8)
    uint64_t batch_id;               // client/correlation key (was per-buffer request_id; renamed per taxonomy)
    uint32_t src_device;             // = home_device
    uint32_t src_row;                // = home_row
    uint32_t kv_loc;                 // reserved for decode (5b+); 0 in prefill
};

struct TokenId {                     // per-row RESIDENT logical identity (positioning); D1.8
    uint64_t seq_id;                 // which sequence
    uint32_t pos;                    // position within the sequence (RoPE / mask / reassembly)
};

struct DataBlock {
    float*   matrix;                 // pre-allocated HBM (cudaMalloc); STABLE base (Step 7 peer map)
    int32_t  epoch_id;
    uint32_t token_row_n;            // current logical rows  — updated at claim/stamp (§5)
    uint32_t token_col_n;            // current logical cols  — updated at claim/stamp (§5)

    BlockClass block_class{BlockClass::Legacy};   // program counter (Step 2 drives transitions)
    uint16_t   layer_idx{0};

    uint32_t   expert_id;            // gather key on the receiver (Step 8)
    cuda::atomic<uint32_t, cuda::thread_scope_device> count{0};  // local bump cursor (ExpertGrouped fill; Step 8)
    BackRoute* back_route;           // per-row TRAVELLING return addr; into the back-route arena; nullptr in Legacy (Step 8 fills)
    TokenId*   token_id;             // per-row RESIDENT identity; into the token-id arena; nullptr in Legacy (D1.8)
    uint32_t   n_rows_meta;          // valid length of both side arrays (≤ N_ROWS_BUFFER)

    // legacy single-op compatibility (drives BlockClass::Legacy until Step 3)
    FuncType      func_type{FuncType::MatrixSum};
    DirectiveType directive_type{DirectiveType::Standard2D};
    uint64_t request_id{0};

    cuda::atomic<BufferStatus, cuda::thread_scope_system> status{B_STALED};
};
```

`ScoreBoard.input` / `.output` become `DataBlock*` (was `TokenInBuffer*` / `TokenOutBuffer*`).
`BlockRole` is not stored on the block; it is how a **claim** wires the block into a stage (Step 3).

## 3. Allocation strategy (explicit — reviewer gap)

- **DataBlock structs live in a device array** `DataBlock pool_blocks[POOL_SIZE]`, with `pool[]` a
  pointer array into it — same shape as today's `ti[]`/`to[]`. Each `block.matrix` is a `cudaMalloc`
  HBM region of the **max** block byte size (`BUFFER_SIZE`). Bases are **stable** for the device's
  lifetime → satisfies Step 7's peer address map (it maps to these bases).
- **All pool sizes are compile-time constants (decided 2026-06-18).** Prefill-only + stateless →
  every block is short-lived, so the substrate is **fixed-size**, not dynamically grown. In
  particular the **pipeline-terminal pool** (host-facing model input/output, pinned-DRAM meta) has a
  **fixed compile-time count** — exactly like today's `N_TOKEN_BUFFER` — which *defines the max
  concurrent pipeline terminals*. Tune by changing the constant, not at runtime.
- **HBM work-pool size** `POOL_SIZE` ≥ (max concurrent in-flight SOPs × max block-set per SOP); the
  admission-credit `K_max` (§3d) finalizes it. Step 1 picks a safe constant ≥
  `ti_size + to_size + (MAX_BARRIER_FREE_DEPTH+1)` so legacy + first-client FFN fit.
- **Back-route arena**: one `cudaMalloc` `BackRoute arena[POOL_SIZE * N_ROWS_BUFFER]`; `block.back_route`
  points at `arena + block_idx * N_ROWS_BUFFER` (max rows per block). Reserved in Step 1; written by
  the gather in Step 8. **D1.2** resolved → side arena.
- **Token-id arena** (D1.8): a sibling `cudaMalloc` `TokenId arena[POOL_SIZE * N_ROWS_BUFFER]`;
  `block.token_id` points at `arena + block_idx * N_ROWS_BUFFER`. Same SoA shape as the back-route
  arena (row-parallel to `matrix`). **Resident, not travelling:** the feeder stamps `seq_id`/`pos` at
  model ingest; the entry stays valid across the whole forward pass because the layer-spine row `r`
  ping-pongs L→L+1 in place and Combine returns the MoE detour to the same `r`. Read only by attention
  (RoPE/mask) and final output (reassembly); `nullptr` in Legacy. Internal-only FFN slabs
  (`ExpertGrouped`) need just `back_route` — `token_id` is meaningful on the layer-spine / terminal
  blocks. Reserved in Step 1; populated by the feeder + Step-8 gather.

## 3b. Sizing & the slab allocator (decided 2026-06-16)

The acquisition interface — **not** addressing — is the only indirection installed now. All
acquisition goes through:
```cpp
DataBlock* Claim(BlockClass c, uint32_t rows);   // fixed-single today; bucketed slab later
void       Release(DataBlock*);                  // → free-list of its size-class
```
Because `Claim` always returns a **contiguous** `matrix`, swapping the allocator later is a pure
allocator change with **zero kernel/gather/comms impact** (no resolver, no page table — the addressing
surface never moves). Kernels keep flat `matrix[row*N+col]`.

**Why slab, not buddy/paging (refactor-risk answer).** The MoE gather's two design rules make slabs
**uniform**, which removes all allocator dynamism:
- **`max_batch` hard cap + overflow→next-window** (Step 8) → every `ExpertGrouped` slab is the same
  size → a plain **free-list, atomic pop/push, zero external fragmentation**. No grow → no paging.
- **Short slab lifetime** (gather→FFN→free, one pass) → **free the whole slab**; the unfilled tail
  `[count, max_batch)` is held briefly then released wholesale → **no partial-page return**, no bitmap,
  no coalescing.

So **buddy buys nothing here** (sizes are uniform); keep buddy / true scattered-paging for **KV-cache
(5b)**, where growth is genuinely unbounded. **No dedicated allocator thread:** the free-list *is* the
distributor — `Claim`/`Release` are atomic pop/push by any worker/JobIssuer, local **or remote**
(a remote sender pops from the peer's free-list = the Step-7 cross-device claim). A thread/daemon is
only warranted for buddy-coalescing or partial-return — both deferred. Start **fixed-single-size**;
swap in bucketed slabs when short-batch waste bites — free, anytime.

### MoE-layer DataBlock classes (bulk-send/local-regroup dispatch, Step 8)
| class | size | role | lifetime |
|---|---|---|---|
| `Reception` | **bucketed** to the bulk-send count | mixed-expert ingress (one per sender→device send); flips `B_READY` per arrival | short (until regroup) |
| `ExpertGrouped` | **uniform `max_batch`** | per-active-expert regroup target + FFN input; `count` = local fill | short (until FFN done) |
| boundary / scratch / pinned | per `dim_rule` | the Step-1/3 roles | per pass |

(Option for `ExpertGrouped`: pre-allocate one `max_batch` slab per **local** expert — `N_LOCAL_EXPERT_PER_DEVICE`
= 32 — and just reset `count` per window; skips the free-list entirely for the grouped stage. Revisit
if `32 × max_batch` HBM is too large under aggressive `max_batch`. **D1.6**.)

## 3c. Meta location — unified type, per-pool placement (decided 2026-06-17)

Confirmed in the current code: a `TokenInBuffer`/`TokenOutBuffer` **struct** (meta: status, dims,
`matrix` ptr) is allocated in **pinned-mapped DRAM**
([device_agent.cu:382,398](../../../../src/device_agent.cu) `cudaHostAlloc(..., cudaHostAllocMapped)`)
so the **host** reads/writes status **zero-copy** (the rotation handshake); the **data `matrix` is
HBM** ([:415-418](../../../../src/device_agent.cu)). `ibuf` is **pure HBM, no meta struct**
([:577](../../../../src/device_agent.cu)). The unification keeps **one `DataBlock` struct + one
state-machine**, but the **meta struct array is allocated per pool** in the right memory — **logical
separation, not a second type**:

| pool (by `BlockClass`) | meta struct | data `matrix` | who flips status |
|---|---|---|---|
| **model I/O** (layer-0 input, final output) | **pinned-mapped DRAM** (`cudaHostAllocMapped`) | HBM | **host** + device |
| **`Reception`** (device↔device) | **HBM, P2P-mapped** (system-scope atomic over NVLink) | HBM | **peer device** + device |
| **everything internal** (per-layer intermediates, scratch, pinned residual, `ExpertGrouped`) | **HBM** | HBM | local device only |

Rule: **meta in pinned DRAM iff the host participates in that block's status handshake; else HBM**
(putting host-boundary meta in HBM would force the host to `cudaMemcpy` status every rotation =
PCIe waste + latency + a maintained copy; putting scratch meta in DRAM would make the GPU read
ping-pong meta over PCIe every stage). **Data is always HBM.**

**The DRAM pool is tiny.** SOP outputs are normally internal intermediates (HBM); the host only
touches the **model entry** and **model exit**. So **meta-location = terminal-vs-internal**, which the
**Pipeline already knows**: the successor edge is `TERMINAL` (→ claim sink from the small DRAM output
pool) or internal (→ HBM work pool). Meta-pool selection **rides the Step-2 successor stamp** — no new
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
per_batch_demand_p = n_pinned(p) + max over the stage path of ( n_pingpong scratch(p) + sink(p) )
```
- **Binding pool = the HBM work pool** (holds the pinned residual + intermediates). `Reception` /
  `ExpertGrouped` are **separate pools with their own backpressure** → carved out as `reserve`, they
  don't fight the credit. So admission governs only the per-batch **pipeline** blocks.
- `K_max` is **computable from the loaded program** (Pipeline path × SOP block-sets), not guessed.
- **Two mechanisms, two jobs:** admission credit = **safety** (deadlock-freedom); PC drain-priority =
  **liveness/latency** (push completions so credits free fast). Distinct.
- **Mechanics:** a device atomic `credits{K_max}`. JobIssuer admits a **stage-0 source** only on
  `credits.fetch_sub` (>0); SBW on **batch-complete** `credits.fetch_add(1)`. Self-balancing:
  completion → free credit → admit one. Single admitter (JobIssuer) → no admit race beyond the atomic.
- **Load-time assertion:** `cap_p − reserve_p ≥ per_batch_demand_p` for every pool, else `K_max = 0`
  → the program can't fit this HBM → **config error at Pipeline load**, not a runtime hang.

This makes stage-0 starvation a non-issue: stage-0 only competes for a credit, which only a completion
frees — no separate "don't starve stage-0" rule needed.

## 4. CAS claim

`FetchBuffer` today is load-then-store ([scheduler_daemons.cu:57-58](../../../../src/scheduler_daemons.cu)):
safe only because each pool has a single writer per state. The unified pool + future remote senders
need a real CAS:

```cpp
template <typename T>
__device__ T* FetchBuffer(T* pool[], size_t n, BufferStatus want, BufferStatus set, uint32_t* cursor) {
    uint32_t i = cursor ? *cursor : 0;
    while (ShouldRun()) {
        BufferStatus expected = want;
        if (pool[i]->status.compare_exchange_strong(
                expected, set, cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            if (cursor) *cursor = (i + 1) % n;
            return pool[i];
        }
        i = (i + 1) % n;
    }
    return nullptr;
}
```

Single-writer call sites behave identically (CAS succeeds first try). Multi-writer correctness is
what Step 7 relies on. **Note:** the single JobIssuer block serializes claims
([scheduler_daemons.cu:332](../../../../src/scheduler_daemons.cu)) → this prevents the *concurrent-claim
race* (two batches grabbing the same block) and the *partial-claim* hazard within one batch's
all-or-nothing block-set. It does **not** prevent **pipeline-wide** deadlock (in-flight batches'
held pinned + transient blocks exhausting the pool so nothing can claim a sink to advance) — that
needs **admission credit**, §3c.

## 5. Role-flip + dim update over one pool

A round (control flow unchanged in JobIssuer/SBW):
1. Claim a **source**: CAS `B_READY → B_INUSE`.
2. Claim a **sink**: CAS `B_CLEANED → B_FILLING`.
3. Workers fill the sink (+ scratch, Step 3).
4. SBW on batch-complete: sink `B_FILLING → B_READY` ([scheduler_daemons.cu:651](../../../../src/scheduler_daemons.cu)),
   source `B_INUSE → … → B_CLEANED` ([:655-658](../../../../src/scheduler_daemons.cu)).
5. The sink (now `B_READY`) is the next round's source. Ping-pong within the regime's HBM work pool
   (§3c — role-flip-in-place is a *same-regime* optimization; host I/O crosses to the DRAM pool only
   at model entry/exit).

**`token_row_n`/`token_col_n` update timing (reviewer gap):** non-square, stage-varying stages mean
the same block carries different row/col counts as it changes role across rounds. **JobIssuer sets
them on the SINK at claim time** from the SOP's output shape (Step 3/`dim_rule`, Step 4); the SOURCE
keeps the counts stamped when it was a sink. In Legacy they are set once as today.

## 5b. Host channel — no new atomicity

Host↔device I/O (load the layer's input batch from DRAM; drain results to DRAM) is **just another
coarse producer/consumer on the unified pool** — identical to today's `DataFeeder` /
`MonitorAndMoveData` ([io_interface.cu](../../../../src/io_interface.cu)): claim `B_CLEANED` →
`cudaMemcpy` H2D → flip `B_READY`; out: `B_READY` → `cudaMemcpy` D2H → `B_CLEANED`. **No new atomicity
is needed** — the `status` atom is already `thread_scope_system`, which is *why* it spans host↔device.
The one (benign) difference: the host is not in the megakernel, so it can only do **whole-block (coarse)**
ops — no per-token bump/scatter. That is fine: host I/O is the **bulk entry/exit** of the layer; the
fine bump/regroup (Step 8) stays device-side. Same status machine, same atomic, different granularity
+ initiator. (PCIe / no-P2P device pairs reuse this host-staged path as the Step-7 fallback.)

## 6. DeviceConfig migration (explicit — reviewer gap)

`DeviceConfig` ([device_config.cuh:22](../../../../include/device_config.cuh)) is `__constant__`. Step-1
touches only the buffer arrays; everything else is **explicitly deferred** with a disposition:

| `d_config` field | Step-1 disposition |
|------------------|--------------------|
| `ti[] / to[] / ti_size / to_size` | **replaced** by the **per-regime pools** (§3c): a small pinned-mapped-DRAM **model-I/O pool** (keeps today's `cudaHostAllocMapped` meta) + **HBM** work/`Reception` pools |
| `ibuf[MAX_BARRIER_FREE_DEPTH+1]` | **removed** (scratch now claimed from an HBM work pool) |
| *(new)* `credits` | admission-credit atomic (§3d); `K_max` from the loaded program |
| `sb[] / sb_size / peer_sb[]` | unchanged (Step 7 uses `peer_sb` pattern for the peer map) |
| `batch_ctx` | unchanged — stays HBM-resident (see §7) |
| `pipeline` (`PipelineDescriptor*`) | unchanged in Step 1; split into Pipeline+SOP in Steps 2–3 |
| `router_map` (`ExpertRouterMap*`) | unchanged (Step 7/8 read it for dest resolution) |
| `local_eml / local_sem / local_expert_matrices` | unchanged (expert weights; Step 4 weight base) |
| `jq / pq / ds / sbws / wsb / rt_cfg / hcq / haq / drain_sig / stop_flag` | unchanged |
| `peer_crq / peer_hgl / local_cgl` | unchanged (coord) |

So Step 1 is a **localized** edit: drop `ti/to/ibuf`, add `pool`. No coord / scoreboard-pool /
expert-map churn.

## 7. BatchContext disposition (explicit — reviewer gap)

`BatchContext` ([buffer_types.cuh:317](../../../../include/buffer_types.cuh): `version` +
`n_tokens_per_expert[MAX_EXPERT_ID]`) **stays a separate HBM-resident struct** (`d_config.batch_ctx`).
It is **not** merged into `DataBlock` and **not** into the SOP: it is per-*batch* routing metadata,
written by routing/histogram (Step 8) and read by the dispatch planner. Step 1 leaves it untouched;
Step 8 reuses `n_tokens_per_expert` as the histogram output that drives the dispatch fan-out count.

## 8. ScoreBoard finished-arrays — why Steps 1–3 don't break (reviewer gap)

`ScoreBoard` ([buffer_types.cuh:264](../../../../include/buffer_types.cuh)) has
`stage_row_finished[...][N_ROWS_BUFFER/ROW_DIM_PER_BLOCK]` and
`stage_col_finished[...][EXPERT_DIM_1/COL_DIM_PER_BLOCK]` — **upper-bound-sized** compile-time arrays.
(Reviewer note: `ScoreBoard` does **not** contain `ibuf`; `ibuf` is in `d_config`.) Runtime dims
≤ those bounds index a **prefix** of each array, so Steps 1–3 keep the compile-time arrays unchanged
and correct. **Step 4 does not shrink the arrays**; it computes the *used extent* per stage from
`dim_rule` (replacing the hardcoded `EXPERT_DIM_1/COL` extent at init). No intermediate breakage.

## 9. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | replace `TokenInBuffer`/`TokenOutBuffer` with `DataBlock`; add `BlockClass`, `BlockRole`, `BackRoute`, **`TokenId`**; `ScoreBoard.input/output` → `DataBlock*` |
| `include/device_config.cuh` | drop `ti/to/ti_size/to_size/ibuf`; add per-regime `pool/pool_size` + back-route arena ptr + **token-id arena ptr** + `credits` (§6) |
| `include/scheduler_daemons.cuh` | `FetchBuffer` signature stays; impl → CAS |
| `src/scheduler_daemons.cu` | `FetchBuffer` CAS; `JobIssuer`/`SBW` use `DataBlock`; **admission credit** (`fetch_sub` admit / `fetch_add` on complete); `InitOutBuffer`/`InitScoreboard` field renames; stage in/out wiring still uses ibuf-equivalent (legacy ring carved from pool until Step 3) |
| `src/io_interface.cu` | host feeder writes `DataBlock` fields; claims `B_CLEANED` by CAS |
| `src/device_agent.cu` | allocate per-regime pools — **`cudaHostAllocMapped` meta for the model-I/O pool, `cudaMalloc` for HBM pools** (§3c); matrices (HBM) + back-route arena + **token-id arena**; populate `d_config` pools + `credits` |
| `tests/*` | rename in the existing tapid e2e; add the Step-1 unit test |

## 10. Test gate

Green = all of:
1. **CAS race test** — N device threads hammer `FetchBuffer` on a pool with M < N free blocks;
   exactly M succeed, no double-claim, no torn status. (standalone, no daemon)
2. **Ping-pong test** — drive K rounds where each round's sink becomes the next source over one
   pool of size P < K; data integrity preserved across rounds.
3. **Admission/deadlock test** — multi-stage batches each holding a PINNED block, pool sized so
   unbounded admission would deadlock; credit-gating keeps output rate positive (no pileup, no hang),
   and a no-credit config trips the load-time `K_max ≥ 1` assertion.
4. **Host-meta zero-copy** — host-boundary block's status rotates via pinned-mapped DRAM with **no
   `cudaMemcpy` of status**; data `matrix` stays HBM.
5. **Regression** — the existing single-op tapid e2e (`make tapid-test`) passes unchanged on
   `DataBlock` with `BlockClass::Legacy` (scratch carved from an HBM pool as a legacy ring).

New target: `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.

## 11. Open questions

- **D1.1 — one pool vs two views.** Single `pool[]` claimed purely by status (chosen) vs two
  logical views. *Resolved: one pool; host feeder CAS-claims a `B_CLEANED` block like any producer.*
- **D1.2 — back_route allocation.** *Resolved: side arena (§3).*
- **D1.3 — `BlockClass` width / namespace.** *`uint16_t` reserves room; the class→SOP registry is
  Step 3; `MAX_BLOCK_CLASS` is fixed in Step 2 (§ Step-2 doc).*
- **D1.4 — distinct remote-fill status** (`B_REMOTE_FILLING`)? *Defer to Step 7.*
- **D1.5 — `POOL_SIZE`.** Finalize with Step 3's per-SOP block-set; Step 1 picks a safe lower bound.
- **D1.8 — per-token identity side array (resolved 2026-06-18).** Add `TokenId{seq_id, pos}` as a
  row-parallel **resident** side array (sibling to the back-route arena), distinct from the travelling
  back-route. Positioning (RoPE/mask/reassembly) reads it; it never rides the dispatch bus. Reserved
  in Step 1, populated by the feeder at ingest. (Per OVERVIEW §1.1.1 / D12.)
