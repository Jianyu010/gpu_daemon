# Phase 5a · Step 1 — Unified DataBlock pool

**Depends on:** nothing (foundation). **Status:** not started.

## 1. Scope

Collapse `TokenInBuffer` + `TokenOutBuffer` **and the intermediate scratch ring (`ibuf`)** into one
**`DataBlock`** type, managed as a single per-device pool, claimed by status, with **roles**
(SOURCE / SINK / SCRATCH / PINNED) assigned per issue round rather than baked into the type. Make the
claim **CAS** so multiple writers (later: remote senders) are race-free. Add the fields the rest of
5a needs: the program counter `(class, layer)`, the `expert_id` tag, and the per-row **back-route
map** pointer.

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
- One pool `DataBlock* pool[]` per device (replaces `ti[]`/`to[]`/`ibuf[]`).
- `FetchBuffer` → `compare_exchange` claim.
- Role-flip on completion via status transitions over the unified pool.
- `BlockRole` tag (SOURCE/SINK/SCRATCH/PINNED) carried on the claim wiring (the *roles* exist;
  the *block-set computation* is Step 3).
- Back-route arena reserved + allocated; field on the block (`nullptr` in Legacy; Step 6 populates).
- `DeviceConfig` migration (see §6) + `BatchContext` disposition (see §7).
- Keep the existing single-op e2e green on the new type.

### Out of scope (later steps)
- Block-set sizing + all-or-nothing claim per SOP (Step 3).
- Meaning of `class`/`layer` transitions (Step 2).
- Remote/peer claim + system-scope fence (Step 5 — the CAS lands here; the fence does not).
- Dispatch populating the back-route map (Step 6).
- Sizing the scoreboard finished-arrays from `dim_rule` (Step 4 — see §8 for why 1–3 don't break).

## 2. The `DataBlock` type (proposed)

```cpp
enum class BlockClass : uint16_t { Legacy = 0 /* 5b/5c add AttnIn, NormRoute, ExpertIngress, ... */ };
enum class BlockRole  : uint8_t  { Source, Sink, Scratch, Pinned };

struct BackRoute {                   // per-row origin, for Combine scatter-home (Step 6)
    uint64_t request_id;
    uint32_t src_device;
    uint32_t src_row;
    uint32_t kv_loc;                 // reserved for decode (5b+); 0 in prefill
};

struct DataBlock {
    float*   matrix;                 // pre-allocated HBM (cudaMalloc); STABLE base (Step 5 peer map)
    int32_t  epoch_id;
    uint32_t token_row_n;            // current logical rows  — updated at claim/stamp (§5)
    uint32_t token_col_n;            // current logical cols  — updated at claim/stamp (§5)

    BlockClass block_class{BlockClass::Legacy};   // program counter (Step 2 drives transitions)
    uint16_t   layer_idx{0};

    uint32_t   expert_id;            // gather key on the receiver (Step 6)
    BackRoute* back_route;           // into the back-route arena; nullptr in Legacy (Step 6 fills)
    uint32_t   n_back_route;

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
  lifetime → satisfies Step 5's peer address map (it maps to these bases).
- **Pool size** `POOL_SIZE` ≥ (max concurrent in-flight SOPs × max block-set per SOP). Sizing rule
  finalized in Step 3; Step 1 picks a safe constant ≥ `ti_size + to_size + (MAX_BARRIER_FREE_DEPTH+1)`
  so legacy + first-client FFN fit. **D1.5**.
- **Back-route arena**: one `cudaMalloc` `BackRoute arena[POOL_SIZE * N_ROWS_BUFFER]`; `block.back_route`
  points at `arena + block_idx * N_ROWS_BUFFER` (max rows per block). Reserved in Step 1; written by
  the gather in Step 6. **D1.2** resolved → side arena.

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
what Step 5 relies on. **Note:** local claims are serialized by the single JobIssuer block
([scheduler_daemons.cu:332](../../../../src/scheduler_daemons.cu)) → no hold-and-wait deadlock on one
device even after Step 3's multi-block claim; pool exhaustion is backpressure, not deadlock.

## 5. Role-flip + dim update over one pool

A round (control flow unchanged in JobIssuer/SBW):
1. Claim a **source**: CAS `B_READY → B_INUSE`.
2. Claim a **sink**: CAS `B_CLEANED → B_FILLING`.
3. Workers fill the sink (+ scratch, Step 3).
4. SBW on batch-complete: sink `B_FILLING → B_READY` ([scheduler_daemons.cu:651](../../../../src/scheduler_daemons.cu)),
   source `B_INUSE → … → B_CLEANED` ([:655-658](../../../../src/scheduler_daemons.cu)).
5. The sink (now `B_READY`) is the next round's source. Ping-pong over one pool.

**`token_row_n`/`token_col_n` update timing (reviewer gap):** non-square, stage-varying stages mean
the same block carries different row/col counts as it changes role across rounds. **JobIssuer sets
them on the SINK at claim time** from the SOP's output shape (Step 3/`dim_rule`, Step 4); the SOURCE
keeps the counts stamped when it was a sink. In Legacy they are set once as today.

## 6. DeviceConfig migration (explicit — reviewer gap)

`DeviceConfig` ([device_config.cuh:22](../../../../include/device_config.cuh)) is `__constant__`. Step-1
touches only the buffer arrays; everything else is **explicitly deferred** with a disposition:

| `d_config` field | Step-1 disposition |
|------------------|--------------------|
| `ti[] / to[] / ti_size / to_size` | **replaced** by `pool[] / pool_size` |
| `ibuf[MAX_BARRIER_FREE_DEPTH+1]` | **removed** (scratch now claimed from `pool[]`) |
| `sb[] / sb_size / peer_sb[]` | unchanged (Step 5 uses `peer_sb` pattern for the peer map) |
| `batch_ctx` | unchanged — stays HBM-resident (see §7) |
| `pipeline` (`PipelineDescriptor*`) | unchanged in Step 1; split into Pipeline+SOP in Steps 2–3 |
| `router_map` (`ExpertRouterMap*`) | unchanged (Step 5/6 read it for dest resolution) |
| `local_eml / local_sem / local_expert_matrices` | unchanged (expert weights; Step 4 weight base) |
| `jq / pq / ds / sbws / wsb / rt_cfg / hcq / haq / drain_sig / stop_flag` | unchanged |
| `peer_crq / peer_hgl / local_cgl` | unchanged (coord) |

So Step 1 is a **localized** edit: drop `ti/to/ibuf`, add `pool`. No coord / scoreboard-pool /
expert-map churn.

## 7. BatchContext disposition (explicit — reviewer gap)

`BatchContext` ([buffer_types.cuh:317](../../../../include/buffer_types.cuh): `version` +
`n_tokens_per_expert[MAX_EXPERT_ID]`) **stays a separate HBM-resident struct** (`d_config.batch_ctx`).
It is **not** merged into `DataBlock` and **not** into the SOP: it is per-*batch* routing metadata,
written by routing/histogram (Step 6) and read by the dispatch planner. Step 1 leaves it untouched;
Step 6 reuses `n_tokens_per_expert` as the histogram output that drives the dispatch fan-out count.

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
| `include/buffer_types.cuh` | replace `TokenInBuffer`/`TokenOutBuffer` with `DataBlock`; add `BlockClass`, `BlockRole`, `BackRoute`; `ScoreBoard.input/output` → `DataBlock*` |
| `include/device_config.cuh` | drop `ti/to/ti_size/to_size/ibuf`; add `pool/pool_size` + back-route arena ptr (§6) |
| `include/scheduler_daemons.cuh` | `FetchBuffer` signature stays; impl → CAS |
| `src/scheduler_daemons.cu` | `FetchBuffer` CAS; `JobIssuer`/`SBW` use `DataBlock`; `InitOutBuffer`/`InitScoreboard` field renames; stage in/out wiring still uses ibuf-equivalent (legacy ring carved from pool until Step 3) |
| `src/io_interface.cu` | host feeder writes `DataBlock` fields; claims `B_CLEANED` by CAS |
| `src/device_agent.cu` | allocate `pool_blocks[]` + matrices + back-route arena; populate `d_config.pool` |
| `tests/*` | rename in the existing tapid e2e; add the Step-1 unit test |

## 10. Test gate

Green = all of:
1. **CAS race test** — N device threads hammer `FetchBuffer` on a pool with M < N free blocks;
   exactly M succeed, no double-claim, no torn status. (standalone, no daemon)
2. **Ping-pong test** — drive K rounds where each round's sink becomes the next source over one
   pool of size P < K; data integrity preserved across rounds.
3. **Regression** — the existing single-op tapid e2e (`make tapid-test`) passes unchanged on
   `DataBlock` with `BlockClass::Legacy` (scratch carved from `pool[]` as a legacy ring).

New target: `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.

## 11. Open questions

- **D1.1 — one pool vs two views.** Single `pool[]` claimed purely by status (chosen) vs two
  logical views. *Resolved: one pool; host feeder CAS-claims a `B_CLEANED` block like any producer.*
- **D1.2 — back_route allocation.** *Resolved: side arena (§3).*
- **D1.3 — `BlockClass` width / namespace.** *`uint16_t` reserves room; the class→SOP registry is
  Step 3; `MAX_BLOCK_CLASS` is fixed in Step 2 (§ Step-2 doc).*
- **D1.4 — distinct remote-fill status** (`B_REMOTE_FILLING`)? *Defer to Step 5.*
- **D1.5 — `POOL_SIZE`.** Finalize with Step 3's per-SOP block-set; Step 1 picks a safe lower bound.
