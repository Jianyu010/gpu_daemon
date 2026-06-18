# Phase 5a · Step 1 — Data substrate implementation notes

**Design:** [DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md).
**Progress:** [PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md).

This file is the mutable implementation guide for Step 1. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, and test commands here. Short architectural
correspondence is included so an implementer can verify each code change against the design.

## Architectural Correspondence

Step 1 implements the activation half of the data substrate first:
- one `DataBlock` type in **two pools** (terminal: pinned-DRAM meta; work: HBM meta) replaces
  `TokenInBuffer`, `TokenOutBuffer`, and the global `ibuf` scratch ring. HBM is globally P2P-enabled,
  so `Reception` lives in the HBM work pool with no separate P2P meta regime;
- sidecar arenas hold `BackRoute` and `TokenId` row metadata;
- `FetchBuffer` becomes a CAS claim surface;
- admission credit prevents pool exhaustion deadlock;
- weight/resource/map structs are ABI reservations unless this checklist says otherwise.

Concise layout:
```
DeviceSubstrate
  ├─ Pool[terminal]
  │   ├─ DataBlock descriptors[N_TERMINAL]
  │   ├─ matrix_arena: one big HBM allocation
  │   ├─ BackRoute sidecar arena
  │   └─ TokenId sidecar arena
  │
  └─ Pool[work]
      ├─ DataBlock descriptors[N_WORK_SLABS]
      ├─ matrix_arena: one big HBM allocation
      ├─ BackRoute sidecar arena
      └─ TokenId sidecar arena
```

Implementation vocabulary:
```
Pool.matrix_arena = whole allocation
DataBlock         = per-slot descriptor over one arena slice
BlockRef          = travelling/logical reference to one slot/row
```

Later steps wire the reserved substrate targets:
- Phase 5.2 loader/manifest fills `WeightPool`, `WeightRef`, and `TensorDesc`;
- coordination/migration rewires expert arrays into `ResourceSlot`;
- Step 7/8 wire `ExpertLocationMap`, dispatch snapshot epochs, and `DispatchPlan`.

Consistency / version checks to preserve:
- `status` CAS owns claim/release of each slot.
- `slot_epoch` is slot recycle generation; `Release` bumps it and resolver/return rejects stale
  `BlockRef.slot_epoch`.
- `epoch_id` remains batch/run/debug correlation, not recycle safety.
- `token_col_cap` is physical row stride for address math; `token_col_n` is logical valid width.
- `ExpertLocationMap.epoch(layer, expert)` validates routing snapshots.

Slot independence rule:
- Each slot advances independently through the status machine.
- Temporary coupling exists only inside an SOP-claimed block set (`source + sink + scratch + pinned`).

## Existing Code Facts To Preserve

- `ibuf` currently lives in `DeviceConfig` as a device-global ring of
  `MAX_BARRIER_FREE_DEPTH + 1 = 3` scratch buffers
  ([device_config.cuh](../../../../include/device_config.cuh),
  [scheduler_daemons.cu](../../../../src/scheduler_daemons.cu)). Step 1 removes that global ring and
  carves legacy scratch from claimed HBM work-pool blocks until Step 3 owns per-SOP block sets.
- `TokenInBuffer` / `TokenOutBuffer` metadata is currently allocated with `cudaHostAllocMapped` in
  [device_agent.cu](../../../../src/device_agent.cu), while each `matrix` is HBM. Keep that boundary:
  **terminal-pool** metadata remains pinned-mapped DRAM; **work-pool** metadata (internal + reception)
  moves to HBM. No separate P2P pool — HBM is globally P2P-enabled, so a peer flips a work-pool block's
  `thread_scope_system` status over NVLink like a local writer.
- `ibuf` has no metadata struct today; it is pure HBM. Scratch becomes a `DataBlock` role rather than
  a separate type.
- `FetchBuffer` currently uses load-then-store. Single-writer call sites behave as before after CAS;
  future remote senders need CAS to prevent double-claim.
- `ScoreBoard` contains upper-bound-sized finished arrays, not `ibuf`. Step 1 keeps array sizes and
  indexes only runtime-used prefixes. Step 4 computes used extents from `dim_rule`.
- `BatchContext` is HBM-resident per-batch histogram/routing metadata. Step 1 leaves it separate;
  Step 8 can place `DispatchPlan` beside it.

## DeviceConfig Migration

`DeviceConfig` is `__constant__`; Step 1 should touch only buffer/substrate fields.

| `d_config` field | Step-1 action |
|------------------|---------------|
| `ti[] / to[] / ti_size / to_size` | Replace with **two pools**: small pinned-mapped-DRAM-meta terminal pool + one HBM-meta work pool (internal + reception) |
| `ibuf[MAX_BARRIER_FREE_DEPTH+1]` | Remove; scratch is claimed from HBM work pool |
| new `credits` | Add admission-credit atomic; initialized from loaded Pipeline × SOP demand when available, safe legacy constant first |
| new sidecar arenas | Add back-route arena pointer + token-id arena pointer |
| `sb[] / sb_size / peer_sb[]` | Keep unchanged |
| `batch_ctx` | Keep unchanged |
| `pipeline` | Keep unchanged in Step 1; Step 2/3 split Pipeline + SOP |
| `router_map` | Keep legacy field wired initially; target is `ExpertLocationMap` in Step 7/8 |
| `local_eml / local_sem / local_expert_matrices` | Keep legacy fields wired initially; target is `WeightPool` + `TensorDesc` + `ResourceSlot` in Phase 5.2/migration work |
| `jq / pq / ds / sbws / wsb / rt_cfg / hcq / haq / drain_sig / stop_flag` | Keep unchanged |
| `peer_crq / peer_hgl / local_cgl` | Keep unchanged |

## New Constants (`include/config.cuh`)

Exact values are model-dependent (or model + tolerance) — set them where they belong now with
reasonable bring-up defaults, tune when the Qwen3.6 manifest lands.

| constant | meaning | init (tune w/ model) |
|---|---|---|
| `N_BATCH_ROW` | rows in a full terminal batch | start = current batch row capacity (`N_ROWS_BUFFER`) |
| `N_EXPERTS` | local experts per card for slab division | `N_LOCAL_EXPERT_PER_DEVICE` (= 32) |
| `SLAB_ROWS` | work-slab rows = balanced per-expert rows | `N_BATCH_ROW / N_EXPERTS` (intentionally small, §3b/D1.6) |
| `N_WORK_SLABS` | work-pool slab count | `≥ K_max·per_batch_demand`; init `N_EXPERTS·(d+1) + dense_reserve` |
| `N_TERMINAL` | terminal (model-I/O) pool count = max concurrent pipelines | like `N_TOKEN_BUFFER` (= 15) |
| `MAX_LAYERS` | `ExpertLocationMap` layer cap | model layer count; init 64 |
| `MAX_EXPERTS_PER_LAYER` | `ExpertLocationMap` expert cap | model experts/layer; init 128 |
| `MAX_BLOCK_CLASS` | `BlockClass` namespace cap | fixed in Step 2; reserve placeholder |
| `WEIGHT_POOL_CAP_BYTES` | `WeightPool` HBM capacity cap | model weight bytes; init placeholder, real value from loader (5.2) |

`d` = FFN fused-kernel ping-pong depth. `SLAB_ROWS` small on purpose → re-batching is the common case
(§3b); pick `N_BATCH_ROW` large enough that each slab is still GEMM-efficient, then settle exact values
by sweep. Sidecar arenas size to each pool's block row capacity (`N_BATCH_ROW` terminal, `SLAB_ROWS` work).

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | Replace `TokenInBuffer`/`TokenOutBuffer` with `DataBlock`; add descriptor fields `pool_id`, `block_idx`, `matrix_offset_bytes`; add `BlockClass`, `BlockRole`, `BlockRef`, `BackRoute`, `TokenId`; reserve `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`, `ExpertLocationEntry` / `ExpertLocationMap`; update `ScoreBoard.input/output` to `DataBlock*` |
| `include/device_config.cuh` | Drop `ti/to/ti_size/to_size/ibuf`; add **terminal + work pools** (counts `N_TERMINAL`/`N_WORK_SLABS`), HBM matrix arena bases/sizes, sidecar arena pointers, and `credits`; reserve pointers for weight/map substrate if harmless |
| substrate resolver header | Add `ResolveBlockMeta(BlockRef)`, `ResolveBlockMatrix(BlockRef)`, and `ResolveRowPtr(BlockRef, col)` helpers |
| `include/scheduler_daemons.cuh` | Keep `FetchBuffer` signature if possible; implementation becomes CAS |
| `src/scheduler_daemons.cu` | Convert `FetchBuffer`; update `JobIssuer`/`SBW` field names; add admission credit; carve legacy scratch from HBM work pool until Step 3 |
| `src/io_interface.cu` | `DataFeeder` / `MonitorAndMoveData*` write `DataBlock` fields and claim by CAS |
| `src/device_agent.cu` | Allocate two pools (terminal + work); terminal metadata via `cudaHostAllocMapped`, work metadata via `cudaMalloc`; allocate one HBM matrix arena per pool (terminal batch-sized slices, work slab-sized slices); hand-initialize each DataBlock descriptor with arena offsets/pointers; allocate sidecar arenas; populate `d_config` |
| `tests/datablock_test.cu` | Add Step-1 unit tests |
| `Makefile` | Add `datablock-test` target, single-call nvcc style like `expert-ffn-test` |

## Implementation Tasks

### A. Types
- [ ] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) and `BlockRole` enum
  (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
  Role meaning: `Source` = read input, `Sink` = write output, `Scratch` = temp workspace,
  `Pinned` = retained input/residual held past normal source cleanup.
- [ ] Add `BlockRef {device_id, pool_id, dblock_id, row_id, slot_epoch}`.
- [ ] Add `BackRoute {batch_id, home: BlockRef, expert_id, kv_loc}`.
- [ ] Add `TokenId {seq_id, pos}`; `seq_id` is globally unique.
- [ ] Define `DataBlock` fields from the design, including `pool_id`, `block_idx`,
  `matrix_offset_bytes`, `token_col_cap` (fixed physical row stride), and `slot_epoch` (recycle
  generation, distinct from batch `epoch_id`); keep legacy `func_type`, `directive_type`, and
  `request_id` for `BlockClass::Legacy`.
- [ ] Update `ScoreBoard.input/output` to `DataBlock*`.
- [ ] Reserve substrate ABI structs: `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`,
  `ExpertLocationEntry`, `ExpertLocationMap`.

### B. Allocation
- [ ] Allocate two `DataBlock <pool>_blocks[N]` descriptor arrays (terminal `N_TERMINAL`, work
  `N_WORK_SLABS`) + `pool[]` pointer arrays; `BlockRef.pool_id` selects pool.
- [ ] Allocate one contiguous HBM matrix arena for the terminal pool:
  `N_TERMINAL * BUFFER_SIZE` bytes.
- [ ] Allocate one contiguous HBM matrix arena for the work pool:
  `N_WORK_SLABS * SLAB_ROWS * token_col_cap * sizeof(dtype)` bytes.
- [ ] Hand-initialize every descriptor:
  `pool_id`, `block_idx`, `matrix_offset_bytes`, and `matrix = arena_base + matrix_offset_bytes`.
  This makes `DataBlock` a logical slice descriptor over singleton HBM arenas, not an owner of an
  independent matrix allocation. `matrix` is a local cached pointer; resolvers remain authoritative.
- [ ] Allocate `BackRoute` + `TokenId` sidecar arenas sized to each pool's block row capacity
  (`N_BATCH_ROW` terminal, `SLAB_ROWS` work); set each `block.back_route` / `block.token_id`.
- [ ] Allocate terminal-pool (model-I/O) metadata in pinned-mapped DRAM.
- [ ] Allocate work-pool (internal + reception) metadata in HBM — single pool, no separate P2P regime.
- [ ] Reserve `WeightPool` capacity constants as HBM caps; real loader fills descriptors later.

### C. Claim / Release
- [ ] Rewrite `FetchBuffer` to `compare_exchange_strong` with acquire/release semantics.
- [ ] Confirm existing single-writer call sites still take the same fast path.
- [ ] Keep acquisition through `Claim(BlockClass c, uint32_t rows)` / `Release(DataBlock*)` even if
  v1 maps to one fixed-size free list.
- [ ] `Release` bumps `block.slot_epoch`; every resolve/return compares `ref.slot_epoch` vs
  `block.slot_epoch` and rejects a mismatch (recycled slot). Sidecar round-trip test exercises it.
- [ ] `ResolveRowPtr` strides by `token_col_cap` (fixed allocated width), **not** `token_col_n`:
  `arena_base + matrix_offset_bytes + row_id·token_col_cap·elem + col·elem`.

Resolver shape:
```cpp
__device__ DataBlock* ResolveBlockMeta(BlockRef ref);
__device__ void*      ResolveBlockMatrix(BlockRef ref);
__device__ float*     ResolveRowPtr(BlockRef ref, uint32_t col = 0);
```

Implementation rule:
- local refs use this device's pool descriptor + arena base;
- P2P refs use the peer device's pool descriptor + peer-mapped arena base;
- host/device-agent code resolves the same `BlockRef` through its per-device table before H2D/D2H.

Pass `BlockRef` through SOP/wrapper/sidecar interfaces. Keep arena bases, raw offsets, and cached
`matrix` pointers inside substrate helpers.

CAS shape:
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

### D. Daemon Wiring
- [ ] `JobIssuer` fetch pair uses `DataBlock` + CAS.
- [ ] `InitOutBuffer` / `InitScoreboard` field names become `DataBlock` field names.
- [ ] Sink `token_row_n` / `token_col_n` are set at claim/stamp time; legacy path may set them once.
- [ ] `ScoreBoardWatcher` flips sink/source status on `DataBlock`.
- [ ] Legacy scratch ring is carved from claimed HBM work-pool blocks until Step 3 all-or-nothing
  block-set claim exists.
- [ ] Add admission credit: JobIssuer admits stage-0 only when credit is available; SBW returns credit
  on batch completion.

### E. Host Interface
- [ ] Host feeder claims `B_CLEANED` by CAS, writes input matrix, stamps token sidecars, flips
  `B_READY`.
- [ ] Feeder stamps `token_id[r] = {globally_unique_seq_id, pos}` and sets `n_rows_meta`.
- [ ] Output drain claims `B_READY`, copies whole-block D2H, then returns block to `B_CLEANED`.
- [ ] Keep status metadata zero-copy for host-boundary blocks; avoid adding status `cudaMemcpy`.

### F. Weight / Resource Placeholders
- [ ] Define resolver contract `ResolveWeight(WeightRef) -> TensorDesc`; stub is acceptable in Step 1.
- [ ] Document model-load checks near loader TODOs: WorkerOP registered, SOP registered, Pipeline
  legal, manifest covers refs, shapes/dtypes compatible, placement/capacity fits.
- [ ] Add `ResourceSlot` state names `Free`, `Loading`, `Ready`, `Retracting`, `Draining`.
- [ ] Keep existing expert arrays wired until Phase 5.2 / migration rewiring.
- [ ] Set `WeightRef.shard_id = 0` in 5a; field exists for future TP.

### G. Routing / Map Placeholders
- [ ] Define `ExpertLocationMap` shape as `(layer_idx, expert_id) -> availability_bits + epoch`.
- [ ] Preserve single-writer availability-bit protocol: publish bit after weight copy + descriptor
  publish; clear bit before drain/reclaim.
- [ ] Reserve per `(layer, expert)` epoch validation for Step 8 dispatch snapshots.
- [ ] Keep `BatchContext` unchanged; later `DispatchPlan` sits beside it.

## Test Gate

Green = all of:
1. **CAS race test**: N device threads hammer `FetchBuffer` on a pool with M < N free blocks; exactly M
   succeed, no double claim, no torn status.
2. **Ping-pong test (dense mode)**: K rounds where each round's sink becomes the next source over pool
   size P < K; data integrity preserved.
3. **MoE-fill / re-batching test (sparse mode)**: a batch of `N_BATCH_ROW` rows regrouped across
   `N_EXPERTS` slabs of `SLAB_ROWS`; `count` bump-cursor fills each slab; overflow past `SLAB_ROWS`
   rolls to the next-window slab; row count conserved across the split.
4. **Admission/deadlock test (both demand profiles)**: dense (cheap batch → high `K_max`) and MoE (full
   expert-FFN fan-out, PINNED residual held → low `K_max`); pool sized so unbounded admission would
   deadlock; credit-gating keeps output rate positive; a pool too small for one expert-FFN trips the
   load-time `K_max >= 1` assertion (config error, not hang).
5. **Host-meta zero-copy**: host-boundary block status rotates through pinned-mapped DRAM with no
   status `cudaMemcpy`; matrix stays HBM.
6. **Sidecar preservation**: packing/regroup copies `BackRoute` + `TokenId` under the same row
   permutation and rejects stale `BlockRef.slot_epoch`.
7. **Regression**: existing single-op `make tapid-test` passes with `BlockClass::Legacy`.

Command gate:
```bash
make datablock-test ARCH=sm_89 && ./build/datablock_test
make tapid-test ARCH=sm_89
```

Record actual GPU model/topology and node name in the progress doc after node verification.
