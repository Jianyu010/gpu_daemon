# Phase 5a · Step 1 — Data substrate implementation notes

**Design:** [DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md).
**Progress:** [PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md).

This file is the mutable implementation guide for Step 1. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, and test commands here. Short architectural
correspondence is included so an implementer can verify each code change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs* to match OVERVIEW; reconciling OVERVIEW itself is a separate later
doc-sync pass, never a Step-1 coding blocker.

> **Status:** **UNFINISHED — NOT frozen.** The 2026-06-19 Step-1 v1 substrate compiles + is GPU-verified,
> but Step 1 is **not complete**: the reserved `ContribCount` ABI is not yet in code (the one open item
> below), and coding is paused until Steps 1–6 docs are finished (docs-first, decided 2026-06-25).
> D1.15 reshaped 2026-06-25:
> **retention machinery dropped** — `BlockRole::Join`, `RetainPolicy`, `JoinMeta`-as-retained-accumulator,
> `join_epoch`, `B_RESERVED`/`B_JOINING` are **not** added. But the per-token **`ContribCount{expected,
> arrived}` counter is RESERVED** as Step-1 substrate ABI (struct + `DataBlock.contrib_count` field +
> per-pool arena, inert/`nullptr`) so the phase-5b Attention re-batch SOP adds no Step-1 fields. The shipped
> v1 code does **not** yet carry `ContribCount` → it is the **one open Step-1 item** (unchecked below), to
> land inert before 5a freeze; 5b wires+runs it. 5a combine itself is batch-cohesive (scoreboard `expected`).
> Per-item state + verification log live in [PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md).
>
> **Implementation-reality reconciliation — terminal pool stays in/out-split.** The "two pools" in the
> table below are realized as **meta-placement regimes**, not a single merged terminal array. A literal
> `ti`+`to` merge breaks the Legacy path: with no Pipeline role/class tags yet (those land Step 2), a merged
> pool cannot tell a fresh-input `B_READY` block from a done-output `B_READY` block, so JobIssuer's source
> claim and the host drain would collide. Step 1 therefore keeps terminal **`term_in`** and **`term_out`**
> as two claimable `DataBlock` sets in the DRAM-meta regime, unifies the *type* to `DataBlock`, and converts
> the claim to CAS (the hard "no scheduler control-flow change" constraint dominates). The full single-pool
> role-flip merge rides `BlockClass` once Step 2 stamps successor roles. Likewise, work-pool slabs stay
> batch-sized (`BUFFER_SIZE`) in Step 1 so existing multi-stage pipelines keep full-size intermediates;
> the small-slab (`SLAB_ROWS`) MoE regroup is exercised by the unit test on a test-local pool and becomes
> the production sizing with the per-SOP block-set claim (Step 2/3).

## Architectural Correspondence

Step 1 implements the activation half of the data substrate first:
- one `DataBlock` type in **two pools** (terminal: pinned-DRAM meta; work: HBM meta) replaces
  `TokenInBuffer`, `TokenOutBuffer`, and the global `ibuf` scratch ring. HBM is globally P2P-enabled,
  so `Reception` lives in the HBM work pool with no separate P2P meta regime;
- sidecar arenas hold `DestRoute` and `TokenId` row metadata + a **reserved** per-token `ContribCount`
  counter arena (inert; wired+run by the 5b re-batch SOP). No retained `JoinMeta` (D1.15 — retention dropped);
- `FetchBuffer` becomes a CAS claim surface;
- the `credits` field reserves the admission-credit hook; Step 2/3 wires the actual admit/release budget
  that prevents pool-exhaustion deadlock;
- weight/resource/map structs are ABI reservations unless this checklist says otherwise.

Concise layout:
```
DeviceSubstrate
  ├─ Pool[terminal]
  │   ├─ DataBlock descriptors[N_TERMINAL]
  │   ├─ matrix_arena: one big HBM allocation
  │   ├─ DestRoute sidecar arena
  │   ├─ TokenId sidecar arena
  │   └─ ContribCount sidecar arena    (reserved inert; 5b wires+runs)
  │
  └─ Pool[work]
      ├─ DataBlock descriptors[N_WORK_SLABS]
      ├─ matrix_arena: one big HBM allocation
      ├─ DestRoute sidecar arena
      ├─ TokenId sidecar arena
      └─ ContribCount sidecar arena    (reserved inert; 5b wires+runs)
```

Implementation vocabulary:
```
Pool.matrix_arena = whole allocation
DataBlock         = per-slot descriptor over one arena slice
BlockRef          = travelling/logical reference to one slot/row
```

Overview-to-code correspondence:
- Overview `home_device/home_row` → code-level `BlockRef{device_id,pool_id,dblock_id,row_id,slot_epoch}`.
- Overview "weight region" → `WeightPool` capacity + `WeightRef -> TensorDesc` resolver.
- Overview "expert-location map" → `ExpertLocationMap[layer,expert]` entries with availability bits
  and epoch checks.
- Overview "movement primitives" → substrate resolvers + peer/host address decoding; callers pass
  refs, not raw arena bases.

Later steps wire the reserved substrate targets:
- Phase 5.2 loader/manifest fills `WeightPool`, `WeightRef`, and `TensorDesc`;
- coordination/migration rewires expert arrays into `ResourceSlot`;
- Step-5 PeerWrite/channel revision + 5b dispatch realization wire `ExpertLocationMap`, dispatch snapshot epochs, and `DispatchPlan`.
- 5b MoE dispatch/combine wires Recombine on the ordinary substrate (D1.15 — no retained anchor): contribution carriers and
  the accumulator are ordinary `DataBlock`s; the accumulator is a `B_FILLING` sink whose scoreboard
  `expected` = the key's contribution count, published `B_READY` on completion. Step 1 adds **no** join
  fields/arena.

Consistency / version checks to preserve:
- `status` CAS owns claim/release of each slot.
- Recombine needs **no** retained/reserved status (D1.15): the accumulator is an ordinary `B_FILLING` sink
  (already invisible to `B_READY` source scans and `B_CLEANED` sink claims), published `B_READY` by SBW on
  scoreboard completion. No `B_RESERVED`/`B_JOINING` encoding to choose.
- `slot_epoch` is slot recycle generation; resolver/return rejects stale `BlockRef.slot_epoch`.
  Release-time bumping is still pending in the v1 status-flip release path.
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
  5b MoE dispatch/combine can place `DispatchPlan` beside it.

## DeviceConfig Migration

`DeviceConfig` is `__constant__`; Step 1 should touch only buffer/substrate fields.

| `d_config` field | Step-1 action |
|------------------|---------------|
| `ti[] / to[] / ti_size / to_size` | Replace with **two pools**: small pinned-mapped-DRAM-meta terminal pool + one HBM-meta work pool (internal + reception) |
| `ibuf[MAX_BARRIER_FREE_DEPTH+1]` | Remove; scratch is claimed from HBM work pool |
| new `credits` | **Reserve** the inert atomic field only. Admit/release + `K_max` compute + load-assert wire with the Pipeline/bootstrap (Step 2/3, OVERVIEW §1.5) — not Step 1 |
| new sidecar arenas | Add dest-route + token-id + **`ContribCount`** arena pointers (ContribCount reserved inert; no retained join-meta arena — D1.15) |
| `sb[] / sb_size / peer_sb[]` | Keep unchanged |
| `batch_ctx` | Keep unchanged |
| `pipeline` | Keep unchanged in Step 1; Step 2/3 split Pipeline + SOP |
| `router_map` | Keep legacy field wired initially; target is `ExpertLocationMap` in Step-5 PeerWrite/channel + 5b dispatch work |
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
| `token_col_cap` | fixed physical col width = row stride (per pool) | model max stage width; tie to `EXPERT_DIM_1` |
| `N_WORK_SLABS` | work-pool slab count | Step-1 code uses legacy minimum `MAX_BARRIER_FREE_DEPTH + 1`; real `≥ K_max·per_batch_demand` sizing is retuned with Step 2/3 block-set claims |
| `N_TERMINAL` | terminal (model-I/O) pool count = max concurrent pipelines | like `N_TOKEN_BUFFER` (= 15) |
| `MAX_LAYERS` | `ExpertLocationMap` layer cap | model layer count; init 64 |
| `MAX_EXPERTS_PER_LAYER` | `ExpertLocationMap` expert cap | model experts/layer; init 128 |
| `MAX_BLOCK_CLASS` | `BlockClass` namespace cap | fixed in Step 2; reserve placeholder |
| `WEIGHT_POOL_CAP_BYTES` | `WeightPool` HBM capacity cap | model weight bytes; init placeholder, real value from loader (5.2) |

`d` = FFN fused-kernel ping-pong depth. `SLAB_ROWS` small on purpose → re-batching is the common case
(§3b); pick `N_BATCH_ROW` large enough that each slab is still GEMM-efficient, then settle exact values
by sweep. Row sidecar arenas size to each pool's block row capacity (`N_BATCH_ROW` terminal, `SLAB_ROWS`
work). No join-meta constant/arena (D1.15 dropped); Recombine sizes its accumulator's scoreboard `expected`
from the routing histogram at issue (Step 3 M3).

## File-Level Edit Plan

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | Replace `TokenInBuffer`/`TokenOutBuffer` with `DataBlock`; add descriptor fields `pool_id`, `dblock_id`, `matrix_offset_bytes`; add `BlockClass`, `BlockRole` (`Source/Sink/Scratch/Pinned` — **no** `Join`), `BlockRef`, `DestRoute`, `TokenId`, **`ContribCount{expected,arrived}`** + `DataBlock.contrib_count` (reserved inert); reserve `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`, `ExpertLocationEntry` / `ExpertLocationMap`; update `ScoreBoard.input/output` to `DataBlock*`. **No** `RetainPolicy`/retained-`JoinMeta`/`join_epoch`/`retain_policy` (D1.15 — retention dropped) |
| `include/device_config.cuh` | Drop `ti/to/ti_size/to_size/ibuf`; add **terminal + work pools** (counts `N_TERMINAL`/`N_WORK_SLABS`), HBM matrix arena bases/sizes, sidecar arena pointers, per-`(dev,pool)` peer arena-base table, and **reserve** the inert `credits` field + the `ContribCount` arena pointer; reserve pointers for weight/map substrate if harmless (no retained join-meta arena — D1.15) |
| `include/data_substrate.cuh` (new) | Resolver helpers `ResolveBlockMeta/ResolveBlockMatrix/ResolveRowPtr(BlockRef)`; single-shot peer decode (arena-base table + arithmetic, no remote descriptor read) |
| `include/scheduler_daemons.cuh` | Keep `FetchBuffer` signature if possible; implementation becomes CAS |
| `src/scheduler_daemons.cu` | Convert `FetchBuffer` to CAS; update `JobIssuer`/`SBW` field names; carve legacy scratch from HBM work pool until Step 3 (admission-credit wiring is Step 2/3) |
| `src/io_interface.cu` | `DataFeeder` / `MonitorAndMoveData*` write `DataBlock` fields and claim by CAS |
| `src/device_agent.cu` | Allocate two pools (terminal + work); terminal metadata via `cudaHostAllocMapped`, work metadata via `cudaMalloc`; allocate one HBM matrix arena per pool (terminal batch-sized slices, work slab-sized slices); hand-initialize each DataBlock descriptor with arena offsets/pointers; allocate dest-route + token-id + **`ContribCount`** sidecar arenas (ContribCount inert); populate `d_config` (no retained join-meta arena — D1.15) |
| `tests/datablock_test.cu` | Add Step-1 unit tests |
| `Makefile` | Add `datablock-test` target, single-call nvcc style like `expert-ffn-test` |

## Implementation Tasks

### A. Types
- [x] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) and `BlockRole` enum
  (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
  Role meaning: `Source` = read input, `Sink` = write output, `Scratch` = temp workspace,
  `Pinned` = retained input/residual held past normal source cleanup.
- [x] **D1.15 — retention dropped:** `BlockRole` stays `{Source, Sink, Scratch, Pinned}` — no `Join`; no
  `RetainPolicy` (Recombine uses an ordinary `B_FILLING` accumulator, not a retained anchor).
- [ ] **D1.15 — reserve `ContribCount {uint16_t expected; uint16_t arrived;}`** (per-token Recombine
  counter). Inert in 5a; the phase-5b re-batch SOP wires+runs it. Not in shipped v1 code yet.
- [x] Add `BlockRef {device_id, pool_id, dblock_id, row_id, slot_epoch}`.
- [x] Add `DestRoute {batch_id, dest: BlockRef, expert_id, kv_loc}`.
- [x] Add `TokenId {seq_id, pos}`; `seq_id` is globally unique.
- [x] Define `DataBlock` fields from the design, including `pool_id`, `dblock_id`,
  `matrix_offset_bytes`, `token_col_cap` (fixed physical row stride), and `slot_epoch` (recycle
  generation, distinct from batch `epoch_id`); keep legacy `func_type`, `directive_type`, and
  `request_id` for `BlockClass::Legacy`.
- [ ] **D1.15 — add `DataBlock.contrib_count` (`ContribCount*`, `nullptr` in Legacy/until 5b)**, row-parallel
  alongside `dest_route`/`token_id`; `n_rows_meta` covers its length. No `join_meta`/`n_join_meta`/
  `retain_policy`/`join_epoch` (retention dropped). 5a combine rides scoreboard `expected`; 5b uses `contrib_count`.
- [ ] **Add `DataBlock.valid` (`uint8_t*`, `nullptr` until 5b)** — per-row occupancy marker, row-parallel
  alongside `contrib_count`; `n_rows_meta` covers its length. Reception-only; **byte-per-row, not packed bits**.
- [x] Update `ScoreBoard.input/output` to `DataBlock*`.
- [x] Reserve substrate ABI structs: `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`,
  `ExpertLocationEntry`, `ExpertLocationMap`.

### B. Allocation
- [x] Allocate two `DataBlock <pool>_blocks[N]` descriptor arrays (terminal `N_TERMINAL`, work
  `N_WORK_SLABS`) + `pool[]` pointer arrays; `BlockRef.pool_id` selects pool.
- [x] Allocate one contiguous HBM matrix arena for the terminal pool:
  `N_TERMINAL * BUFFER_SIZE` bytes.
- [x] Allocate one contiguous HBM matrix arena for the work pool:
  `N_WORK_SLABS * BUFFER_SIZE` bytes in the Step-1 legacy carve; the small-slab formula
  (`N_WORK_SLABS * SLAB_ROWS * token_col_cap * sizeof(dtype)`) rides the Step-2/3 block-set claim.
- [x] Hand-initialize every descriptor:
  `pool_id`, `dblock_id`, `matrix_offset_bytes`, and `matrix = arena_base + matrix_offset_bytes`.
  This makes `DataBlock` a logical slice descriptor over singleton HBM arenas, not an owner of an
  independent matrix allocation. `matrix` is a local cached pointer; resolvers remain authoritative.
- [ ] Allocate `DestRoute` + `TokenId` sidecar arenas sized to each pool's block row capacity
  (`N_BATCH_ROW` terminal, `SLAB_ROWS` work); set each `block.dest_route` / `block.token_id`.
  **Partial:** work-pool arenas are allocated and wired on each work `DataBlock`; terminal term-in
  sidecar arenas are allocated/exported through `DeviceConfig`, but terminal `DataBlock` descriptors do
  not yet point at those sidecars.
- [ ] **D1.15 — allocate `ContribCount` arena** (per pool) `cudaMalloc(ContribCount[N_blocks * rows_cap])`,
  row-parallel like dest-route/token-id; wire `block.contrib_count` (inert/`nullptr` until 5b). No retained
  join-meta arena (retention dropped); the Recombine accumulator is an ordinary `B_FILLING` sink.
- [ ] **allocate `valid` (occupancy) arena** (per pool) `cudaMalloc(uint8_t[N_blocks * rows_cap])`,
  row-parallel like contrib-count; wire `block.valid` (inert/`nullptr` until 5b); zero-init at claim.
- [ ] **`MoveRow` + sidecar registry (core primitive)** — `MoveRow(dst,dpos,src,spos)` copies `matrix` row
  + every registered sidecar (`dest_route`/`token_id`/`contrib_count`; `valid` deliberately excluded) under
  one index. Generalizes the existing sidecar-preservation packing into a registry-driven core primitive.
- [x] Allocate terminal-pool (model-I/O) metadata in pinned-mapped DRAM.
- [x] Allocate work-pool (internal + reception) metadata in HBM — single pool, no separate P2P regime.
- [x] Reserve `WeightPool` capacity constants as HBM caps; real loader fills descriptors later.

### C. Claim / Release
- [x] Rewrite `FetchBuffer` to `compare_exchange_strong` with acquire/release semantics.
- [x] Confirm existing single-writer call sites still take the same fast path.
- [x] Keep acquisition through the v1 `Claim`/`Release` behavior. **v1 has no separate free-list
  structure:** claim = `FetchBuffer` scan for the desired state → CAS to the in-use/filling state;
  ordinary release flips back to `B_CLEANED`. The status-CAS-scan *is* the distributor (explicit index
  free-list and named `Claim`/`Release` wrappers = later bucketed-slab swap).
- [x] **D1.15 dropped:** no retained-anchor release path. Recombine's accumulator is an ordinary
  `B_FILLING` sink published `B_READY` on scoreboard completion; ordinary release applies.
- [x] Peer decode is **single-shot** from `BlockRef` + per-`(dev,pool)` arena-base table + compile-time
  `SLAB_BYTES`/stride — **never read the remote descriptor** on the P2P write path.
- [ ] `Release` bumps `block.slot_epoch`; every resolve/return compares `ref.slot_epoch` vs
  `block.slot_epoch` and rejects a mismatch (recycled slot). The resolver stale check and sidecar
  round-trip predicate are tested; the actual release-time epoch bump is still pending.
- [x] **D1.15 dropped:** no `join_epoch`. Only `slot_epoch` (physical recycle guard) exists; Recombine
  validates `slot_epoch` on contribution acceptance.
- [x] `ResolveRowPtr` strides by `token_col_cap` (fixed allocated width), **not** `token_col_n`:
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

**Terminal sub-pool resolution (Step-2 concern).** `POOL_TERMINAL` resolves to `term_in` in Step 1. When
Pipeline role-stamping starts routing output through the terminal pool (Step 2), the resolver must also map
`POOL_TERMINAL → term_out` (the terminal regime is realized as the in/out-split, per "terminal pool stays
in/out-split" above). Until then a `term_out` `BlockRef` is never produced, so the gap is inert.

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
- [x] `JobIssuer` fetch pair uses `DataBlock` + CAS.
- [x] `InitOutBuffer` / `InitScoreboard` field names become `DataBlock` field names.
- [x] Sink `token_row_n` / `token_col_n` are set at claim/stamp time; legacy path may set them once.
- [x] `ScoreBoardWatcher` flips sink/source status on `DataBlock`.
- [x] **D1.15 dropped:** no retained status encoding. Recombine's accumulator stays in the existing
  `B_FILLING` state (already invisible to `B_READY` source scans and `B_CLEANED` sink claims) until SBW
  publishes it `B_READY` on scoreboard completion. No `B_RESERVED`/`B_JOINING`.
- [x] Legacy scratch ring is carved from claimed HBM work-pool blocks until Step 3 all-or-nothing
  block-set claim exists.
- [ ] **(Step 2/3, not Step 1)** Admission-credit wiring — JobIssuer `fetch_sub` admit / SBW `fetch_add`
  on complete / `K_max` compute / load-time assert. Step 1 only **reserves** the `credits` field and
  sizes pools so `K_max ≥ 1` is satisfiable. Admission is a pipeline phenomenon, not a buffer one.

### E. Host Interface
- [ ] Host feeder claims `B_CLEANED` by CAS, writes input matrix, stamps token sidecars, flips
  `B_READY`. **Partial:** feeder writes `DataBlock` matrix/legacy fields and flips status with
  load/store; host-side CAS and sidecar stamping are not in code yet.
- [ ] Feeder stamps `token_id[r] = {globally_unique_seq_id, pos}` and sets `n_rows_meta`.
- [x] Output drain observes `B_READY`, marks `B_INUSE`, copies the logical result D2H, zeroes the HBM
  buffer, then returns block to `B_CLEANED` (load/store path, not CAS).
- [x] Keep status metadata zero-copy for host-boundary blocks; avoid adding status `cudaMemcpy`.

### F. Weight / Resource Placeholders
- [x] Define resolver contract `ResolveWeight(WeightRef) -> TensorDesc`; stub is acceptable in Step 1.
- [x] Document model-load checks near loader TODOs: WorkerOP registered, SOP registered, Pipeline
  legal, manifest covers refs, shapes/dtypes compatible, placement/capacity fits. Step 1 reserves the
  vocabulary; the loadable-program precondition is documented in `IMPLEMENT_step2_pipeline.md`, while the
  code-side loader hook waits for the Step-2/5.2 loader path.
- [x] Add `ResourceSlot` state names `Free`, `Loading`, `Ready`, `Retracting`, `Draining`.
- [x] Keep existing expert arrays wired until Phase 5.2 / migration rewiring.
- [x] Set `WeightRef.shard_id = 0` in 5a; field exists for future TP.

### G. Routing / Map Placeholders
- [x] Define `ExpertLocationMap` shape as `(layer_idx, expert_id) -> availability_bits + epoch`.
- [x] Preserve single-writer availability-bit protocol: publish bit after weight copy + descriptor
  publish; clear bit before drain/reclaim.
- [x] Reserve per `(layer, expert)` epoch validation for 5b dispatch snapshots.
- [x] Keep `BatchContext` unchanged; later `DispatchPlan` sits beside it.

## Test Gate

Green = all of:
1. **CAS race test**: N device threads hammer `FetchBuffer` on a pool with M < N free blocks; exactly M
   succeed, no double claim, no torn status.
2. **Ping-pong test (dense mode)**: K rounds where each round's sink becomes the next source over pool
   size P < K; data integrity preserved.
3. **MoE-fill / re-batching test (sparse mode)**: a batch of `N_BATCH_ROW` rows regrouped across
   `N_EXPERTS` slabs of `SLAB_ROWS`; `count` bump-cursor fills each slab; overflow past `SLAB_ROWS`
   rolls to the next-window slab; row count conserved across the split.
4. **Host-meta zero-copy**: host-boundary block status rotates through pinned-mapped DRAM with no
   status `cudaMemcpy`; matrix stays HBM.
5. **Sidecar preservation**: packing/regroup copies `DestRoute` + `TokenId` under the same row
   permutation and rejects stale `BlockRef.slot_epoch`.
   (No D1.15 retained-Join tests — that substrate was dropped; Recombine correctness is a Step-3/8
   gate over an ordinary `B_FILLING` accumulator + scoreboard `expected`.)
6. **Single-shot peer decode**: `ResolveRowPtr` on a peer `BlockRef` yields the correct address from the
   arena-base table + arithmetic alone (assert vs a known layout); no remote descriptor read.
7. **Regression**: existing single-op `make tapid-test` passes with `BlockClass::Legacy`.

(Admission/deadlock is **not** a Step-1 test — it is a pipeline phenomenon, exercised in Step 2/3 once
JobIssuer + Pipeline drive the `credits` gate. The Step-1 gate proves malloc + claim/CAS + read/write +
resolve correctness only.)

Command gate:
```bash
make datablock-test ARCH=sm_89 && ./build/datablock_test
make tapid-test ARCH=sm_89
```

Record actual GPU model/topology and node name in the progress doc after node verification.
