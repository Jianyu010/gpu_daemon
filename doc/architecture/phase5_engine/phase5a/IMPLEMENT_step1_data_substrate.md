# Phase 5a · Step 1 — Data substrate implementation notes

**Design:** [DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md).
**Progress:** [PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md).

This file is the mutable implementation guide for Step 1. Keep architectural decisions in the design
doc; keep codebase cross-checks, file-level edits, and test commands here. Short architectural
correspondence is included so an implementer can verify each code change against the design.

**OVERVIEW.md is the architectural source of truth.** Naming/structure changes forced by implementation
reality update *these step docs* to match OVERVIEW; reconciling OVERVIEW itself is a separate later
doc-sync pass, never a Step-1 coding blocker.

> **Status (2026-06-29): R1–R7 implemented and GPU-verified on L20X-4.**
> Source now carries all seven residual tasks, and the test gate proves release bump and dense-prefix
> semantics directly. Local dev host cannot run the CUDA gate because `nvcc` is absent; final verification
> was run under `/home/jylong/GPU_Daemon_step1_verify_20260629_174833` on **L20X-4** (4x NVIDIA L20X,
> CUDA 13.0, `sm_89`). R1–R7 =
> rename `BackRoute→DestRoute`;
> reserve `ContribCount`; add `valid`; add `MoveRow`+registry; finish terminal sidecar wiring; `slot_epoch`
> release bump; feeder CAS + `token_id` stamping (see the section below + PROGRESS).
> D1.15 reshaped 2026-06-25:
> **retention machinery dropped** — `BlockRole::Join`, `RetainPolicy`, `JoinMeta`-as-retained-accumulator,
> `join_epoch`, `B_RESERVED`/`B_JOINING` are **not** added. But the per-token **`ContribCount{expected,
> arrived}` counter is RESERVED** as Step-1 substrate ABI (struct + `DataBlock.contrib_count` field +
> per-pool arena) so the phase-5b Attention re-batch SOP adds no Step-1 fields. The shipped v1 code did
> **not** carry `ContribCount`; current Step-1 source now reserves it as task **R2**. The
> protocol-agnostic substrate primitive is also live: `SubstrateContribReset`,
> `SubstrateContribArrive`, and `SubstrateContribReady` provide zero-init, atomic arrive, and threshold-read.
> What stays deferred to 5b is setting `expected` from routing fan-in and running the Recombine consumer.
> 5a combine itself is batch-cohesive (scoreboard `expected`).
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

## Implementation Record and R1-R7 Closure (authoritative — 2026-06-29)

**Design contract, read as if no code exists.** Step 1 creates the physical storage substrate only:
`DataBlock` slots in terminal/work pools, row-parallel travelling sidecars, logical `BlockRef`
resolution, CAS-based slot claim, and recycle protection via `slot_epoch`. It does **not** decide
pipeline meaning, SOP block-set sizing, model loading, migration policy, or dispatch/combine policy.
Those later wheels must see a stable substrate surface: rows can move with their travelling sidecars,
stale refs fail, terminal host I/O stays claimable, and work-pool blocks can become source/sink/scratch/
reception blocks without adding new storage types.

**Where the code is.** The v1 substrate baseline was already in `main` and was GPU-verified on **L20X-4**
(`datablock_test` 8/8; phase4/ipc e2e ALL PASS). Current branch `tapid_core_abstraction` now carries the
R1–R7 residual Step-1 closure across `include/buffer_types.cuh`, `include/device_config.cuh`,
`include/device_agent.cuh`, `include/data_substrate.cuh`, `src/device_agent.cu`, `src/host_scheduler.cu`,
`src/io_interface.cu`, `src/scheduler_daemons.cu`, and `tests/datablock_test.cu`. So Step 1 is **not** a
from-scratch build — these sections describe the original migration plus the residual closure. Everything
outside R1–R7 remains the v1 substrate surface (DataBlock type, CAS `FetchBuffer`, two-pool arena alloc +
hand-init, `data_substrate.cuh` resolvers + single-shot peer decode, weight/map ABI reservations, and
tests J/K). Each task names exact files/symbols; the design is frozen, so these are mechanical against
[DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md).

Do them in order (later tasks depend on earlier naming/fields). Each must keep the current Legacy smoke
green (`make all tapid`; direct `tapid start/status/stop`) and the `buffer_types.cuh` ABI `static_assert`s
holding.

> **All R1–R7 source changes are present and GPU-verified (2026-06-29); evidence is recorded by the Test Gate below.** R1 rename, R2 `ContribCount`,
> R3 `valid`, R4 `MoveRow`+registry (`include/data_substrate.cuh` `SubstrateMoveRow`), R5 terminal
> sidecar wiring (`term_out` left minimal by design), R6 `slot_epoch` bump at both release sites
> ([scheduler_daemons.cu](../../../../src/scheduler_daemons.cu) SBW return + [io_interface.cu](../../../../src/io_interface.cu) host drain),
> R7 feeder CAS + `token_id` stamping. R-tests: `tests/datablock_test.cu` adds the `SubstrateMoveRow`
> unit (matrix + `DestRoute`+`TokenId`+`ContribCount` carried; `valid` not carried; dense-prefix restored)
> plus a real `SubstrateReleaseToCleaned` recycle-bump unit. The per-task detail below is retained as the
> implementation record.

## Deferred / Not In The Step-1 Source Slice

These items are intentionally outside Step 1. They are not mixed into the landed Step-1 checklist below.

| Deferred item | Why deferred |
|---|---|
| Production `N_WORK_SLABS` retune to the real `K_max * per_batch_demand` MoE/TP value | Step 1 keeps the legacy `MAX_BARRIER_FREE_DEPTH + 1` floor so existing multi-stage paths remain runnable. The real demand value comes from Step 2/3 block-set claims and SOP demand computation. |
| Admission-credit wiring: JobIssuer `fetch_sub` admit, SBW `fetch_add` on complete, `K_max` compute, load-time assert | Step 1 only reserves the inert `credits` field and sizes pools so `K_max >= 1` is satisfiable. Runtime admission is a Pipeline/SOP budget phenomenon owned by Step 2/3, not the buffer substrate. |

### R1 — Rename `BackRoute` → `DestRoute` (design↔code reconciliation; pure rename, zero behavior)
The v1 code used stale `BackRoute`/`back_route`/`home` names; the frozen design uses
`DestRoute`/`dest_route`/`dest` (origin-return is just one case of a generic next-hop ref). Current source
has been renamed across all sites:
- [include/buffer_types.cuh](../../../../include/buffer_types.cuh): `struct BackRoute`→`DestRoute`,
  field `home`→`dest`, `DataBlock.back_route`(`BackRoute*`)→`dest_route`(`DestRoute*`); drop the
  `TODO(p5a-doc-refactor)` rename note (7 refs).
- [include/device_config.cuh](../../../../include/device_config.cuh): `term_in_backroute`/`work_backroute`
  (`BackRoute*`)→`term_in_dest_route`/`work_dest_route`(`DestRoute*`) (3 refs).
- [include/device_agent.cuh](../../../../include/device_agent.cuh): members `d_term_in_backroute_`/
  `d_work_backroute_`, getters `GetTermInBackRoute`/`GetWorkBackRoute`→`*DestRoute` (5 refs).
- [src/device_agent.cu](../../../../src/device_agent.cu): member alloc + descriptor wiring (7 refs).
- [src/host_scheduler.cu](../../../../src/host_scheduler.cu:81): cfg wiring lines 81/83 (3 refs).
- [tests/datablock_test.cu](../../../../tests/datablock_test.cu): test references + comments (10 refs).
- **Accept:** clean compile; `sizeof(DestRoute)==sizeof(BackRoute)` (layout unchanged) so ABI
  `static_assert`s are untouched; `datablock_test` still 8/8.

### R2 — Reserve `ContribCount` ABI + arrive/read primitive (D1.15; 5b owns `expected` population)
- [include/buffer_types.cuh](../../../../include/buffer_types.cuh): add
  `struct ContribCount { uint16_t expected; uint16_t arrived; };` and the field
  `ContribCount* contrib_count{nullptr};` to `DataBlock` (row-parallel, after `token_id`; covered by
  `n_rows_meta`). **No** `JoinMeta`/`RetainPolicy`/`join_epoch`/`B_RESERVED` (retention dropped).
- [include/device_config.cuh](../../../../include/device_config.cuh): per-pool arena ptrs
  `term_in_contrib` + `work_contrib`. Do not add a retained/join-meta arena.
- [include/device_agent.cuh](../../../../include/device_agent.cuh): add arena members + getters beside
  the renamed `d_term_in_dest_route_` / `d_work_dest_route_` family.
- [src/device_agent.cu](../../../../src/device_agent.cu): `cudaMalloc`+`cudaMemset(0)` a
  `ContribCount[N_blocks * rows_cap]` arena per pool; set each descriptor's `contrib_count`
  (`arena + dblock_id*rows_cap`). Inert/`nullptr`-tolerant in 5a; arena exists for the frozen ABI.
- [include/data_substrate.cuh](../../../../include/data_substrate.cuh): add
  `SubstrateContribReset`, `SubstrateContribArrive`, and `SubstrateContribReady`. These are 5a substrate
  primitives only: zero-init at claim, atomic packed-CAS increment of `arrived`, and acquire threshold read.
  No routing knowledge is embedded here.
- **Accept:** struct + field + per-pool arena present; descriptors wired; primitive covered by
  `datablock_test`. No 5a production caller sets `expected`; `expected` population and Recombine consumption
  remain 5b client work.

### R3 — Add `valid` occupancy sidecar (inert until 5b)
- [include/buffer_types.cuh](../../../../include/buffer_types.cuh): add `uint8_t* valid{nullptr};` to
  `DataBlock` (after `contrib_count`). **Byte-per-row, NOT packed bits** (static-offset dispatch writers
  never CAS-contend). Reception-class only; `nullptr` elsewhere; **consumed** by the GatherGroup regroup,
  does **not** travel (excluded from the R4 registry).
- [include/device_config.cuh](../../../../include/device_config.cuh): arena ptr `work_valid`
  (Reception lives in the work pool; terminal has none unless a later terminal-reception edge exists).
- [include/device_agent.cuh](../../../../include/device_agent.cuh): add `d_work_valid_` member + getter.
- [src/device_agent.cu](../../../../src/device_agent.cu): `cudaMalloc`+`cudaMemset(0)` a
  `uint8_t[N_blocks * rows_cap]` work-pool arena; wire `block.valid` (zero-init at claim once 5b uses it).
- **Accept:** field + work-pool arena present, inert.

### R4 — `MoveRow` + sidecar registry (TAPID **core** primitive)
- [include/data_substrate.cuh](../../../../include/data_substrate.cuh) (or a sibling): a substrate-owned
  registry — `{ offset-of-sidecar-ptr-in-DataBlock, elem_size }` per **travelling** sidecar
  (`dest_route`, `token_id`, `contrib_count`; **`valid` excluded** — it is the permutation *driver*, not a
  passenger). `MoveRow(DataBlock* dst, uint32_t dst_pos, DataBlock* src, uint32_t src_pos)` copies the
  `matrix` row **and every registered sidecar** under one index. Adding a sidecar later auto-participates
  with no WorkerOp edit.
- After a pack, the dense destination needs no occupancy marker:
  `dst.token_row_n = dst.count = popcount(src.valid)` (dense-prefix invariant restored).
- **Accept:** new unit test (see R-tests) proves all registered sidecars travel together under one
  permutation and `valid` does not.

### R5 — Finish terminal-descriptor sidecar wiring (partial → done)
v1 allocates the `term_in` sidecar arenas but the **terminal `DataBlock` descriptors don't point at
them**, and `term_out` has no sidecar arenas.
- [src/device_agent.cu](../../../../src/device_agent.cu): set each `term_in` descriptor's
  `dest_route`/`token_id` to `arena + dblock_id*rows_cap` (rows_cap = `N_BATCH_ROW`). (The terminal
  `contrib_count` arena + descriptor wiring is owned by R2 — both pools — so it is not repeated here.)
- Keep `term_out` minimal in Step 1: no `term_out` sidecar arena until Step 2 stamps a consuming output
  edge that needs one. Document this inline near the `term_out` descriptor init so the absence is
  deliberate, not an allocation miss.
- **Accept:** terminal descriptors resolve their sidecars; round-trip sidecar test passes on the terminal
  pool too.

### R6 — `slot_epoch` release-time bump (recycle guard is currently half-wired)
Resolver stale-check + the round-trip predicate are tested, but **no site bumps `slot_epoch` on
release**, so the guard never actually fires in the live path. Add `block->slot_epoch++` at the two
return-to-`B_CLEANED` sites:
- [src/scheduler_daemons.cu:666](../../../../src/scheduler_daemons.cu:666) — SBW source return
  (`this_sb->input->status.store(B_CLEANED)`).
- [src/io_interface.cu:168](../../../../src/io_interface.cu:168) — host output drain return.
- Bump the (plain `uint32_t`) `slot_epoch` **ordered before** the `B_CLEANED` release-store — the store's
  release semantics publish the new epoch, so a thread that later acquire-claims the recycled slot sees it.
  (`slot_epoch` is best-effort recycle detection, not the primary safety; the status CAS is. Do **not**
  make it atomic.) **Accept:** extend the recycle-guard test to drive a real release and confirm a
  pre-release `BlockRef` is rejected after one round.

### R7 — Host feeder: CAS claim + `token_id` stamping
- [src/io_interface.cu:131](../../../../src/io_interface.cu:131): the feeder claims a `B_CLEANED`
  terminal block with **`compare_exchange`** (mirror the device `FetchBuffer` claim) instead of the
  current load/store, so a future remote/host co-writer can't double-claim.
- At model ingest, stamp `token_id[r] = { globally_unique_seq_id, pos }` and set `n_rows_meta`
  (`seq_id` is the Recombine gather key + per-sequence fire-signal input — D1.8).
- Use `request_id` as the initial globally unique `seq_id` source for the existing host API; if later
  batching packs multiple sequences into one terminal block, the feeder must stamp each sequence's real
  external id instead.
- **Accept:** feeder uses CAS; ingested terminal blocks carry a populated `token_id` array + correct
  `n_rows_meta`.

### R-tests — gate additions (extend `tests/datablock_test.cu`)
- Extend the **sidecar-preservation** test to also carry `contrib_count` under `MoveRow` (registry-driven).
- Add a **`MoveRow` registry** unit: every registered travelling sidecar moves under one index; `valid`
  is **not** moved; `popcount(valid)`→dense `token_row_n/count` after a pack.
- Extend the **recycle-guard** test to exercise the real R6 release bump.
- Keep all existing J/K gates green; re-verify on **L20X-4** (H200 fallback) and log in
  [PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md) §K.

**Definition of done for Step 1:** R1–R7 landed, `datablock_test` green (including the new units), Legacy
build/daemon smoke green (`make all tapid`; direct `tapid start/status/stop`), re-verified on a real GPU
node — then Step 1 can be **frozen**.

## Architectural Correspondence

Step 1 implements the activation half of the data substrate first:
- one `DataBlock` type in **two pools** (terminal: pinned-DRAM meta; work: HBM meta) replaces
  `TokenInBuffer`, `TokenOutBuffer`, and the global `ibuf` scratch ring. HBM is globally P2P-enabled,
  so `Reception` lives in the HBM work pool with no separate P2P meta regime;
- sidecar arenas hold `DestRoute` and `TokenId` row metadata + a **reserved** per-token `ContribCount`
  counter arena. The reset/arrive/ready primitive is live in 5a; `expected` population and the Recombine
  consumer remain 5b client work. No retained `JoinMeta` (D1.15 — retention dropped);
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
  │   └─ ContribCount sidecar arena    (arena + reset/arrive/ready live; 5b sets expected/runs consumer)
  │
  └─ Pool[work]
      ├─ DataBlock descriptors[N_WORK_SLABS]
      ├─ matrix_arena: one big HBM allocation
      ├─ DestRoute sidecar arena
      ├─ TokenId sidecar arena
      ├─ ContribCount sidecar arena    (arena + reset/arrive/ready live; 5b sets expected/runs consumer)
      └─ valid (occupancy) arena       (uint8_t, work-pool only; reserved inert; 5b wires+runs)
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
  Release-time bumping is implemented through `SubstrateReleaseToCleaned` at the live release sites.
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
| new sidecar arenas | Add dest-route + token-id + **`ContribCount`** arena pointers (ContribCount reserved ABI + 5a reset/arrive/ready primitive; no retained join-meta arena — D1.15) |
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
| `include/buffer_types.cuh` | Replace `TokenInBuffer`/`TokenOutBuffer` with `DataBlock`; add descriptor fields `pool_id`, `dblock_id`, `matrix_offset_bytes`; add `BlockClass`, `BlockRole` (`Source/Sink/Scratch/Pinned` — **no** `Join`), `BlockRef`, `DestRoute`, `TokenId`, **`ContribCount{expected,arrived}`** + `DataBlock.contrib_count` (reserved ABI; reset/arrive/ready primitive live in 5a); reserve `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`, `ExpertLocationEntry` / `ExpertLocationMap`; update `ScoreBoard.input/output` to `DataBlock*`. **No** `RetainPolicy`/retained-`JoinMeta`/`join_epoch`/`retain_policy` (D1.15 — retention dropped) |
| `include/device_config.cuh` | Drop `ti/to/ti_size/to_size/ibuf`; add **terminal + work pools** (counts `N_TERMINAL`/`N_WORK_SLABS`), HBM matrix arena bases/sizes, sidecar arena pointers, per-`(dev,pool)` peer arena-base table, the `ContribCount` arena pointer, and the admission-credit placeholder field; reserve pointers for weight/map substrate if harmless (no retained join-meta arena — D1.15; `ContribCount` reset/arrive/ready lives in `data_substrate.cuh`) |
| `include/data_substrate.cuh` (new) | Resolver helpers `ResolveBlockMeta/ResolveBlockMatrix/ResolveRowPtr(BlockRef)`; single-shot peer decode (arena-base table + arithmetic, no remote descriptor read) |
| `include/scheduler_daemons.cuh` | Keep `FetchBuffer` signature if possible; implementation becomes CAS |
| `src/scheduler_daemons.cu` | Convert `FetchBuffer` to CAS; update `JobIssuer`/`SBW` field names; carve legacy scratch from HBM work pool until Step 3 (admission-credit wiring is Step 2/3) |
| `src/io_interface.cu` | `DataFeeder` / `MonitorAndMoveData*` write `DataBlock` fields and claim by CAS |
| `src/device_agent.cu` | Allocate two pools (terminal + work); terminal metadata via `cudaHostAllocMapped`, work metadata via `cudaMalloc`; allocate one HBM matrix arena per pool (terminal batch-sized slices, work slab-sized slices); hand-initialize each DataBlock descriptor with arena offsets/pointers; allocate dest-route + token-id + **`ContribCount`** sidecar arenas; populate `d_config` (no retained join-meta arena — D1.15; 5b still sets `expected` and runs the consumer) |
| `tests/datablock_test.cu` | Add Step-1 unit tests |
| `Makefile` | Add `datablock-test` target, single-call nvcc style like `expert-ffn-test` |

## Implementation Tasks

> **Note (2026-06-29):** the `[ ]` items below (ContribCount reserve + field, `valid` field/arena,
> `MoveRow`, terminal sidecar wiring, `slot_epoch` release bump, feeder CAS + `token_id` stamping) are
> **all closed by R1–R7** above (compile-green and GPU-verified). This A–G list is kept as the original
> migration record; the R1–R7 section is the authoritative residual tracker.

### A. Types
- [x] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) and `BlockRole` enum
  (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
  Role meaning: `Source` = read input, `Sink` = write output, `Scratch` = temp workspace,
  `Pinned` = retained input/residual held past normal source cleanup.
- [x] **D1.15 — retention dropped:** `BlockRole` stays `{Source, Sink, Scratch, Pinned}` — no `Join`; no
  `RetainPolicy` (Recombine uses an ordinary `B_FILLING` accumulator, not a retained anchor).
- [x] **D1.15 — reserve `ContribCount {uint16_t expected; uint16_t arrived;}`** (per-token Recombine
  counter). 5a owns the arena plus reset/arrive/ready primitive; the phase-5b re-batch SOP sets `expected`
  and consumes readiness.
- [x] Add `BlockRef {device_id, pool_id, dblock_id, row_id, slot_epoch}`.
- [x] Add `DestRoute {batch_id, dest: BlockRef, expert_id, kv_loc}`.
- [x] Add `TokenId {seq_id, pos}`; `seq_id` is globally unique.
- [x] Define `DataBlock` fields from the design, including `pool_id`, `dblock_id`,
  `matrix_offset_bytes`, `token_col_cap` (fixed physical row stride), and `slot_epoch` (recycle
  generation, distinct from batch `epoch_id`); keep legacy `func_type`, `directive_type`, and
  `request_id` for `BlockClass::Legacy`.
- [x] **D1.15 — add `DataBlock.contrib_count` (`ContribCount*`, `nullptr` in Legacy/until 5b)**, row-parallel
  alongside `dest_route`/`token_id`; `n_rows_meta` covers its length. No `join_meta`/`n_join_meta`/
  `retain_policy`/`join_epoch` (retention dropped). 5a combine rides scoreboard `expected`; 5b uses `contrib_count`.
- [x] **Add `DataBlock.valid` (`uint8_t*`, `nullptr` until 5b)** — per-row occupancy marker, row-parallel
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
- [x] Allocate `DestRoute` + `TokenId` sidecar arenas sized to each pool's block row capacity
  (`N_BATCH_ROW` terminal, `SLAB_ROWS` work); set each `block.dest_route` / `block.token_id`.
  **Current policy:** work-pool arenas and terminal `term_in` arenas are allocated/wired; `term_out`
  sidecars intentionally remain null until Step 2 stamps a consuming output edge.
- [x] **D1.15 — allocate `ContribCount` arena** (per pool) `cudaMalloc(ContribCount[N_blocks * rows_cap])`,
  row-parallel like dest-route/token-id; wire `block.contrib_count`. No retained join-meta arena
  (retention dropped); the Recombine accumulator is an ordinary `B_FILLING` sink.
- [x] **ContribCount arrive/read substrate primitive** — `SubstrateContribReset` zero-inits the live row range
  at claim; `SubstrateContribArrive` atomically increments `arrived` with a packed 4-byte CAS; and
  `SubstrateContribReady` reads `arrived >= expected` with acquire ordering. 5b still owns `expected`
  population and the Recombine SOP consumer.
- [x] **allocate `valid` (occupancy) arena** (per pool) `cudaMalloc(uint8_t[N_blocks * rows_cap])`,
  row-parallel like contrib-count; wire `block.valid` (inert/`nullptr` until 5b); zero-init at claim.
- [x] **`MoveRow` + sidecar registry (core primitive)** — `MoveRow(dst,dpos,src,spos)` copies `matrix` row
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
- [x] `Release` bumps `block.slot_epoch`; every resolve/return compares `ref.slot_epoch` vs
  `block.slot_epoch` and rejects a mismatch (recycled slot). `SubstrateReleaseToCleaned` is used at both
  release sites and covered by the standalone recycle-bump unit.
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
- [x] Admission-credit runtime wiring remains out of Step 1; see **Deferred / Not In The Step-1 Source Slice**.

### E. Host Interface
- [x] Host feeder claims `B_CLEANED` by CAS, writes input matrix, stamps token sidecars, flips
  `B_READY`.
- [x] Feeder stamps `token_id[r] = {globally_unique_seq_id, pos}` and sets `n_rows_meta`.
- [x] Output drain observes `B_READY`, marks `B_INUSE`, copies the logical result D2H, zeroes the HBM
  buffer, then returns block to `B_CLEANED` through `SubstrateReleaseToCleaned`.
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

Step 1 is a substrate/foundation step. Do **not** judge it by final TAPID semantics that belong to
Steps 2–6. Judge it by the contracts Step 1 owns, plus a bounded Legacy compatibility smoke while that
path is still meant to run.

### Gate 0 — Build/link surface
- **Purpose:** prove the changed ABI is visible to real translation units.
- **Pass:** all touched headers and users compile/link in the local build target.
- **Fail:** missing include, stale type name (`BackRoute`, `back_route`, `home`), stale getter/config field,
  or struct/API mismatch in any normal target.
- **Command:**
  ```bash
  make all ARCH=sm_89
  ```

### Gate 1 — Step-owned substrate contracts (`datablock_test`)
The standalone substrate gate must check only facts owned by Step 1:
1. **CAS claim uniqueness:** N device threads hammer a pool with M < N `B_CLEANED` blocks; exactly M
   claims succeed; every claimed slot has one winner; no slot remains in the old state after a winning claim.
2. **Dense reuse / ping-pong:** K>P reuse rounds over a pool of size P; each round reads prior output as
   next input; matrix contents survive the status rotation.
3. **Sparse reception / regroup shape:** `N_BATCH_ROW` rows route across `N_EXPERTS` work slabs of
   `SLAB_ROWS`; per-slab `count` cursors produce a conserved row total; overflow rolls to the next-window
   slab rather than overwriting.
4. **Host-meta zero-copy:** terminal `DataBlock` metadata is pinned-mapped; device and host observe the
   same `status` object without copying status bytes; matrix payload remains HBM.
5. **Travelling sidecar preservation:** one permutation carries `DestRoute`, `TokenId`, and
   `ContribCount` under the same source row index as the matrix row.
6. **`valid` exclusion:** `valid` is consumed as the sparse-row driver and is not copied by `MoveRow`.
7. **Dense-prefix restoration:** a pack using `valid` sets destination logical occupancy to
   `popcount(valid)` (`token_row_n` and the fill cursor agree). This can be tested in a tiny helper even
   before 5b owns the real regroup SOP.
8. **Recycle guard:** a `BlockRef` minted before release is rejected after release bumps `slot_epoch`;
   the test must exercise a real release/bump path, not only a hand-written equality predicate.
9. **Single-shot peer decode:** peer row address is derived from arena-base table + `BlockRef` arithmetic
   only; no remote descriptor read is needed.
- **Command:**
  ```bash
  make datablock-test ARCH=sm_89 && ./build/datablock_test
  ```

### Gate 2 — Legacy compatibility smoke (`tapid_test` / `tapid`)
- **Purpose:** prove Step 1 did not accidentally break the existing `BlockClass::Legacy` runtime path while
  the implementation still claims compatibility.
- **Pass:** current single-op TAPID smoke runs and exits 0.
- **Fail:** hang, nonzero exit, or output corruption in the unchanged Legacy path.
- **Command:**
  ```bash
  make all tapid ARCH=sm_89
  ./build/tapid start 0 1 2 --socket /tmp/tapid_step1.sock &
  ./build/tapid status --socket /tmp/tapid_step1.sock
  ./build/tapid stop
  ```
- **Intentional-break rule:** if a later Step 2–6 refactor intentionally invalidates the old smoke path,
  do **not** count `tapid_test`/`tapid` smoke failure as a Step-1 substrate failure. The commit/IMPLEMENT update must
  name:
  - old gate being retired or xfailed;
  - exact reason it is no longer a valid semantic test;
  - replacement gate that proves the new contract.

### Gate 3 — Live GPU freeze evidence
- **Purpose:** catch runtime/coherence/shutdown failures that static/unit gates cannot prove.
- **Pass before freeze:** run Gate 1 + Gate 2 on a real GPU node, record GPU model/topology, command,
  exit code, and any watchdog used in [PROGRESS_step1_data_substrate.md](PROGRESS_step1_data_substrate.md).
- **Preferred node:** L20X-4; H200 fallback only if explicitly recorded.
- **Current evidence (2026-06-29):** `/home/jylong/GPU_Daemon_step1_verify_20260629_174833`,
  L20X-4, 4x NVIDIA L20X, CUDA 13.0, `sm_89`. `make clean && make all tapid datablock-test ARCH=sm_89`
  exited 0; `./build/datablock_test` exited 0 with 12/12 PASS; direct `tapid start/status/stop` exited 0
  with PONG and clean shutdown; `make phase4-e2e ipc-e2e ARCH=sm_89` exited 0; watchdog runs
  `timeout 240 ./build/phase4_e2e_runner 0 1 2 --all` and
  `timeout 240 ./build/ipc_e2e_runner 0 1 2 --all` both exited 0.

### Non-goals
- Admission/deadlock is **not** a Step-1 test; it is a Pipeline/SOP phenomenon and starts when Step 2/3
  drive `credits`.
- Final MoE dispatch/combine correctness is **not** a Step-1 test; Step 1 only proves the storage,
  sidecar, claim/release, and address-resolution contracts that those later SOPs depend on.
