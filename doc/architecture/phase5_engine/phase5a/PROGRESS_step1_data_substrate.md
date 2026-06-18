# Phase 5a · Step 1 — Data substrate (progress)

**Status: NOT STARTED.** Design: [DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md).
Implementation notes: [IMPLEMENT_step1_data_substrate.md](IMPLEMENT_step1_data_substrate.md).

## Task checklist

### A. Types
- [ ] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) + `BlockRole` enum (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
- [ ] Add `BlockRef` (`device_id, pool_id, dblock_id, row_id, slot_epoch`) + `BackRoute` (`batch_id, home: BlockRef, expert_id, kv_loc`) — travelling logical slot sidecar resolved by substrate.
- [ ] Add `TokenId` struct (`seq_id, pos`) — logical identity side array; `seq_id` is globally unique.
- [ ] Define `DataBlock` (fields per design §2); add arena descriptor fields (`pool_id`, `block_idx`, `matrix_offset_bytes`, `token_col_cap`, `slot_epoch`), `token_id` ptr, and `n_rows_meta`; keep legacy `func_type`/`directive_type`/`request_id`.
- [ ] Add substrate address resolver helpers: `ResolveBlockMeta(BlockRef)`, `ResolveBlockMatrix(BlockRef)`, `ResolveRowPtr(BlockRef, col)`.
- [ ] Remove `TokenInBuffer` / `TokenOutBuffer`; update `ScoreBoard.input/output` → `DataBlock*`.
- [ ] Reserve substrate ABI structs in `buffer_types.cuh`: `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`, `ExpertLocationEntry` / `ExpertLocationMap` (no loader or migration behavior in this step).

### B. CAS claim
- [ ] Rewrite `FetchBuffer` to `compare_exchange_strong` (`include/scheduler_daemons.cuh` + `src/scheduler_daemons.cu`).
- [ ] Confirm existing single-writer call sites behave identically.

### C. Allocation (§3)
- [ ] Two `DataBlock <pool>_blocks[N]` descriptor arrays (terminal + work) + `pool[]` pointer arrays; `BlockRef.pool_id` selects pool.
- [ ] Allocate one contiguous HBM matrix arena per pool; hand-initialize each `DataBlock` descriptor with `pool_id`, `block_idx`, `matrix_offset_bytes`, and `matrix = arena + offset`.
- [ ] Back-route arena (per pool) `cudaMalloc(BackRoute[N_blocks * rows_cap])` (rows_cap = `N_BATCH_ROW` terminal, `SLAB_ROWS` work); wire `block.back_route`.
- [ ] Token-id arena (per pool) `cudaMalloc(TokenId[N_blocks * rows_cap])`; wire `block.token_id`.
- [ ] Size `N_WORK_SLABS` ≥ `K_max·per_batch_demand` for the **MoE** profile + "≥1 expert-FFN fits" floor.
- [ ] Reserve `WeightPool` capacity constants as HBM capacity caps; loader/manifest fills `TensorDesc` in Phase 5.2.

### D. Daemon wiring
- [ ] `JobIssuer` fetch pair uses `DataBlock` + CAS (`src/scheduler_daemons.cu`).
- [ ] `InitOutBuffer` / `InitScoreboard` field renames + carry `block_class`/`layer_idx` (defaults).
- [ ] Set sink `token_row_n`/`token_col_n` at claim time (§5); legacy = once.
- [ ] `ScoreBoardWatcher` flip/clean path on `DataBlock`.
- [ ] Legacy scratch ring carved from `pool[]` (full per-SOP claim is Step 3).

### E. Meta-pools + admission credit (§3c, §3d)
- [ ] Two-pool meta allocation: **terminal pool** struct array in pinned-mapped DRAM (`cudaHostAllocMapped`); single **HBM work pool** for internal + `Reception` (HBM is globally P2P-enabled — no separate P2P regime). Matrix arenas are HBM.
- [ ] Sink meta-pool chosen by Pipeline edge (TERMINAL→DRAM, else HBM) — rides the Step-2 successor stamp.
- [ ] `credits{K_max}` device atomic; JobIssuer admits stage-0 on `fetch_sub`; SBW `fetch_add` on batch-complete.
- [ ] Compute `K_max = min_p floor((cap_p−reserve_p)/per_batch_demand_p)` from the loaded Pipeline×SOPs.
- [ ] Load-time assert `cap_p−reserve_p ≥ per_batch_demand_p` (else config error, not hang).

### F. DeviceConfig / BatchContext (§6, §7)
- [ ] `d_config`: drop `ti/to/ti_size/to_size` **and `ibuf[]`**; add `pool/pool_size` (per-pool) + back-route arena ptr + **token-id arena ptr** + `credits`.
- [ ] Confirm all other `d_config` fields untouched (see implementation notes).
- [ ] `BatchContext` left as-is (HBM-resident; Step 8 reuses) — no change.

### G. Host interface
- [ ] `DataFeeder` / `MonitorAndMoveData*` in `src/io_interface.cu` write `DataBlock` fields.
- [ ] Feeder stamps `token_id[r] = {globally_unique_seq_id, pos}` at model ingest + sets `n_rows_meta` (resident under 5a home-return policy).
- [ ] Host claims a `B_CLEANED` block by CAS (mirror device claim).

### H. Weight/resource substrate placeholders
- [ ] Define resolver contract `ResolveWeight(WeightRef) -> TensorDesc`; implementation may be a stub until Phase 5.2.
- [ ] Document loadable-model checks in code comments or loader TODOs: registered WorkerOPs, registered SOPs, Pipeline legality, manifest coverage, shape/dtype compatibility, and `WeightPool`/placement capacity.
- [ ] Add `ResourceSlot` state names (`Free/Loading/Ready/Retracting/Draining`) for expert migration receive space; existing expert arrays remain wired until Phase 5.2 / migration steps.
- [ ] Reserve `shard_id` in `WeightRef` for future TP; 5a sets it to 0.

### I. Routing/map substrate placeholders
- [ ] Define `ExpertLocationMap` shape as `(layer_idx, expert_id) -> availability_bits + epoch`.
- [ ] Preserve current single-writer availability-bit protocol: publish bit only after weight copy + descriptor publish; clear bit before drain/reclaim.
- [ ] Reserve per `(layer, expert)` epoch check for dispatch snapshot validation; Step 8 will build/retry `DispatchPlan` entries from it.
- [ ] Keep `BatchContext` as HBM histogram metadata; later `DispatchPlan` sits beside it instead of replacing it.

### J. Tests
- [ ] `tests/datablock_test.cu` — CAS race (M<N free, exactly M succeed, no double-claim).
- [ ] `tests/datablock_test.cu` — ping-pong K rounds (dense mode) over pool size P<K, integrity preserved.
- [ ] `tests/datablock_test.cu` — **MoE-fill / re-batching** (sparse mode): `N_BATCH_ROW` rows regrouped
      across `N_EXPERTS` slabs of `SLAB_ROWS`; `count` cursor fills + overflow→next-window; rows conserved.
- [ ] **Admission/deadlock (both modes)** — dense (high `K_max`) + MoE (expert-FFN fan-out + PINNED hold,
      low `K_max`); pool sized so unbounded admission would deadlock; credit-gating keeps output rate
      positive; pool too small for 1 expert-FFN trips load-time `K_max ≥ 1` assert (config error, not hang).
- [ ] Host-boundary meta in pinned-mapped DRAM survives the rotation handshake zero-copy (no `cudaMemcpy` of status).
- [ ] Sidecar preservation unit: packing/regroup copies `BackRoute` under the same row permutation and rejects stale `BlockRef.slot_epoch`.
- [ ] `Makefile` target `datablock-test` (single-call nvcc build like `expert-ffn-test`).
- [ ] Regression: `make tapid-test` passes unchanged (Legacy class).

### K. Verify on node (L20X-4 primary; Node_H200 fallback — per milestone plan; build under `/home/jylong`)
- [ ] `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.
- [ ] `make tapid-test ARCH=sm_89` e2e green.
- [ ] Record commit + actual GPU model/topology (alias may report L20X) + node result here.

## Decision source
Architectural decisions and D-numbered rationale live only in
[DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md) §7 to avoid drift.

## Notes
- `ibuf` is **merged in** (decided 2026-06-16): scratch is now a claimed DataBlock role, not the
  device-global ring. Ping-pong = modulo over claimed scratch; residual = held PINNED source. The
  per-SOP block-set claim is Step 3; Step 1 only makes the pool + roles + CAS exist.
- This step must NOT change scheduler control flow or the one-Job-one-tile invariant — structures +
  claim mechanism only. If a change here needs JobIssuer logic edits beyond field renames, stop and
  re-scope.
- Weight/map additions in this doc are substrate ABI reservations unless the checklist says otherwise.
  Loader, adapter manifest, real expert migration rewiring, and dispatch-plan population land in their
  later phase/step gates.
