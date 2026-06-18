# Phase 5a · Step 1 — Unified DataBlock pool (progress)

**Status: NOT STARTED.** Design: [DESIGN_step1_datablock.md](DESIGN_step1_datablock.md).

## Task checklist

### A. Types
- [ ] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) + `BlockRole` enum (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
- [ ] Add `BackRoute` struct (`batch_id, src_device, src_row, kv_loc`) — travelling return addr.
- [ ] Add `TokenId` struct (`seq_id, pos`) — resident positioning side array (**D1.8**).
- [ ] Define `DataBlock` (fields per design §2); add `token_id` ptr + `n_rows_meta`; keep legacy `func_type`/`directive_type`/`request_id`.
- [ ] Remove `TokenInBuffer` / `TokenOutBuffer`; update `ScoreBoard.input/output` → `DataBlock*`.
- [ ] **D1.1 resolved** (one pool), **D1.2 resolved** (back_route side arena) — implement per §3.

### B. CAS claim
- [ ] Rewrite `FetchBuffer` to `compare_exchange_strong` (`include/scheduler_daemons.cuh` + `src/scheduler_daemons.cu`).
- [ ] Confirm single-writer call sites (`:335`, `:337`) behave identically.

### C. Allocation (§3)
- [ ] `DataBlock pool_blocks[POOL_SIZE]` device array + `pool[]` pointer array; each `matrix` = `cudaMalloc(BUFFER_SIZE)`, **stable base**.
- [ ] Back-route arena `cudaMalloc(BackRoute[POOL_SIZE * N_ROWS_BUFFER])`; wire `block.back_route`.
- [ ] Token-id arena `cudaMalloc(TokenId[POOL_SIZE * N_ROWS_BUFFER])`; wire `block.token_id` (**D1.8**, sibling to back-route arena).
- [ ] Pick safe `POOL_SIZE` ≥ legacy + first-client FFN set (**D1.5**, finalized in Step 3).

### D. Daemon wiring
- [ ] `JobIssuer` fetch pair uses `DataBlock` + CAS (`src/scheduler_daemons.cu`).
- [ ] `InitOutBuffer` / `InitScoreboard` field renames + carry `block_class`/`layer_idx` (defaults).
- [ ] Set sink `token_row_n`/`token_col_n` at claim time (§5); legacy = once.
- [ ] `ScoreBoardWatcher` flip/clean path on `DataBlock` (`:651`, `:655-658`).
- [ ] Legacy scratch ring carved from `pool[]` (full per-SOP claim is Step 3).

### E. Meta-pools + admission credit (§3c, §3d)
- [ ] Per-pool meta allocation: **model-I/O pool** struct array in pinned-mapped DRAM (`cudaHostAllocMapped`); **HBM** pools for internal + `Reception` (P2P-mapped). Data `matrix` always `cudaMalloc` HBM.
- [ ] Sink meta-pool chosen by Pipeline edge (TERMINAL→DRAM, else HBM) — rides the Step-2 successor stamp.
- [ ] `credits{K_max}` device atomic; JobIssuer admits stage-0 on `fetch_sub`; SBW `fetch_add` on batch-complete.
- [ ] Compute `K_max = min_p floor((cap_p−reserve_p)/per_batch_demand_p)` from the loaded Pipeline×SOPs.
- [ ] Load-time assert `cap_p−reserve_p ≥ per_batch_demand_p` (else config error, not hang).

### F. DeviceConfig / BatchContext (§6, §7)
- [ ] `d_config`: drop `ti/to/ti_size/to_size` **and `ibuf[]`**; add `pool/pool_size` (per-pool) + back-route arena ptr + **token-id arena ptr** + `credits`.
- [ ] Confirm all other `d_config` fields untouched (migration table §6).
- [ ] `BatchContext` left as-is (HBM-resident; Step 8 reuses) — no change.

### G. Host interface
- [ ] `DataFeeder` / `MonitorAndMoveData*` in `src/io_interface.cu` write `DataBlock` fields.
- [ ] Feeder stamps `token_id[r] = {seq_id, pos}` at model ingest + sets `n_rows_meta` (**D1.8**; resident, set once).
- [ ] Host claims a `B_CLEANED` block by CAS (mirror device claim).

### H. Tests
- [ ] `tests/datablock_test.cu` — CAS race (M<N free, exactly M succeed, no double-claim).
- [ ] `tests/datablock_test.cu` — ping-pong K rounds over pool size P<K, integrity preserved.
- [ ] **Admission/deadlock** — multi-stage batches with a PINNED hold, pool sized so unbounded
      admission would deadlock; assert credit-gating keeps output rate positive (no pileup, no hang).
- [ ] Host-boundary meta in pinned-mapped DRAM survives the rotation handshake zero-copy (no `cudaMemcpy` of status).
- [ ] `Makefile` target `datablock-test` (single-call nvcc build like `expert-ffn-test`).
- [ ] Regression: `make tapid-test` passes unchanged (Legacy class).

### I. Verify on node (L20X-4 primary; Node_H200 fallback — per milestone plan; build under `/home/jylong`)
- [ ] `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.
- [ ] `make tapid-test ARCH=sm_89` e2e green.
- [ ] Record commit + actual GPU model/topology (alias may report L20X) + node result here.

## Decisions log
- **D1.1 resolved** — one *type*, but **per-pool meta placement** (logical separation, §3c): host-I/O
  meta in pinned-mapped DRAM, internal + `Reception` in HBM; data always HBM.
- **D1.2 resolved** — back_route side arena.
- D1.3 (`BlockClass` width = `uint16_t`; `MAX_BLOCK_CLASS` fixed in Step 2; class→SOP registry Step 3).
- D1.4 (`B_REMOTE_FILLING`?) — defer → Step 7.
- **D1.5 resolved (2026-06-18)** — all pool sizes are **compile-time constants** (prefill-only +
  stateless → fixed-size substrate). The pinned-DRAM **terminal pool** count is a compile-time
  constant (like `N_TOKEN_BUFFER`) = max concurrent pipeline terminals; the HBM work-pool size is
  bounded by `K_max` (admission credit). Tune by constant, not at runtime.
- **D1.7 resolved (2026-06-17)** — **admission credit** for pipeline-wide deadlock-freedom (§3d):
  serialization + all-or-nothing claim alone is **insufficient** against held-pinned accumulation.
- D1.6 (`ExpertGrouped` pre-allocated-per-local-expert vs free-list) — Step 8 measurement.
- **D1.8 resolved (2026-06-18)** — per-token **resident** identity `TokenId{seq_id, pos}` as a
  row-parallel side array (sibling to back-route arena), distinct from the **travelling** back-route.
  Positioning (RoPE/mask/reassembly) reads it; never on the dispatch bus; feeder stamps at ingest.
  Meaningful on layer-spine / terminal blocks; `ExpertGrouped` slabs need only `back_route`. (OVERVIEW
  §1.1.1 / D12.)

## Notes
- `ibuf` is **merged in** (decided 2026-06-16): scratch is now a claimed DataBlock role, not the
  device-global ring. Ping-pong = modulo over claimed scratch; residual = held PINNED source. The
  per-SOP block-set claim is Step 3; Step 1 only makes the pool + roles + CAS exist.
- This step must NOT change scheduler control flow or the one-Job-one-tile invariant — structures +
  claim mechanism only. If a change here needs JobIssuer logic edits beyond field renames, stop and
  re-scope.
