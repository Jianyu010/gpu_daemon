# Phase 5a · Step 1 — Unified DataBlock pool (progress)

**Status: NOT STARTED.** Design: [DESIGN_step1_datablock.md](DESIGN_step1_datablock.md).

## Task checklist

### A. Types
- [ ] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) + `BlockRole` enum (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
- [ ] Add `BackRoute` struct (`request_id, src_device, src_row, kv_loc`).
- [ ] Define `DataBlock` (fields per design §2); keep legacy `func_type`/`directive_type`/`request_id`.
- [ ] Remove `TokenInBuffer` / `TokenOutBuffer`; update `ScoreBoard.input/output` → `DataBlock*`.
- [ ] **D1.1 resolved** (one pool), **D1.2 resolved** (back_route side arena) — implement per §3.

### B. CAS claim
- [ ] Rewrite `FetchBuffer` to `compare_exchange_strong` (`include/scheduler_daemons.cuh` + `src/scheduler_daemons.cu`).
- [ ] Confirm single-writer call sites (`:335`, `:337`) behave identically.

### C. Allocation (§3)
- [ ] `DataBlock pool_blocks[POOL_SIZE]` device array + `pool[]` pointer array; each `matrix` = `cudaMalloc(BUFFER_SIZE)`, **stable base**.
- [ ] Back-route arena `cudaMalloc(BackRoute[POOL_SIZE * N_ROWS_BUFFER])`; wire `block.back_route`.
- [ ] Pick safe `POOL_SIZE` ≥ legacy + first-client FFN set (**D1.5**, finalized in Step 3).

### D. Daemon wiring
- [ ] `JobIssuer` fetch pair uses `DataBlock` + CAS (`src/scheduler_daemons.cu`).
- [ ] `InitOutBuffer` / `InitScoreboard` field renames + carry `block_class`/`layer_idx` (defaults).
- [ ] Set sink `token_row_n`/`token_col_n` at claim time (§5); legacy = once.
- [ ] `ScoreBoardWatcher` flip/clean path on `DataBlock` (`:651`, `:655-658`).
- [ ] Legacy scratch ring carved from `pool[]` (full per-SOP claim is Step 3).

### E. DeviceConfig / BatchContext (§6, §7)
- [ ] `d_config`: drop `ti/to/ti_size/to_size` **and `ibuf[]`**; add `pool/pool_size` + back-route arena ptr.
- [ ] Confirm all other `d_config` fields untouched (migration table §6).
- [ ] `BatchContext` left as-is (HBM-resident; Step 6 reuses) — no change.

### F. Host interface
- [ ] `DataFeeder` / `MonitorAndMoveData*` in `src/io_interface.cu` write `DataBlock` fields.
- [ ] Host claims a `B_CLEANED` block by CAS (mirror device claim).

### E. Tests
- [ ] `tests/datablock_test.cu` — CAS race (M<N free, exactly M succeed, no double-claim).
- [ ] `tests/datablock_test.cu` — ping-pong K rounds over pool size P<K, integrity preserved.
- [ ] `Makefile` target `datablock-test` (single-call nvcc build like `expert-ffn-test`).
- [ ] Regression: `make tapid-test` passes unchanged (Legacy class).

### F. Verify on node (L20X-4 primary; Node_H200 fallback — per milestone plan; build under `/home/jylong`)
- [ ] `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.
- [ ] `make tapid-test ARCH=sm_89` e2e green.
- [ ] Record commit + actual GPU model/topology (alias may report L20X) + node result here.

## Decisions log
- **D1.1 resolved** — one pool, status-claimed (host feeder is just another producer).
- **D1.2 resolved** — back_route side arena.
- D1.3 (`BlockClass` width = `uint16_t`; `MAX_BLOCK_CLASS` fixed in Step 2; class→SOP registry Step 3).
- D1.4 (`B_REMOTE_FILLING`?) — defer → Step 5.
- D1.5 (`POOL_SIZE`) — finalize with Step 3 block-set.

## Notes
- `ibuf` is **merged in** (decided 2026-06-16): scratch is now a claimed DataBlock role, not the
  device-global ring. Ping-pong = modulo over claimed scratch; residual = held PINNED source. The
  per-SOP block-set claim is Step 3; Step 1 only makes the pool + roles + CAS exist.
- This step must NOT change scheduler control flow or the one-Job-one-tile invariant — structures +
  claim mechanism only. If a change here needs JobIssuer logic edits beyond field renames, stop and
  re-scope.
