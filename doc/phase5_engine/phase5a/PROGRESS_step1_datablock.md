# Phase 5a · Step 1 — Unified DataBlock pool (progress)

**Status: NOT STARTED.** Design: [DESIGN_step1_datablock.md](DESIGN_step1_datablock.md).

## Task checklist

### A. Types
- [ ] Add `BlockClass` enum (`Legacy = 0`) to `buffer_types.cuh`.
- [ ] Add `BackRoute` struct (`request_id, src_device, src_row, kv_loc`).
- [ ] Define `DataBlock` (fields per design §2); keep legacy `func_type`/`directive_type`/`request_id`.
- [ ] Remove `TokenInBuffer` / `TokenOutBuffer`; update `ScoreBoard.input/output` → `DataBlock*`.
- [ ] Decide **D1.1** (one pool vs two views) and **D1.2** (back_route inline vs side arena).

### B. CAS claim
- [ ] Rewrite `FetchBuffer` to `compare_exchange_strong` (`include/scheduler_daemons.cuh` + `src/scheduler_daemons.cu`).
- [ ] Confirm single-writer call sites (`:335`, `:337`) behave identically.

### C. Daemon wiring
- [ ] `JobIssuer` fetch pair uses `DataBlock` + CAS (`src/scheduler_daemons.cu`).
- [ ] `InitOutBuffer` / `InitScoreboard` field renames + carry `block_class`/`layer_idx` (defaults).
- [ ] `ScoreBoardWatcher` flip/clean path on `DataBlock` (`:651`, `:655-658`).
- [ ] `d_config` `ti[]`/`to[]` → `pool[]` (or views).

### D. Host interface
- [ ] `DataFeeder` / `MonitorAndMoveData*` in `src/io_interface.cu` write `DataBlock` fields.
- [ ] Host claims a `B_CLEANED` block by CAS (mirror device claim).

### E. Tests
- [ ] `tests/datablock_test.cu` — CAS race (M<N free, exactly M succeed, no double-claim).
- [ ] `tests/datablock_test.cu` — ping-pong K rounds over pool size P<K, integrity preserved.
- [ ] `Makefile` target `datablock-test` (single-call nvcc build like `expert-ffn-test`).
- [ ] Regression: `make tapid-test` passes unchanged (Legacy class).

### F. Verify on node (H200)
- [ ] `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.
- [ ] `make tapid-test ARCH=sm_89` e2e green.
- [ ] Record commit + node result here.

## Decisions log
- (pending) D1.1, D1.2, D1.3 (defer→Step3), D1.4 (defer→Step5).

## Notes
- This step must NOT change scheduler control flow or the one-Job-one-tile invariant — structures +
  claim mechanism only. If a change here needs JobIssuer logic edits beyond field renames, stop and
  re-scope.
