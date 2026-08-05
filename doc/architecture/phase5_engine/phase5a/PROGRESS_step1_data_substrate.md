# Phase 5a · Step 1 — Data substrate (progress)

**Status (2026-06-29): residual tasks R1–R7 implemented and GPU-verified on L20X-4.** All seven
Step-1 residual tasks (R1 `BackRoute`→`DestRoute` rename; R2 `ContribCount` ABI; R3 `valid` sidecar; R4
`MoveRow`+sidecar registry in [data_substrate.cuh](../../../../include/data_substrate.cuh); R5 terminal
sidecar wiring; R6 `slot_epoch` release-bump at both release sites; R7 feeder CAS claim + `token_id`
stamping) are coded on branch `tapid_core_abstraction`. The test gate now includes direct checks for
`SubstrateMoveRow`, dense-prefix restoration from `valid`, and real `SubstrateReleaseToCleaned`
`slot_epoch` bumping. Local dev host cannot run the CUDA gate because `nvcc` is absent; live Gate 0/1/2/3
results are recorded in §L. _Prior v1 status retained for history:_

**Prior status: UNFINISHED — NOT frozen** (v1 substrate GPU-verified, but the reserved `ContribCount` ABI was
not yet in code; coding paused until Steps 1–6 docs are done, docs-first 2026-06-25). **D1.15 reshaped
(2026-06-25).** The 2026-06-19 Step-1 substrate remains GPU-verified
on L20X-4 (datablock_test 8/8; phase4-e2e RC=0 ×2 shutdown-clean after the hang fix; ipc-e2e ALL PASS).
D1.15 became **Recombine**: **retention machinery dropped** (`JoinMeta`-as-retained-accumulator,
`RetainPolicy`, `BlockRole::Join`, `B_RESERVED`/`B_JOINING`, `join_epoch` — **not** added), but the
per-token **`ContribCount{expected, arrived}` counter is RESERVED** as Step-1 substrate ABI (struct + field
+ per-pool arena, inert) so the phase-5b Attention re-batch SOP adds no Step-1 fields. Shipped v1 did
**not** carry `ContribCount`; current source now reserves it as R2. 5a combine is batch-cohesive
(scoreboard `expected`). See §K for the v1 evidence.
Design: [DESIGN_step1_data_substrate.md](DESIGN_step1_data_substrate.md).
Implementation notes: [IMPLEMENT_step1_data_substrate.md](IMPLEMENT_step1_data_substrate.md).

## Deferred / Not In The Step-1 Source Slice

These items are intentionally deferred rather than unfinished by accident. They are kept out of the main
completed checklist so the Step-1 landed slice is readable.

| Deferred item | Why deferred |
|---|---|
| Production `N_WORK_SLABS` retune to the real `K_max * per_batch_demand` MoE/TP value | Step 1 keeps the legacy `MAX_BARRIER_FREE_DEPTH + 1` floor so existing multi-stage paths remain runnable. The real demand value comes from Step 2/3 block-set claims and SOP demand computation. |
| Admit/release wiring (`fetch_sub`/`fetch_add`), `K_max` compute, load-time assert | Step 1 reserves the inert `credits` field and sizes pools so `K_max >= 1` is satisfiable. Runtime admission is a Pipeline/SOP budget phenomenon owned by Step 2/3, not the buffer substrate. |

## Substrate seam reclassified into 5a scope (2026-07-07)

`ContribCount` was previously lumped "5b". It splits into a **substrate mechanism (5a)** and a **client
policy (5b)** — only the latter is genuinely 5b:

| Part | Scope | Note |
|---|---|---|
| `ContribCount{expected, arrived}` arena + per-row atomic **arrive** + threshold **read** | **5a substrate — LANDED (2026-07-07)** | protocol-agnostic per-token arrival counter; needs no routing knowledge. `SubstrateContribReset` (zero-init at claim) + `SubstrateContribArrive` (4-byte packed-CAS atomic increment of `arrived`, preserves `expected`) + `SubstrateContribReady` (atomic acquire threshold read) in [data_substrate.cuh](../../../../include/data_substrate.cuh). Synthetic gate in [datablock_test.cu](../../../../tests/datablock_test.cu): K producers/row atomically arrive → exactly K land; threshold read ready iff arrived≥expected; one short row stays not-ready; reset scrubs arena. GPU-verified on L20X-4 (16/16 PASS). |
| Setting `expected` = routing fan-in count; the Recombine SOP that **consumes** the counter | **5b client** | data-dependent; needs the dispatch / attention-re-batch client that knows the fan-in split |

The client half is tracked in phase5b
[PROGRESS_step5_recombine_next_mixer_simple.md](../phase5b/PROGRESS_step5_recombine_next_mixer_simple.md)
and [PROGRESS_step8_sequence_ready_rebatch.md](../phase5b/PROGRESS_step8_sequence_ready_rebatch.md).

## Implementation status (2026-06-19, branch `phase5a_step1`)

Done for the 2026-06-19 v1 substrate (all of A–J except explicitly unchecked items and Step-2/3-deferred
admission wiring):
- `DataBlock` + `BlockClass`/`BlockRole`/`BlockRef`/`DestRoute`/`TokenId` and the weight/resource/map
  ABI reservations (`WeightRef`/`TensorDesc`/`WeightPool`/`ResourceSlot`/`ExpertLocationMap`) added to
  [buffer_types.cuh](../../../../include/buffer_types.cuh); `ScoreBoard.input/output` → `DataBlock*`.
- New [data_substrate.cuh](../../../../include/data_substrate.cuh): `SubstrateRowPtr` / `SubstratePeerRowPtr`
  (pure arithmetic, single-shot peer decode) + d_config-backed `ResolveBlockMeta/Matrix/RowPtr` with the
  recycle guard, and a `ResolveWeight` stub.
- `FetchBuffer` → `compare_exchange_strong` (CAS claim).
- New constants in [config.cuh](../../../../include/config.cuh): `N_BATCH_ROW`, `N_EXPERTS`, `SLAB_ROWS`,
  `N_TERMINAL`, `N_WORK_SLABS`, `TOKEN_COL_CAP`, `MAX_LAYERS`, `MAX_EXPERTS_PER_LAYER`, `MAX_BLOCK_CLASS`,
  `WEIGHT_POOL_CAP_BYTES`.
- `DeviceConfig`: dropped `ti/to/ti_size/to_size/ibuf`; added `term_in`/`term_out`/`work_pool` (+ sizes),
  per-pool HBM arenas, per-`(dev,pool)` peer arena-base tables, dest-route + token-id sidecar arenas, and
  the inert `credits` field. Allocation + hand-init wired in `device_agent.cu`; cfg build in `host_scheduler.cu`.
- Daemon/IO wiring renamed to the new fields (`expert`→`expert_id`, `ti/to`→`term_in/term_out`,
  `ibuf`→`work_pool[..]->matrix`); `coordinate_daemons.cu` hotspot scan reads `term_in`.
- New gate [tests/datablock_test.cu](../../../../tests/datablock_test.cu) + `make datablock-test`.

D1.15 reshaped (2026-06-25): the combine mechanism is **Recombine**. Two parts:
- **retention machinery NOT added** (dropped): `BlockRole::Join`, `RetainPolicy`,
  `JoinMeta`-as-retained-accumulator, `join_meta`/`n_join_meta`/`retain_policy`, join-meta arenas,
  `B_RESERVED`/`B_JOINING`, `join_epoch`;
- **per-token counter RESERVED (Step-1 ABI):** `ContribCount{expected, arrived}`
  struct + `DataBlock.contrib_count` field + per-pool arena, row-parallel (length = `n_rows_meta`).
  The 5a reset/arrive/ready primitive is live; `expected` population and the phase-5b Attention re-batch
  consumer remain client work. This was absent from shipped v1 and is now present as R2.
- `n_rows_meta` covers `DestRoute`/`TokenId`/`ContribCount` (all row-parallel);
- Recombine (Step 3/8) sums contributions into an ordinary `B_FILLING` accumulator published `B_READY` on
  scoreboard completion (`finished == expected`, M3). Per-sequence re-batch is phase 5b (D3.6).

Scoping note (control-flow constraint): a literal single-terminal-pool merge of `ti`+`to` breaks the
Legacy path (a merged pool can't distinguish fresh-input `B_READY` from done-output `B_READY` without the
Pipeline role/class tags that arrive in Step 2). So Step 1 keeps terminal **in/out** as two claimable
`DataBlock` sets inside the DRAM-meta regime, unifies the *type*, and converts the claim to CAS. The full
single-pool merge rides `BlockClass` once Step 2 stamps roles. Work blocks stay batch-sized (`BUFFER_SIZE`)
so existing multi-stage e2e keeps full-size intermediates; small-slab (`SLAB_ROWS`) regroup is exercised in
the unit test on a test-local pool.

Verification so far (docker, `nvidia/cuda:12.3.1-devel`, compile-only — no GPU):
- `make ARCH=sm_80 all` and `make ARCH=sm_89 all datablock-test expert-ffn-test phase3-e2e phase4-e2e
  ipc-e2e coord-e2e tapid` → all link clean.
- contract + source suites green (struct-layout changes preserve the ABI static_asserts).
- Incidental fix: removed a stray `</content>` LLM artifact committed in 19a9ff0 into
  `include/kernels/expert_ffn.cuh`, `src/kernels/expert_ffn.cu`, `tests/expert_ffn_test.cu` — it broke
  `make all`/`expert-ffn-test` before this step could compile.

GPU verification (2026-06-19, **L20X-4**, 4× NVIDIA L20X sm_89 CUDA 13.0; latest temp verify tree
`/tmp/GPU_Daemon_phase5a_step1_fix3_20260619_134832`):
`datablock_test` 8/8 PASS; `expert_ffn_test` PASS; `phase4_e2e_runner 0 1 2 --all` RC=0 twice
consecutively after the shutdown fix; `ipc_e2e_runner 0 1 2 --all` ALL PASS. Docker compile gate also
passed from a clean image build with `datablock-test`, `test-phase4-contracts`, and
`test-phase4b-shutdown-contracts` included. The correct node is **L20X-4** (not Node_H200 — that alias
was publickey-denied).

## Task checklist

### A. Types
- [x] Add `BlockClass` enum (`Legacy = 0`, `uint16_t`) + `BlockRole` enum (`Source/Sink/Scratch/Pinned`) to `buffer_types.cuh`.
- [x] **D1.15 — retention dropped:** `BlockRole` stays `{Source, Sink, Scratch, Pinned}` — no `Join`, no `RetainPolicy`.
- [x] Add `BlockRef` (`device_id, pool_id, dblock_id, row_id, slot_epoch`) + `DestRoute` (`batch_id, dest: BlockRef, expert_id, kv_loc`) — travelling logical slot sidecar resolved by substrate.
- [x] Add `TokenId` struct (`seq_id, pos`) — logical identity side array; `seq_id` is globally unique.
- [x] **D1.15 — reserve `ContribCount{expected, arrived}` struct** — per-token Recombine counter. **Reclassified 2026-07-07:** the arena + atomic-arrive + threshold-read is a **5a substrate** mechanism (pull-forward below); only `expected`-population + the Recombine SOP that consumes it are **5b**.
- [x] **(5a substrate, LANDED 2026-07-07)** `ContribCount` runtime **arrive/read primitive** + synthetic gate: per-row atomic `arrived++` (4-byte packed-CAS, preserves `expected`), threshold-vs-`expected` read (atomic acquire), arena zero-init at claim (`SubstrateContribReset`/`SubstrateContribArrive`/`SubstrateContribReady` in [data_substrate.cuh](../../../../include/data_substrate.cuh); gate in [datablock_test.cu](../../../../tests/datablock_test.cu), GPU-verified L20X-4 16/16). Protocol-agnostic; no routing knowledge. (`expected`-population + Recombine consumer stay 5b — see phase5b §0.)
- [x] Define `DataBlock` (fields per design §2); add arena descriptor fields (`pool_id`, `dblock_id`, `matrix_offset_bytes`, `token_col_cap`, `slot_epoch`), `token_id` ptr, and `n_rows_meta`; keep legacy `func_type`/`directive_type`/`request_id`.
- [x] **D1.15 — add `DataBlock.contrib_count` (`ContribCount*`)**, row-parallel; `n_rows_meta` covers it. No `join_meta`/`n_join_meta`/`retain_policy` (retention dropped). 5a owns reset/arrive/ready; 5b owns `expected` and the consumer.
- [x] Add substrate address resolver helpers: `ResolveBlockMeta(BlockRef)`, `ResolveBlockMatrix(BlockRef)`, `ResolveRowPtr(BlockRef, col)`.
- [x] Remove `TokenInBuffer` / `TokenOutBuffer`; update `ScoreBoard.input/output` → `DataBlock*`.
- [x] Reserve substrate ABI structs in `buffer_types.cuh`: `WeightRef`, `TensorDesc`, `WeightPool`, `ResourceSlot`, `ExpertLocationEntry` / `ExpertLocationMap` (no loader or migration behavior in this step).

### B. CAS claim
- [x] Rewrite `FetchBuffer` to `compare_exchange_strong` (`include/scheduler_daemons.cuh` + `src/scheduler_daemons.cu`).
- [x] Confirm existing single-writer call sites behave identically.

### C. Allocation (§3)
- [x] Two `DataBlock <pool>_blocks[N]` descriptor arrays (terminal + work) + `pool[]` pointer arrays; `BlockRef.pool_id` selects pool.
- [x] Allocate one contiguous HBM matrix arena per pool; hand-initialize each `DataBlock` descriptor with `pool_id`, `dblock_id`, `matrix_offset_bytes`, and `matrix = arena + offset`.
- [x] Dest-route arena (per pool) `cudaMalloc(DestRoute[N_blocks * rows_cap])` (rows_cap = `N_BATCH_ROW` terminal, `SLAB_ROWS` work); wire `block.dest_route`. `term_out` sidecars intentionally stay null until Step 2 output-edge stamping needs them.
- [x] Token-id arena (per pool) `cudaMalloc(TokenId[N_blocks * rows_cap])`; wire `block.token_id`. `term_out` sidecars intentionally stay null until Step 2 output-edge stamping needs them.
- [x] **D1.15 — allocate `ContribCount` arena** (per pool, row-parallel like dest-route/token-id); wire
      `block.contrib_count` (inert/`nullptr` until 5b). No retained join-meta arena (retention dropped).
- [x] **allocate `valid` (occupancy) arena** (per pool, `uint8_t`, row-parallel like contrib-count); wire
      `block.valid` (inert/`nullptr` until 5b); zero-init at claim. Reception-only; byte-per-row.
- [x] **`MoveRow` + sidecar registry** (core): carry `matrix` + all registered travelling sidecars under one
      permutation index; `valid` excluded (driver, not passenger). Generalizes the sidecar-preservation packing.
- [x] Size `N_WORK_SLABS` to the Step-1 legacy floor (`MAX_BARRIER_FREE_DEPTH + 1`) so existing
      multi-stage paths remain runnable.
- [x] Production `N_WORK_SLABS` retune remains out of Step 1; see **Deferred / Not In The Step-1 Source Slice**.
- [x] Reserve `WeightPool` capacity constants as HBM capacity caps; loader/manifest fills `TensorDesc` in Phase 5.2.

### D. Daemon wiring
- [x] `JobIssuer` fetch pair uses `DataBlock` + CAS (`src/scheduler_daemons.cu`).
- [x] `InitOutBuffer` / `InitScoreboard` field renames + carry `block_class`/`layer_idx` (defaults).
- [x] Set sink `token_row_n`/`token_col_n` at claim time (§5); legacy = once.
- [x] `ScoreBoardWatcher` flip/clean path on `DataBlock`.
- [x] **D1.15 dropped:** no retained-anchor cleanup path. Recombine's accumulator is an ordinary
      `B_FILLING` sink (already invisible to `B_READY`/`B_CLEANED` claims), published on scoreboard
      completion; ordinary release applies; only `slot_epoch` is validated.
- [x] Release-to-`B_CLEANED` paths use `SubstrateReleaseToCleaned`, which bumps `slot_epoch` before the
      release-store.
- [x] Legacy scratch ring carved from `pool[]` (full per-SOP claim is Step 3).

### E. Meta-pools (§3c) + credits field reservation (§3d)
- [x] Two-pool meta allocation: **terminal pool** struct array in pinned-mapped DRAM (`cudaHostAllocMapped`); single **HBM work pool** for internal + `Reception` (HBM is globally P2P-enabled — no separate P2P regime). Matrix arenas are HBM.
- [x] Two meta-placement regimes established (terminal: pinned DRAM, work: HBM); selection logic rides Step-2 output-PC stamp (not implemented in Step 1).
- [x] **Reserve** the inert `credits` field + size pools so `K_max ≥ 1` is satisfiable.
- [x] Admit/release runtime wiring remains out of Step 1; see **Deferred / Not In The Step-1 Source Slice**.

### F. DeviceConfig / BatchContext (§6, §7)
- [x] `d_config`: drop `ti/to/ti_size/to_size` **and `ibuf[]`**; add `pool/pool_size` (per-pool) + dest-route arena ptr + **token-id arena ptr** + `credits`.
- [x] Confirm all other `d_config` fields untouched (see implementation notes).
- [x] `BatchContext` left as-is (HBM-resident; 5b reuses) — no change.

### G. Host interface
- [x] `DataFeeder` / `MonitorAndMoveData*` in `src/io_interface.cu` write `DataBlock` matrix/status and legacy metadata fields.
- [x] Feeder stamps `token_id[r] = {globally_unique_seq_id, pos}` at model ingest + sets `n_rows_meta` (`seq_id` is the Recombine gather key + per-sequence fire-signal input).
- [x] Host claims a `B_CLEANED` block by CAS (mirror device claim).

### H. Weight/resource substrate placeholders
- [x] Define resolver contract `ResolveWeight(WeightRef) -> TensorDesc`; implementation may be a stub until Phase 5.2.
- [x] Document loadable-model checks in Step-2 loader notes: registered WorkerOPs, registered SOPs, Pipeline legality, manifest coverage, shape/dtype compatibility, and `WeightPool`/placement capacity. Code-side loader hook waits for the loader path.
- [x] Add `ResourceSlot` state names (`Free/Loading/Ready/Retracting/Draining`) for expert migration receive space; existing expert arrays remain wired until Phase 5.2 / migration steps.
- [x] Reserve `shard_id` in `WeightRef` for future TP; 5a sets it to 0.

### I. Routing/map substrate placeholders
- [x] Define `ExpertLocationMap` shape as `(layer_idx, expert_id) -> availability_bits + epoch`.
- [x] Preserve current single-writer availability-bit protocol: publish bit only after weight copy + descriptor publish; clear bit before drain/reclaim.
- [x] Reserve per `(layer, expert)` epoch check for dispatch snapshot validation; 5b will build/retry `DispatchPlan` entries from it.
- [x] Keep `BatchContext` as HBM histogram metadata; later `DispatchPlan` sits beside it instead of replacing it.

### J. Tests
- [x] `tests/datablock_test.cu` — CAS race (M<N free, exactly M succeed, no double-claim).
- [x] `tests/datablock_test.cu` — ping-pong K rounds (dense mode) over pool size P<K, integrity preserved.
- [x] `tests/datablock_test.cu` — **MoE-fill / re-batching** (sparse mode): `N_BATCH_ROW` rows regrouped
      across `N_EXPERTS` slabs of `SLAB_ROWS`; `count` cursor fills + overflow→next-window; rows conserved.
- [x] Host-boundary meta in pinned-mapped DRAM survives the rotation handshake zero-copy (no `cudaMemcpy` of status).
- [x] Sidecar/MoveRow units: packing/regroup copies `DestRoute` + `TokenId`; `SubstrateMoveRow` copies
      matrix + `DestRoute` + `TokenId` + `ContribCount`, excludes `valid`, restores dense-prefix occupancy
      from `popcount(valid)`, and exercises real `SubstrateReleaseToCleaned` `slot_epoch` bumping.
- [x] **D1.15 dropped:** no retained-Join tests (that substrate is gone). Recombine correctness is a
      Step-3/8 gate over an ordinary `B_FILLING` accumulator + scoreboard `expected`.
- [x] Single-shot peer decode: `ResolveRowPtr` on a peer `BlockRef` matches a known layout from arena-base table + arithmetic alone (no remote descriptor read).
- [x] *(admission/deadlock is NOT a Step-1 test — pipeline phenomenon, Step 2/3)*
- [x] `Makefile` target `datablock-test` (single-call nvcc build like `expert-ffn-test`).
- [x] Regression: current Legacy build/daemon smoke passes (`make all tapid`; direct `tapid start/status/stop`).

### K. Verify on node (L20X-4 primary; Node_H200 fallback — per milestone plan)
- [x] `make clean && make all tapid datablock-test ARCH=sm_89` → exit 0.
- [x] `./build/datablock_test` → **12/12 PASS** (includes R1–R7 additions: `ContribCount`,
      `valid` exclusion, dense-prefix restoration, real `SubstrateReleaseToCleaned` bump).
- [x] Direct Legacy daemon smoke: `tapid start 0 1 2 --socket /tmp/tapid_step1c.sock`;
      `tapid status` → PONG; `tapid stop`; service exits 0 with `tapid: shutdown complete`.
- [x] e2e green under watchdog: `timeout 240 ./build/phase4_e2e_runner 0 1 2 --all` → exit 0;
      `timeout 240 ./build/ipc_e2e_runner 0 1 2 --all` → exit 0, **ALL PASS**
      (incl 3-stage set-pipeline over the migrated work pool, and the hotspot scan over `term_in`).
- [x] Node/GPU: **L20X-4**, 4× NVIDIA L20X (sm_89, CUDA 13.0), latest build+run under
      `/home/jylong/GPU_Daemon_step1_verify_20260629_174833` on 2026-06-29. Clean daemon shutdown —
      new arena/pool free path verified ("data substrate arenas/pools freed").
- [x] **Shutdown-hang fix (found + fixed 2026-06-19).** First pass: `phase4_e2e_runner --all` printed every
      subtest PASS but **hung in shutdown** after host-thread joins (timed out, RC 124) — the original
      "ALL PASS" claim was premature. Root cause was the known class "`stop_flag` doesn't reach inner spin
      loops": `try_dequeue`/`try_dequeue_once` ready-waits ([workers.cu](../../../../src/workers.cu)),
      `enqueue_to_ring`/`try_enqueue_waiting` retry + publish waits
      ([scheduler_daemons.cu](../../../../src/scheduler_daemons.cu)), and the `ActionMonitor` HMQ-convergence
      loop + blocking `cudaStreamSynchronize` ([device_agent.cu](../../../../src/device_agent.cu)) ignored
      `ShouldRun()`/`stop_flag`. Fixed: all those waits now observe `ShouldRun()` and bail; `ActionMonitor`
      drops the post-stop HMQ wait and uses stop-aware `cudaStreamQuery` polling. Source-pinned by
      `make test-phase4b-shutdown-contracts`.
- [x] **Re-verified under a hang watchdog:** `phase4_e2e_runner 0 1 2 --all` → **RC=0 twice consecutively**,
      no hang (≤180 s), 0 FAILs; `ipc_e2e_runner 0 1 2 --all` → RC=0, ALL PASS; `datablock_test` 8/8;
      `expert_ffn_test` PASS. Contract gates `test-phase4-contracts` + `test-phase4b-shutdown-contracts` rc=0.
      Docker compile gate (Dockerfile) includes `datablock-test` + both phase4 contract targets.

## L. Residual tasks R1–R7 (2026-06-29, branch `tapid_core_abstraction`)

Source-complete; Gate 0/1/2/3 live verification green on 2026-06-29.

- [x] **R1 — `BackRoute`→`DestRoute` rename** (`back_route`→`dest_route`, field `home`→`dest`). All sites:
      buffer_types, device_config, device_agent.cuh/.cu, host_scheduler, datablock_test. Pure rename, layout
      unchanged. Verification recorded by Gate 0/1/2 below.
- [x] **R2 — `ContribCount{expected,arrived}` ABI** (D1.15): struct + `DataBlock.contrib_count` +
      per-pool arenas (`term_in_contrib`/`work_contrib`) alloc/zero/wired; members+getters on DeviceAgent;
      cfg wiring; reset/arrive/ready primitive landed. No retained join-meta. `expected` population and
      Recombine consumption remain 5b.
- [x] **R3 — `valid` occupancy sidecar** (inert): `DataBlock.valid` (`uint8_t*`) + `work_valid` arena
      (work pool only, byte-per-row) alloc/zero/wired.
- [x] **R4 — `MoveRow` + sidecar registry** (core): `SubstrateMoveRow` in
      [data_substrate.cuh](../../../../include/data_substrate.cuh) — copies matrix row + every registered
      travelling sidecar (`dest_route`/`token_id`/`contrib_count`) under one index; `valid` excluded (driver).
      The `reg[]` table is the single source of truth (add a sidecar = one line, no WorkerOp edit).
- [x] **R5 — terminal sidecar wiring**: `term_in` descriptors now point at their dest-route/token-id/contrib
      arena slices (v1 left them null); `term_out` kept minimal by design (no sidecar arena until Step 2
      stamps a consuming output edge).
- [x] **R6 — `slot_epoch` release bump**: `block->slot_epoch++` ordered before the `B_CLEANED` release-store
      at both sites — SBW source return ([scheduler_daemons.cu](../../../../src/scheduler_daemons.cu)) and
      host output drain ([io_interface.cu](../../../../src/io_interface.cu)).
- [x] **R7 — feeder CAS + `token_id` stamping**: feeder claims `B_CLEANED`→`B_FILLING` via
      `compare_exchange_strong` (was load/store); stamps `token_id[r]={seq_id=request_id, pos=r}` at ingest
      (staged host→device copy, since the token-id arena is device HBM).
- [x] **R-tests**: `datablock_test` adds `SubstrateMoveRow` coverage (travelling sidecars incl.
      `ContribCount`; `valid` not carried; dense-prefix restored) plus real `SubstrateReleaseToCleaned`
      recycle-bump coverage.
- [x] **Compile/test gates**: local dev host lacks `nvcc`; live verification was run on L20X-4 under
      `/home/jylong/GPU_Daemon_step1_verify_20260629_174833` with CUDA 13.0 / `sm_89`.
- [x] **GPU run on L20X-4**: `make clean && make all tapid datablock-test ARCH=sm_89` → exit 0;
      `./build/datablock_test` → exit 0, **12/12 PASS**; direct `tapid start 0 1 2 --socket
      /tmp/tapid_step1c.sock`, `tapid status`, `tapid stop` → PONG + clean shutdown, exit 0;
      `make phase4-e2e ipc-e2e ARCH=sm_89` → exit 0; `timeout 240 ./build/phase4_e2e_runner 0 1 2
      --all` → exit 0; `timeout 240 ./build/ipc_e2e_runner 0 1 2 --all` → exit 0, **ALL PASS**.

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
- D1.15 reshaped (2026-06-25): retention machinery is dropped (no Join/RetainPolicy/B_RESERVED), but the
  per-token `ContribCount` counter is **reserved** Step-1 ABI. 5a owns the arena plus reset/arrive/ready;
  phase-5b sets `expected` and runs the re-batch consumer.
- Weight/map additions in this doc are substrate ABI reservations unless the checklist says otherwise.
  Loader, adapter manifest, real expert migration rewiring, and dispatch-plan population land in their
  later phase/step gates.
