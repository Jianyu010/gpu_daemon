# Live-ScoreBoard bitmask for the worker idle sweep

Branch `claude/wo-livemask` (from `claude/wo-handoff` `80f54bf`, which carries the default-off `TAPID_WO_MARKS`
instrumentation and the capture / report scripts). Parent docs: `docs/results/2026-10-01-worker-overhead.md`,
`docs/results/2026-10-01-wo-handoff.md`. Evidence: gpu_node `/data/ljy/wo-livemask/` (README inside). Nothing here
is proposed for merge; the change is behind `TAPID_SB_LIVE_MASK` (default off).

## Summary

- **Why:** W1 measured the idle worker's sweep at ≈ 10.7 µs per successful sweep at K=1 T=1, ≈ 7.6 µs of it acquire-loading
  `in_use` of the 15 ScoreBoards that are not in use (16 boards; at K=1 only board 0 is live; the sweep restarts at the
  board after the last hit). The sweep period sets both discovery and ramp of every stage handoff.
- **What:** a device-wide bitmask mirrors `in_use == 1` (bit set right after every store of 1, cleared right after every
  store of 0 or 2); the sweep loads it once and touches only boards whose bit is set. `in_use` stays the authority, and every
  64th sweep is a full scan. v1 checked the bit after loading the board pointer; **v2 skips a dead board before loading its
  pointer**; v3 = v2 with the mask on its own 128-byte line.
- **Sweep, VERIFIED (K=1 T=1, marks build, same reservation each):** successful sweep **10.66 → 6.11 µs** (v2/v3; v1 6.91),
  empty-sweep period 12.7 → 7.8 µs; per handoff 21.1 → 18.6 µs (discovery 3.2 → 2.7, ramp 7.4 → 5.7); intra-SOP list
  handoffs 10.1 → 8.9 ms per request. SOP boundaries unchanged (18.5 → 18.7 ms). K=4 T=4: successful sweep 11.6 → 9.6 µs
  (mean), idle 12.0 → 11.5% of worker time.
- **Production, VERIFIED (3 reservations, base vs mask arms interleaved ×3, every output bit-identical):** K=1 T=1
  **−0.8 … −1.3%** (67.0–67.3 → 66.3–66.7 ms), T=4 −0.2 … −0.5%, T=16 −0.1 … −1.0%, T=64 −1.2 … −1.7%, K=4 T=4 +0.3 … +0.6%,
  K=4 T=32 +0.4 … +0.7%. v2 and v3 are equal; v1 is slightly smaller at T=1.
- **Where the rest of the sweep goes (VERIFIED split, cause NOT verified):** with the mask, "loop top → first live board's
  pointer loaded" is 3.7 µs, where the old path's "loop top → first pointer" was 0.6 µs; the live board's `in_use` load then
  costs only 0.2 µs. So the single mask load costs ≈ 3 µs. **Hypothesis "false sharing with neighbouring daemon globals" —
  REFUTED:** v3 (mask alone on an aligned 128-byte line, verified with cuobjdump: `g_sb_live_mask` at 0x12a80, size 0x80)
  measures exactly the same 3.72 µs. Untested candidate: it is the first acquire load after the worker's
  `W_FETCHING_JOB` release store at the loop top, so it may be paying for that store's ordering (in the old path the same
  cost would have been hidden in the first dead board's `in_use` load).

## Change (`33a29a8` v1, `75f206e` v2, `0fd1d0f` v3)

- `include/core/shared/sb_live_mask.cuh`: `g_sb_live_mask` (v3: `struct alignas(128) SbLiveMaskLine`), `SbLiveSet/Clear/Load`
  (device-scope `atomic_ref`, release RMW / acquire load).
- `src/core/device_side/daemon/scheduler_daemons.cu`: `SB_LIVE_SET/CLEAR(sb)` after the five `in_use` stores (claim → 2,
  `Termination` → 0, graph publish → 1, `ScoreBoardResetter` → 0, `ScoreBoardParkBound` → 1); index via `ScoreBoardIndexOf`.
- `src/core/device_side/worker/workers.cu` `PersistentCore`: one mask load per sweep (full scan every 64th sweep); v2/v3
  `continue` on a clear bit before `d_config.sb[sb_idx]` is loaded. The marks stamp "first board pointer" now means the first
  pointer actually loaded.

## Measurements

Runs (`scripts/benchmark/wo_livemask_run.sh`; one `gpu run --gpus 1` each; captures `wo_handoff_capture.py --requests 6
--warmups 2`, reports `wo_handoff_report.py`; A/B `sb_bench --k1-tokens 1 4 16 64 --k1-repeats 5 --k4-tokens 4 32
--k4-repeats 5`, arms interleaved ×3, fresh process each):

| run | GPU, window, loadavg | captures (marks vs) | A/B arms | evidence |
|---|---|---|---|---|
| run1 | GPU 1, 2026-10-02 01:13–01:35, 17–43 | marks+mask v1 | base, mask v1 | `cap/`, `ab/`, `report-*.md`, `run.gpu.log` |
| run2 | GPU 2, 01:25–01:42, 28–41 | marks+mask v2 | base, mask v1, mask v2 | `run2/` |
| run3 | GPU 0, 01:35–01:54, 22–39 | marks+mask v3 | base, mask v2, mask v3 | `run3/` |

### Sweep and handoff (marks builds, K=1 T=1; µs unless noted)

| metric | marks (run3) | +mask v1 (run1) | +mask v2 (run2) | +mask v3 (run3) |
|---|---:|---:|---:|---:|
| successful sweep, mean | 10.68 | 6.99 | 6.11 | 6.11 |
| loop top → first pointer loaded | 0.62 | 0.89 | 3.72 | 3.72 |
| loop top → live board `in_use` seen | 8.26 | 4.80 | 3.89 | 3.89 |
| empty-sweep period (median) | 12.71 | 8.91 | 7.84 | 7.84 |
| handoff mean: straggler / publish / discovery / dispatch / ramp | 3.36 / 5.51 / 3.23 / 1.63 / 7.45 | 3.28 / 5.55 / 2.55 / 1.64 / 5.95 | 3.12 / 5.51 / 2.66 / 1.63 / 5.71 | 3.14 / 5.51 / 2.65 / 1.63 / 5.72 |
| handoff mean | 21.19 | 18.98 | 18.63 | 18.65 |
| list handoffs per request (ms) | 10.17 | 9.11 | 8.94 | 8.95 |
| SOP spans / boundaries per request (ms) | 47.80 / 18.52 | 46.84 / 18.74 | 46.71 / 18.68 | 46.74 / 18.67 |
| worker idle share | 60.6% | 60.1% | 60.0% | 60.0% |

The marks-only column reproduces across runs (run1 10.66, run2 10.66, run3 10.68 µs successful sweep).

K=4 T=4 (marks vs +mask v3, run3): successful sweep mean 11.57 → 9.63 µs (failed-board probes 4.40 → 4.48 µs, the probe
that gave the job 7.17 → 5.16 µs); idle 12.0 → 11.5%; handoff mean 221.9 → 219.4 µs (at K=4 handoffs are dominated by
ramp ≈ 127 µs and straggler ≈ 44 µs, i.e. workers busy on other requests' jobs).

### Production A/B (median of 3 per-process medians; `run*/ab/summary.md`, `ab/summary.md`)

| run | arm | K=1 T=1 ms | T=4 | T=16 | T=64 | K=4 T=4 tok/s | K=4 T=32 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| run1 | base | 67.30 [67.30 / 67.14 / 67.54] | 86.45 | 173.88 | 571.20 | 88.11 | 149.24 |
| run1 | mask v1 | 66.65 (−1.0%) [66.70 / 66.34 / 66.65] | 86.12 (−0.4%) | 173.63 (−0.1%) | 564.19 (−1.2%) | 88.60 (+0.6%) | 149.82 (+0.4%) |
| run2 | base | 66.99 [67.04 / 66.92 / 66.99] | 86.25 | 173.94 | 569.21 | 88.34 | 149.17 |
| run2 | mask v1 | 66.45 (−0.8%) | 86.05 (−0.2%) | 172.58 (−0.8%) | 560.81 (−1.5%) | 88.65 (+0.3%) | 149.91 (+0.5%) |
| run2 | mask v2 | 66.33 (−1.0%) [66.28 / 66.48 / 66.33] | 85.78 (−0.5%) | 172.20 (−1.0%) | 560.61 (−1.5%) | 88.70 (+0.4%) | 149.85 (+0.5%) |
| run3 | base | 67.17 [66.97 / 67.17 / 67.22] | 86.34 | 173.71 | 569.88 | 88.20 | 149.01 |
| run3 | mask v2 | 66.35 (−1.2%) [66.35 / 66.65 / 66.17] | 85.93 (−0.5%) | 172.60 (−0.6%) | 561.51 (−1.5%) | 88.68 (+0.5%) | 150.05 (+0.7%) |
| run3 | mask v3 | 66.30 (−1.3%) [66.63 / 66.30 / 65.93] | 85.98 (−0.4%) | 172.58 (−0.7%) | 560.05 (−1.7%) | 88.63 (+0.5%) | 150.12 (+0.7%) |

All 27 production processes and all 12 captures: `all_bit_identical=True`, `max_rel_delta=0.0`.

### Reading

- The predicted "sweep ≈ 3 µs" was too optimistic: the mask removed ≈ 4.6 µs of the 10.7 µs, the ≈ 3 µs mask load remains,
  and Pop (0.8) + fetch_add (0.7) + derive (1.1) are untouched.
- End to end the sweep saving shows up as ≈ 1.2 ms less handoff time per T=1 request (≈ 2.1 µs × 480 handoffs + ramp), of
  which ≈ 0.7–0.9 ms reaches wall clock (−1.0 … −1.3%).
- At K=4 the gain is small (+0.5%): workers there are mostly busy; the idle sweep is a smaller share.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-10-02 | branch from `claude/wo-handoff`; mask v1 (bit checked after the pointer load) | `33a29a8` | — |
| 2026-10-02 | 4 libs built; run1: sweep 10.66 → 6.99 µs, T=1 −1.0% | `33a29a8` | `/data/ljy/wo-livemask/{cap,ab}/`, `run.gpu.log` |
| 2026-10-02 | v2 (skip before pointer load) + env-driven run script; run2: sweep 6.11 µs, T=1 −1.0% | `75f206e` | `run2/` |
| 2026-10-02 | v3 (own 128-B line): false-sharing hypothesis REFUTED (3.72 µs unchanged); run3: T=1 −1.3% | `0fd1d0f` | `run3/` |
| 2026-10-02 | results doc | this commit | `/data/ljy/wo-livemask/README.md` |
