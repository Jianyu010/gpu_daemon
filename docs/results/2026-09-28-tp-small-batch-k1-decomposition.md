# TP at small batch: K=1 latency decomposition (issue #187 follow-up)

Measured on `gpu_node` on 2026-09-28, branch `claude/tp-small-k1` (base `447f4f3` =
`codex/issue187-tp-kscan-profile`: PR #194 harness + PR #195 F1–F4 fixes + profiling
instrumentation). Question: does tensor parallelism help TAPID at **small batch**
(decode-like: one request in flight, few rows), and where does the time go?

## TL;DR

- **TP makes small requests slower.** Production K=1 latency, Qwen3.6-27B, BF16 weights /
  FP32 compute: at 1 token TP2 is 1.35× and TP4 1.49× slower than one card; TP only wins
  from ~16 tokens (TP2) and clearly at 64 (TP2 1.41×, TP4 1.63×).
- **The hardware is Hopper-class, and the weight floor is ~13 ms, not ~54 ms.** L20X
  reports compute capability 9.0, 132 SMs, 60 MB L2; torch reads HBM at 4.24 TB/s and
  cuBLAS BF16 GEMV (M=1 and M=4) streams at 3.89 TB/s. One 27B request reads 52.3 GB of
  weights, so the one-card floor is 12.3–13.4 ms. TAPID one card at 1 token (83.5 ms) is
  **6.2× the floor**; TP2 (113 ms) is ~17× its 6.7 ms floor. The 09-27 profile doc's
  "single card ≈ 1.03 TB/s, near HBM peak" is wrong: that is ~24% of peak.
- **Where 1-token time goes (profile build, critical path accounts for 98–99% of wall):**

  | ms per request | 1 card | TP2 | TP4 |
  |---|---:|---:|---:|
  | compute bodies | 66.5 | 49.0 | 40.4 |
  | comm bodies (bcast + sum) | — | 18.4 | 30.8 |
  | worker pickup (Issue → first job) | 9.0 | 16.9 | 16.5 |
  | boundary gaps (last job → next Issue) | 13.1 | 39.4 | 46.7 |
  | **wall (profile build)** | **89.6** | **125.0** | **135.5** |
  | SOP boundaries | 129 | 385 | 385 |

- Three costs, all of which also hurt one card:
  1. **Compute bodies do not scale with bytes.** Across 1C/TP2/TP4 every body fits
     `fixed + marginal × weight_share` within 1%: MLP 236 + 380 µs, GDN 269 + 172 µs, FA
     215 + 158 µs. Per 1-token request that is **31.4 ms fixed** plus 35.1 ms of streaming at
     ~1.5 TB/s (35% of HBM peak). TP divides only the marginal part.
  2. **~170 µs fixed per SOP boundary** (one card, 129 boundaries ≈ 22 ms): completing worker's `CleanupTail` publish 25,
     issuer fetch/claim 72–82, Issue→StampStart 22–27, stamping 31–52, worker pickup 4.5 µs
     (medians). All of it is serial single-CTA device code on the critical path (there is no SBW daemon since S6 — the completing worker CTA runs `CleanupTail`; the rest is the JobIssuer).
  3. **TP comm as separate SOPs**: 256 extra SOPs per request; one bcast+sum pair costs
     ≈ 400 µs (bcast body alone 136 µs at TP2 / 230 µs at TP4 for 20 KB of rows), ≈ 51–55 ms
     per request at TP2. At K=1 the partner is not the problem: partner_wait mean 58 µs
     (upper bound: `BoundaryArrive` is claim time), issuer_lag 52 µs.
- **What each fix would buy (1 token, profile-build terms):** fusing comm into compute SOPs
  alone gives TP2 ≈ 71 ms (1.26× over one card); also cutting the boundary cost to ~20 µs,
  ≈ 1.34×. TP only approaches its 2× once bodies stream near HBM speed: with bodies at
  3.9 TB/s and ~40 µs per boundary, one card ≈ 19 ms and TP2 ≈ 12–13 ms (~1.5×). The bigger
  prize is on **one card**: 83.5 → ~19 ms is ~4.5×.

## Protocol

- Harness `scripts/benchmark/tp_k1_profile.py` (`c816ccf`): K=1 serial latency (submit,
  fetch, repeat), warmups 2, repeats 7, one `(T, tp_degree)` per process. T ∈ {1, 4, 16, 64}.
  4 and 64 use the saved goldens; 1 and 16 are the first T ids of the 32-token prompt, with the
  one-card output of the same build as reference. TP outputs checked against it (TP tolerance
  1% rel_rms relative). Pools minimal for K=1; a 10/4 run at T=4 shows sizing does not matter
  at K=1 (1C 100.23 vs 100.35 ms; TP2 126.9 vs 129.6 ms).
- Production lib `build/libtapid_py.so`; profile lib `build/libtapid_profile_py.so`
  (`TAPID_TEST_PIPELINE_TRACE + TAPID_TEST_CORE_PROFILE`). Profile wall is 7–10% above
  production for every config, so the decomposition shares are representative.
- Every GPU run through `gpu run` (never `gpu reserve`): `--gpus 1` (1C), `--gpus 2` (TP2),
  `--gpus 4` (TP4). Box shared; loadavg 16–41 during runs; repeat spread ≤ 1.7%.
- All 12 production configs and all profile configs: correctness `ok` on every wave (TP vs
  one card rel_rms ≤ 3e-6 at T=1/16; goldens at T=4/64).

## Production latency (median of 7, ms)

| tokens | 1 card | TP2 | TP4 | TP2 vs 1C | TP4 vs 1C |
|---:|---:|---:|---:|---:|---:|
| 1 | 83.5 | 113.1 | 124.8 | 1.35× slower | 1.49× slower |
| 4 | 100.2 | 126.9 | 139.3 | 1.27× slower | 1.39× slower |
| 16 | 202.2 | 189.7 | 194.8 | 1.07× faster | 1.04× faster |
| 64 | 572.0 | 406.5 | 351.1 | 1.41× faster | 1.63× faster |

Weight floor (52.3 GB/request at cuBLAS-GEMV 3.89 TB/s): 13.4 ms (1C), 6.7 ms (TP2), 3.4 ms (TP4).

## HBM ceiling (`/data/ljy/tpsb-bf16base/bw.py`, `bw.json`)

| kernel | GB/s |
|---|---:|
| copy (read+write), 8 GiB BF16 | 4265 |
| sum (read), 8 GiB BF16 | 4238 |
| cuBLAS BF16 `linear`, M=1, W 139264×5120 | 3887 |
| cuBLAS BF16 `linear`, M=4, same W | 3879 |

`torch.cuda.get_device_properties`: `NVIDIA L20X, major=9, minor=0,
multi_processor_count=132, L2_cache_size=60MB`. `nvidia-smi` labels the part "Ada Lovelace"
and the repo builds `ARCH=sm_89` (the device runs it via PTX JIT); both hide that this is a
cc 9.0 part.

## Body scaling: fixed + marginal

Per-body median (µs), profile build, T=1:

| op (per layer) | 1 card | TP2 | TP4 | fit: fixed + marginal·share | marginal rate |
|---|---:|---:|---:|---|---:|
| MLP (574 MB) | 616 | 426 | 334 | 236 + 380·s (TP4 pred. 331) | 1.51 TB/s |
| GDN (249 MB) | 441 | 355 | 311 | 269 + 172·s (pred. 312) | 1.45 TB/s |
| FA (225 MB) | 373 | 294 | 252 | 215 + 158·s (pred. 255) | 1.43 TB/s |

Bodies also go compute-bound early (no tensor cores): one-card MLP effective bandwidth is
0.87 TB/s at T=1, 0.73 at T=4, 0.35 at T=16, 0.12 at T=64 — batching 16 decode rows already
doubles the step time.

## SOP boundary: where ~170 µs goes

Medians (µs) per step class, one rank's clock (`scripts/benchmark/tp_boundary_phases.py`):

| class | last job → park | park → Issue | Issue → StampStart | stamp | stamp → first job | body |
|---|---:|---:|---:|---:|---:|---:|
| 1C mlp | 24.5 | 72.3 | 22.4 | 30.9 | 4.5 | 615 |
| 1C gdn | 25.3 | 82.0 | 27.4 | 52.2 | 4.5 | 440 |
| 1C fa | 25.0 | 77.4 | 25.1 | 43.0 | 4.7 | 373 |
| TP2 core_tp_bcast | — | 68.3 | 20.3 | 16.4 | 4.6 | 136 |
| TP2 core_tp_sum | 24.4 | (gap 119, incl. partner wait 58) | 15.2 | 10.1 | 4.9 | 8.0 |
| TP4 core_tp_bcast | — | 84.4 | 19.7 | 16.6 | 4.2 | 230 |

The largest single hop is the issuer noticing a published sink and issuing the successor
(72–82 µs); stamping is next (31–52 µs). At K=1 the successor is fully determined when the
predecessor is issued, so this whole chain is a candidate for pre-staging (the "SOP = device
boundary" / ahead-of-time graph line).

## Fit and required costs

`tp_k1_decompose.py` fit `wall ≈ Σ compute body + N_boundaries·o + N_sync·h`:
o = 179 µs (T=1) / 190 µs (T=4) per boundary; h = 56 / 83 µs extra per sync on top of 2·o.
To beat one card by 1.5× at the current body times, TP2 needs `385·o + 128·h ≤ 10.7 ms`
(T=1) / `≤ 16.4 ms` (T=4): e.g. o ≤ 28 µs with h = 0 at T=1. With comm fused into the compute
SOPs (129 boundaries, no extra syncs) the budget is o ≤ 83 µs at T=1.

## Artifacts (gpu_node)

- `/data/ljy/tpsb-k1/prod-{single,tp2,tp4}-T{1,4,16,64}.json`, `prod-*-T4-ws10.json`
- `/data/ljy/tpsb-k1/prof-{single,tp2,tp4}-T{1,4,16,64}.json` (trace + core profile per rank)
- `/data/ljy/tpsb-k1/decompose-full-claude.txt`, `decompose-partial-claude.txt`,
  `boundary-phases-claude.txt`; queue logs `*-gpu-run.log`, run logs `*-prod.log`, `*-prof.log`
- `/data/ljy/tpsb-bf16base/bw.py`, `bw.json`, `bw.log`

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | harness | `c816ccf` | `tp_k1_profile.py` K=1, T ∈ {1,4,16,64}, tp 1/2/4 |
| 2026-09-28 | decomposition script | `8373e75` | `tp_k1_decompose.py` critical path + o/h fit |
| 2026-09-28 | 1C / TP2 / TP4 runs | — | all `rc=0`, 7 reps, correctness ok; logs `/data/ljy/tpsb-k1/*.log` |
| 2026-09-28 | hp-laptop job stopped (API budget 150/150 at 00:40); Claude took over analysis | — | `decompose-full-claude.txt`, `boundary-phases-claude.txt` |
| 2026-09-28 | HBM ceiling | — | `bw.json`: 4.24 TB/s read, cuBLAS GEMV 3.89 TB/s, cc 9.0 |
| 2026-09-28 | results doc + boundary-phase script | this commit | tables above |
