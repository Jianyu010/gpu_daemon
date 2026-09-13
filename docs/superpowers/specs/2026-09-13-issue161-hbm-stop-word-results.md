# Issue #161 — `ShouldRun()` on an HBM stop word: results

**Date:** 2026-09-13
**Branch:** `perf/issue161-stop-word` (PR #163), base `vllm_qwen3-6-27B_dev` @ `432b66a`
**Arms:** `base` = `a748bce` (harness only, runtime unchanged) · `mirror` = `d26f09f` (the fix)
**Node:** gpu_node, 8× L20X, `ARCH=sm_89`, production `libtapid_py.so` built the same way for both arms

## Verdict

**Success criterion met.** With the stop flag mirrored into HBM, dropping the idle-poll
backoff ceiling from the shipped 1 ms to 64 ns (backoff fully off) **does not slow the
system — it makes it slightly faster** (−2.6% to −11.0%), with a within-cell spread of
0.03–0.51%. On the parent commit the same knob change makes every request 3.3–6.4× slower.
Host-mapped polling is off the critical path for the loops the knob controls.

The fix also pays at the shipped 1 ms ceiling: −63% at 4 and 64 tokens, −35% at 1024 tokens.
Output is bit-identical across both libraries and both ceilings.

Also in the same PR: workers no longer sleep in their idle poll (§8), and a pre-existing
frontier race that hung ~1 in 20 1024-token prefills — worse once workers stopped sleeping —
is root-caused and fixed (§9). Final library, §10: 4 / 32 / 64 / 1024 tokens in
0.967 / 1.056 / 1.175 / 7.15 s on both placements, all gates green.

## 1. What changed

`ShouldRun()` — the loop guard of every worker and daemon, evaluated on every thread of
every CTA each round — loaded `d_config.stop_flag`, a `thread_scope_system` atomic in
`cudaHostAllocMapped` memory. `hbm_poll_bench` S7 showed that exact access pattern stalls
the whole device, HBM-only CTAs included.

* `DeviceConfig::stop_word`: `cuda::atomic<uint32_t, thread_scope_device>` in HBM, zeroed
  before launch. `ShouldRun()` loads only this word.
* `DeviceAgent::Stop()`: `cudaMemcpyAsync` of a pinned `1` into the HBM word on a dedicated
  `cudaStreamNonBlocking` stream, synchronize, **then** store the host flag. Copy failures
  are logged, never `CUDA_CHECK`-exited; the host flag is always stored.
* `Termination()`: stores the HBM word, then the host flag (device → host direction kept).
* `stop_flag` remains the host-visible channel; no device code loads it.
* `tests/phase4b_shutdown_contracts.sh` pins all of the above (RED on `432b66a`).

## 2. A/B protocol

`scripts/bench/ceilab.sh`, one `gpu run`, two levels of interleaving:

* **outer** — library processes, order rotated per round (3 rounds);
* **inner** — ceiling arms {1 ms, 64 ns} inside one process and one weight load, order
  reversed per inner round (2 inner rounds), the knob read back from every device before
  every measured request.

Qwen3.6-27B, 64 layers, real BF16 weights, F32 activations, one warmup per token count.
`64 ns` equals `NANOSLEEP_POLL_DELAY_NS`, so it disables backoff exactly; any value below
it behaves identically (`PollBackoffNext` returns the base delay).

## 3. pp2 — 32+32 two-card pipeline

Median request seconds. Spread = (max − min) / median.

| tok | base 1 ms | base 64 ns | Δ | mirror 1 ms | mirror 64 ns | Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.8452 (9.7%) | 13.4558 (8.9%) | **+372.9%** | 1.0587 (0.10%) | 0.9681 (0.10%) | **−8.6%** |
| 64 | 3.5303 (11.1%) | 22.5456 (20.9%) | **+538.6%** | 1.3212 (0.45%) | 1.1756 (0.28%) | **−11.0%** |
| 1024 | 11.2771 (3.3%) | 52.0542 (18.0%) | **+361.6%** | 7.3297 (0.27%) | 7.1426 (0.30%) | **−2.6%** |

n = 4 per base cell (see §6), 6 per mirror cell.

Library effect at the same ceiling:

| tok | mirror vs base @ 1 ms | mirror vs base @ 64 ns |
|---:|---:|---:|
| 4 | −62.8% | −92.8% |
| 64 | −62.6% | −94.8% |
| 1024 | −35.0% | −86.3% |

`rel_rms` distinct values across every cell: `0.003905662999636448` (4),
`0.0042287608123476525` (64), `0.019233004852520413` (1024) — one each.

## 4. 1card — production 64-layer program on one device

| tok | base 1 ms | base 64 ns | Δ | mirror 1 ms | mirror 64 ns | Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.8677 (19.0%) | 10.3408 (31.5%) | **+260.6%** | 1.0579 (0.10%) | 0.9688 (0.25%) | **−8.4%** |
| 64 | 3.7845 (21.8%) | 21.8351 (61.4%) | **+477.0%** | 1.3198 (0.26%) | 1.1749 (0.03%) | **−11.0%** |
| 1024 | 11.5544 (6.0%) | 38.1700 (31.4%) | **+230.4%** | 7.3380 (0.33%) | 7.1619 (0.51%) | **−2.4%** |

n = 6 per base cell, **2 per mirror cell**: mirror round 1 hit the 1024-token hang (§6) and
round 2 was lost with the reservation — the 1card group used one GPU of a two-GPU
reservation, the idle second GPU was auto-released after 30 minutes, and that killed the
command. The two mirror samples reproduce pp2's mirror cells to within 0.3%, and every
direction agrees with pp2. `rel_rms` bit-identical across every cell.

Mirror vs base at 1 ms: −63.1% / −65.1% / −36.5% (4 / 64 / 1024 tokens).

## 5. Stop latency

Idle `Session.close()` (Stop → all device loops drain → host threads joined → agents freed),
one sample per completed process:

| arm | pp2 | 1card |
|---|---|---|
| base | 1.356, 0.226 s | 0.128, 0.304, 0.326 s |
| mirror | 0.199, 0.774, 0.184 s | 0.213 s |

Same order of magnitude on both arms; no stop path got slower. The mid-batch close group
did not run (reservation lost) and is measured on the final library instead.

## 6. Correctness

### Gates (`scripts/run_gates.sh`, 4 devices, one reservation, base then mirror)

Identical on both arms: every gate PASS except `coord` → `granter-urgency-serving`, which
fails on **both** (documented pre-existing flake). All 14 source contracts PASS, including
the updated `test-phase4b-shutdown-contracts`.

### Launch/shutdown stress (same reservation, base and mirror interleaved per iteration)

| binary | mirror | base |
|---|---|---|
| `wheel_e2e_test` | **16/16** clean | 15/16 — iter 15: T1.2 timeout, then `illegal memory access` at `device_agent.cu:79` |
| `movement_e2e_test` | **8/8** (25/0/1) | 7/8 — iter 1: T3.2b–f failed |
| `pipeline_test` | **8/8** | 8/8 |
| `sop_test --unsupported` (device-initiated `Termination`) | **3/3** | 3/3 |
| `ipc_e2e_runner --all` (IPC shutdown path) | 3/3 FAIL on `set-pipeline` | 3/3 FAIL on `set-pipeline` |

`ipc_e2e` `set-pipeline` (3-stage payload → `InvalidPayload`) fails identically on both arms:
pre-existing, unrelated. Its `shutdown` case and teardown pass on both.

**Device → host direction.** In `sop_test --unsupported`, gpu0's `MoveOut thread stopping` and
`[ActionMonitor] gpu 0 exiting` print **before** the `D2` report line, which only prints after
a 30 s fetch timeout; the other three devices' host threads exit only after `Shutdown()`.
The host flag set by `Termination()` is what stopped them — on both arms.

**Host → device direction (DMA write visibility).** Every mirror gate, stress iteration and
benchmark process that reached teardown joined all host threads and completed
`~DeviceAgent`'s `cudaDeviceSynchronize()`: every daemon and worker loop observed the
DMA-written HBM word.

### A pre-existing 1024-token hang, seen on both arms

Two processes of the A/B stopped making progress on a 1024-token request and were killed
(rc 137); their rounds are missing from the cells.

| arm | group | where |
|---|---|---|
| base | pp2 round 2 | 1024-tok warmup, 1 ms ceiling, previous request 64 tok |
| mirror | 1card round 1 | inner round 1, 1024 tok, 64 ns ceiling, previous request 64 tok |

2 hangs in ~45 1024-token requests; 0 in ~90 requests at 4 and 64 tokens. It occurs with and
without the fix and at both ceilings, so #161 does not cause it.

Both logs carry a device watchdog line (`stalled_sb=0x1 … worst≈2–2.9 s`), but it is NOT
evidence of the hang: the watchdog reports once per process, and in the mirror log that line
precedes eight successful requests. Root cause and fix: §9.
Logs: `docs/results/issue161_stop_word/hangs.txt`.

## 8. Follow-up: workers no longer sleep

Given §3–§4, the worker idle-poll `PollBackoffSleep` was removed from `PersistentCore`
(commit `64b7518`). An empty ScoreBoard sweep goes straight back to the sweep. JobIssuer and every
daemon keep their sleeps: they still poll host-mapped memory (terminal DataBlock status,
HostCommandQueue), which needs its own synchronisation design (#162). The shutdown contract
now also pins "PersistentCore must not sleep".

## 9. The 1024-token hang: root cause and fix

With the worker sleep gone the hang went from ~1 in 20 1024-token requests to both 1card
processes of the first benchmark. The driver's new hang snapshot caught it twice, identically
(`docs/results/issue161_stop_word/hangs_nosleep_unfixed.txt`):

* ScoreBoard in use, graph node with 40 lists, 911 of 1424 jobs finished;
* `list[23]` (1 job): `deps=0`, `next_tile=0`, **frontier ready bit set**;
* its 16 successor lists: `deps=1`;
* all 80 workers in `W_FETCHING_JOB`, no job running; nothing changed between two dumps 5 s apart.

The frontier is a two-level bitmap: `ready[w]` holds one bit per list (32 per word; a node
has at most 56 lists, so two words) and `summary` holds one bit per ready word.
`FrontierPop` reads a ready word only if its summary bit is set. `FrontierRetire` cleared a
list's ready bit and, when its snapshot showed the word now empty, cleared the word's summary
bit — two separate atomics. A `FrontierPublish` into the same word between them set the ready
bit and the summary bit, and the retire then wiped the summary bit. The published list is ready
forever and no worker ever reads its word. A 40-list node is where a list's last retire and a
new publish in the same word coincide; faster workers made it more likely.

Fix (commit `5b626c3`): `FrontierRetire` = `FrontierClearReadyBit` + `FrontierSettleEmptyWord`,
which drops the summary bit, re-loads the word, and restores the bit if the word is not empty.
Any publish either lands before that re-load or sets the summary bit itself after the clear.
`graph_runtime_test` replays the exact interleaving step by step on the host, for both frontier
words. The two-level frontier came with #150 (`432b66a`).

## 10. Final library: HBM stop word + no worker sleep + frontier fix

Library at `5b626c3`, production pyshim, default ceiling (daemons only). No A/B.

### Gates and shutdown stress (4 devices)

`run_gates.sh`: **ALL GATES PASS** (19/19, including `coord` and the new `graph_runtime` case).
Stress: wheel **16/16**, movement **8/8**, pipeline **8/8**, `sop_test --unsupported` **3/3**,
`ipc_e2e --all` 3/3 with only the pre-existing `set-pipeline` failure and `shutdown` PASS.

### E2E benchmark

Median request seconds, n = 6 per cell (2 processes × 3 rounds, one warmup), spread in brackets.

| tok | 1card | pp2 |
|---:|---:|---:|
| 4 | 0.9672 (0.07%) | 0.9676 (0.08%) |
| 32 | 1.0559 (0.39%) | 1.0558 (0.26%) |
| 64 | 1.1749 (0.15%) | 1.1743 (0.28%) |
| 1024 | 7.1517 (0.22%) | 7.1439 (0.37%) |

`rel_rms` bit-identical to every earlier cell: `0.003905662999636448`, `0.003859058477547916`,
`0.0042287608123476525`, `0.019233004852520413`. For context only (different reservations, not
an A/B): the A/B `base` at 1 ms measured 2.85 / 3.53 / 11.28 s at 4 / 64 / 1024 tokens on pp2.

### Stop latency

Idle close: 0.83, 1.09 s (1card), 0.59, 1.02 s (pp2). **Mid-batch close** (1024-token request
submitted, closed 2 s later without fetching): 0.756, 0.311, 0.411 s, all processes rc 0.

### Hang hunt

One 1card process, 40 consecutive 1024-token requests with a 60 s fetch timeout:
**40/40 returned, 0 hangs**, median 7.131 s (7.113–7.158), `rel_rms` identical. Before the fix
the same library minus `5b626c3` hung in 2 of 2 processes within 6 1024-token requests.
Log: `docs/results/issue161_stop_word/final_hunt1024.txt`.

## 11. Reproduce

```bash
make -j24 ARCH=sm_89 tapid-pyshim          # per arm, unreserved
# size the reservation to the placement: 1card -> --gpus 1, pp2 -> --gpus 2
gpu run --gpus 2 --timeout 150m -- bash scripts/bench/ceilab.sh <group> pp2 3 base=<base.so> mirror=<mirror.so>
python3 scripts/bench/ceilab_report.py <bench-root>/<group>
# final benchmark (single library, default ceiling)
gpu run --gpus 1 --timeout 90m -- env ARMS=1000000 INNER_ROUNDS=3 TOKENS="4 32 64 1024" \
    bash scripts/bench/ceilab.sh <group> 1card 2 fix=<lib.so>
```

Raw per-process logs, `results.json` and loadavg stamps are retained on gpu_node;
summaries are copied under `docs/results/issue161_stop_word/`.
