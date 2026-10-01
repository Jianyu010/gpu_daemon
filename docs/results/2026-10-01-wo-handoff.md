# W1 — where a worker handoff's time goes (Qwen3.6-27B, TAPID, one L20X) — measurement only

Branch `claude/wo-handoff` (from `claude/worker-overhead` `a1b9d69`, dev base `24f1ffc`). Parent line:
`docs/results/2026-10-01-worker-overhead.md` (plan step W1). Nothing here changes behaviour. Everything is behind the new
macro `TAPID_WO_MARKS`, which is undefined by default and not tied to `TAPID_TEST_PIPELINE_TRACE`. This doc proposes no
design.

## Summary

**Status: DONE.** Final code commit `3058dfb` (marks). Docs and scripts are in later commits on `claude/wo-handoff`.
Evidence: `/data/ljy/wo-handoff/` on gpu_node; see its `README.md`. The final run is run 4 (`cap4/`, `ovh4/`,
`report4.md`). Runs 1–3 used earlier mark sets and agree with run 4 to within a few percent. Every capture and every
sb_bench output is bit-identical to `/data/ljy/sb/base/ref`. All runs were on GPU 2 with loadavg 10–20.

- **Overhead of the marks: ≤ 0.7% (VERIFIED).** Production pyshim with vs without marks, ×3 interleaved, run 4:
  K=1 T=1 66.83 → 67.30 ms (+0.7%), K=1 T=4 +0.7%, K=4 T=4 −0.8% tok/s. Runs 1–3: +0.0…+0.5% at T=1.
- **Intra-SOP list handoff, K=1 T=1 (VERIFIED):** mean 21.1 µs per handoff, 480 handoffs per request, 10.1 ms per
  request. The 21.1 µs splits into:
  - waiting for stragglers: 3.3 µs
  - publish: 5.5 µs. This is the list-completing job's own retire chain: end → MarkJobFinished 0.77, list
    `jobs_finished` fetch_add 0.54, `DynamicFrontierClearList` 1.38, successor `deps.fetch_sub` + publish 2.66
    (medians).
  - discovery: 3.3 µs
  - dispatch: 1.6 µs
  - ramp: 7.4 µs

  The five parts reconstruct the handoff at 89–101% of the median for every SOP/stage row, and exactly for the means.
  T=4 is the same shape: 22.6 µs per handoff, 11.9 ms per request.
- **Discovery and ramp both come from the idle loop's sweep period (VERIFIED).** One sweep takes ≈ 12.5 µs, and a
  successful one takes 10.7 µs. In a successful sweep, 8.3 µs pass before the worker has seen `in_use == 1` on the live
  board: 0.6 µs up to the first board pointer, which includes the status-store fence, then 7.6 µs in the `in_use`
  checks. Pop takes 0.8, `fetch_add` 0.7 and derive 1.1 µs.
  - The sweep reads `in_use` on all 16 ScoreBoards in order (`sb_size = N_SCORE_BOARD = 16`; the pyshim's
    TOKEN_BUFFERS=2 flag is dead).
  - At K=1 only board 0 is ever used (VERIFIED from the records). The rotation then starts the next sweep at board 1,
    so the sweep walks 15 idle boards first. That gives 7.6 µs ≈ 15 × 0.51 µs per board (ESTIMATED: segment ÷ board
    count).
  - With about 100 idle workers sweeping at random phases, the first one takes a newly published list after ≈ 2.4 µs
    (discovery). The rest arrive over one period: ramp ≈ 13 µs for a 107-job list, ≈ 7 µs for 65 jobs, ≈ 0.2 µs for 7.
- **Fixed cost per job, production build (VERIFIED):**
  - acquire → body start: 1.47 µs
  - body end → retire end: 2.98 µs. That is MarkJobFinished 0.77 + list fetch_add 0.54 + total fetch_add 0.77 +
    fence / `active_workers` / heartbeat 0.93.
  - Together that is 162 ms·worker per request, 2.0% of worker time at T=1 and 3.2% at K=4 T=4.
  - Separately, every job is preceded by at least one sweep: ≥ 10.7 µs, median 11.4 µs.
- **SOP boundary, mlp → next SOP, median 155 µs (VERIFIED).** That is:
  - last body END → last retire: 4.5
  - CleanupTail: 18.4
  - CleanupTail end → issuer claims the source: 23.7
  - issuer source → `in_use` (issuer serial): 105.8
  - `in_use` → first body START: 4.7

  gdn → mlp is 129 µs. Boundaries total 18.3 ms per T=1 request.
- **Time per request, T=1 (VERIFIED):** the device is busy 66.1 ms per request. SOP spans take 47.7 ms, of which
  10.1 ms are list handoffs; SOP boundaries take 18.3 ms. Worker time splits as body 37.3%, fixed cost per job 2.1%
  and idle 60.5%. Of the idle time, 511 of 4 940 ms·worker had a list with unacquired jobs.
- **K=4 T=4 (VERIFIED):** worker time splits as body 84.6%, fixed cost per job 3.2% and idle 12.0%. Two thirds of the
  idle time (532 of 805 ms·worker per request) passed while some list had unacquired jobs. In 365 ms·worker of that,
  the work belonged to another request's SOP.
  - 87% of intra-SOP handoff gaps had another request's unacquired jobs available inside the gap.
  - The handoffs of a single instance look long here (mean 224 µs). That is mostly workers busy on other requests,
    not idle time.
  - The idle time is mostly the ≈ 10.7 µs sweep before each job. In 51% of the jobs, the sweep also probed a board
    that gave no job (median 1.7 µs, mean 4.3 µs).

## Method

### Marks (`-DTAPID_WO_MARKS`, default off)

- **`include/core/shared/wo_marks.cuh`.** Defines `tapid::wo::JobRec` (112 B) and `IssueRec` (64 B), plus the device
  storage `g_wo_marks` (`__device__`, defined in `workers.cu`).
  - Each of the 120 workers has its own ring of 16 384 records. Thread 0 of the worker keeps the ring index in shared
    memory and writes one record per job: 7 × 16-B stores plus one plain count store. There are no atomics and no
    loads on the hot path.
  - Values that must survive the body sit in `__shared__`, so no new register is live across `WorkerDispatch`.
    `cuobjdump` reports omni_entry REG 255 / STACK 8392 for both builds; SHARED is 29 184 → 29 360 B.
- **Per job (`workers.cu` `PersistentCore`, globaltimer ns):**
  - acquire, taken after the successful `next_job.fetch_add` and derive
  - body start, just before `WorkerDispatch`, and body end, after `__syncthreads_and`
  - after `MarkJobFinished`, after the list's `jobs_finished.fetch_add`, after `DynamicFrontierClearList`
    (list-completing job), after the successor publish loop (list-completing job), and after `jobs_finished_total`
  - retire end, after the fence, `active_workers` and heartbeat
  - CleanupTail end (SOP-completing job)
  - idle time since the end of the previous iteration, the number of empty sweeps, and the number of sweeps that hit a
    stale ready bit (`job >= expected`)
  - successor lists published (first index and count)
  - clock64 cycles for acquire→start and end→retire, and the successful sweep split into loop top → first board
    pointer → `in_use` seen → Pop → fetch_add → derive. Each stamp follows a branch on the loaded value, so it is
    ordered after that load. The sweep record also stores the cycles spent in board probes that gave no job.
  - The hooks inside `graph_orchestration.cuh` (`AcquireDynamicJob` / `RetireDynamicJob`) take an optional
    `WoGraphInfo*` parameter. It exists only under the macro, and every existing call site compiles unchanged.
- **Per SOP (JobIssuer thread 0):** source claimed, `InitDynamicBatch` done (root lists published), the `in_use = 1`
  store (the point from which workers can take stage-0 jobs), request id, pc, jobs, lists and stages. A job belongs to
  the SOP instance whose issue record on the same ScoreBoard has the latest `t_inuse` ≤ its acquire time. 100% of jobs
  were assigned, and every non-root list had exactly one recorded publisher.
- **Read-back.** `tapid_wo_marks_layout` / `tapid_wo_marks_read` (pyshim) read with `cudaMemcpyAsync` on a
  non-blocking stream, from `cudaGetSymbolAddress(g_wo_marks)`.
- **`%globaltimer` resolution is 32 ns (VERIFIED):** every timestamp is ≡ 0 mod 32. The SM clock is 1.96 GHz
  (clock64 / globaltimer over the same intervals). The globaltimer and clock64 numbers for each job agree to 0.01 µs.

### Tools

- `scripts/benchmark/wo_handoff_capture.py`: one Session per process. It runs 2 warm-up rounds, then 6 captured
  rounds: K=1 runs 6 requests one at a time, K=4 runs 6 rounds of 4 in flight. It snapshots the per-worker record
  counts before and after and dumps only the window (npz + json). Each output is checked bit-identical against the
  sb_bench reference.
- `scripts/benchmark/wo_handoff_report.py`: produces all the tables below.
- `scripts/benchmark/wo_handoff_run.sh`: one reservation; capture K=1 T=1, then sb_bench base/marks ×3 interleaved,
  then capture K=1 T=4 and K=4 T=4.

### Definitions (per non-root list L of stage s+1; its publisher P is the list-completing job of list Lp, stage s)

| name | definition |
|---|---|
| straggler | last END(Lp) − median END(Lp) |
| publish | b(L) − last END(Lp), where b(L) = P's time after its successor-publish loop (ready bit set) |
| discovery | first acquire on L (job 0's successful `fetch_add`) − b(L) |
| dispatch | first body START(L) − first acquire(L) |
| ramp | last body START(L) − first body START(L) |
| gap | first START(L) − last END(Lp) = publish + discovery + dispatch |
| **handoff** | last START(L) − median END(Lp) = straggler + publish + discovery + dispatch + ramp |
| stage-0 "publish" | the issuer's `in_use = 1` store |
| SOP boundary | last body END of an SOP → first body START of the same request's next SOP |

At T ≤ 4 every stage has one list, except fa attn at T=4, which has 4. "Per request" values are means of sums (exact).
The tables show medians (p90). As an independent cross-check, Σ(SOP span − Σ stage mean body) comes to 9.1 ms against
Σ handoffs 10.1 ms at T=1. The two differ only in how ramp and straggler overlap the mean body.

## Marks overhead (production pyshim, sb_bench, base vs marks interleaved ×3 in one reservation)

Final (run 4, commit `3058dfb`, GPU 2, 2026-10-01 11:02–11:10, loadavg 11–19, `/data/ljy/wo-handoff/ovh4/`):

```
$ gpu run --gpus 1 --wait 1d --timeout 3h --note "wo-handoff W1 run4 overhead+captures" -- /data/ljy/wo-handoff/run_main4.sh
  (inside: python3 scripts/benchmark/sb_bench.py --lib build-{base,marks}/libtapid_py.so --ref-dir /data/ljy/sb/base/ref \
     --k1-tokens 1 4 --k1-repeats 5 --k4-tokens 4 --k4-repeats 5 --output ovh4/<arm>-<i>.json --tag <arm>-<i>)
$ python3 scripts/benchmark/sb_summary.py --dir ovh4 --ref base
| arm | K=1 T=1 ms | K=1 T=4 ms | K=4 T=4 tok/s | bit-identical |
|---|---:|---:|---:|---|
| base | 66.83 [66.83 / 66.78 / 66.96] | 86.18 [86.68 / 86.18 / 86.14] | 88.15 [88.03 / 88.15 / 88.17] | yes |
| marks | 67.30 (+0.7%) [67.63 / 67.30 / 66.97] | 86.76 (+0.7%) [86.73 / 87.12 / 86.76] | 87.47 (-0.8%) [87.68 / 87.43 / 87.47] | yes |
$ grep -h all_bit ovh4/*.log
[base-1] all_bit_identical=True max_rel_delta=0.0   (… base-2, base-3, marks-1, marks-2, marks-3: all True, 0.0)
```

| run (marks commit) | evidence | K=1 T=1 Δ | K=1 T=4 Δ | K=4 T=4 Δ tok/s | bit-identical |
|---|---|---:|---:|---:|---|
| 1 (`3c9366d`, 80-B rec) | `ovh/summary.txt` | +0.5% | +0.3% | −0.3% | yes ×6 |
| 2 (`933aef4`, + sweep fail split) | `ovh2/summary.txt` | +0.3% | +0.5% | −0.7% | yes ×6 |
| 3 (`7a3a48e`, + sweep internal split) | `ovh3/summary.txt` | +0.0% | +0.6% | −0.3% | yes ×6 |
| **4 (`3058dfb`, final)** | `ovh4/summary.txt` | **+0.7%** | **+0.7%** | **−0.8%** | yes ×6 |

All are below the 2% budget (VERIFIED). The spread inside an arm is 0.8–1.8%, so these deltas sit at the noise floor.

## Plain-language answer (K=1 T=1 unless noted; VERIFIED = measured in run 4, ESTIMATED = derived)

**Of the 21.1 µs in each intra-SOP handoff:**

- 3.3 µs is waiting for stragglers.
- 5.5 µs is publish. The last job's retire chain is 5.3 µs from its body end to the ready bit:
  - end → MarkJobFinished 0.77 (status release store + `n_jobs_finished` fetch_add)
  - → list `jobs_finished` fetch_add 0.54
  - → `ClearList` 1.38
  - → `deps.fetch_sub` + ready/summary `fetch_or` 2.66
- 3.3 µs is discovery: time until the first of the ~100 sweeping idle workers sees the bit.
- 1.6 µs is dispatch: the first job's acquire → body start.
- 7.4 µs is ramp. The other workers find the list over one sweep period: 13 µs for 107-job lists, 7 µs for 65-job
  lists.

Per request that is 1.6 + 2.6 + 1.6 + 0.8 + 3.6 = 10.1 ms (VERIFIED). The handoff gap alone, first START − last END,
is 10.4 µs (VERIFIED).

**The sweep (VERIFIED unless marked):**

- An idle worker re-sweeps every 12.5 µs. A successful sweep takes 10.7 µs:
  - 0.6 µs to the first board pointer (W_FETCHING_JOB release-store fence + pointer load)
  - 7.6 µs reading `in_use` on the other 15 ScoreBoards before the live one. ESTIMATED 0.51 µs per board: only board 0
    is live at K=1, and the rotation starts the sweep after it.
  - Pop 0.8, `fetch_add` 0.7, derive 1.1
- An empty sweep also walks the 27 frontier words of the live board, ≈ 4 µs more (ESTIMATED: empty-sweep period minus
  successful sweep).
- 0.3 sweeps per job hit a stale ready bit (`fetch_add` beyond `jobs_expected`) at T=1, 0.55 at T=4 and 0.05 at K=4.

**Fixed cost per job (production build, VERIFIED):**

- acquire → body start: 1.47 µs median
- body end → retire end: 2.98 µs (MarkJobFinished 0.77, list fetch_add 0.54, `jobs_finished_total` fetch_add 0.77,
  fence + `active_workers` + heartbeat 0.93)
- 35 841 jobs per request make that 53.5 + 108.8 = 162 ms·worker per request, 2.0% of worker time.

This is lower than the profile build's 2.2 + 4.9 µs, because the profile build adds its own atomics to retirement. On
top, each job pays at least one sweep (≈ 10.7–11.4 µs) before its acquire.

**Per SOP boundary (VERIFIED):**

| boundary (median) | last END → last retire | CleanupTail | CleanupTail end → next source claim | issuer source → `in_use` | `in_use` → first START | total |
|---|---:|---:|---:|---:|---:|---:|
| mlp → next | 4.5 µs | 18.4 µs | 23.7 µs | 105.8 µs | 4.7 µs | **155 µs** |
| gdn → mlp | 4.4 µs | 17.8 µs | 20.4 µs | 81.7 µs | 4.8 µs | **129 µs** |

Boundaries total 18.3 ms per request. The issuer's serial work is `src → InitDynamicBatch` 64–80 µs plus graph →
`in_use` (the stage-prototype stamp) 17–27 µs. The sb-issuer-marks doc already splits this further.

**K=4 T=4 (VERIFIED):**

- Worker time: 84.6% body, 1.1% acquire→start, 2.1% end→retire, 12.0% idle.
- Of the idle time, 66% (532 ms·worker per request) passed while some list had unacquired jobs; for 365 ms·worker of
  that, the jobs belonged to another request's SOP.
- 87% of handoff gaps had another request's work available. So at K=4, idle workers are not starved by the
  dependencies of a single request: they lose ≈ 10.7 µs per job (median) to the sweep, and 51% of those sweeps also
  probed a board that gave no job.

## Decomposition tables (run 4, final marks commit `3058dfb`)

Evidence: `/data/ljy/wo-handoff/cap4/{k1t1,k1t4,k4t4}.{npz,json,log}`. The report was produced by
`python3 scripts/benchmark/wo_handoff_report.py cap4/k1t1 cap4/k1t4 cap4/k4t4 --json report4.json > report4.md`
(`/data/ljy/wo-handoff/report4.{md,json}`). It ran in the run-4 reservation: GPU 2, 2026-10-01 11:01–11:12, loadavg
12.6–18.8 (`main4.log`). Every number in these tables is VERIFIED (measured).

Capture log tails:

```
[k1t1] capture rep=5 K=1 T=1 67.08 ms bit=True load=13.40
[k1t1] jobs=215046 issues=774 max_per_worker=1997 all_bit_identical=True
[k1t4] capture rep=5 K=1 T=4 86.28 ms bit=True load=14.45
[k1t4] jobs=229656 issues=774 max_per_worker=2085 all_bit_identical=True
[k4t4] capture rep=5 K=4 T=4 183.04 ms bit=True load=14.67
[k4t4] jobs=918624 issues=3096 max_per_worker=7821 all_bit_identical=True
```

How to read them:

- In "Per SOP", the columns from "cleanup end→next src" onward describe the boundary that FOLLOWS an SOP of that kind.
  The order is gdn → mlp, mlp → gdn or fa, fa → mlp.
- "Σ med / med handoff" is the reconstruction check: the sum of the five component medians over the median handoff.
  It is 89–102% at K=1. At K=4 it is 61–91%, because the components are heavy-tailed there and medians do not add;
  the means reconstruct exactly.
- "Worker idle vs available work" counts idle windows that overlap any list with unacquired jobs.
- Idle in the worker-time accounting is clipped to the busy window of each request.

#### Config k1t1: K=1 T=1, 6 captured requests (215046 job records, 774 SOPs)

- capture: commit `3058dfb`, CUDA_VISIBLE_DEVICES=2, loadavg ['13.40', '13.40', '13.40', '13.40', '13.40', '13.40', '13.40', '13.40'], host wall ms [67.28, 67.04, 67.15, 66.99, 67.11, 67.08], all_bit_identical=True
- integrity: jobs outside any SOP window 0; lists without a recorded publisher 0; duplicate publishers 0; %globaltimer min step 32 ns, frac(t%32==0) 1.000, frac(t%1000==0) 0.008

##### Per-job fixed cost (production build + marks)

| per job (µs) | median | p90 | mean | per request (ms) |
|---|---:|---:|---:|---:|
| acquire → body start (globaltimer) | 1.47 | 1.57 | 1.50 | 53.69 |
| acquire → body start (clock64) | 1.48 | 1.56 | 1.50 | — |
| body end → retire end (globaltimer) | 2.98 | 3.23 | 3.04 | 109.03 |
| body end → retire end (clock64) | 2.98 | 3.23 | 3.04 | — |
|   non-completing job end → retire | 2.98 | 3.20 | 2.98 | — |
|   list-completing job end → successor publish | 5.28 | 6.08 | 4.97 | — |
|   list-completing job publish → retire end | 1.41 | 1.50 | 1.40 | — |
| body (start → end) | 60.61 | 182.62 | 82.54 | 2958.45 |
| worker idle before acquire (prev iteration end → acquire) | 49.63 | 371.58 | 142.87 | 5120.47 |

Retire path split (µs, median (p90) / mean):

| segment | median | p90 | mean | n |
|---|---:|---:|---:|---:|
| end→MarkJobFinished done (status store + n_jobs_finished.fetch_add) | 0.77 | 0.80 | 0.78 | 215046 |
| → list jobs_finished.fetch_add done | 0.54 | 0.61 | 0.52 | 215046 |
|   [completing] → DynamicFrontierClearList done | 1.38 | 1.60 | 1.40 | 3654 |
|   [completing] → successor deps.fetch_sub + publish done | 2.66 | 3.39 | 2.29 | 3654 |
|   [completing] → jobs_finished_total.fetch_add done | 0.54 | 0.58 | 0.53 | 3654 |
|   [non-completing] → jobs_finished_total.fetch_add done | 0.77 | 0.83 | 0.77 | 211392 |
| → retire end (__threadfence, active_workers, heartbeat.fetch_add) | 0.93 | 1.02 | 0.91 | 215046 |

Idle-loop sweep period (records with ≥ 8 empty sweeps: idle / (sweeps+1)): median 12.69 µs, p90 13.55 µs, pooled 12.48 µs over 90536 records.

jobs/request 35841; SM clock from clock64/globaltimer 1.961 GHz; empty sweeps before a job: median 2, p90 26; stale-bit (overshoot) sweeps per job mean 0.307

##### Intra-SOP list handoffs: median (p90) µs

| SOP | stage (s→s+1) | lists | n | jobs s / s+1 | straggler | publish | discovery | dispatch | ramp | **gap** | **handoff** | Σ med / med handoff | ramp: acquire spread | publish: publisher end→pub |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 0→1 rmsnorm→input_proj | 1 | 288 | 1 / 65 | 0.00 (0.00) | 5.22 (5.38) | 2.62 (5.70) | 1.44 (1.50) | 7.84 (9.38) | 9.34 | 17.66 | 97% | 7.82 | 5.22 |
| gdn | 1→2 input_proj→conv_silu | 1 | 288 | 65 / 65 | 6.14 (8.19) | 6.05 (6.30) | 2.46 (2.62) | 1.73 (1.92) | 6.19 (9.90) | 10.30 | 22.53 | 100% | 6.42 | 6.05 |
| gdn | 2→3 conv_silu→scan_prep | 1 | 288 | 65 / 65 | 3.33 (6.14) | 5.31 (5.57) | 4.00 (5.10) | 1.63 (1.77) | 3.34 (5.28) | 10.91 | 17.66 | 100% | 3.50 | 5.31 |
| gdn | 3→4 scan_prep→scan | 1 | 288 | 65 / 96 | 1.92 (2.82) | 5.47 (5.70) | 5.18 (5.99) | 1.63 (1.76) | 7.41 (11.57) | 12.32 | 21.76 | 99% | 7.57 | 5.47 |
| gdn | 4→5 scan→gate_norm | 1 | 288 | 96 / 48 | 7.17 (8.96) | 5.31 (5.51) | 3.47 (4.84) | 1.60 (1.73) | 3.44 (5.31) | 10.46 | 20.99 | 100% | 3.54 | 5.31 |
| gdn | 5→6 gate_norm→out_proj | 1 | 288 | 48 / 107 | 1.54 (2.82) | 5.12 (5.38) | 2.46 (2.66) | 1.60 (1.70) | 13.14 (13.76) | 9.22 | 23.81 | 100% | 13.22 | 5.12 |
| mlp | 0→1 rmsnorm→gate_up | 1 | 384 | 1 / 68 | 0.00 (0.00) | 5.18 (5.38) | 2.86 (5.78) | 1.44 (1.50) | 7.33 (9.41) | 9.60 | 17.66 | 95% | 7.34 | 5.18 |
| mlp | 1→2 gate_up→down | 1 | 384 | 68 / 107 | 6.91 (9.73) | 6.05 (6.40) | 2.46 (2.69) | 1.73 (1.95) | 12.80 (13.57) | 10.34 | 30.46 | 98% | 12.99 | 6.05 |
| fa | 0→1 rmsnorm→qkv | 1 | 96 | 1 / 56 | 0.00 (0.00) | 5.18 (5.42) | 2.80 (5.78) | 1.44 (1.50) | 5.09 (8.43) | 9.58 | 16.64 | 87% | 4.78 | 5.18 |
| fa | 1→2 qkv→qk_norm_rope | 1 | 96 | 56 / 7 | 5.25 (7.81) | 6.06 (6.42) | 2.46 (2.59) | 1.73 (1.92) | 0.16 (0.54) | 10.34 | 15.87 | 99% | 0.35 | 6.06 |
| fa | 2→3 qk_norm_rope→attn | 1 | 96 | 7 / 24 | 1.28 (1.54) | 5.38 (5.60) | 3.04 (3.62) | 1.60 (1.70) | 2.11 (3.34) | 10.03 | 13.31 | 101% | 2.22 | 5.39 |
| fa | 3→4 attn→out_proj | 1 | 96 | 24 / 107 | 0.00 (0.26) | 5.63 (5.81) | 2.40 (2.50) | 1.60 (1.86) | 13.14 (13.58) | 9.66 | 23.04 | 99% | 13.22 | 5.66 |

Per request (480 list handoffs/request; means of sums, ms): straggler 1.58, publish 2.64, discovery 1.57, dispatch 0.78, ramp 3.55; Σ = 10.12 = handoff 10.12; gap (publish+discovery+dispatch) 4.99.
Per handoff mean (µs): straggler 3.28, publish 5.50, discovery 3.27, dispatch 1.63, ramp 7.39, gap 10.41, handoff 21.08

##### Per SOP (median (p90) µs)

| SOP | n | issuer src→graph | graph→in_use | in_use→first acquire | in_use→first start | last END→last retire | CleanupTail | cleanup end→next src | next src→in_use | next in_use→first start | **boundary** (last END→next first START) | span | span − Σ stage mean body |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 288 | 79.30 (80.32) | 26.99 (27.74) | 3.01 (3.50) | 4.67 (5.90) | 4.38 (4.71) | 17.76 (18.98) | 20.43 (28.42) | 81.73 (83.08) | 4.83 (5.98) | 129.22 (138.02) | 357.55 (360.91) | 108.36 |
| mlp | 384 | 64.40 (65.34) | 17.31 (17.95) | 3.14 (3.62) | 4.83 (5.98) | 4.51 (4.80) | 18.43 (19.52) | 23.70 (30.11) | 105.79 (107.32) | 4.74 (5.95) | 154.69 (163.64) | 403.39 (406.29) | 45.73 |
| fa | 96 | 70.83 (71.68) | 23.57 (24.37) | 3.15 (3.76) | 4.90 (6.05) | 4.32 (4.61) | 17.95 (19.14) | 21.68 (30.50) | 81.50 (82.42) | 4.83 (6.30) | 129.58 (140.37) | 296.94 (300.37) | 65.77 |
| final_norm | 6 | 62.54 (63.42) | 13.14 (13.30) | 3.28 (3.84) | 5.09 (5.86) | 4.08 (4.38) | 31.63 (31.98) | — | — | — | — | 16.80 (17.90) | 0.00 |

Per request: Σ SOP spans 47.70 ms, Σ boundaries 18.26 ms; Σ (span − Σ stage mean body) = 9.10 ms vs Σ list handoffs 10.12 ms (cross-check)

##### Worker-time accounting inside the device-busy window (ms·worker per request)

Busy window 66.12 ms/request × 120 workers = 7934.1 ms·worker/request.

| bucket | ms·worker / request | share |
|---|---:|---:|
| body (start → end) | 2958.5 | 37.3% |
| acquire → body start | 53.7 | 0.7% |
| body end → retire end | 109.0 | 1.4% |
| retire end → next sweep (record write; CleanupTail on the completing CTA) | 6.6 | 0.1% |
| idle (sweeping, no job taken) | 4797.4 | 60.5% |
| **accounted** | 7925.1 | 99.9% |

Idle before a job found on the FIRST sweep (no empty/stale sweep): n 80640, median 11.42 µs, p90 11.84 µs.

Successful sweep (clock64, µs): | total | in probes of boards that gave no job | in the probe that gave the job (+loop) |
|---|---:|---:|---:|
| median | 10.67 | 0.00 | 10.67 |
| p90 | 11.01 | 0.00 | 11.01 |
| mean | 10.66 | 0.00 | 10.66 |
| share of jobs with a failed board probe in the successful sweep | 0.0% | | |

Successful sweep, probe that gave the job (clock64, µs):

| segment | median | p90 | mean |
|---|---:|---:|---:|
| loop top → first board pointer loaded (waits on the W_FETCHING_JOB release-store fence) | 0.62 | 0.64 | 0.62 |
| loop top → in_use == 1 seen (status release store, sb ptr, in_use acquire load) | 8.26 | 8.46 | 8.26 |
| → DynamicFrontierPop returned | 0.81 | 0.88 | 0.82 |
| → next_job.fetch_add returned | 0.73 | 0.85 | 0.74 |
| → DeriveDynamicJob done (acquire stamp) | 1.14 | 1.30 | 1.17 |

##### Worker idle vs available work

Idle worker time (sum over workers of prev-iteration-end → acquire) 4940.02 ms·worker per request; of it, a list with unacquired jobs existed for 511.21 ms·worker (same SOP as the worker's next job 471.99, another SOP instance 39.22).

#### Config k1t4: K=1 T=4, 6 captured requests (229656 job records, 774 SOPs)

- capture: commit `3058dfb`, CUDA_VISIBLE_DEVICES=2, loadavg ['14.45', '14.45', '14.45', '14.45', '14.45', '14.45', '14.45', '14.45'], host wall ms [86.81, 86.25, 86.28, 86.37, 86.35, 86.28], all_bit_identical=True
- integrity: jobs outside any SOP window 0; lists without a recorded publisher 0; duplicate publishers 0; %globaltimer min step 32 ns, frac(t%32==0) 1.000, frac(t%1000==0) 0.008

##### Per-job fixed cost (production build + marks)

| per job (µs) | median | p90 | mean | per request (ms) |
|---|---:|---:|---:|---:|
| acquire → body start (globaltimer) | 1.47 | 1.54 | 1.48 | 56.69 |
| acquire → body start (clock64) | 1.46 | 1.54 | 1.48 | — |
| body end → retire end (globaltimer) | 2.94 | 3.23 | 3.05 | 116.57 |
| body end → retire end (clock64) | 2.94 | 3.22 | 3.05 | — |
|   non-completing job end → retire | 2.94 | 3.20 | 2.96 | — |
|   list-completing job end → successor publish | 4.51 | 5.76 | 4.76 | — |
|   list-completing job publish → retire end | 1.41 | 1.50 | 1.41 | — |
| body (start → end) | 76.45 | 284.06 | 116.34 | 4453.08 |
| worker idle before acquire (prev iteration end → acquire) | 68.10 | 470.78 | 162.78 | 6230.62 |

Retire path split (µs, median (p90) / mean):

| segment | median | p90 | mean | n |
|---|---:|---:|---:|---:|
| end→MarkJobFinished done (status store + n_jobs_finished.fetch_add) | 0.77 | 0.80 | 0.75 | 229656 |
| → list jobs_finished.fetch_add done | 0.54 | 0.61 | 0.52 | 229656 |
|   [completing] → DynamicFrontierClearList done | 1.31 | 1.54 | 1.34 | 6264 |
|   [completing] → successor deps.fetch_sub + publish done | 1.92 | 3.10 | 2.14 | 6264 |
|   [completing] → jobs_finished_total.fetch_add done | 0.54 | 0.58 | 0.53 | 6264 |
|   [non-completing] → jobs_finished_total.fetch_add done | 0.77 | 0.83 | 0.77 | 223392 |
| → retire end (__threadfence, active_workers, heartbeat.fetch_add) | 0.90 | 1.02 | 0.92 | 229656 |

Idle-loop sweep period (records with ≥ 8 empty sweeps: idle / (sweeps+1)): median 12.30 µs, p90 13.80 µs, pooled 12.28 µs over 94521 records.

jobs/request 38276; SM clock from clock64/globaltimer 1.961 GHz; empty sweeps before a job: median 4, p90 33; stale-bit (overshoot) sweeps per job mean 0.553

##### Intra-SOP list handoffs: median (p90) µs

| SOP | stage (s→s+1) | lists | n | jobs s / s+1 | straggler | publish | discovery | dispatch | ramp | **gap** | **handoff** | Σ med / med handoff | ramp: acquire spread | publish: publisher end→pub |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 0→1 rmsnorm→input_proj | 1 | 288 | 1 / 65 | 0.00 (0.00) | 5.22 (5.38) | 2.43 (2.63) | 1.44 (1.47) | 5.74 (9.28) | 9.09 | 14.85 | 100% | 5.70 | 5.22 |
| gdn | 1→2 input_proj→conv_silu | 1 | 288 | 65 / 65 | 7.68 (10.06) | 5.86 (6.18) | 2.50 (2.72) | 1.73 (1.95) | 8.99 (10.27) | 10.18 | 27.65 | 97% | 9.34 | 5.86 |
| gdn | 2→3 conv_silu→scan_prep | 1 | 288 | 65 / 65 | 3.58 (5.45) | 5.31 (5.57) | 3.01 (4.05) | 1.60 (1.77) | 3.20 (5.16) | 10.00 | 16.64 | 100% | 3.38 | 5.33 |
| gdn | 3→4 scan_prep→scan | 1 | 288 | 65 / 96 | 2.05 (3.07) | 5.44 (5.73) | 2.94 (4.77) | 1.63 (1.76) | 6.74 (8.27) | 10.06 | 19.20 | 98% | 6.88 | 5.44 |
| gdn | 4→5 scan→gate_norm | 1 | 288 | 96 / 48 | 17.15 (18.69) | 5.28 (5.50) | 2.78 (3.11) | 1.60 (1.70) | 4.35 (5.16) | 9.73 | 31.23 | 100% | 4.45 | 5.28 |
| gdn | 5→6 gate_norm→out_proj | 1 | 288 | 48 / 107 | 2.30 (3.07) | 5.25 (5.50) | 3.09 (4.13) | 1.60 (1.73) | 9.78 (11.69) | 10.00 | 22.27 | 99% | 9.89 | 5.25 |
| mlp | 0→1 rmsnorm→gate_up | 1 | 384 | 1 / 68 | 0.00 (0.00) | 5.22 (5.41) | 2.40 (2.53) | 1.44 (1.47) | 4.80 (9.62) | 9.09 | 13.82 | 100% | 4.54 | 5.22 |
| mlp | 1→2 gate_up→down | 1 | 384 | 68 / 107 | 7.68 (10.68) | 5.82 (6.18) | 2.50 (2.78) | 1.73 (1.92) | 12.80 (13.54) | 10.14 | 30.72 | 99% | 13.06 | 5.82 |
| fa | 0→1 rmsnorm→qkv | 1 | 96 | 1 / 112 | 0.00 (0.00) | 5.22 (5.39) | 2.40 (2.56) | 1.44 (1.47) | 13.90 (14.22) | 9.09 | 23.04 | 100% | 13.76 | 5.22 |
| fa | 1→2 qkv→qk_norm_rope | 1 | 96 | 112 / 7 | 6.40 (10.75) | 5.87 (6.21) | 2.72 (3.65) | 1.76 (1.97) | 0.19 (1.81) | 10.50 | 16.90 | 100% | 0.35 | 5.89 |
| fa | 2→3 qk_norm_rope→attn | 4 | 384 | 7 / 24 | 4.86 (7.68) | 11.30 (11.94) | 2.16 (12.73) | 1.47 (1.63) | 3.02 (8.45) | 15.28 | 24.58 | 93% | 3.01 | 11.31 |
| fa | 3→4 attn→out_proj | 1 | 96 | 24 / 107 | 3.33 (7.55) | 5.07 (5.30) | 2.72 (3.57) | 1.60 (1.70) | 10.19 (13.06) | 9.50 | 22.40 | 102% | 10.29 | 5.09 |

Per request (528 list handoffs/request; means of sums, ms): straggler 2.59, publish 3.25, discovery 1.52, dispatch 0.85, ramp 3.72; Σ = 11.93 = handoff 11.93; gap (publish+discovery+dispatch) 5.62.
Per handoff mean (µs): straggler 4.91, publish 6.15, discovery 2.89, dispatch 1.61, ramp 7.04, gap 10.64, handoff 22.59

##### Per SOP (median (p90) µs)

| SOP | n | issuer src→graph | graph→in_use | in_use→first acquire | in_use→first start | last END→last retire | CleanupTail | cleanup end→next src | next src→in_use | next in_use→first start | **boundary** (last END→next first START) | span | span − Σ stage mean body |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 288 | 81.82 (82.91) | 27.14 (27.74) | 2.94 (3.36) | 4.58 (5.50) | 4.54 (4.77) | 18.45 (19.38) | 22.72 (29.90) | 84.16 (85.16) | 4.80 (5.92) | 134.50 (142.54) | 523.65 (528.25) | 118.07 |
| mlp | 384 | 66.78 (67.74) | 17.31 (18.02) | 3.14 (3.61) | 4.80 (5.86) | 4.45 (4.67) | 18.30 (19.30) | 25.41 (30.37) | 108.45 (109.89) | 4.61 (5.62) | 156.91 (166.81) | 543.15 (546.67) | 45.31 |
| fa | 96 | 75.14 (76.19) | 23.52 (24.35) | 3.07 (3.57) | 4.74 (5.73) | 4.45 (4.72) | 18.37 (19.23) | 21.81 (28.77) | 84.22 (85.01) | 4.78 (5.74) | 133.17 (140.74) | 407.10 (413.18) | 90.48 |
| final_norm | 6 | 64.00 (65.02) | 13.17 (13.26) | 3.26 (3.34) | 4.88 (5.04) | 4.48 (4.61) | 32.54 (33.33) | — | — | — | — | 17.07 (18.66) | 2.76 |

Per request: Σ SOP spans 66.43 ms, Σ boundaries 18.73 ms; Σ (span − Σ stage mean body) = 10.02 ms vs Σ list handoffs 11.93 ms (cross-check)

##### Worker-time accounting inside the device-busy window (ms·worker per request)

Busy window 85.32 ms/request × 120 workers = 10238.4 ms·worker/request.

| bucket | ms·worker / request | share |
|---|---:|---:|
| body (start → end) | 4453.1 | 43.5% |
| acquire → body start | 56.7 | 0.6% |
| body end → retire end | 116.6 | 1.1% |
| retire end → next sweep (record write; CleanupTail on the completing CTA) | 6.9 | 0.1% |
| idle (sweeping, no job taken) | 5595.0 | 54.6% |
| **accounted** | 10228.2 | 99.9% |

Idle before a job found on the FIRST sweep (no empty/stale sweep): n 74254, median 11.49 µs, p90 11.87 µs.

Successful sweep (clock64, µs): | total | in probes of boards that gave no job | in the probe that gave the job (+loop) |
|---|---:|---:|---:|
| median | 10.69 | 0.00 | 10.69 |
| p90 | 11.04 | 0.00 | 11.04 |
| mean | 10.69 | 0.00 | 10.69 |
| share of jobs with a failed board probe in the successful sweep | 0.0% | | |

Successful sweep, probe that gave the job (clock64, µs):

| segment | median | p90 | mean |
|---|---:|---:|---:|
| loop top → first board pointer loaded (waits on the W_FETCHING_JOB release-store fence) | 0.62 | 0.64 | 0.62 |
| loop top → in_use == 1 seen (status release store, sb ptr, in_use acquire load) | 8.26 | 8.46 | 8.26 |
| → DynamicFrontierPop returned | 0.86 | 0.93 | 0.87 |
| → next_job.fetch_add returned | 0.72 | 0.84 | 0.73 |
| → DeriveDynamicJob done (acquire stamp) | 1.12 | 1.32 | 1.16 |

##### Worker idle vs available work

Idle worker time (sum over workers of prev-iteration-end → acquire) 5830.18 ms·worker per request; of it, a list with unacquired jobs existed for 557.34 ms·worker (same SOP as the worker's next job 517.56, another SOP instance 39.78).

#### Config k4t4: K=4 T=4, 24 captured requests (918624 job records, 3096 SOPs)

- capture: commit `3058dfb`, CUDA_VISIBLE_DEVICES=2, loadavg ['14.67', '14.67', '14.67', '14.67', '14.67', '14.67', '14.67', '14.67'], host wall ms [183.1, 183.83, 182.75, 183.13, 183.05, 183.04], all_bit_identical=True
- integrity: jobs outside any SOP window 0; lists without a recorded publisher 0; duplicate publishers 0; %globaltimer min step 32 ns, frac(t%32==0) 1.000, frac(t%1000==0) 0.008

##### Per-job fixed cost (production build + marks)

| per job (µs) | median | p90 | mean | per request (ms) |
|---|---:|---:|---:|---:|
| acquire → body start (globaltimer) | 1.54 | 1.76 | 1.58 | 60.29 |
| acquire → body start (clock64) | 1.52 | 1.77 | 1.58 | — |
| body end → retire end (globaltimer) | 2.94 | 3.20 | 3.02 | 115.73 |
| body end → retire end (clock64) | 2.95 | 3.19 | 3.02 | — |
|   non-completing job end → retire | 2.94 | 3.17 | 2.93 | — |
|   list-completing job end → successor publish | 4.80 | 5.98 | 4.89 | — |
|   list-completing job publish → retire end | 1.38 | 1.60 | 1.40 | — |
| body (start → end) | 76.00 | 296.67 | 120.39 | 4607.87 |
| worker idle before acquire (prev iteration end → acquire) | 11.10 | 30.50 | 23.64 | 904.92 |

Retire path split (µs, median (p90) / mean):

| segment | median | p90 | mean | n |
|---|---:|---:|---:|---:|
| end→MarkJobFinished done (status store + n_jobs_finished.fetch_add) | 0.74 | 0.80 | 0.74 | 918624 |
| → list jobs_finished.fetch_add done | 0.54 | 0.61 | 0.53 | 918624 |
|   [completing] → DynamicFrontierClearList done | 1.28 | 1.54 | 1.28 | 25056 |
|   [completing] → successor deps.fetch_sub + publish done | 2.34 | 3.26 | 2.35 | 25056 |
|   [completing] → jobs_finished_total.fetch_add done | 0.51 | 0.58 | 0.50 | 25056 |
|   [non-completing] → jobs_finished_total.fetch_add done | 0.77 | 0.86 | 0.77 | 893568 |
| → retire end (__threadfence, active_workers, heartbeat.fetch_add) | 0.90 | 1.02 | 0.90 | 918624 |

Idle-loop sweep period (records with ≥ 8 empty sweeps: idle / (sweeps+1)): median 13.08 µs, p90 19.04 µs, pooled 9.05 µs over 3247 records.

jobs/request 38276; SM clock from clock64/globaltimer 1.961 GHz; empty sweeps before a job: median 0, p90 0; stale-bit (overshoot) sweeps per job mean 0.053

##### Intra-SOP list handoffs: median (p90) µs

| SOP | stage (s→s+1) | lists | n | jobs s / s+1 | straggler | publish | discovery | dispatch | ramp | **gap** | **handoff** | Σ med / med handoff | ramp: acquire spread | publish: publisher end→pub |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 0→1 rmsnorm→input_proj | 1 | 1152 | 1 / 65 | 0.00 (0.00) | 5.38 (5.82) | 6.02 (59.66) | 1.73 (1.98) | 79.34 (196.15) | 13.26 | 107.01 | 86% | 79.73 | 5.38 |
| gdn | 1→2 input_proj→conv_silu | 1 | 1152 | 65 / 65 | 28.42 (164.86) | 5.95 (6.34) | 17.63 (143.30) | 1.82 (2.05) | 106.27 (246.36) | 25.54 | 249.34 | 64% | 106.62 | 5.95 |
| gdn | 2→3 conv_silu→scan_prep | 1 | 1152 | 65 / 65 | 58.75 (206.85) | 5.41 (5.82) | 5.22 (38.70) | 1.73 (1.92) | 100.90 (269.62) | 12.40 | 222.72 | 77% | 100.99 | 5.44 |
| gdn | 3→4 scan_prep→scan | 1 | 1152 | 65 / 96 | 55.42 (157.06) | 5.66 (6.27) | 11.74 (113.39) | 1.79 (2.05) | 131.92 (371.43) | 19.10 | 254.21 | 81% | 132.38 | 5.66 |
| gdn | 4→5 scan→gate_norm | 1 | 1152 | 96 / 48 | 35.71 (222.67) | 5.47 (6.02) | 7.57 (73.00) | 1.73 (1.98) | 35.02 (203.15) | 14.74 | 133.89 | 64% | 35.20 | 5.47 |
| gdn | 5→6 gate_norm→out_proj | 1 | 1152 | 48 / 107 | 8.96 (64.41) | 5.41 (5.89) | 7.82 (85.61) | 1.73 (1.95) | 132.67 (313.15) | 15.02 | 184.32 | 85% | 133.07 | 5.41 |
| mlp | 0→1 rmsnorm→gate_up | 1 | 1536 | 1 / 68 | 0.00 (0.00) | 5.38 (5.86) | 7.36 (54.75) | 1.73 (1.98) | 118.86 (246.34) | 14.67 | 156.42 | 85% | 118.91 | 5.38 |
| mlp | 1→2 gate_up→down | 1 | 1536 | 68 / 107 | 75.52 (213.76) | 5.92 (6.34) | 19.71 (132.21) | 1.82 (2.05) | 219.10 (368.64) | 27.57 | 363.90 | 89% | 219.33 | 5.92 |
| fa | 0→1 rmsnorm→qkv | 1 | 384 | 1 / 112 | 0.00 (0.00) | 5.34 (5.76) | 5.62 (62.94) | 1.73 (1.98) | 166.24 (289.29) | 12.62 | 194.69 | 92% | 166.29 | 5.34 |
| fa | 1→2 qkv→qk_norm_rope | 1 | 384 | 112 / 7 | 46.46 (206.52) | 5.95 (6.43) | 18.10 (129.94) | 1.86 (2.10) | 1.73 (32.96) | 26.06 | 110.72 | 67% | 2.05 | 5.98 |
| fa | 2→3 qk_norm_rope→attn | 4 | 1536 | 7 / 24 | 0.51 (10.75) | 12.56 (13.70) | 95.76 (271.86) | 1.54 (1.92) | 22.13 (109.79) | 109.71 | 164.74 | 80% | 22.22 | 12.58 |
| fa | 3→4 attn→out_proj | 1 | 384 | 24 / 107 | 7.68 (71.48) | 5.31 (5.88) | 5.65 (73.47) | 1.73 (1.98) | 174.72 (396.97) | 12.62 | 232.96 | 84% | 174.98 | 5.31 |

Per request (528 list handoffs/request; means of sums, ms): straggler 23.89, publish 3.40, discovery 21.96, dispatch 0.94, ramp 67.88; Σ = 118.07 = handoff 118.07; gap (publish+discovery+dispatch) 26.30.
Per handoff mean (µs): straggler 45.25, publish 6.44, discovery 41.59, dispatch 1.77, ramp 128.57, gap 49.80, handoff 223.61

##### Per SOP (median (p90) µs)

| SOP | n | issuer src→graph | graph→in_use | in_use→first acquire | in_use→first start | last END→last retire | CleanupTail | cleanup end→next src | next src→in_use | next in_use→first start | **boundary** (last END→next first START) | span | span − Σ stage mean body |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 1152 | 91.52 (96.86) | 29.86 (32.10) | 11.78 (86.70) | 13.50 (88.54) | 4.29 (4.86) | 19.04 (21.06) | 49.82 (186.08) | 93.66 (99.74) | 40.61 (133.02) | 243.42 (370.07) | 1425.41 (1692.63) | 991.28 |
| mlp | 1536 | 74.78 (79.84) | 18.85 (20.67) | 35.10 (127.36) | 36.91 (129.26) | 4.29 (4.83) | 19.17 (20.96) | 25.26 (110.51) | 118.72 (126.45) | 14.90 (91.25) | 193.31 (305.20) | 970.08 (1169.18) | 454.47 |
| fa | 384 | 83.26 (88.44) | 26.32 (28.50) | 15.20 (93.25) | 16.91 (95.12) | 4.32 (4.83) | 18.96 (21.02) | 31.81 (170.17) | 93.54 (99.64) | 29.20 (117.73) | 214.22 (348.57) | 1112.24 (1414.88) | 758.42 |
| final_norm | 24 | 67.68 (71.36) | 13.14 (14.47) | 6.46 (107.05) | 8.32 (108.96) | 4.37 (4.78) | 33.65 (36.32) | — | — | — | — | 20.82 (41.95) | 3.79 |

Per request: Σ SOP spans 148.51 ms, Σ boundaries 30.24 ms; Σ (span − Σ stage mean body) = 89.11 ms vs Σ list handoffs 118.07 ms (cross-check)

##### Worker-time accounting inside the device-busy window (ms·worker per request)

Busy window 45.41 ms/request × 120 workers = 5449.7 ms·worker/request.

| bucket | ms·worker / request | share |
|---|---:|---:|
| body (start → end) | 4607.9 | 84.6% |
| acquire → body start | 60.3 | 1.1% |
| body end → retire end | 115.7 | 2.1% |
| retire end → next sweep (record write; CleanupTail on the completing CTA) | 7.0 | 0.1% |
| idle (sweeping, no job taken) | 656.4 | 12.0% |
| **accounted** | 5447.3 | 100.0% |

Idle before a job found on the FIRST sweep (no empty/stale sweep): n 830092, median 10.66 µs, p90 23.97 µs.

Successful sweep (clock64, µs): | total | in probes of boards that gave no job | in the probe that gave the job (+loop) |
|---|---:|---:|---:|
| median | 9.89 | 1.66 | 4.65 |
| p90 | 23.29 | 12.05 | 11.63 |
| mean | 11.45 | 4.31 | 7.14 |
| share of jobs with a failed board probe in the successful sweep | 51.1% | | |

Successful sweep, probe that gave the job (clock64, µs):

| segment | median | p90 | mean |
|---|---:|---:|---:|
| loop top → first board pointer loaded (waits on the W_FETCHING_JOB release-store fence) | 0.62 | 0.68 | 0.63 |
| loop top → in_use == 1 seen (status release store, sb ptr, in_use acquire load) | 7.24 | 20.65 | 8.80 |
| → DynamicFrontierPop returned | 0.93 | 1.14 | 0.97 |
| → next_job.fetch_add returned | 0.75 | 0.88 | 0.76 |
| → DeriveDynamicJob done (acquire stamp) | 1.20 | 1.45 | 1.24 |

##### Worker idle vs available work

Idle worker time (sum over workers of prev-iteration-end → acquire) 804.57 ms·worker per request; of it, a list with unacquired jobs existed for 531.86 ms·worker (same SOP as the worker's next job 478.56, another SOP instance 365.19).

##### K>1: other requests' work during a handoff gap

11079 of 12672 intra-SOP handoff gaps (87.4%) had another SOP instance with unacquired jobs at some point inside the gap; median fraction of the gap covered 1.00, mean 0.76.


## Reproduction across runs (K=1 T=1; each run is its own reservation and mark set)

| run | marks commit | evidence | handoff mean µs | handoffs ms/req | sweep period µs | acq→start µs | end→retire µs | K=4 idle share |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `3c9366d` | `cap/`, `report.md` | 21.06 | 10.11 | 12.59 | 1.41 | 2.91 | 12.0% |
| 2 | `933aef4` | `cap2/`, `report2.md` | 21.18 | 10.17 | 12.63 | 1.44 | 2.98 | 12.0% |
| 3 | `7a3a48e` | `cap3/`, `report3.md` | 21.22 | 10.19 | 12.64 | 1.47 | 2.98 | 12.0% |
| 4 | `3058dfb` | `cap4/`, `report4.md` | 21.08 | 10.12 | 12.69 | 1.47 | 2.98 | 12.0% |

How the sweep finding was narrowed down, one probe per run with a verdict each time:

- Runs 1–2 showed a successful sweep of 10.6 µs. Hypothesis: a parked board with `in_use = 1` makes Pop walk an empty
  frontier. **Refuted in run 2:** at K=1, failed-board probes cost 0.00 µs.
- Run 3 put 8.2 µs before `in_use == 1` is seen.
- Run 4 split that into 0.62 µs up to the first board pointer, which waits on the status release-store fence, and
  7.6 µs in the rest of the `in_use` walk. Code: `sb_size = N_SCORE_BOARD = 16`, and the rotation moves to
  `sb_idx + 1` after each success; records: only board 0 is used at K=1. Together these explain the 7.6 µs as 15
  idle-board `in_use` acquire loads, ≈ 0.51 µs each. That per-board figure is ESTIMATED.
- Not measured: whether one such load costs ~0.5 µs because of the `ld.acquire.gpu` itself, or because `in_use`
  shares a cache line with the `volatile active_workers[120]` array that every job writes.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-10-01 | default-off `TAPID_WO_MARKS` marks (per-worker job ring, issuer ring, pyshim read API); both pyshims build (REG/STACK unchanged) | `0bc1b4e` | `/data/ljy/wo-handoff/build.out`, `build-{base,marks}.log` |
| 2026-10-01 | capture driver `wo_handoff_capture.py`; smoke K=1 T=1 on GPU 2 (71 682 jobs, 258 SOPs, bit-identical) | `87a2a13` | `smoke.log`, `smoke/`, `run_smoke.sh` |
| 2026-10-01 | retire-path split marks + report columns; run 1 (overhead ×3 + 3 captures) | `3c9366d`, `11bde82` | `main.log`, `ovh/`, `cap/`, `report.md`, `run_main.sh` |
| 2026-10-01 | successful-sweep failed-probe split + worker-time accounting; run 2 (parked-board hypothesis refuted) | `933aef4` | `main2.log`, `ovh2/`, `cap2/`, `report2.md`, `run_main2.sh` |
| 2026-10-01 | sweep-internal split (in_use / Pop / fetch_add / derive); run 3 | `7a3a48e` | `main3.log`, `ovh3/`, `cap3/`, `report3.md`, `run_main3.sh` |
| 2026-10-01 | fence vs in_use split (stamp after first board pointer); run 4 = FINAL; reusable `wo_handoff_run.sh` | `3058dfb`, `3c7f5c9` | `main4.log`, `ovh4/`, `cap4/`, `report4.md`, `run_main4.sh` |
| 2026-10-01 | results doc (Summary DONE, tables, overhead, plain-language answer); evidence README | this commit | `/data/ljy/wo-handoff/README.md` |
