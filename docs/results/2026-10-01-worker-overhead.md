# Worker overhead: job grab, stage handoff, retirement (Qwen3.6-27B, TAPID, one L20X)

Branch `claude/worker-overhead` (from `claude/worker-size` `ef23a21`, base dev `24f1ffc`). Owner direction
(2026-10-01): the way forward is cutting the worker-side overhead around the computation (job grab, handoff,
retirement) — SOP merging lowered latency per request but not throughput with several requests in flight.
First deliverables: (1) answer "how are input / weight reads not contiguous, why not TMA", (2) survey how
similar persistent-megakernel runtimes dispatch work, before any design. Nothing here is proposed for merge.

## Summary

- **Q1 (contiguity) — answered with a measurement.** Inputs are contiguous (and tiny at T ≤ 16). Weights are
  one contiguous row-major [K × N] matrix, but a job reads only a column tile: K runs of 2·C bytes that sit
  N·2 bytes apart (down T=1 tile: 17 408 runs of 96 B, 10 KB apart). That is exactly what a TMA 2-D tensor map
  fetches, and it is fast: on the existing layout, one issuing thread per CTA copies the down T=1 slab in
  **41 µs at 106 CTAs = 4.15 TB/s**, the same as a re-tiled contiguous slab (39 µs, 4.36 TB/s) — against
  155 µs for today's staged body and 98 µs for 256 threads of plain 16-B loads. **Contiguity is not the
  blocker; the bodies' copy mechanism is.** The small-batch doc's "2-D TMA is row-bound on this layout" was a
  misattribution: that probe's time was set by its slow consumer loop.
- **Prior art** (below): MPK, Hazy's megakernels, Event Tensor and Fleet all end up with (a) per-worker queues
  or precomputed per-SM lists instead of every worker scanning one shared structure, (b) plain integer event
  counters that a consumer waits on, (c) tasks pushed to a worker ahead of time and started when their counter
  fires, (d) the next task's weight loads started before the current task ends.
- **Measured worker overhead today** (existing profile JSONs, no new run): ≈ 2.2 µs from dequeue to body start
  and ≈ 4.9 µs retirement per job, for 35 841 jobs per T=1 request; on top, each stage handoff costs 20–25 µs
  and each SOP boundary ≈ 190 µs. Many GDN jobs are shorter than their overhead.
- **Next:** measure one stage handoff end-to-end (W1 below) before choosing a design.

## Q1 — why the weight reads are "not contiguous", and whether TMA applies

### What a job reads (code)

- Input `X` (`ctx.in_[0]`): a DataBlock slab, row-major `[rows, K]` F32 with `in_stride` — each row is one
  contiguous run of K·4 bytes; at T ≤ 16 the whole input is ≤ 1.1 MB and every job of a stage reads all of it
  (it stays in L2).
- Weight `W` (`ctx.wt_[0]`, DenseWeight): the checkpoint matrix stored row-major `[K, N]` BF16,
  `weight_stride = N` (`models/workerop/qwen3_6_27b_dense/down_accum_workerop.cu` header comment:
  "Wd is K-major ([K, N], stride N)"). A job owns output columns `[c0, c0 + C)` and needs `W[k][c0 … c0+C)` for
  every k: **K separate runs of 2·C bytes, each N·2 bytes after the previous one.**

| stage tile (T=1) | K | N | C | run length | run spacing | runs per job | slab per job |
|---|---:|---:|---:|---:|---:|---:|---:|
| down_accum (staged) | 17 408 | 5 120 | 48 | 96 B | 10 KB | 17 408 | 1.67 MB |
| gate_up (thin) | 5 120 | 17 408 | 256 | 512 B | 34 KB | 5 120 × 2 weights | 2 × 2.62 MB |

So the matrix is contiguous, the job's slice of it is not. The thin body turns that into one 2-byte (BF16)
load per thread per k (a column per thread, U loads in flight); the staged body into 16-B `cp.async` chunks
from 6 producer warps.

### Measurement — `scripts/benchmark/contig_probe.cu` (copy side only, no compute)

One CTA per column tile streams exactly its job slab; arms: 256 threads of 16-B `__ldcs` loads with U = 4 or
16 in flight, from the real row-major layout ("strided") or from a layout where each job's slab is contiguous
("pretiled"); one thread issuing `cp.async.bulk.tensor.2d` boxes `[kb × C]` on the real layout (4-slot 48 KB
ring); one thread issuing 1-D `cp.async.bulk` chunks of a pretiled slab. GPU 2, 2026-10-01 01:16, loadavg 25–28,
`/data/ljy/wo/contig.log`, median of 5.

| geometry, CTAs | ldg strided U4 | ldg strided U16 | ldg pretiled U16 | **TMA 2-D, real layout** | bulk pretiled 12 KB | today's body (job µs) |
|---|---:|---:|---:|---:|---:|---:|
| down 1×48, 106 CTAs (µs / TB/s) | 98.3 / 1.78 | 64.0 / 2.75 | 39.5 / 4.23 | **41.4 / 4.15** | 39.1 / 4.36 | staged 155 |
| gate 1×256, 68 CTAs | 139.1 / 1.26 | 94.3 / 1.88 | 41.9 / 4.05 | **52.4 / 3.26** | 46.8 / 3.64 | thin 184–192 (2 weights: ×2 bytes) |
| down 1×256, 20 CTAs | 471.7 / 0.38 | 318.6 / 0.56 | 101.0 / 1.71 | 164.8 / 1.07 | 119.4 / 1.47 | thin 352 |
| gate 1×48, 120 CTAs | 29.6 / 1.96 | 19.7 / 2.94 | 13.6 / 4.04 | **13.8 / 4.09** | 13.2 / 4.19 | staged 102–111 (2 weights) |

- Contiguity matters for per-thread loads (strided U16 is 1.4–3× slower than pretiled U16), because each
  16-B load of a 96-B run is its own request.
- TMA 2-D on the **existing** layout is within 5–25% of a fully contiguous layout whenever the box has enough
  rows (kb = 128 for 48-column tiles; the 256-column box only fits 17–20 rows in a 12 KB slot, which is why
  down 1×256 lags). One thread does all the issuing; the other 255 threads are free.
- Therefore re-laying out the weights is not needed to reach HBM speed; a TMA-fed body is. For bit-identity
  the consumer still walks each column in k order (41 µs floor for K = 17 408, ws-move M6), so a TMA-fed
  staged down job is bounded near ≈ 41–50 µs vs 155 µs today. **This is a body lever, separate from the
  worker-overhead line;** recorded, not pursued here.
- Correction to `docs/results/2026-09-29-small-batch-single-card.md` "Probes v4–v7": the "2-D TMA tensor-map box,
  best 138 µs, row-bound (≈ 7 ns per box row)" arm (`stream_probe.cu` `Tma2dKernel`) also ran a generic consumer
  loop (≈ 20 cycles/k) and a second bulk copy of X per box; its time was consumer-bound, not TMA-bound.

## Prior art — how persistent megakernels hand work to SMs

| system | who decides what an SM runs next | readiness / dependency | hand-off cost measures |
|---|---|---|---|
| **Hazy "No Bubbles"** (Llama-1B, H100/B200) | static: each SM's instruction list precomputed in Python, reused across forward passes | integer counters in global memory; an instruction increments on finish, the next waits for a target value | 2 load + 2 store latencies per instruction transition; weights of the next instruction prefetched into freed shared-memory pages while the current one finishes; 80 µs setup + 40 µs sync of a 600 µs pass |
| **Hazy TP megakernel** (throughput) | dynamic: one global instruction counter, `atomicAdd` to take the next instruction | per-128-row / per-head counters | fine for ≥ 100 µs instructions; at small batch the queue overhead outweighs its benefit |
| **MPK / Mirage Persistent Kernel** | workers = one SM each with its own task queue (circular buffer, `atomicAdd` enqueue/dequeue); scheduler warps on 4 SMs track events and push ready tasks | events = counters with a required trigger count; task–event alternation; event fusion; tasks triggered by one event get contiguous indices (fan-out = [first, last]) | JIT (push when ready: two syncs) vs **AOT** (pre-enqueued to a worker, the worker waits on the event: one sync); workers prefer ready JIT tasks, else check the first AOT task's event; paged shared memory for cross-task prefetch (1.2–1.3× task time) |
| **Event Tensor (ETC, MLSys 2026)** | static per-SM queues (sampled shapes) or dynamic central queue | events lowered to integer tensors: notify = atomic decrement, wait = spin to zero | static scheduling = "minimal synchronization overhead" |
| **Fleet** (multi-die) | per-die scheduler workgroup, per-worker queues | two-level counters: workers count in a per-die counter; only the last one fences and updates the global event | 8 fences instead of 248 per GEMM |
| Blackwell CLC | hardware: cancel an unlaunched cluster and take its coordinates | — | not available on L20X (Hopper) |

What TAPID does today (read in code): every idle worker's thread 0 sweeps all request ScoreBoards, and per board
scans the dynamic graph's ready bitmap (`DynamicFrontierPop`, acquire loads of summary + ready words) and takes
a job with `fetch_add` on the list's `next_job` (`include/core/device_side/daemon/graph_orchestration.cuh`
140–153). It then copies the stage's prototype `Job` from HBM with one thread, stores a status word, sets
`active_workers[w]` and issues `__threadfence()` before the body (`src/core/device_side/worker/workers.cu`
255–327: acquire 261, prototype copy 277, `active_workers` + fence 326–327). On retire: `n_jobs_finished.fetch_add`, `jobs_finished.fetch_add` on the list, and — for the last job
of a list — clear the ready bit, `deps.fetch_sub` on every successor list and publish its ready bit;
`jobs_finished_total.fetch_add`; another `__threadfence()`, `active_workers[w] = 0`, heartbeat `fetch_add`
(workers.cu 364–378, graph_orchestration.cuh 155–196). The next stage's jobs become visible only when some idle
worker's sweep re-reads the bit. All 120 workers poll the same words.

## Existing measurements of the overhead (profile build, `/data/ljy/ws-sopmerge/s5/prof-OFF-T{1,4}.json`)

Per job (core profile, per op, T=1): dequeue → body start ≈ 1.9–2.3 µs, retirement ≈ 4.5–5.4 µs (8.4 µs for
the SOP-first rmsnorm). 35 841 jobs per T=1 request (38 276 at T=4). Short-body ops where the fixed cost is
comparable to the body: gdn_scan 4 608 jobs × 10 µs, gdn_conv_silu 3 120 × 5 µs, gdn_scan_prep 3 120 × 16 µs,
gdn_gate_norm 2 304 × 8 µs, full_attn_prefill 384 × 11 µs. Stage handoff inside an SOP ≈ 20–25 µs, SOP boundary
≈ 190 µs (small-batch doc, sb-issuer-marks). Caveat: the profile build adds its own atomics to retirement
(`CorePublishDependencyReady`), so production per-job cost is lower by an unknown amount — W1 measures it.

## Plan (one variable per step, prediction before each run)

- **W1 — decompose one stage handoff.** Default-off marks (new macro, not the pyshim's always-on trace flag):
  last body end of stage s → retire of that job → successor-list publish → first `next_job` taken on the
  successor → first body start → last worker's first body start of stage s+1. Also the per-job dequeue / retire
  split in the production build. Question: of the 20–25 µs, how much is discovery (polling latency) vs per-job
  fixed work vs ramp (workers arriving one by one).
- **W2 — remove per-job fixed work that is not needed, one item at a time**, each A/B'd (bit-identical outputs):
  the two `__threadfence()` per job, status / heartbeat / `active_workers` stores, the single-thread prototype
  copy, the duplicate completion counters (`n_jobs_finished` vs `jobs_finished_total`).
- **W3 — structural options from the prior art, chosen by W1's numbers:** (a) MPK-style AOT: the issuer (or the
  retiring worker) writes the next stage's job indices into per-worker slots and each worker waits on one
  counter, so discovery is one load; (b) Hazy-style static per-worker lists per SOP; (c) Fleet-style two-level
  counters to cut contention on list/total counters; (d) prefetching the next job's weights before the current
  one retires.

## W1 outcome (wo-handoff, DONE 2026-10-01; coordinator re-read `ovh4/*.json` on gpu_node: base T=1 66.83/66.78/66.96 ms, marks 67.63/67.30/66.97 ms, all bit-identical)

Branch `claude/wo-handoff` (marks `3058dfb`, doc `80f54bf`), doc `docs/results/2026-10-01-wo-handoff.md`, evidence
`/data/ljy/wo-handoff/` (final run 4: `cap4/`, `ovh4/`, `report4.md`). Production build + default-off `TAPID_WO_MARKS`
(+0.7% at T=1).

- K=1 T=1: device busy 66.1 ms/request = SOP spans 47.7 ms (of which intra-SOP list handoffs 10.1 ms) + SOP
  boundaries 18.3 ms. Worker time: 37.3% body, 2.1% per-job fixed cost, 60.5% idle.
- One intra-SOP handoff (480/request) = 21.1 µs mean: straggler 3.3 + publish 5.5 (the last job's retire chain:
  MarkJobFinished 0.77, list fetch_add 0.54, ClearList 1.38, successor deps.fetch_sub + publish 2.66) + discovery 3.3
  + dispatch 1.6 + ramp 7.4. T=4: 22.6 µs, 11.9 ms/request.
- Discovery and ramp are set by the idle loop's sweep period: an empty sweep ≈ 12.5 µs, a successful one ≈ 10.7 µs, of
  which ≈ 7.6 µs is checking `in_use` on the 15 boards that are not in use (16 ScoreBoards; at K=1 only board 0 is
  live; after a success the rotation starts the next sweep at board 1) ≈ 0.5 µs per board (ESTIMATED split); Pop
  0.8, fetch_add 0.7, derive 1.1 µs. Why one `in_use` load costs ≈ 0.5 µs is not measured.
- Per-job fixed cost in the production build: acquire→body 1.47 µs, body end→retire 2.98 µs (the profile build's
  2.2 / 4.9 µs were inflated by its own atomics).
- SOP boundary: mlp→next 155 µs (issuer serial 106), gdn→mlp 129 µs (issuer serial 82); CleanupTail ≈ 18 µs.
- K=4 T=4: worker time 84.6% body, 3.2% fixed, 12.0% idle; two thirds of the idle time passed while some list
  still had unacquired jobs (365 of 532 ms·worker of it was another request's work); 87% of handoff gaps had another
  request's work available; the idle is mostly the ≈ 10.7 µs sweep before each job.

## Jobs

| job | step | branch | results doc | evidence | prompt | end marker |
|---|---|---|---|---|---|---|
| `wo-handoff` (local Claude subagent; hp-laptop offline) | W1 handoff / grab / retire decomposition, production build + default-off `TAPID_WO_MARKS` | `claude/wo-handoff` | `docs/results/2026-10-01-wo-handoff.md` | `/data/ljy/wo-handoff/` | `docs/superpowers/prompts/2026-10-01-hplaptop-wo-handoff.txt` | `WO_HANDOFF_END` |

## Live-ScoreBoard bitmask (2026-10-02, branch `claude/wo-livemask`, doc `docs/results/2026-10-02-wo-livemask.md`)

Default-off `TAPID_SB_LIVE_MASK`: one mask load per sweep, dead boards skipped before their pointer is loaded. K=1 T=1:
successful sweep 10.7 → 6.1 µs, handoff 21.2 → 18.6 µs, list handoffs 10.2 → 8.9 ms/request; production T=1 −1.0 … −1.3%
in three reservations, T=64 −1.5%, K=4 +0.5%, all bit-identical. The remaining mask load costs ≈ 3 µs (not false sharing:
an own 128-B line measured the same); cause not measured.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-10-01 | branch from `claude/worker-size` `ef23a21`; contig_probe (copy side of one job slab: strided/pretiled × LDG/TMA 2-D/1-D bulk) | `ef23a21` | `/data/ljy/wo/contig.log`, `run_contig.sh` |
| 2026-10-01 | Q1 answered (TMA 2-D on the existing layout ≈ contiguous speed); prior-art survey; existing per-job overhead numbers; W1–W3 plan | this commit | profile JSONs `/data/ljy/ws-sopmerge/s5/prof-OFF-T{1,4}.json` |
| 2026-10-01 | W1 prompt for hp-laptop `wo-handoff` committed (dispatch pending: laptop unreachable at write time) | this commit | prompt file |
| 2026-10-01 | hp-laptop offline → `wo-handoff` dispatched to a local subagent instead (same prompt, local worktree `.worktrees/wo-handoff`) | this commit | branch `claude/wo-handoff` |
| 2026-10-01 | W1 wo-handoff DONE: handoff 21 µs = straggler 3.3 + publish 5.5 + discovery 3.3 + dispatch 1.6 + ramp 7.4; sweep ≈ 10.7 µs, ≈ 7.6 µs of it probing 15 unused ScoreBoards | this commit | `/data/ljy/wo-handoff/report4.md` |
| 2026-10-02 | live-ScoreBoard bitmask tried (v1–v3): sweep 10.7 → 6.1 µs, T=1 −1.0…−1.3% | `claude/wo-livemask` `0fd1d0f` | `/data/ljy/wo-livemask/` |
