# `scripts/benchmark/` — real-model A/B and profiling harness

These are the scripts that produced the #136 rework results and the #139 component
profile. They exist in the repo for one reason: **the numbers they produce are only
trustworthy if the protocol is reproduced exactly**, and the protocol is not obvious.

## The protocol, and why it is not optional

`gpu_node` is shared. During one session its load average ranged 7 → 116, and the effect
sizes being measured are single-digit percent. Under sequential single-arm runs the *same
two libraries swapped rank* across two reservations twenty minutes apart:

| arm | reservation A | reservation B |
|---|---:|---:|
| baseline | 5.7455 s | 6.5371 s (+13.8%) |
| candidate | 6.2661 s | 5.7149 s (−8.8%) |

Intra-invocation spread was ~1%, which makes such numbers look far more solid than they
are — it measures one process under one CPU-scheduling regime, not the variance that
decides the comparison. Hence:

1. **Interleave arms round-robin inside ONE reservation**, rotating the order each round,
   so a slow patch hits every arm equally. `runint.sh` does this.
2. **Hard-timeout every arm.** A wedged arm must be *recorded* (`rc=137`), not left to eat
   the whole reservation. One 48-minute wedge cost a full sweep before this was added.
3. **Keep the full per-arm log.** Grepping stdout for `warmup|measured` and discarding the
   rest hides the device's own `DAEMON ENQUEUE FAILURE` printf. Each arm writes `run.log`.
4. **Report the median AND the spread across rounds**, never a bare median.
5. **Never compare wall-clock across reservations.**

Also: **nvcc output is not reproducible.** The same commit with the same flags built from a
different worktree path yields a different `.so` sha256, so a library hash is not a
functional identity — build every arm the same way instead of trusting hashes.

## Current production baseline snapshot (2026-08-26)

This is bookkeeping for the post-#141/#142/#143 baseline, not an A/B result. It was run
on `gpu_node` from `vllm_qwen3-6-27B_dev` commit `b1de121` with the production
`libtapid_py.so`, `--profile-mode off`, one warmup, and all four token counts inside one
`gpu run` reservation. The model was `Qwen/Qwen3.6-27B` revision
`6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`; the device was an NVIDIA L20X with CUDA
13.0. The 4/32/64-token cases used three measured repeats and 1024 used two.

| tokens | n | median (s) | min (s) | max (s) | spread | `rel_rms` | correct |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 4 | 3 | 5.8143 | 5.7921 | 5.8222 | 0.52% | 0.003905663 | yes |
| 32 | 3 | 4.7337 | 4.7042 | 4.8155 | 2.35% | 0.003859058478 | yes |
| 64 | 3 | 5.9583 | 5.8986 | 6.0050 | 1.79% | 0.004228760812 | yes |
| 1024 | 2 | 15.3324 | 15.3006 | 15.3641 | 0.41% | 0.019233004853 | yes |

The raw reports and logs are retained on `gpu_node` under
`/data/ljy/baseline-benchmarks/2026-08-26-b1de121-production/`. Every token-count process
returned zero, produced exactly the expected number of fresh reports, joined the
ActionMonitor/MoveIn/MoveOut threads, entered the host destructor, and freed the data
substrate. A post-run exact-argv scan found no profiler process; the reservation was
released, GPU 1 had no compute process, and `ljy` had no running GPU reservation.

Do not compare this table directly with a run from another reservation. The shared-node
noise described above still applies, and the non-monotonic 4/32-token values are a useful
reminder that this snapshot is a regression/bookkeeping reference, not causal performance
evidence.

## Scripts

| script | what |
|---|---|
| `buildlib.sh <tag> <commit>` | Build one production `libtapid_py.so` per arm from a detached worktree, with identical flags, and stash it as `$BENCH_ROOT/libs/<tag>.so`. Build unreserved. |
| `runint.sh <group> <prompt-idx> <rounds> <tag>=<lib> …` | The interleaved A/B. Rotates arm order per round, hard-bounds each arm (`ARMTMO`, default 420 s), writes per-arm `run.log`, prints medians with spread. |
| `profall.sh <tag> [repeats]` | Aggregate core profile at 4/32/64/1024 tokens in one reservation. Needs a profile-build library (`make tapid-profile-pyshim`). |
| `coordrep.sh <rounds> <tag>:<worktree> …` | Alternate the `coord` gate between two built trees inside one reservation — the control that proves whether a gate failure is yours or pre-existing. Both `movement` T3.2d/e and `coord` `granter-urgency-serving` were shown pre-existing this way. |
| `decode_load_matrix.py` | Whole-flow decode worker-load matrix — see the section below. |
| `nsys_busy.py` | Reduction of an nsys sqlite export for the framework baselines: union busy%, kernel-time totals, per-op table (numbers only, no images) — see the HF baseline section below. |
| `hf_baseline_bench.py` | Official-implementation baseline: the real Qwen3.6-27B via HuggingFace `transformers`, same decode-matrix protocol, one cell per process for nsys wrapping, two concurrency methods (`--parallel batch\|per-request`). |
| `hf_sweep_summary.py` | Merges the per-cell wall-time JSONs and nsys JSONs of both methods into one markdown table. |
| `../models/model_assembly/qwen3_6_27b_dense/decode_smoke.py` | The decode harness the matrix reuses (`arm_session`/`run_sequences`/`worker_load_report`); also runs standalone for one prompt's per-token timings + Gantt. Lives with the model assembly, not here. |

## Worker-load matrix (decode)

This produced the worker-load numbers reported for the decode study (per-worker busy%,
whole-flow Gantt). It sweeps (input tokens × concurrency) cells against ONE armed
persistent kernel — bind happens once, every cell only resets the trace ring, submits,
drains, and reads its own worker intervals.

Build first: the load instrumentation is test-only (`-DTAPID_TEST_PIPELINE_TRACE`) and
rides the pyshim flag set. `PYSHIM_SLABS=32` deepens the work pool for the 8-parallel
leg (16 starves 8 concurrent frontiers):

```bash
make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100 PYSHIM_SLABS=32

# full sweep, resumable: a cell whose JSON exists is skipped, so an interrupted
# sweep picks up where it stopped
CUDA_VISIBLE_DEVICES=7 python3 scripts/benchmark/decode_load_matrix.py \
    --checkpoint /data/models/Qwen3.6-27B

# single cell or a custom sweep (default: in=4,16,64,1024 x c=1,2,4,8, 5 out tokens)
CUDA_VISIBLE_DEVICES=7 python3 scripts/benchmark/decode_load_matrix.py \
    --checkpoint /data/models/Qwen3.6-27B --input-tokens 1024 --concurrency 8
```

Outputs land in `bench_results/worker_load_matrix/in{T}_c{C}/` (override with
`--out`): `<stem>.json` (stats + intervals), `<stem>.png` (Gantt), and
`summary.md`/`summary.csv` at the root collecting span, overall/mean/max worker
busy%, TTFT and per-sequence decode rate per cell.

Reading the numbers:

* **busy%** = per-worker summed interval time / observed span. Job bars span
  acquire → retire (not dispatch → body), so gaps between bars are true idle;
  `CleanupTail` (the batch-owned 68 MiB BufferCleaner) gets its own grey bars.
* **Truncation caveat.** The trace ring is test-only and finite (`N_TRACE`,
  currently 1<<26 records = 4 GiB per device). A cell that emits more records
  than the ring holds wraps and silently drops the oldest events — a Gantt that
  starts mid-prefill, or spans that SHRINK as concurrency grows, means the
  capture was truncated; the python read cap (`TRACE_READ_CAP` in
  `python/tapid/bench/session.py`) must stay ≥ `N_TRACE`
  (`include/core/shared/buffer_types.cuh`).
* **Big cells.** Above 2M intervals the JSON keeps stats only (the raw array
  would be a multi-hundred-MB file) and the Gantt renders grid-merged — per
  worker × time-bin, ops laid out at full lane height with colored width =
  that bin's true busy time (blank stays real idle; colored area reconciles
  against the busy% table). Stats always come from the full interval list.

## HF baseline (nsys)

The framework-side reference: the real Qwen3.6-27B through HuggingFace
`transformers` (needs a release with Qwen3-Next-class GDN support), bf16,
under the same decode-matrix protocol as the TAPID table — one prefill
phase, then 4 decode iterations (K=1 per step). ONE CELL PER PROCESS so
nsys wraps it.

**Two concurrency methods** (`--parallel`), the TAPID-comparable one
second:

* `batch` (default) — C independent equal-length sequences through the
  batch dimension: one (C, T) prefill forward, decode advances the whole
  batch. Per-sequence caches, attention never crosses sequences, no mask
  packing.
* `per-request` — the daemon's frontier protocol: each prompt is its own
  request with its own forwards and caches, NO batch axis. C independent
  (1, T) prefills are issued back-to-back without host syncs so their
  kernels interleave on the device; every decode iteration advances each
  request one token with one sync at the iteration boundary.

Output is the mean timing block only (`prefill_ms` / `decode_ms` /
`total_ms`, means over the 3 timed reps — no per-rep dumps), and the
reducer produces **numbers only, no images**: the Gantt was dropped.
(The bare-run wall times are kept as an optional fallback in the
summary; the sweep itself is nsys-only.)

The framework side has no device-side worker instrumentation, so ALL
reported numbers come from `nsys_busy.py --phase-stats` over an
`nsys export --type sqlite` — nine per cell per method, every one a
MEAN over the 3 timed reps, one self-consistent run:

* **prefill_ms / decode_ms** — the busy% DENOMINATORS (mean kernel-span
  per phase: first kernel start → last kernel end inside each
  `hf_prefill` / `hf_decode` range);
* **total_ms** — prefill_ms + decode_ms (the phases are sequential, so
  they add exactly; inter-rep gaps are NOT included);
* **kernel_ms / pre_k_ms / dec_k_ms** — summed kernel durations, means
  over reps (overlapping kernels double-count; kernel_ms = pre_k_ms +
  dec_k_ms by construction);
* **busy% / pre_busy% / dec_busy%** — union busy: merged kernel
  intervals / span. Gap to 100% = launch-bound idle; gap between
  kernel_ms/span and busy% = kernel overlap (concurrency);
* per-op table — the non-phase-stats `--nvtx hf_cell --nvtx-all` mode
  still prints it to stdout for diagnosis only.

NVTX ranges `hf_cell` (whole timed region), `hf_prefill` / `hf_decode`
bracket the phases identically under both methods. `--warmup 0` is the
reducer default: under `--capture-range=cudaProfilerApi` the warmup
pass's ranges are pushed before `profiler.start()` and never reach the
report, so the 3 timed reps are all there is.

nsys overhead control: the bench script brackets the timed reps with
`cudaProfilerStart/Stop`, so `--capture-range=cudaProfilerApi` records
ONLY the timed region (the 13 s weight-load phase's H2D records never
enter the report); `--sample=none --cpuctxsw=none` drops nsys's
periodic CPU sampling, which is pure loss on a launch-bound workload.

```bash
# full sweep, both methods, resumable: a cell with a .nsys.json is skipped
OUT=bench_results/hf_matrix; mkdir -p $OUT
for T in 4 16 64 1024; do for C in 1 2 4 8; do for PAR in batch per-request; do
  TAG=in${T}_c${C}_${PAR}
  [ -f $OUT/${TAG}.nsys.json ] && continue
  nsys profile -o $TAG --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --force-overwrite=true \
      python3 scripts/benchmark/hf_baseline_bench.py \
      --model /data/models/Qwen3.6-27B --tokens $T --concurrency $C \
      --parallel $PAR --out $OUT
  nsys export --type sqlite --force-overwrite=true ${TAG}.nsys-rep
  python3 scripts/benchmark/nsys_busy.py ${TAG}.sqlite --phase-stats \
      --out-prefix $OUT/${TAG}.nsys || echo "REDUCER FAILED: $TAG"
  rm -f ${TAG}.sqlite ${TAG}.nsys-rep
done; done; done
# one table, both methods side by side
python3 scripts/benchmark/hf_sweep_summary.py $OUT --out $OUT/summary.md
```

`--start-ns/--end-ns` clips to absolute nanoseconds instead of an NVTX
range; the reducer accepts every nsys sqlite layout (kernel table under
either CUPTI name, demangled or short kernel names).

## TAPID one-cell 10k phase bench

The TAPID side of the same comparison: one in10240/c4 cell through the
daemon, worker-interval trace split into prefill and decode. The split
anchor is device-side, not host timing — a single whole-run trace
snapshot is taken after the drain, and the boundary is the max over
slots of each slot's first `Terminal` event clock (the moment the last
prefill retired). Never reset the trace ring at the barrier: decode's
back edge is device-autonomous and the slow host drain can miss the
whole decode window (decode=0 intervals).

Build first — the cell only fits with the capacity knobs (all
default-preserving; without them the a100 profile stays at 2560 rows /
8 token buffers / 12 slabs):

```bash
make clean && make -j32 tapid-pyshim ARCH=sm_80 PROFILE=a100 \
    MAX_TOKENS=10240 TOKEN_BUFFERS=4 PYSHIM_SLABS=16 SKIP_SWAP_POOL=1
```

* `MAX_TOKENS=10240` — raises `N_ROWS_BUFFER`; below it `tapid_submit`
  rejects the [10240,1] shape (`invalid runtime tensor shape`);
* `TOKEN_BUFFERS=4` — terminal depth = concurrency;
* `PYSHIM_SLABS=16` — 4 work slabs per in-flight prefill × 4 slots; 12
  starves the 4th prefill (`budget starve: want=4 free=0` serializes
  it, invalidating the measurement);
* `SKIP_SWAP_POOL=1` — skips the 2 GiB MoE expert-swap pool (all reads
  are behind the SE_ACTIVE guard; dense model never uses it). With
  `--max-len 10496` the KV pool shrinks to 2.9 GiB; ~1.4 GiB stays free
  after arm.

Run (the bench wraps `decode_smoke.py`, one process, one cell — the
defaults already are the measured cell):

```bash
python3 scripts/benchmark/tapid_phase_bench.py \
    --checkpoint /data/models/Qwen3.6-27B \
    --input-tokens 10240 --concurrency 4 --workers 100
```

Output is the 9-number RESULT line — denominators
`spans_ms total/prefill/decode`, numerators `worker_ms/<workers>`
(summed worker time divided by the worker count), and the three `busy%`
values normalized by BOTH span and workers (`worker_ms / (span_ms ×
workers) × 100`; the raw numerator sums 100 parallel persistent
workers, so the un-normalized ratio reads ~100×) — plus ttft and
per-sequence decode throughput into `<tag>_summary.json`;
`<tag>_prefill.json` / `<tag>_decode.json` carry the full interval
dumps (start/end µs, per-phase baselined). The trace ring stays at
1<<26 records (4 GiB) — in10240_c4 produces ~15.0M intervals and the
GEMM tiling at 10240 rows doubles the column jobs vs smaller cells, so
1<<25 would wrap; `--trace-records` must match a custom `TRACE_RING`
build.

## Machine-specific paths

Every script takes its roots from the environment, defaulting to `gpu_node`:

| variable | default |
|---|---|
| `TAPID_BENCH_ROOT` | `/data/ljy/issue136-rework-bench` |
| `TAPID_WORKTREE_ROOT` | `/data/ljy/worktrees` |
| `TAPID_REPO` | `/data/ljy/software/gpu_daemon` |
| `TAPID_CHECKPOINT` | `/data/models/Qwen3.6-27B` |
| `TAPID_ARTIFACTS` | `/data/ljy/issue136-waitlist-scan-bench` |

`TAPID_ARTIFACTS` must hold `prompts.json`, `prompts-1024.json`, `reference/` and
`reference-1024/`. Those are captured artifacts, not tracked here — see
[`tests/golden/real/README.md`](../../tests/golden/real/README.md) for how to regenerate them and for
the `--prompts` path gotcha.

All CUDA work goes through `gpu run`, which owns the reservation, `CUDA_VISIBLE_DEVICES`,
the timeout and the release. Never launch these directly on a shared node.

## Example

```bash
# one library per arm, unreserved
scripts/benchmark/buildlib.sh base134 15cb9b7
scripts/benchmark/buildlib.sh cand    HEAD

# interleaved 32-token A/B, 3 rounds, 420 s per arm
L=$TAPID_BENCH_ROOT/libs
ARMTMO=420 scripts/benchmark/runint.sh headline 1 3 base134=$L/base134.so cand=$L/cand.so

# 1024 uses the larger prompt/reference set and a longer bound
PROMPTS=$TAPID_ARTIFACTS/prompts-1024.json REFDIR=$TAPID_ARTIFACTS/reference-1024 \
  ARMTMO=900 scripts/benchmark/runint.sh tok1024 0 2 base134=$L/base134.so cand=$L/cand.so
```
