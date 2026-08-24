# K-loop staging + promoter doorbell — results

**Date:** 2026-08-24
**Branch:** `perf/issue139-kloop-staging`, baseline `83830ab`
**Node:** gpu_node, 1× L20X `sm_89`, CUDA 13.0, everything through `gpu run`
**Plan:** [`2026-08-23-kloop-staging-and-doorbell.md`](../plans/2026-08-23-kloop-staging-and-doorbell.md)
**Supersedes:** items 1 and 3 of the ranked plan in `2026-08-23-post-rework-component-profile.md`

**Landed:** the K-loop staging change (steps 1–2) and one test-coverage fix.
**Rejected and reverted:** the `sA` row padding (step 4) and all three promoter-wake
arms (step 6). Every rejection is a measurement, not an opinion.

---

## 0. What made this measurable at all

The 64-token wall-clock spread on this shared node is **8–26%** across three rounds, so a
5% effect is invisible to `runint.sh`. Two tools closed that gap:

1. **PTX opcode counting, zero GPU time.** `nvcc -Iinclude -std=c++17 -O2 -arch=sm_89
   -rdc=true -ptx src/kernels/gemm.cu`, then count opcodes inside one function. This
   confirmed the diagnosis before a single reservation was taken. (`nvdisasm` is *not*
   installed on gpu_node and no pip package supplies it, so `cuobjdump -sass` is
   unavailable — PTX is the tool here.)
2. **`scripts/bench/profint.sh` + `profint_report.py`** (new, tracked): `runint.sh`'s
   rotate-arms-in-one-reservation discipline applied to `--profile-mode aggregate`, with
   every per-op delta **divided by that run's wall ratio**. `body_ns` is wall time inside
   the body on a shared machine, so all ops scale together; reading a raw per-op delta as
   a win is exactly the error that made issue #139 item 1 look like −14% when it was 0%.
   Untouched ops stay in the table as a built-in control group.

## 1. The defect

Every GEMM-shaped WorkerOP staged its K-tile like this:

```c
for (i = t.linear_id; i < total; i += t.stride)
    sB[...] = W[...];        // the shared store consumes the load issued on this line
```

An `LDG` is asynchronous at **issue** and only stalls the warp at the first **use** of its
destination register. Consuming it immediately costs a full HBM latency *inside every
iteration* — one load in flight per thread. And `t.stride` is `blockDim`-derived, so the
trip count is runtime-unknown: ptxas can neither unroll the loop nor pipeline across
iterations.

PTX, `GemmMicroTile`:

| | base | s1u4 | s1u8 |
|---|---:|---:|---:|
| `ld.f32` | **2** | 10 | 18 |
| `st.shared.f32` | **2** | 10 | 18 |
| `fma.rn.f32` | 1024 | 1024 | 1024 |

Two global loads in the entire function, against 1024 fully unrolled FMAs. Little's law on
this node (~864 GB/s × ~700 ns ≈ 605 KB in flight, over 96 SMs × 1 persistent CTA × 256
threads) wants **~6 four-byte loads per thread**. There was one.

## 2. The change

`StageTile` (`include/auxiliary.cuh`) splits each staging loop into a load phase and a
store phase `U` deep, with a residual loop so it stays stride-agnostic for any `blockDim`.
No arch-specific intrinsic — sm_80 and sm_89 compile identically. `TAPID_STAGE_UNROLL`
selects `U`, so an A/B arm is one `-D` rather than a source fork. GateUp batches a
`float2`, because one index feeds both `sBg` and `sBu`.

Applied to `GemmMicroTile`, `GateUpSwiGLUMicroTileStridedT`, `DownMicroTileStridedT`,
`qkv_proj`, `gdn_input_proj`, `fa_out_proj_accum`, `gdn_out_proj_accum`, `down_accum`,
`dense_gemm`.

PTX confirms the emitted shape is the intended one:
`ld ld ld ld → st st st st → ld st (residual)`, twice per micro-tile.

## 3. Result — accepted

64 tokens, `profint.sh`, 3 rounds interleaved. "vs wall" below 1.00 means the op genuinely
got cheaper; ~1.00 means it merely rode a faster run.

| op | base ms/job | s2u4 ms/job | vs wall | base CTA-s | edited |
|---|---:|---:|---:|---:|---|
| `gate_up_swiglu` | 4.3283 | **2.6015** | **0.628** | 37.67 | yes |
| `qwen27b_down_accum` | 10.9137 | 9.8107 | 0.940 | 27.94 | yes |
| `qwen27b_out_proj_accum` | 3.8659 | 3.5037 | 0.948 | 7.42 | yes |
| `qwen27b_fa_out_proj_accum` | 3.8688 | 3.4373 | 0.929 | 2.48 | yes |
| `qwen27b_full_attn_prefill` | 8.8231 | 8.8684 | 1.051 | 6.78 | **control** |
| `qwen27b_gdn_scan` | 1.1647 | 1.1788 | 1.058 | 5.37 | **control** |
| `qwen27b_qk_norm_rope` | 6.0229 | 6.3860 | 1.109 | 0.10 | **control** |

**Total worker body time 117.4 → 97.3 CTA-s, −17.2%.** Every untouched control sits at or
above 1.0 — the pattern the refuted row clamp never produced. Replicated across four
reservations (`gate_up` 0.601 / 0.620 / 0.618 / 0.605).

`U = 4` beats `U = 8`: U=8 is marginally better on `gate_up` (2.534 vs 2.602) but regresses
`qkv_proj` +7.6% and `gdn_input_proj` +6.9%.

### Wall clock, full sweep (3 rounds each, 2 at 1024)

| tokens | base | s2 | delta | spreads |
|---:|---:|---:|---:|---|
| 4 | 5.5181 | 5.0758 | −8.0% | 16% / 16% |
| 32 | 5.8768 | 6.0045 | +2.2% | 21% / 17% |
| 64 | 6.1480 | 6.0880 | −1.0% | 9% / 14% |
| **1024** | **56.7559** | **54.1289** | **−4.6%** | **2.5% / 5.7%** |

`rel_rms` **bit-identical to base at every size** (0.003905655 / 0.003859081 /
0.004228615 / 0.01922715). No hang at 1024.

Only 1024 clears its own spread, and it is also the cleanest measurement of the four — a
55 s run averages out the tenant noise that swamps a 6 s one. At ≤64 tokens the wall is
unchanged within noise: the body-time win does not convert, because idle CTA-s barely
moves (75.0 → 73.5). **State this plainly rather than quoting the −17% as a speedup.**

### Cost

| arm | `libtapid_py.so` | `omni_entry` |
|---|---:|---|
| base | 4,913,056 | REG:254 STACK:8320 SHARED:23488 |
| s2 (landed) | 5,048,224 (+2.75%) | REG:254 **STACK:8320** SHARED:23488 |

**No extra spill in any arm**, including the register-tight GateUp body (`accg`+`accu` =
128 accumulator registers live across the whole K-loop, plus a `float2` batch).

## 4. Step 3, `cp.async` — not needed, not done

Planned as the escape hatch if register batching spilled. It never did (`STACK` identical
in every arm), so it was dropped rather than implemented for completeness. Registers do
not cost occupancy here in any case: `omni_entry` is a persistent launch of 97 blocks on
96 SMs, so warps-per-SM is fixed by geometry, not by register count. The only risk was
crossing the 255-register cap into more local-memory spill.

## 5. Step 4, `sA` row padding — rejected

`ROW_STAGE_STRIDE = ROW_DIM_PER_BLOCK + 1`, to break the 16-way bank conflict on the
staging store (16 lanes share `m`, vary `k`, and land `128 % 32 == 0` floats apart).
Absolute per-op body cost, padded vs unpadded, same reservation:

| op | s2u4 | s4 | |
|---|---:|---:|---|
| `gate_up_swiglu` | 2.6717 | 2.7091 | +1.4% |
| `qwen27b_down_accum` | 9.8924 | 10.2319 | +3.4% |
| `qwen27b_out_proj_accum` | 3.5440 | 3.6679 | +3.5% |
| `qwen27b_qkv_proj` | 2.9402 | 3.0639 | +4.2% |
| **total body CTA-s** | **99.39** | **102.82** | **+3.5%** |

The conflict is real but it is 8 stores per thread per K-step against **128
accumulate-side reads** of the same tile, and the odd stride perturbs the larger side more
than it saves on the smaller one. If shared-memory throughput is attacked again, the lever
is the **read** side (wide/vectorised LDS), not the store side.

Also, the component profile's claim that the staging global read is uncoalesced is
**wrong**: `m = i / BK` keeps `k` fastest, so lanes read 16 consecutive floats.

## 6. Step 6, promoter wake — rejected, all three arms

The premise: `readiness_to_promotion` sits at 1.03 ms against a ceiling of exactly 1 ms,
with `promotion_scan` ~0.34 s cumulative and both `promotion_cas_failures` and
`promotion_queue_failures` at zero — so the cost is the promoter sleeping, not scanning or
contending.

| arm | mechanism | wall | body CTA-s | ready→promo | all-idle |
|---|---|---:|---:|---:|---:|
| base | — | 6.639 | 118.70 | 1.002 ms | 17.9% |
| s2u4 | staging only | **6.260** | **96.56** | 1.014 ms | 19.6% |
| d1 | wake on `n_jobs_finished` change | — | 96.89 | 0.903 ms | 20.6% |
| d2 | 16 µs promoter ceiling | 7.542 | 118.45 | **0.426 ms** | **8.4%** |
| d3 | sliced sleep, cheap wake predicate | 6.499 | 100.11 | 0.780 ms | 22.3% |

All three moved the target metric (−20%, −60%, −22%). **None converted to wall clock**, and
each cost a little worker throughput against staging-only. All three held
`promotion_cas_failures = promotion_queue_failures = 0`, so none of it was contention.

**d2 is the decisive one.** It halved all-workers-idle, 19.0% → 8.4% — the entire envelope
item 2 was meant to recover — and wall still got **worse**, because the promoter's full
waitlist scan running 62× more often slowed the 89 worker CTAs it shares L2 with by 24% of
body time (`gate_up_swiglu` 2.64 → 3.35 ms/job, absolute). #136's "the scan is 0.06% of
HBM" was measured at the 1 ms rate and does not survive being multiplied by 62.

Two things a future attempt should carry forward:

- **`__nanosleep` cannot be interrupted.** Waking on completion shortens the *next* sleep,
  never the one in progress — and one long op creates a quiet stretch by itself
  (`qwen27b_full_attn_prefill` is 8.8 ms/job at 64 tokens), so the promoter is already deep
  in a saturated sleep when the dependency lands. That is why d1 was weak.
- **The latency is bounded by the SCAN period, not the sleep.** Waking early without
  scanning promotes nothing, which is why d3 — cheap wake predicate between sleep slices —
  landed back at d1's −22% instead of matching d2. The lever would be making the promoter's
  scan event-indexed rather than a sweep. `PollBackoffSleepSliced` is preserved in the
  branch history if that is ever wanted.

So the 1 ms wake latency is real but is **not the wall-clock bottleneck at 64 tokens**, and
item 2 fails the same way item 1 did: a metric parked at a suspicious ceiling is not
thereby the constraint.

## 6b. JobIssuer idle backoff — real defect, rejected anyway

Raised as: if one promoter CTA scanning at 16 µs hurts, JobIssuer's idle polling must be
worse, since when a SOP's jobs are all posted the issuer knows it will find nothing.

**The defect is real and bigger than expected.** JobIssuer's no-source path had **no delay
at all** — not a backoff, and not even the 64 ns flat `__nanosleep` its other retry paths
use. It set `b_exit` and hit `continue`, re-scanning every DataBlock status word with
device-scope acquire loads at full issue rate:

```c
if (!got_source || this_buffer_in == nullptr) { b_exit = true; }   // no sleep
...
if (b_exit) { continue; }
```

The profile puts the issuer in exactly that state for **96.9 / 97.3 / 97.3%** of capture at
4 / 32 / 64 tokens. Thread 0 does the scan, but the other 255 cycle on the loop's
`__syncthreads()`, so the whole CTA spins and never yields its SM — and with 97 CTAs on 96
SMs, one worker is co-resident with a daemon. It was the runtime's largest un-backed-off
poller, while `JobPromoter` already slept up to 1 ms.

**Fixing it does not help.** Two independent 5-round interleaved runs at 64 tokens:

| arm | run A | run B |
|---|---:|---:|
| **s2** (staging only) | **5.8945** | **5.6698** |
| i1 issuer backoff @1 ms | 5.9689 (+1.3%) | 6.2126 (+9.6%) |
| i2 i1 + promoter @16 µs | 6.5655 (+11.4%) | — |
| i3 issuer backoff @16 µs | — | 6.0946 (+7.5%) |

`s2` wins both, at either issuer ceiling. A 3-round *profile* run had shown i1 at −3.1% with
idle CTA-s 91.55 → 83.97; **that did not replicate and was noise** — a caution against
calling a 3-round wall delta on this node.

Why quietening a spinner makes things worse: JobIssuer sits on the critical path of every
one of the 129 pipeline steps, so the latency it adds by sleeping costs more than the
traffic it saves. Same trade the promoter arms lost, opposite direction, same sign.
**#135's backoff paid off because 89 WORKER CTAs were spinning — a fleet effect. One daemon
spinning is cheaper than making it sleep.**

It also settles the second half of the hypothesis: with the issuer quiet the promoter
**still** cannot afford a higher scan rate (i2 = +11.4%), so d2's cost was not the issuer
crowding it out.

## 6c. Why every scheduling arm cancels itself

Across all 18 profiled arm-runs:

```
wall = body_CTA_seconds / useful_CTA_concurrency      (holds to ±0.5%)
```

That identity is **definitional** — `useful_cta_concurrency` is body/span — so it is not a
discovery. What *is* empirical is that **UCC falls whenever body falls**:

| change | body | UCC | wall |
|---|---:|---:|---:|
| base → s2u4 | −17% | −13% | −4.4% |
| base → s4 | −12% | −22% | +12% |
| base → d2 | +4% | −7% | +10% |

Achieved concurrency is pinned at **15–20 of 89 CTAs by the dependency graph**, not by how
fast bodies run. Make bodies faster and you simply get less overlap. Even d2, which halved
all-workers-idle (19.0 → 8.4%), saw UCC fall 16.7 → 15.6.

So the lever that would actually move wall is **raising the number of concurrently-ready
jobs** — a scheduling/decomposition change — not making any existing participant faster or
quieter. Every arm in this document that tried the latter cancelled itself.

## 7. Validation

`scripts/run_gates.sh --arch sm_89 --gpus "0"` — single-GPU only, as requested, at loadavg
193.

**All 15 single-GPU gates PASS**, plus all 12 source-contract gates:
`datablock` 18/0, `workerop` 5/0, `waitlist_sidecar` 7/0, `expert_ffn` PASS,
`model_format` 4/0, `sdk_layer_shape` 14/0, `sdk_workerop` 6/0, `sdk_sop` 8/0,
`sdk_coord` 9/0, `pipeline` 18/0, `sop` 10/0, `sop_unsupported` 10/0, `denseweight` 19/0,
`sop_gate` 8/0, `runtime_shape` 0 failures.

The 5 non-passing entries are multi-device **by requirement**, confirmed from their logs
rather than assumed:

| gate | log says |
|---|---|
| `runtime_api` | `physical gpu id 1 out of range [0,1)` |
| `step6p5` | `physical gpu id 1 out of range [0,1)` |
| `wheel` | `[SKIP] needs 4 CUDA devices (found 1)` |
| `movement` | `[SKIP] needs 4 CUDA devices (found 1)` |
| `coord` | `SKIP needs 4 gpu ids, have 1` |

`qwen27b_kernel_test`: **14/14 PASS in f32 and 14/14 in bf16**, covering `gateup_swiglu`,
`gdn_input_proj`, `out_proj_accum`, `fa_qkv_proj`, `fa_out_proj_accum` among the edited
bodies. `down_accum` is covered by the `mlp` case in `sop_gate_test` (8/0).

**Trap:** `./build/qwen27b_kernel_test 0` runs **zero cases** and still prints
`ALL PASS 0 passed` with exit 0 — a bare positional argument is a kernel-name filter, not a
GPU id, and nothing is named `0`. Always check the case count, not the verdict.

**Coverage hole found and closed:** `dense_gemm` was commented out of the kernel-test spec
list while `golden/tiny/dense_gemm.tapidgold` sat in the tree unused, so
`tests/qwen27b_ops/dense_gemm_workerop.cu` had no GPU coverage anywhere. Enabled; it passes
at exactly zero error, so it had been disabled from bring-up rather than because it failed.

## 8. Reproduction

```bash
scripts/bench/buildlib.sh <tag> <commit>
ARMTMO=900 scripts/bench/profint.sh <group> 2 0064 3 base=$L/baseP.so cand=$L/candP.so
scripts/run_gates.sh --arch sm_89 --gpus "0"
```
