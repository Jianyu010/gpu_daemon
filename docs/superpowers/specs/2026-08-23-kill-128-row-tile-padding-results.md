# Kill 128-Row Tile Padding — results: REFUTED, rolled back

**Date:** 2026-08-23
**Branch:** `codex/issue139-kill-128-row-padding`, base `83830ab`
**Scope:** issue #139 item 1
**Outcome:** the change is reverted. The premise it rested on does not survive measurement.

---

## 1. The measured effect of the clamp on the clamped ops is zero

Aggregate core profiles, `profile-v1` (base) vs `profile-issue139-final10-profile` (candidate),
gpu_node, 3 repeats, medians.

A per-op `body_ns` in this profile is **wall time spent inside the body on a shared machine**,
so every op's number scales with how fast the run as a whole went. A per-op delta is therefore
meaningless until it is divided by the run's wall ratio. At 4 tokens the wall ratio was
**0.860**, and:

| op | body ratio | vs wall ratio | clamped by this change? |
|---|---:|---:|---|
| `gate_up_swiglu` | 0.862 | **+0.3%** | **yes** |
| `qwen27b_down_accum` | 0.872 | **+1.5%** | **yes** |
| `qwen27b_out_proj_accum` | 0.860 | +0.1% | no |
| `qwen27b_fa_out_proj_accum` | 0.867 | +0.8% | no |
| `qwen27b_gdn_input_proj` | 0.889 | +3.4% | no |
| `qwen27b_qkv_proj` | 0.902 | +4.9% | no |

The two clamped ops sit inside the same band as four untouched GEMM-shaped ops.
`useful_cta_concurrency` also did not move (15.245 → 15.416).

Removing ~97% of the multiply-accumulates and ~97% of the `sA` staging at 4 tokens changed the
clamped op's cost by **nothing**.

The clamp was genuinely engaged — verified structurally, not assumed:
`output_elements_sampled / (jobs_seen × 128) = 4456448 / (8704 × 128) = 4.0`, and
`mnk_estimate = 8704 × 4 × 128 × 5120` exactly. The job rectangle really is 4 rows tall.

## 2. Why a per-thread row clamp cannot help at 32 or 64 tokens even in principle

`N_THREADS_PER_WORKER = 256` with `WORKER_BLOCK_X = 16` gives a 16×16 thread layout, and each
thread owns rows `[t.y * 8, t.y * 8 + 8)`. A `tile_height` that is a multiple of 8 removes
**whole warps**, never work from the thread on the critical path:

| tokens | `tile_height` | active warps | rows on the critical thread |
|---:|---:|---:|---:|
| 1024 | 128 | 8 / 8 | 8 (full path) |
| 64 | 64 | 4 / 8 | **8** |
| 32 | 32 | 2 / 8 | **8** |
| 4 | 4 | 0.5 / 8 | 4 |

So at 32 and 64 tokens the CTA finishes no earlier, and the warps that were covering the
staging latency are switched off. In a latency-bound CTA that is a straight loss:
`useful_cta_concurrency` fell 18.313 → 16.529 at 32 tokens and 19.850 → 16.833 at 64.

## 3. The dual full/partial specialization made it worse

Keeping the fully unrolled full-height loop *and* adding a non-unrolled, dynamically bounded
partial loop duplicates the hottest block in a persistent megakernel — for
`GateUpSwiGLUMicroTileStridedT` that block is `BK × ROW_DIM_PER_THREAD × COL_DIM_PER_THREAD × 2`
accumulators = 2048 unrolled FMAs, emitted twice. At 32/64 tokens the branch that executes is
the *de-optimized* one, and it runs its full 8 iterations anyway.

| arm | `libtapid_py.so` | 4 tok | 32 | 64 | 1024 |
|---|---:|---:|---:|---:|---:|
| base `83830ab` | 4,913,056 B | — | — | — | — |
| cand9 — single clamped loop | **4,904,864 B** (−0.2%) | **−5.5%** | **−2.5%** | +1.5% | +2.3% |
| cand — first attempt | 5,314,464 B (+8.2%) | +16% | +18% | +12% | +10% |
| cand10 — dual path (branch tip) | 5,547,936 B (**+12.9%**) | −1.3% | **+10.3%** | **+4.5%** | +1.7% |

Interleaved A/B, 3 rounds, rotated arm order, one reservation, per `scripts/bench/runint.sh`.
The dual path was introduced to protect the 1024-token control; the control did not need
protecting (cand9 +2.3% vs cand10 +1.7% at 1024, inside the spread), and it cost 12.8 points at
32 tokens.

## 4. What the kernel is actually bound by

With the clamp engaged at 4 tokens, GateUp runs at roughly **0.06% of L20X FP32 peak** and
**1.1% of HBM peak** (64 × 5120 × 17408 × 2 tensors × 2 B of BF16 gate/up weights = 22.8 GB over
its ~2.45 s share = 9.3 GB/s). Base was ~2% of compute peak at the *same* 1.1% of bandwidth.
Neither is the limiter.

Per K-step a CTA moves 8 KB in ~13.4 µs. That is consistent with the staging loops being a
**serialized load-use chain**: `for (i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride)`
has a runtime-unknown stride, so it does not unroll, and each iteration's shared store consumes
the global load it just issued — one full HBM latency per element-batch, ~16 round trips per
K-step, with only 8 warps per CTA and one CTA per SM (97 persistent blocks on 96 SMs) available
to cover them.

Critically, the `sB` (weight) staging is **independent of `tile_height`** and was never touched
by this change. It is the whole memory bill.

## 5. Where the original estimate went wrong

`docs/superpowers/specs/2026-08-23-post-rework-component-profile.md` §3 sized this work from
CTA-seconds of worker body time ("93.62 of 96.64 CTA-s is padding, 32× waste"). CTA-seconds of
body time counts **stall**, not arithmetic. Using it to size an arithmetic optimization
predicted 32× and delivered 0×. §3 and the §6 ranking are superseded by this document.

## 6. Disposition

- The three source files are reverted to `83830ab`. The design and plan documents are kept as
  the record of what was tried.
- Issue #139 item 1 is closed as refuted. If it is ever revisited, use the **single** clamped
  loop (cand9), never the dual path.
- Re-ranked follow-ups: (1) pipeline the K-loop staging — arch-neutral forms first, `cp.async`
  is sm_80+ so it is available on both sm_80 and sm_89; (2) the promoter doorbell (#139 item 2),
  1 ms wake latency × 41 888 readiness events; (3) `qwen27b_full_attn_prefill`, 75.4% of body
  time at 1024.

## Reproduction

```bash
python3 /tmp/ratio.py     # on gpu_node: per-op body ratio vs wall ratio
python3 /tmp/cmp.py /data/ljy/issue136-rework-bench/profile-v1 \
                   /data/ljy/issue136-rework-bench/profile-issue139-final10-profile base cand10
```

Note: `nvdisasm` is not installed on gpu_node, so `cuobjdump -sass` fails there. Only
`cuobjdump -res-usage` works — it reports `omni_entry` at REG:254 STACK:8320 SHARED:23488 in
**every** arm including base, so register pressure is not what separates them.
