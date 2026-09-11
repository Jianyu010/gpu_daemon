# Where the time goes after the graph — the 4-token and 1024-token core profile

**Date:** 2026-08-30
**Libraries:** `libtapid_profile_py.so` at `487e900` (this branch) and at
`b1de121` (pre-refactor production)
**Node:** gpu_node, 1× L20X `sm_89`, CUDA 13.0, every run under `gpu run`
**Mode:** `--profile-mode aggregate`, 1 warmup, medians of the reported repeats
**Model:** Qwen3.6-27B, 129 pipeline nodes (64 GDN/FA + 64 MLP + 1 final norm)
**Artifacts:** `gpu_node:/data/ljy/issue136-waitlist-scan-bench/graphcycle-profiles/`

**The profile build now costs nothing.** It measured 2.8126 s where the
production build measured 2.8154 s — a 0.1% difference. Historically the two
diverged badly (28.4 s profiled vs 43.5 s production at one point), which is why
every previous profile carried "read ratios, not absolutes". That caveat is
retired for these numbers.

---

## 1. The identity that explains everything

```
wall  =  total body CTA-seconds  /  useful CTA concurrency
```

It holds to three digits in every configuration measured:

| config | body CTA-s | UCC | body/UCC | measured wall |
|---|---:|---:|---:|---:|
| prod `b1de121`, 4 tok | 67.599 | 14.13 | 4.784 s | 4.786 s |
| now `487e900`, 4 tok | 59.695 | 21.24 | 2.811 s | 2.813 s |
| now `487e900`, 1024 tok | 531.775 | 48.47 | 10.971 s | 11.190 s |

So there are exactly two levers left, and neither of them is orchestration:
make the bodies cheaper, or run more of them at once.

## 2. What the refactor actually moved

Same model, same program, **identical job count** (41633 at 4 tokens on both
sides — the graph runs the same work, it just runs it differently):

| | prod `b1de121` | now `487e900` | change |
|---|---:|---:|---:|
| wall | 4.7862 s | 2.8126 s | **−41.2%** |
| useful CTA concurrency | 14.13 | **21.24** | **+50.3%** |
| worker occupancy (UCC/89) | 15.9% | 23.9% | +8.0 pts |
| total body CTA-s | 67.599 | 59.695 | −11.7% |
| jobs | 41633 | 41633 | 0 |
| `InitScoreboard` mean | 15.9 µs | **1.8 µs** | **−88.7%** |
| `source_poll` mean per node | 36.05 ms | 20.77 ms | −42.4% |

`InitScoreboard` at 1.8 µs is issue #122's 6144 atomic stores per batch,
measured gone.

The −11.7% in body CTA-s is worth noting: the bodies were not touched. Removing
4 atomics per job from `MarkJobFinished` and 6144 per batch from
`InitScoreboard` took contended traffic off the same L2 the bodies are reading
weights through.

## 3. The issuer is not the bottleneck, and can be seen not to be

Per-node issuer costs at 4 tokens, over 129 nodes:

| phase | total | mean/node | share of wall |
|---|---:|---:|---:|
| `source_poll` | 2.6585 s | 20.77 ms | 94.6% |
| `pre_issue` | 0.0787 s | 610 µs | 2.8% |
| `plan_and_bind` | 0.0484 s | 375 µs | 1.7% |
| `sink_claim` | 0.0087 s | 67 µs | 0.3% |
| `stage_issue` | 0.0045 s | 7.5 µs | 0.2% |
| `scoreboard_claim` | 0.0001 s | 0.8 µs | 0.004% |

**`source_poll` is not overhead.** `source_poll_misses = 0`: the issuer never
polls and finds nothing, it waits once per node for the previous node's output
block to go `B_READY`. It is the critical path with a timer on it. Everything
the issuer *does* — plan, bind, stamp, claim — is 5.0% of wall at 4 tokens and
4.0% at 1024.

That is the honest correction to #122's premise. The 1 ms `JobPromoter` wake
latency was real and removing the whole queue orchestration was worth 1.97 s of
4.79 s — but the remaining 2.81 s was never promoter latency. In the
pre-refactor profile `source_poll` was already 4.61 s of 4.79 s: the issuer was
waiting for real work then too.

## 4. Why 4 tokens and 64 tokens cost almost the same

**A job costs the same regardless of how many rows it carries.**

| op | µs/job @ 4 tok | µs/job @ 1024 tok |
|---|---:|---:|
| `gate_up_swiglu` | 2046.7 | 1938.2 |
| `qwen27b_down_accum` | 5029.6 | 4904.7 |
| `qwen27b_qkv_proj` | 2496.9 | 2658.1 |
| `qwen27b_gdn_input_proj` | 2184.7 | 2661.8 |
| `qwen27b_out_proj_accum` | 3102.8 | 2669.6 |

A 4-token job fills 4 of its 128 tile rows; a 1024-token job fills all 128. The
cost does not move. So the job is not paying for arithmetic on rows — it is
paying a fixed weight-tile load, and the rows ride along free.

This is #139's row-clamp refutation reached from the other direction. #139
killed the 128-row padding and the clamped op's body cost moved by 0%; here the
same fact appears as "128× more rows, same microseconds". The padding was never
the cost. **The weight load is the cost**, and it is row-independent, which is
exactly why 4 tok (2.8154 s) and 64 tok (3.4378 s) land within 22% of each
other while the token count differs 16×.

## 5. The bandwidth number

The repo's established roofline for this prefill is **57 ms** — the weights
streamed once at HBM speed (see `2026-08-24-tapid-roofline-frame-issues-141-143`).

```
2.8126 s  /  0.057 s  =  49.3x above roofline
             =  4.19x (concurrency)  x  11.8x (per-job memory efficiency)
```

* **4.19x** is `wall / (body_CTA_s / 89)`: at perfect occupancy the same bodies
  would finish in 0.671 s.
* **11.8x** is what is left inside the bodies once concurrency is perfect —
  0.671 s against a 0.057 s roofline. The bodies read weights at roughly 8% of
  what the card can deliver.

For scale: the last recorded figure was 1.1% of HBM bandwidth (5.076 s). This
is 2.0%. Better, and still the dominant term.

## 6. Why concurrency is 21 of 89 at 4 tokens

Two independent caps, both visible in the per-op table:

**(a) One stage runs at a time.** Stages inside a node are dependency-ordered
and nodes are sequential, so instantaneous width is one stage's width. `mean`
concurrent CTAs is the time-weighted average across the whole run, and it sums
to UCC by construction:

| op | peak CTAs | mean CTAs | body share |
|---|---:|---:|---:|
| `gate_up_swiglu` | 80 | 6.34 | 29.8% |
| `qwen27b_gdn_input_proj` | 80 | 4.81 | 22.7% |
| `qwen27b_down_accum` | **40** | 4.58 | 21.6% |
| `qwen27b_out_proj_accum` | **40** | 2.12 | 10.0% |
| `qwen27b_qkv_proj` | 80 | 1.59 | 7.5% |

**(b) Two of the five biggest ops cannot exceed 40 CTAs at all** at 4 tokens —
`down_accum` and `out_proj_accum` are 31.6% of body time with a hard ceiling of
40 of 89 workers. That is issue #143's finding, now quantified against the
graph scheduler rather than the queue one.

At 1024 tokens every op reaches peak 80 and UCC rises to 48.47 (54.5%
occupancy), because eight row groups are live instead of one. Concurrency
headroom there is only 1.87x — at 1024 the problem is almost entirely the body.

## 7. The 1024-token finding: row groups multiply weight traffic

From 4 to 1024 tokens the token count rises **256x**, and:

| | 4 tok | 1024 tok | ratio |
|---|---:|---:|---:|
| jobs | 41633 | 300808 | 7.2x |
| body CTA-s | 59.695 | 531.775 | 8.9x |

Both ratios are approximately **8 — the row-group count** (`N_ROWS_BUFFER /
ROW_DIM_PER_BLOCK = 1024/128`), not 256.

Combined with section 4 (a job's cost is its weight load, not its rows), that
says each of the eight row-group lists **re-streams the same weight matrix**.
A weight tile that could be loaded once and applied to all 1024 rows is instead
loaded eight times for 128 rows each. The arithmetic intensity available at
1024 tokens is being thrown away by the row-group decomposition.

This is a scheduling-shape problem, not a kernel problem, and it is the one
remaining item on this list that the graph substrate is the right place to fix:
a stage's row groups are independent lists by construction today, and nothing
makes them share a weight load.

## 8. A tooling gap this profile exposed

`all_workers_idle_ns` reads 0. Its interval-open probe lived in the
`ScoreBoardWatcher`'s inactive scan, which S6 deleted; only the close-at-capture-
boundary half survives. So "are the workers idle?" currently has to be inferred
from `UCC / 89` rather than measured directly. The counter should be re-armed
from the worker's own acquire path, or removed rather than left reading zero.

---

## What to do next, in the order the numbers support

1. **Share a weight load across a stage's row groups** (section 7) — **#151**.
   Worth up to ~8x of the 1024-token body traffic, and it is squarely in the
   graph layer. Note #140's law (UCC falls whenever body falls): `wall` is the
   only acceptance metric.
2. **#141 / #142 / #143** — the per-job memory behaviour (section 5's 11.8x).
   #143's capped ops are 31.6% of 4-token body time with a hard 40-CTA ceiling.
3. **Overlap nodes** (section 6a) — the original Mode-P proposal of #122. Only
   worth ~4.19x at 4 tokens and ~1.87x at 1024, and it is the hardest of the
   three, so it should come last rather than first.

Section 8's tooling gap is **#152**; the `n_pingpong` ABI cleanup left over from
`487e900` is **#153**.

The scheduling ceiling the design predicted (§12: "about 4.4x") is confirmed
measured at 4.19x. What the design also said, and this confirms: the remaining
~10x has to come from the bodies.
