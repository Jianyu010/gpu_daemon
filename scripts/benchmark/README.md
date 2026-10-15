# MoE precision reproduction and GPU review checks

All new shell launchers live here; their Python implementations live under
`python/benchmarks/qwen35/`. The [complete precision README](../../docs/research/moe_1010/precision_pr_validation_20261013/README.md)
provides prerequisites, weight/reference setup, build flags and the exact
commands that produce the [reported tables](../../docs/research/moe_1010/precision_pr_validation_20261013/PRECISION_PR_DETAILS.md).

| Launcher | Purpose |
|---|---|
| `run_precision_pr_ablation.sh from-evidence --work-dir /fresh/path` | Verify archives and regenerate all 14-variant / 3,778-endpoint / 72-case tables and figures, with no GPU. |
| `run_precision_pr_ablation.sh prepare ...` then `run --config /path/config.json` | Export the frozen native source, build independent arms, run all original and supplemental precision/timing stages, and render new results. |
| `run_precision_supplement.sh` | Supplemental tie/router controls only; requires completed original stages and `TAPID_PRECISION_CONFIG`. The complete launcher runs this stage itself. |
| `run_moe_review_smoke.sh` | Fresh current-tree builds, real two-request prefill Window, strict full48 numerical/router/repeat gate and saved-byte audit; environment configuration is in the reproduction README. |

The MoE launchers use an explicitly selected authorized GPU and a shared Linux
GPU lock. If the host is managed by `gpu run`, enter its reservation first and
retain its device mask. Never run concurrent timing arms or compilation during
a timing wave. CPU report regeneration needs no reservation.

---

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
