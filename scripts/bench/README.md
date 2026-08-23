# `scripts/bench/` — real-model A/B and profiling harness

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
[`golden/real/README.md`](../../golden/real/README.md) for how to regenerate them and for
the `--prompts` path gotcha.

All CUDA work goes through `gpu run`, which owns the reservation, `CUDA_VISIBLE_DEVICES`,
the timeout and the release. Never launch these directly on a shared node.

## Example

```bash
# one library per arm, unreserved
scripts/bench/buildlib.sh base134 15cb9b7
scripts/bench/buildlib.sh cand    HEAD

# interleaved 32-token A/B, 3 rounds, 420 s per arm
L=$TAPID_BENCH_ROOT/libs
ARMTMO=420 scripts/bench/runint.sh headline 1 3 base134=$L/base134.so cand=$L/cand.so

# 1024 uses the larger prompt/reference set and a longer bound
PROMPTS=$TAPID_ARTIFACTS/prompts-1024.json REFDIR=$TAPID_ARTIFACTS/reference-1024 \
  ARMTMO=900 scripts/bench/runint.sh tok1024 0 2 base134=$L/base134.so cand=$L/cand.so
```
