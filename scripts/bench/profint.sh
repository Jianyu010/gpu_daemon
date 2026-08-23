#!/bin/bash
# Interleaved PROFILE capture: the same round-robin discipline as runint.sh, but with
# --profile-mode aggregate so each arm yields per-op body cost, not just wall clock.
#
# Why this exists: at this node's noise level a 5% wall-clock effect is inside the
# run-to-run spread (19-26% observed), so runint.sh alone cannot decide a kernel change.
# The per-op body cost CAN decide it -- but only if every arm's body number is divided by
# its own run's wall ratio first, because body_ns is wall time inside the body on a shared
# machine and every op scales together. Reading a raw per-op delta as a win is exactly the
# error that made issue #139 item 1 look like -14% when it was 0%.
#
# usage: profint.sh <group> <prompt-idx> <tokens-label> <rounds> <tag>=<profile-lib> ...
#   e.g. profint.sh s12 2 0064 3 base=$L/base-prof.so s2=$L/s2-prof.so
#
# Each arm needs a PROFILE build: make tapid-profile-pyshim ARCH=sm_89
set -u

BENCH_ROOT="${TAPID_BENCH_ROOT:-/data/ljy/issue136-rework-bench}"
REPO="${TAPID_REPO:-/data/ljy/software/gpu_daemon}"
CKPT="${TAPID_CHECKPOINT:-/data/models/Qwen3.6-27B}"
ART="${TAPID_ARTIFACTS:-/data/ljy/issue136-waitlist-scan-bench}"
WT="${TAPID_HARNESS_TREE:-$REPO}"

GRP="$1"; IDX="$2"; TOK="$3"; ROUNDS="$4"; shift 4
ARMS=("$@")
N=${#ARMS[@]}
ROOT=$BENCH_ROOT/profint-$GRP
PROMPTS=${PROMPTS:-$ART/prompts.json}
REFDIR=${REFDIR:-$ART/reference}
TMO=${TMO:-180m}
ARMTMO=${ARMTMO:-900}

CMD=""
for ((r=0;r<ROUNDS;r++)); do
  for ((k=0;k<N;k++)); do
    spec="${ARMS[$(( (k+r) % N ))]}"          # rotate arm order every round
    TAG="${spec%%=*}"; LIB="${spec#*=}"
    OUT=$ROOT/$TAG/tokens-$TOK/round-$r
    mkdir -p "$OUT"
    CMD="$CMD
echo \"===ROUND $r ARM $TAG \$(cut -d\\  -f1 /proc/loadavg)===\"
SECONDS=0
timeout --signal=KILL ${ARMTMO}s env TAPID_PY_LIB=$LIB PYTHONPATH=python:tests/tools:. python3 \
  tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py \
  --checkpoint $CKPT --prompts $PROMPTS --reference-dir $REFDIR \
  --output-dir $OUT --prompt-indices $IDX --profile-mode aggregate --warmups 1 --repeats 1 \
  > $OUT/run.log 2>&1
rc=\$?
grep -aE \"measured repeat|ERROR|Traceback|DAEMON ENQUEUE FAILURE|invariant|CUDA error|assert\" $OUT/run.log | tail -10
echo \"===DONE $TAG round $r rc=\$rc elapsed=\${SECONDS}s===\"
"
  done
done

gpu run --gpus 1 --wait 60m --timeout $TMO --note "profint $GRP tokens-$TOK" -- bash -lc "cd $WT
$CMD"

echo "=== INTERLEAVED PROFILE $GRP tokens-$TOK ==="
python3 "$(dirname "$0")/profint_report.py" "$ROOT" "$TOK"
