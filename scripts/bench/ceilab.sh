#!/bin/bash
# Library x idle-poll-ceiling A/B (issue #161).
#
# The question: once a change removes host-mapped polling from the critical path, a
# near-spin backoff ceiling (64 ns == backoff off) should cost no wall clock. So each
# library is measured at the shipped 1 ms ceiling AND at 64 ns, and the verdict is the
# ceiling delta WITHIN a library, not only the library delta at one ceiling.
#
# Two levels of interleaving, both inside ONE reservation:
#   * outer: library processes, order rotated every round (a slow patch on the node hits
#     every library equally, scripts/bench/README.md);
#   * inner: ceiling arms inside one process and ONE weight load, order reversed every
#     inner round (qwen36_backoff_ceiling_sweep.py; the knob is read back per device).
# Every process is hard-bounded so a wedge is recorded, not left to eat the reservation.
#
# Run it UNDER a reservation sized to the placement -- 1card: --gpus 1, pp2: --gpus 2. An
# idle reserved GPU is auto-released after gpu run's --idle-timeout (default 30m) and the
# release kills the whole command. e.g.
#   gpu run --gpus 2 --wait 60m --timeout 180m --note "#161 A/B" -- \
#     bash scripts/bench/ceilab.sh <group> pp2 3 base=/path/base.so mirror=/path/mirror.so
#
# usage: ceilab.sh <group> <pp2|1card> <outer-rounds> <tag>=<lib> ...
# env:   ARMS="1000000 64"  INNER_ROUNDS=2  WARMUPS=1  TOKENS="4 64 1024"  ARMTMO=2400
#        EXTRA_ARGS="..." passed through to the driver, e.g. a stop-latency group:
#        INNER_ROUNDS=0 TOKENS=1024 ARMS=1000000 EXTRA_ARGS="--midbatch-close-tokens 1024"
set -u

BENCH_ROOT="${TAPID_BENCH_ROOT:-/data/ljy/issue161-stop-word-bench}"
CKPT="${TAPID_CHECKPOINT:-/data/models/Qwen3.6-27B}"
ART="${TAPID_ARTIFACTS:-/data/ljy/issue136-waitlist-scan-bench}"
# Harness tree: only the LIBRARY varies between arms, never the python driver.
WT="${TAPID_HARNESS_TREE:-$(cd "$(dirname "$0")/../.." && pwd)}"

GRP="$1"; PLACEMENT="$2"; ROUNDS="$3"; shift 3
LIBS=("$@")
N=${#LIBS[@]}
ARMS="${ARMS:-1000000 64}"
INNER_ROUNDS="${INNER_ROUNDS:-2}"
WARMUPS="${WARMUPS:-1}"
TOKENS="${TOKENS:-4 64 1024}"
ARMTMO="${ARMTMO:-2400}"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "refusing to run outside a reservation: CUDA_VISIBLE_DEVICES is unset" >&2
    echo "launch through 'gpu run --gpus N -- bash $0 ...'" >&2
    exit 2
fi
case "$PLACEMENT" in pp2|1card) ;; *) echo "placement must be pp2 or 1card" >&2; exit 2 ;; esac

declare -A REF=(
    [4]="$ART/reference/prompt-00.safetensors"
    [32]="$ART/reference/prompt-01.safetensors"
    [64]="$ART/reference/prompt-02.safetensors"
    [1024]="$ART/reference-1024/prompt-00.safetensors"
)
REF_ARGS=()
for t in $TOKENS; do REF_ARGS+=(--reference "$t=${REF[$t]}"); done
ARM_ARGS=()
for a in $ARMS; do ARM_ARGS+=(--arm "$a"); done

ROOT="$BENCH_ROOT/$GRP"
mkdir -p "$ROOT"
{
    echo "group=$GRP placement=$PLACEMENT rounds=$ROUNDS inner=$INNER_ROUNDS arms=[$ARMS] tokens=[$TOKENS] extra=[${EXTRA_ARGS:-}]"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES host=$(hostname) start=$(date -Is)"
    echo "harness=$WT @ $(git -C "$WT" rev-parse HEAD 2>/dev/null)"
    for spec in "${LIBS[@]}"; do
        echo "lib ${spec%%=*} $(sha256sum "${spec#*=}" | cut -c1-16) ${spec#*=}"
    done
    nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader 2>&1
} > "$ROOT/meta.txt"
cat "$ROOT/meta.txt"

cd "$WT" || exit 9
for ((r = 0; r < ROUNDS; r++)); do
    for ((k = 0; k < N; k++)); do
        spec="${LIBS[$(( (k + r) % N ))]}"
        TAG="${spec%%=*}"; LIB="${spec#*=}"
        OUT="$ROOT/round-$r/$TAG"
        mkdir -p "$OUT"
        echo "===ROUND $r LIB $TAG loadavg $(cut -d' ' -f1-3 /proc/loadavg) $(date +%T)==="
        cut -d' ' -f1-3 /proc/loadavg > "$OUT/loadavg.start"
        SECONDS=0
        timeout --signal=KILL "${ARMTMO}s" \
            env TAPID_PY_LIB="$LIB" PYTHONPATH="$WT/python:$WT/tests/tools:$WT" \
            python3 tests/tools/qwen36_real_weights/qwen36_backoff_ceiling_sweep.py \
                --checkpoint "$CKPT" --placement "$PLACEMENT" --label "$TAG" \
                "${REF_ARGS[@]}" "${ARM_ARGS[@]}" \
                --rounds "$INNER_ROUNDS" --warmups "$WARMUPS" \
                --gpu0 0 --gpu1 1 --lib "$LIB" --out "$OUT/results.json" \
                ${EXTRA[@]+"${EXTRA[@]}"} \
            > "$OUT/run.log" 2>&1
        rc=$?
        echo "$rc" > "$OUT/rc"
        cut -d' ' -f1-3 /proc/loadavg > "$OUT/loadavg.end"
        grep -aE '^\[(warmup|r[0-9]|close)\]|ERROR|Traceback|RESULT|FAILURE|CUDA error|WARNING: rel_rms' \
            "$OUT/run.log" | tail -40
        echo "===DONE $TAG round $r rc=$rc elapsed=${SECONDS}s==="
        # 130/143 = SIGINT/SIGTERM from outside: the reservation was lost or the run was
        # stopped (gpu run releases a GPU that stays idle past --idle-timeout, e.g. the
        # second card of a 1card group). Never keep launching onto unreserved GPUs.
        if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
            echo "===ABORT: $TAG interrupted (rc=$rc) — reservation lost or stopped==="
            exit "$rc"
        fi
    done
done
echo "end=$(date -Is)" >> "$ROOT/meta.txt"
python3 "$WT/scripts/bench/ceilab_report.py" "$ROOT"
