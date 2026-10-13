#!/usr/bin/env bash
# Queue EP validation on gpu_node. Never use gpu reserve.
# Usage: scripts/issue188_g2_multi.sh build | run <mode> <gpu-count>
set -euo pipefail
cd "$(dirname "$0")/.."
WT="${WT:-$PWD}"
CHECKPOINT="${CHECKPOINT:-/data/models/Qwen3.5-122B-A10B}"
REFERENCE_DIR="${REFERENCE_DIR:-/data/ljy/g2_1/qwen35-122b-4layer-reference-20260925}"
LIB="${LIB:-$WT/build/libtapid_py.so}"
LOG_DIR="${LOG_DIR:-$WT/build/ep-results}"
mkdir -p "$LOG_DIR"
cd "$WT"
if [[ "${1:-}" == build ]]; then
  make -j4 MODEL=qwen3_5_122b_moe ARCH="${ARCH:-sm_89}" \
    NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}" tapid-pyshim
  exit 0
fi
[[ "${1:-}" == run && $# == 3 ]] || { echo 'usage: run <mode> <gpu-count>' >&2; exit 2; }
mode="$2"
case "$mode" in
 single) required=1;;
 ep2|ep2-skew|k2|redeploy|afd-1a1f) required=2;;
 ep4|afd-2a2f|full48) required=4;;
 *) echo "unknown mode: $mode" >&2; exit 2;;
esac
[[ "$3" == "$required" ]] || { echo "$mode requires $required GPUs" >&2; exit 2; }
stamp="$(date +%Y%m%d_%H%M%S)"
report="$LOG_DIR/${mode}_${stamp}.json"
log="$LOG_DIR/${mode}_${stamp}.log"
if [[ "$mode" == full48 ]]; then
 command=(python3 python/tapid/bench/qwen35/qwen35_122b_full48.py)
else
 command=(python3 python/tapid/bench/qwen35/qwen35_122b_g2_multi.py --mode "$mode"
          --gpus 0 1 2 3 --token-lengths "${TOKEN_LENGTHS:-4,32,64,1024}"
          --work-slabs "${WORK_SLABS:-16}" --watchdog-ms 30000 --timeout-ms 180000)
fi
command+=(--checkpoint "$CHECKPOINT" --reference-dir "$REFERENCE_DIR" --lib "$LIB"
          --repeats "${REPEATS:-3}" --report-path "$report")
if gpu run --gpus "$required" --timeout 45m --note "EP188 $mode" -- "${command[@]}" >"$log" 2>&1; then
 rc=0
else
 rc=$?
fi
printf 'exit %s; log: %s; report: %s\n' "$rc" "$log" "$report"
exit "$rc"
