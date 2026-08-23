#!/bin/bash
# Aggregate core profile across token counts, one reservation.
set -u

# Machine-specific roots. Defaults are gpu_node; override to run elsewhere.
BENCH_ROOT="${TAPID_BENCH_ROOT:-/data/ljy/issue136-rework-bench}"
WT_ROOT="${TAPID_WORKTREE_ROOT:-/data/ljy/worktrees}"
REPO="${TAPID_REPO:-/data/ljy/software/gpu_daemon}"
CKPT="${TAPID_CHECKPOINT:-/data/models/Qwen3.6-27B}"
ART="${TAPID_ARTIFACTS:-/data/ljy/issue136-waitlist-scan-bench}"
WT="${TAPID_HARNESS_TREE:-$REPO}"
# Needs a PROFILE build: make tapid-profile-pyshim ARCH=sm_89
LIB="${TAPID_PROFILE_LIB:-$WT/build/libtapid_profile_py.so}"
OUT=$BENCH_ROOT/profile-$1
REP="${2:-3}"
mkdir -p "$OUT"
cd "$WT"
run() {  # idx tokens prompts refdir repeats
  echo "=== profile idx=$1 tokens=$2 load=$(cut -d\  -f1 /proc/loadavg) ==="
  mkdir -p "$OUT/tokens-$2"
  timeout --signal=KILL 1800s env TAPID_PY_LIB=$LIB PYTHONPATH=python:tests/tools:. python3 \
    tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py \
    --checkpoint $CKPT --prompts "$3" --reference-dir "$4" \
    --output-dir "$OUT/tokens-$2" --prompt-indices $1 --profile-mode aggregate \
    --warmups 1 --repeats $5 > "$OUT/tokens-$2/run.log" 2>&1
  echo "rc=$? $(grep -acE measured repeat $OUT/tokens-$2/run.log) reports"
  grep -aE "warmup|measured repeat" "$OUT/tokens-$2/run.log" | sed "s/; report.*//"
}
P=$ART/prompts.json
R=$ART/reference
P1024=$ART/prompts-1024.json
R1024=$ART/reference-1024
run 0 0004 "$P" "$R" "$REP"
run 1 0032 "$P" "$R" "$REP"
run 2 0064 "$P" "$R" "$REP"
run 0 1024 "$P1024" "$R1024" 2
