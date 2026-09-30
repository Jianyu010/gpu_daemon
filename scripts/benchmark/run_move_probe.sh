#!/usr/bin/env bash
# ws-move: standalone data-movement sweep (M1-M6) across three register-cap builds.
# Run inside ONE `gpu run --gpus 1` reservation. Fresh process per (mode, cap, cta-count).
set -u
export PATH=/usr/local/cuda/bin:$PATH

WT=/data/ljy/worktrees/ws-move
EVID=${EVID:-/data/ljy/ws-move/run-$(date +%H%M%S)}
mkdir -p "$EVID"

echo "=== ws-move sweep $(date -Iseconds) ===" | tee "$EVID/header.log"
echo "GPU=$CUDA_VISIBLE_DEVICES" | tee -a "$EVID/header.log"
echo "loadavg: $(cat /proc/loadavg)" | tee -a "$EVID/header.log"
echo "slab default: m1-1cta=512MB, m1-132cta=8192MB, m3=4096MB" | tee -a "$EVID/header.log"

B255=$WT/build-move/move_probe
B128=$WT/build-move128/move_probe
B64=$WT/build-move64/move_probe

run() { # $1 tag  $2 binary  $3... args
  local tag=$1; shift
  local bin=$1; shift
  echo "----- $tag: $bin $* -----" | tee -a "$EVID/run.log"
  $bin "$@" 2>&1 | tee -a "$EVID/run.log"
  echo "loadavg after $tag: $(cat /proc/loadavg)" | tee -a "$EVID/run.log"
}

# ---- cap 255 (default) ----
run m1-1cta   $B255 m1 --ctas 1   --slab-mb 512  --reps 5 --label m1-1cta-c255
run m1-132cta $B255 m1 --ctas 132 --slab-mb 8192 --reps 5 --label m1-132cta-c255
run m2        $B255 m2 --reps 5 --label m2-c255
run m3        $B255 m3 --ctas 132 --slab-mb 4096 --reps 5 --label m3-c255
run m5        $B255 m5 --ctas 132 --reps 5 --label m5-c255
run m6        $B255 m6 --reps 5 --label m6-c255
run m4        $B255 m4 --ctas 132 --slab-mb 4096 --reps 5 --label m4-c255

# ---- cap 128 ----
run m1-132cta $B128 m1 --ctas 132 --slab-mb 8192 --reps 5 --label m1-132cta-c128
run m1-1cta   $B128 m1 --ctas 1   --slab-mb 512  --reps 5 --label m1-1cta-c128
run m4        $B128 m4 --ctas 132 --slab-mb 4096 --reps 5 --label m4-c128

# ---- cap 64 ----
run m1-132cta $B64  m1 --ctas 132 --slab-mb 8192 --reps 5 --label m1-132cta-c64
run m1-1cta   $B64  m1 --ctas 1   --slab-mb 512  --reps 5 --label m1-1cta-c64
run m4        $B64  m4 --ctas 132 --slab-mb 4096 --reps 5 --label m4-c64

echo "=== sweep done $(date -Iseconds) ===" | tee -a "$EVID/run.log"
echo "final loadavg: $(cat /proc/loadavg)" | tee -a "$EVID/run.log"
echo "EVID=$EVID"
