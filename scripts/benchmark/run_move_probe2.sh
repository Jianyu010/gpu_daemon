#!/usr/bin/env bash
# ws-move pass 2: strided M1 (m1s), fixed M5 (+TMA via sm_90a), ThinCol2 M4, clean cap re-run.
# Run inside ONE `gpu run --gpus 1` reservation.
set -u
export PATH=/usr/local/cuda/bin:$PATH

WT=/data/ljy/worktrees/ws-move
EVID=${EVID:-/data/ljy/ws-move/run2-$(date +%H%M%S)}
mkdir -p "$EVID"

echo "=== ws-move pass2 $(date -Iseconds) ===" | tee "$EVID/header.log"
echo "GPU=$CUDA_VISIBLE_DEVICES" | tee -a "$EVID/header.log"
echo "loadavg: $(cat /proc/loadavg)" | tee -a "$EVID/header.log"

B255=$WT/build-move/move_probe
B128=$WT/build-move128/move_probe
B64=$WT/build-move64/move_probe
B90=$WT/build-move90/move_probe

run() { local tag=$1; shift; local bin=$1; shift
  echo "----- $tag: $bin $* -----" | tee -a "$EVID/run.log"
  $bin "$@" 2>&1 | tee -a "$EVID/run.log"
  echo "loadavg after $tag: $(cat /proc/loadavg)" | tee -a "$EVID/run.log"
}

run m5-cpasync $B255 m5 --ctas 132 --reps 5 --label m5-cpasync-c255
run m5-tma     $B90  m5 --ctas 132 --reps 5 --label m5-tma-sm90a
run m1s        $B255 m1s --reps 5 --label m1s-strided-c255
run m4         $B255 m4 --ctas 132 --reps 5 --label m4-thincol2-c255
run m4         $B128 m4 --ctas 132 --reps 5 --label m4-thincol2-c128
run m4         $B64  m4 --ctas 132 --reps 5 --label m4-thincol2-c64
run m1-132cta  $B128 m1 --ctas 132 --slab-mb 8192 --reps 5 --label m1-132cta-c128
run m1-1cta    $B128 m1 --ctas 1   --slab-mb 512  --reps 5 --label m1-1cta-c128
run m1-132cta  $B64  m1 --ctas 132 --slab-mb 8192 --reps 5 --label m1-132cta-c64
run m1-1cta    $B64  m1 --ctas 1   --slab-mb 512  --reps 5 --label m1-1cta-c64

echo "=== pass2 done $(date -Iseconds) ===" | tee -a "$EVID/run.log"
echo "final loadavg: $(cat /proc/loadavg)" | tee -a "$EVID/run.log"
echo "EVID=$EVID"
