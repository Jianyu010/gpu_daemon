#!/bin/bash
# Interleaved A/B: arms are rotated round-robin inside ONE reservation, so
# external tenant drift (issue #65) hits every arm equally.
# usage: runint.sh <group> <tokidx> <rounds> <tag>=<lib> ...
set -u

# Machine-specific roots. Defaults are gpu_node; override to run elsewhere.
BENCH_ROOT="${TAPID_BENCH_ROOT:-/data/ljy/issue136-rework-bench}"
WT_ROOT="${TAPID_WORKTREE_ROOT:-/data/ljy/worktrees}"
REPO="${TAPID_REPO:-/data/ljy/software/gpu_daemon}"
CKPT="${TAPID_CHECKPOINT:-/data/models/Qwen3.6-27B}"
ART="${TAPID_ARTIFACTS:-/data/ljy/issue136-waitlist-scan-bench}"
GRP="$1"; IDX="$2"; ROUNDS="$3"; shift 3
ARMS=("$@")
N=${#ARMS[@]}
# Harness tree: any checkout with the python/ + tests/tools/ runners. Only the
# LIBRARY varies between arms, never the harness.
WT="${TAPID_HARNESS_TREE:-$REPO}"
ROOT=$BENCH_ROOT/$GRP
PROMPTS=${PROMPTS:-$ART/prompts.json}
REFDIR=${REFDIR:-$ART/reference}
TMO=${TMO:-180m}
ARMTMO=${ARMTMO:-420}
CMD=""
for ((r=0;r<ROUNDS;r++)); do
  for ((k=0;k<N;k++)); do
    spec="${ARMS[$(( (k+r) % N ))]}"
    TAG="${spec%%=*}"; LIB="${spec#*=}"
    OUT=$ROOT/$TAG/idx-$IDX/round-$r
    mkdir -p "$OUT"
    CMD="$CMD
echo \"===ROUND $r ARM $TAG \$(cut -d\\  -f1 /proc/loadavg)===\"
SECONDS=0
timeout --signal=KILL ${ARMTMO}s env TAPID_PY_LIB=$LIB PYTHONPATH=python:tests/tools:. python3 \
  tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py \
  --checkpoint $CKPT --prompts $PROMPTS --reference-dir $REFDIR \
  --output-dir $OUT --prompt-indices $IDX --profile-mode off --warmups 1 --repeats 1 \
  > $OUT/run.log 2>&1
rc=\$?
grep -aE \"warmup|measured repeat|ERROR|Traceback|DAEMON ENQUEUE FAILURE|invariant|CUDA error|assert\" $OUT/run.log | tail -20
echo \"===DONE $TAG round $r rc=\$rc elapsed=\${SECONDS}s===\"
"
  done
done
ARMTMO=$ARMTMO gpu run --gpus 1 --wait 60m --timeout $TMO --note "issue136 rework interleaved $GRP idx$IDX" -- bash -lc "cd $WT
$CMD"
echo "=== INTERLEAVED MEDIANS $GRP idx-$IDX ==="
python3 - "$ROOT" "$IDX" <<"PY"
import json,glob,sys,statistics,os
root,idx=sys.argv[1],sys.argv[2]
for tag in sorted(os.listdir(root)):
    fs=sorted(glob.glob(f"{root}/{tag}/idx-{idx}/round-*/*.json"))
    if not fs: continue
    ws=[];ok=True;rr=set()
    for f in fs:
        j=json.load(open(f)); ws.append(j["wall_seconds"])
        ok = ok and j["correctness"]["ok"]; rr.add(round(j["correctness"]["rel_rms"],9))
    print(f"{tag:12s} n={len(ws)} median={statistics.median(ws):.4f} "
          f"min={min(ws):.4f} max={max(ws):.4f} "
          f"spread={100*(max(ws)-min(ws))/statistics.median(ws):.1f}% "
          f"correct={ok} rel_rms={sorted(rr)}")
PY
