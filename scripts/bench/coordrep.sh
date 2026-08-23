#!/bin/bash
# usage: coordrep.sh <rounds> <tag>:<worktree> [<tag>:<worktree> ...]
set -u

# Machine-specific roots. Defaults are gpu_node; override to run elsewhere.
BENCH_ROOT="${TAPID_BENCH_ROOT:-/data/ljy/issue136-rework-bench}"
WT_ROOT="${TAPID_WORKTREE_ROOT:-/data/ljy/worktrees}"
REPO="${TAPID_REPO:-/data/ljy/software/gpu_daemon}"
CKPT="${TAPID_CHECKPOINT:-/data/models/Qwen3.6-27B}"
ART="${TAPID_ARTIFACTS:-/data/ljy/issue136-waitlist-scan-bench}"
R="$1"; shift
for r in $(seq 1 "$R"); do
  for spec in "$@"; do
    tag="${spec%%:*}"; wt="${spec#*:}"
    cd "$wt"
    out=$(timeout 300 ./build/coord_registry_test 0 1 2 3 --all 2>&1)
    p=$(printf "%s" "$out" | grep -ac "RESULT .* PASS")
    f=$(printf "%s" "$out" | grep -ac "RESULT .* FAIL")
    names=$(printf "%s" "$out" | grep -aoE "RESULT [a-z-]+ FAIL" | sed "s/RESULT //;s/ FAIL//" | tr "\n" " ")
    echo "round $r $tag :: pass=$p fail=$f :: $names"
  done
done
