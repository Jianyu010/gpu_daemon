#!/bin/bash
# usage: buildlib.sh <tag> <commit>
set -e

# Machine-specific roots. Defaults are gpu_node; override to run elsewhere.
BENCH_ROOT="${TAPID_BENCH_ROOT:-/data/ljy/issue136-rework-bench}"
WT_ROOT="${TAPID_WORKTREE_ROOT:-/data/ljy/worktrees}"
REPO="${TAPID_REPO:-/data/ljy/software/gpu_daemon}"
CKPT="${TAPID_CHECKPOINT:-/data/models/Qwen3.6-27B}"
ART="${TAPID_ARTIFACTS:-/data/ljy/issue136-waitlist-scan-bench}"
TAG="$1"; REF="$2"
WT=$WT_ROOT/build-$TAG
rm -rf "$WT"
cd $REPO
git worktree prune
git worktree add -q --detach "$WT" "$REF"
cd "$WT"
PATH=/usr/local/cuda/bin:$PATH make -j24 ARCH=sm_89 tapid-pyshim > /tmp/build-$TAG.log 2>&1 || { tail -20 /tmp/build-$TAG.log; exit 1; }
cp build/libtapid_py.so $BENCH_ROOT/libs/$TAG.so
echo "$TAG $(git rev-parse --short HEAD) $(sha256sum build/libtapid_py.so | cut -c1-16)"
