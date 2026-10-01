#!/bin/bash
# Usage (inside ONE gpu run reservation):
#   gpu run --gpus 1 --wait 1d --timeout 3h --note "wo-handoff ..." -- \
#     env WO_RUN=4 scripts/benchmark/wo_handoff_run.sh
# Needs build-base/ and build-marks/ (make ARCH=sm_89 BUILD_DIR=build-marks NVCC="nvcc -DTAPID_WO_MARKS" tapid-pyshim).
# W1 main run (one gpu run reservation, fresh process per config):
#  1. capture K=1 T=1 (marks lib)
#  2. overhead: sb_bench base vs marks x3 interleaved (base, marks, base, marks, ...)
#  3. capture K=1 T=4, K=4 T=4 (marks lib)
cd ${WO_WORKTREE:-/data/ljy/worktrees/wo-handoff}
export PYTHONPATH=$PWD:$PWD/python
E=${WO_EVIDENCE:-/data/ljy/wo-handoff}; RUN=${WO_RUN:-}
REF=/data/ljy/sb/base/ref
mkdir -p $E/ovh$RUN $E/cap$RUN
stamp() { echo "=== $1 $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES load $(cut -d" " -f1-3 /proc/loadavg)"; }
stamp main-start
nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader
cap() { # tag tokens k
  stamp "cap-$1-start"
  python3 scripts/benchmark/wo_handoff_capture.py --lib build-marks/libtapid_py.so --ref-dir $REF \
    --out $E/cap$RUN/$1 --tag $1 --tokens $2 --k $3 --requests 6 --warmups 2 > $E/cap$RUN/$1.log 2>&1
  echo "cap $1 rc=$?"; tail -2 $E/cap$RUN/$1.log; stamp "cap-$1-end"
}
ovh() { # arm rep
  stamp "ovh-$1-$2-start"
  python3 scripts/benchmark/sb_bench.py --lib build-$1/libtapid_py.so --ref-dir $REF \
    --k1-tokens 1 4 --k1-repeats 5 --k4-tokens 4 --k4-repeats 5 \
    --output $E/ovh$RUN/$1-$2.json --tag $1-$2 > $E/ovh$RUN/$1-$2.log 2>&1
  echo "ovh $1-$2 rc=$?"; grep -E "SUMMARY|all_bit" $E/ovh$RUN/$1-$2.log; stamp "ovh-$1-$2-end"
}
cap k1t1 1 1
for i in 1 2 3; do ovh base $i; ovh marks $i; done
cap k1t4 4 1
cap k4t4 4 4
stamp main-end
