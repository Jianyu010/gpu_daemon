#!/bin/bash
# Live-ScoreBoard bitmask A/B (one gpu run reservation, fresh process per config):
#  1. captures with marks: k1t1, k4t4 for marks vs marksmask (interleaved)
#  2. production sb_bench base vs mask x3 interleaved (K=1 T=1/4/16/64, K=4 T=4/32)
# Needs build-{base,<mask>,marks,marks<mask>}/libtapid_py.so (see /data/ljy/wo-livemask/build.sh).
# Env: WO_RUN (evidence subdir), WO_MASK (mask build suffix, default mask), WO_ARMS (A/B arms).
# run1 (2026-10-02 01:13, GPU 1) used the original script with evidence directly in /data/ljy/wo-livemask/{cap,ab}.
cd ${WO_WORKTREE:-/data/ljy/worktrees/wo-livemask}
export PYTHONPATH=$PWD:$PWD/python
E=${WO_EVIDENCE:-/data/ljy/wo-livemask}/${WO_RUN:-run1}; REF=/data/ljy/sb/base/ref
mkdir -p $E/cap $E/ab
stamp() { echo "=== $1 $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES load $(cut -d" " -f1-3 /proc/loadavg)"; }
stamp start
cap() { # lib tag tokens k
  stamp "cap-$2-start"
  python3 scripts/benchmark/wo_handoff_capture.py --lib build-$1/libtapid_py.so --ref-dir $REF \
    --out $E/cap/$2 --tag $2 --tokens $3 --k $4 --requests 6 --warmups 2 > $E/cap/$2.log 2>&1
  echo "cap $2 rc=$?"; tail -2 $E/cap/$2.log
}
ab() { # arm rep
  stamp "ab-$1-$2-start"
  python3 scripts/benchmark/sb_bench.py --lib build-$1/libtapid_py.so --ref-dir $REF \
    --k1-tokens 1 4 16 64 --k1-repeats 5 --k4-tokens 4 32 --k4-repeats 5 \
    --output $E/ab/$1-$2.json --tag $1-$2 > $E/ab/$1-$2.log 2>&1
  echo "ab $1-$2 rc=$?"; grep -E "all_bit" $E/ab/$1-$2.log | tail -1
}
MASK=${WO_MASK:-mask}; ARMS=${WO_ARMS:-"base $MASK"}
cap marks marks-k1t1 1 1; cap marks$MASK marks$MASK-k1t1 1 1
cap marks marks-k4t4 4 4; cap marks$MASK marks$MASK-k4t4 4 4
for i in 1 2 3; do for a in $ARMS; do ab $a $i; done; done
stamp end
