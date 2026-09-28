#!/usr/bin/env bash
# Two-card placement: vLLM TP2 prefill + decode. Shares one GPU queue slot.
set -u -o pipefail
cd /data/ljy/worktrees/tpsb-bf16base
export PATH=/usr/local/cuda/bin:$PATH
OUT=/data/ljy/tpsb-bf16base
LOG="$OUT/run_tp2.log"
PY=/usr/bin/python3

run() {
  local name="$1"; shift
  echo "=== $name $(date -Is) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ===" | tee -a "$LOG"
  "$@" >>"$LOG" 2>&1
  echo "$name rc=$?" | tee -a "$LOG"
}

run vllm-tp2 "$PY" scripts/benchmark/vllm_small_batch_baseline.py \
  --tp 2 --output "$OUT/vllm-tp2.json" \
  --phase prefill decode
echo "=== TP2 DONE $(date -Is) ===" | tee -a "$LOG"