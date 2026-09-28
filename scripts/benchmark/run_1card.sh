#!/usr/bin/env bash
# One-card placement: step-0 GEMM ceilings, HF BF16 prefill + greedy first
# token, then vLLM TP1 prefill/decode/sanity. Shares one GPU queue slot.
set -u -o pipefail
cd /data/ljy/worktrees/tpsb-bf16base
export PATH=/usr/local/cuda/bin:$PATH
OUT=/data/ljy/tpsb-bf16base
LOG="$OUT/run_1card.log"
PY=/usr/bin/python3

run() {
  local name="$1"; shift
  echo "=== $name $(date -Is) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ===" | tee -a "$LOG"
  "$@" >>"$LOG" 2>&1
  echo "$name rc=$?" | tee -a "$LOG"
}

run gemm-ceiling "$PY" scripts/benchmark/gemm_ceiling.py \
  --output "$OUT/gemm-ceiling.json"
run hf-bf16-prefill "$PY" scripts/benchmark/hf_bf16_prefill.py \
  --output-dir "$OUT/hf-bf16" --tokens 4 32 64 1024 \
  --warmups 3 --repeats 3 \
  --first-token-output "$OUT/hf-bf16-greedy-first-token.json"
run vllm-tp1 "$PY" scripts/benchmark/vllm_small_batch_baseline.py \
  --tp 1 --output "$OUT/vllm-tp1.json" \
  --hf-first-token-file "$OUT/hf-bf16-greedy-first-token.json"
echo "=== 1CARD DONE $(date -Is) ===" | tee -a "$LOG"