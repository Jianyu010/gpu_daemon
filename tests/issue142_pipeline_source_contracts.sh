#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "[FAIL] $1" >&2
    exit 1
}

helper=include/auxiliary.cuh
sites=(
    src/kernels/gemm.cu
    include/kernels/expert_ffn.cuh
    tests/qwen27b_ops/down_accum_workerop.cu
    tests/qwen27b_ops/dense_gemm_workerop.cu
    tests/qwen27b_ops/fa_out_proj_accum.cu
    tests/qwen27b_ops/gdn_input_proj.cu
    tests/qwen27b_ops/gdn_out_proj_accum.cu
    tests/qwen27b_ops/qkv_proj.cu
)

grep -q 'struct PrefetchedTile' "$helper" ||
    fail "the register-held next-tile buffer is missing"
grep -q 'PrefetchTile' "$helper" ||
    fail "the next tile must be loaded before current-tile compute"
grep -q 'CommitPrefetchedTile' "$helper" ||
    fail "prefetched registers must be committed after current-tile compute"

for site in "${sites[@]}"; do
    grep -q 'PrefetchTile' "$site" ||
        fail "$site does not prefetch the next K tile"
    grep -q 'CommitPrefetchedTile' "$site" ||
        fail "$site does not commit the held tile after accumulation"
done

if grep -q '99 \* 1024' src/device_agent.cu; then
    fail "the persistent launch must not reserve the device ceiling"
fi
if grep -q '2u \* EXPERT_FFN_.*_SMEM_BYTES_1BUF' include/kernels/expert_ffn.cuh; then
    fail "Phase 1 must retain the single-buffer shared-memory footprint"
fi

echo "issue142 pipeline source contracts: PASS"
