#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "[FAIL] $1" >&2
    exit 1
}

helper=tools/tile_staging.cuh
sites=(
    models/workerop/common/gemm.cu
    models/workerop/common/expert_ffn.cuh
    models/workerop/qwen3_6_27b_dense/down_accum_workerop.cu
)

grep -q 'AsyncStageBTile' "$helper" ||
    fail "the direct global-to-shared B-tile stage is missing"
grep -q '__pipeline_memcpy_async' "$helper" ||
    fail "the pipeline must emit a real asynchronous global-to-shared copy"
grep -q '__pipeline_commit' "$helper" ||
    fail "the asynchronous stage must commit each K-tile group"
grep -q '__pipeline_wait_prior' "$helper" ||
    fail "the consumer must explicitly wait for the required stage"
grep -q '#define TAPID_STAGE_UNROLL 8' "$helper" ||
    fail "the post-pipeline depth sweep selected U=8"

for site in "${sites[@]}"; do
    grep -q 'AsyncStageBTile' "$site" ||
        fail "$site does not asynchronously stage the next B tile"
done

if grep -q '99 \* 1024' src/core/host_side/device_agent.cu; then
    fail "the persistent launch must not reserve the device ceiling"
fi
echo "issue142 pipeline source contracts: PASS"
