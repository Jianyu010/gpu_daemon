#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

require() {
    local pattern=$1
    shift
    if ! grep -Eq "$pattern" "$@"; then
        echo "issue143 contract missing: $pattern in $*" >&2
        exit 1
    fi
}

require 'PlanSplitK2D' include/tapid/sop.cuh src/registries.cu
require 'DecodeSplitK2D' include/tapid/sop.cuh src/registries.cu
require 'stage_k_slices\[stage\]' src/scheduler_daemons.cu
require 'ctx\.k_slice[[:space:]]*=[[:space:]]*\(uint16_t\)\(j\.job_id / base_jobs\)' include/tapid/worker_op.cuh
require '#define TAPID_MLP_SPLIT_K 8' tests/qwen27b_sops/mlp_sop.cu
require 'kProductionSplitK' tests/qwen27b_sops/mlp_sop.cu
require 'stage\[2\]\.directive[[:space:]]*=[[:space:]]*DirectiveType::SplitK' tests/qwen27b_sops/mlp_sop.cu
require 'stage\[2\]\.dep[[:space:]]*=[[:space:]]*StageDependency::FullBarrier' tests/qwen27b_sops/mlp_sop.cu
require 'stage\[3\]\.func[[:space:]]*=[[:space:]]*qwen27b::op::SplitKReduce' tests/qwen27b_sops/mlp_sop.cu
require 'for \(uint32_t slice = 0u; slice < n_slices; slice\+\+\)' tests/qwen27b_ops/split_k_reduce_workerop.cu
require 'partial_row' tests/qwen27b_ops/down_accum_workerop.cu tests/qwen27b_ops/split_k_reduce_workerop.cu
if grep -q 'DenseWeight role word conflicts with SplitK' src/registries.cu; then
    echo "issue143 contract: DenseWeight SplitK must use the reserved high role byte" >&2
    exit 1
fi

echo "issue143 split-K source contracts: PASS"
