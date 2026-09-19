#!/usr/bin/env bash
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd))"
registries="$root/src/core/shared/registries.cu"
boundary="$root/tests/ut/source_contracts/core_model_boundary.sh"
host_test="$root/tests/ut/core/graph_builder_test.cu"
uniform_plan="$(sed -n '/bool UniformPlan/,/bool UniformDecode/p' "$registries")"

fail() {
    echo "phase1c5_rowreduce_contract: FAIL: $*" >&2
    exit 1
}

grep -q 'desc->shape == StageShape::RowReduce' <<<"$uniform_plan" ||
    fail "UniformPlan does not derive full-row tiling from KernelDescriptor.shape"
grep -q 'HostWorkerDescriptorFor' <<<"$uniform_plan" ||
    fail "host UniformPlan cannot resolve a registered WorkerOP descriptor"
grep -q 'WorkerDescFor' <<<"$uniform_plan" ||
    fail "device UniformPlan cannot resolve a registered WorkerOP descriptor"
if grep -qE 'kernels/op_ids\.cuh|common_op::Softmax' "$registries"; then
    fail "registries.cu still names the common Softmax vocabulary"
fi
if grep -q 'src/registries\.cu.*kernels/op_ids\.cuh' "$boundary"; then
    fail "core/model boundary still exempts registries.cu"
fi
grep -q 'TestUniformPlanUsesRegisteredDescriptorShape' "$host_test" ||
    fail "host registry audit/non-Softmax strategy regression is missing"
grep -q 'old_match == descriptor_match' "$host_test" ||
    fail "host test does not prove old/new registered SOP selection equivalence"

echo "phase1c5_rowreduce_contract: OK"
