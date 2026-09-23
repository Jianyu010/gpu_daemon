#!/usr/bin/env bash
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd))"
registries="$root/src/core/shared/registries.cu"
boundary="$root/tests/ut/source_contracts/core_model_boundary.sh"
tiling="$root/include/tapid/tiling.cuh"
stage_tiling="$root/include/tapid/stage_tiling.cuh"
host_test="$root/tests/ut/core/graph_builder_test.cu"

fail() {
    echo "phase1c5_rowreduce_contract: FAIL: $*" >&2
    exit 1
}

# The legacy tile-strategy-plane "UniformPlan" built-in was deleted on purpose
# (PR #183). The invariant it protected survives in the SOP-owned tiling path:
# a StageShape::RowReduce stage must get full-width tiles derived from the
# declared stage shape — never a partial-width rectangle and never an op-name
# allowlist.

# DefaultStageTiling is the surviving default StageTilingFn (the SopTiling
# policy every SOP falls back to). Its RowReduce branch keys off query.shape,
# not the WorkerOP id, and emits one full-width tile per row tile.
grep -q 'case StageShape::RowReduce:' "$tiling" ||
    fail "surviving DefaultStageTiling does not branch on StageShape::RowReduce"
grep -q 'TileChoice{128u, query\.cols}' "$tiling" ||
    fail "surviving DefaultStageTiling does not emit full-width RowReduce tiles"

# ResolveStageShape must keep enforcing the same invariant: a partial-width
# RowReduce tile choice is rejected, so full-row tiling cannot silently regress.
grep -q 'shape == StageShape::RowReduce' "$stage_tiling" ||
    fail "ResolveStageShape no longer validates RowReduce tile width"
# The width rule itself lives in the shared ReductionWidthFits predicate, which
# both ResolveStageShape and TileChoiceFitsWorker call.
grep -q '!ReductionWidthFits(reduction_width, cols, choice\.tile_cols)' "$stage_tiling" ||
    fail "ResolveStageShape no longer delegates RowReduce width to ReductionWidthFits"
grep -q 'if (reduction_width == 0u) return tile_cols == cols;' "$stage_tiling" ||
    fail "ReductionWidthFits no longer rejects partial-width legacy RowReduce tiles"
grep -q 'return tile_cols % reduction_width == 0u;' "$stage_tiling" ||
    fail "ReductionWidthFits no longer enforces reduction-unit alignment"

# The host-side regression still proves RowReduce collapses to a single
# full-width completion column, derived from the stage shape alone.
grep -q 'TestLegacyGeometryUsesStageShape' "$host_test" ||
    fail "host test no longer exercises shape-derived full-row geometry"
grep -q 'completion_cols == 1u' "$host_test" ||
    fail "host test no longer proves RowReduce is a single full-width column group"

if grep -qE 'kernels/op_ids\.cuh|common_op::Softmax' "$registries"; then
    fail "registries.cu still names the common Softmax vocabulary"
fi
if grep -q 'src/registries\.cu.*kernels/op_ids\.cuh' "$boundary"; then
    fail "core/model boundary still exempts registries.cu"
fi

echo "phase1c5_rowreduce_contract: OK"
