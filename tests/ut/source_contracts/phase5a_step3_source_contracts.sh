#!/usr/bin/env bash
# Phase 5a · Step 3 — source/ABI contracts (Gate A; local, no GPU).
set -euo pipefail

search() {
    if command -v rg >/dev/null 2>&1; then
        rg -q "$1" "${@:2}"
    else
        grep -REq "$1" "${@:2}"
    fi
}

absent() {
    if command -v rg >/dev/null 2>&1; then
        ! rg -q "$1" "${@:2}"
    else
        ! grep -REq "$1" "${@:2}"
    fi
}

# --- The Step-2 program stub is gone; the SOP registry path exists. ---
absent 'STEP3_WORKEROP_STUB' src/core/device_side/daemon/scheduler_daemons.cu || {
    echo "JobIssuer still carries the STEP3_WORKEROP_STUB legacy program wheel" >&2; exit 1; }
search 'SopFor\(frontier\.step\.node_kind\)' src/core/device_side/daemon/scheduler_daemons.cu
search 'D_SOP_NOT_AVAILABLE' src/core/device_side/daemon/scheduler_daemons.cu include/core/shared/auxiliary.cuh
search 'D_SOP_UNSUPPORTED' src/core/device_side/daemon/scheduler_daemons.cu include/core/shared/auxiliary.cuh
search 'ResolveStageShape' src/core/device_side/daemon/scheduler_daemons.cu
search 'DecodeStageJob' src/core/device_side/daemon/scheduler_daemons.cu
absent 'TileStrategyFor' src/core/device_side/daemon/scheduler_daemons.cu || {
    echo "JobIssuer must derive jobs arithmetically, not through a tile-strategy registry" >&2; exit 1; }
absent 'stage_tile_strategy|stage_tile_plan|RectTopologyValidator' src/core/device_side/daemon/scheduler_daemons.cu || {
    echo "JobIssuer still carries legacy tile-strategy planning state" >&2; exit 1; }
absent 'ROW_DIM_PER_BLOCK.*stage_tile' src/core/device_side/daemon/scheduler_daemons.cu || {
    echo "JobIssuer still derives tile grids from worker constants" >&2; exit 1; }
# Interior buffers come from the bound ReservedSet, and since the colouring
# owns them the issuer BINDS by colour instead of claiming by scan. Release is
# unchanged: CleanupTail returns the whole set at the SOP boundary.
search 'BindNodeWorkSlabs' src/core/device_side/daemon/scheduler_daemons.cu
search 'BuildGraphSlabTable' src/core/device_side/daemon/scheduler_daemons.cu
search 'ReleaseScratchToSpare' src/core/device_side/daemon/scheduler_daemons.cu
absent 'ClaimScratchFromReserved' src/core/device_side/daemon/scheduler_daemons.cu || {
    echo "the ping-pong scratch claim is gone; the colouring binds interior buffers" >&2; exit 1; }

# --- Registry separation: SopFor lives outside WorkerDispatch/func_registry. ---
search 'SopFor' include/core/shared/sop_registry.cuh
absent 'SopFor' include/core/device_side/worker/func_registry.cuh || {
    echo "SOP lookup must not be folded into WorkerDispatch (func_registry.cuh)" >&2; exit 1; }
search 'struct SopLookup' include/core/shared/buffer_types.cuh
search 'FuncType func' include/core/shared/buffer_types.cuh   # StageDirective.func stays a FuncType

# --- JobIssuer program path resolves the SOP BEFORE issue; missing SOP errors explicitly. ---
if ! awk '
  /__device__ void JobIssuer\(\)/ { in_fn = 1 }
  in_fn && /SopFor\(frontier\.step\.node_kind\)/ { resolve = NR }
  in_fn && /D_SOP_NOT_AVAILABLE/ { err = NR }
  in_fn && /sop->n_stages/ { snapshot = NR }
  in_fn && /^}/ && resolve { exit }
  END {
    if (!resolve || !err || !snapshot) exit 1
    if (!(resolve < snapshot)) exit 2
  }
' src/core/device_side/daemon/scheduler_daemons.cu; then
    echo "JobIssuer must resolve SopFor(node_kind) before building the stage snapshot, with an explicit SOP-not-available error" >&2
    exit 1
fi

# --- Program-path operands come from the colour table; the legacy work-pool
#     ring survives ONLY on the no-program (startup PipelineDescriptor) branch,
#     which is reached only when the colour lookup produced nothing. ---
absent 'sop_scratch_mat' src/core/device_side/daemon/scheduler_daemons.cu || {
    echo "the stage %% n_pingpong operand path is gone; operands are a colour lookup" >&2; exit 1; }
if ! awk '
  /__device__ void JobIssuer\(\)/ { in_fn = 1 }
  in_fn && /graph_in != nullptr/ { colour_in = NR }
  in_fn && /graph_out != nullptr/ { colour_out = NR }
  in_fn && /work_pool\[\(stage - 1u\) % d_config\.work_pool_size\]/ { legacy_in = NR }
  in_fn && /work_pool\[stage % d_config\.work_pool_size\]/ { legacy_out = NR }
  END {
    if (!colour_in || !colour_out || !legacy_in || !legacy_out) exit 1
    if (!(colour_in < legacy_in && colour_out < legacy_out)) exit 2
  }
' src/core/device_side/daemon/scheduler_daemons.cu; then
    echo "JobIssuer must resolve operands from the colour table first; the work-pool ring is the no-graph fallback only" >&2
    exit 1
fi

# --- Developer TUs stay on the public SDK surface. ---
search '#include "tapid/sop.cuh"' tests/st/core/sop_test_sops.cu models/sop/common/builtin_sops.cu
search 'REGISTER_SOP\(' tests/st/core/sop_test_sops.cu models/sop/common/builtin_sops.cu
search 'REGISTER_WORKER_OP\(' tests/st/core/sop_test_sops.cu models/sop/common/builtin_sops.cu
for tu in tests/st/core/sop_test_sops.cu models/sop/common/builtin_sops.cu; do
    if grep -nE '#include "(scheduler_daemons|sop_registry|func_registry|device_config|data_substrate|host_scheduler|coordinate_daemons)' "$tu"; then
        echo "developer TU $tu includes a private core header" >&2; exit 1
    fi
done

# --- Job operand ABI + descriptor types landed; ABI stays static-table friendly. ---
# Operands are UNTYPED as of issue #71: the element type is carried by Job.in_dtype /
# wt_dtype / out_dtype, not by the pointer. This gate previously pinned `const float*`
# and correctly failed the change that erased it -- re-pinned here, deliberately, so
# the next silent retyping still trips.
search 'const void\*  in\[MAX_JOB_INPUTS\]' include/core/shared/buffer_types.cuh
search 'const void\*  wt\[MAX_JOB_WEIGHTS\]' include/core/shared/buffer_types.cuh
search 'DType in_dtype' include/core/shared/buffer_types.cuh
search 'DType wt_dtype\[MAX_JOB_WEIGHTS\]' include/core/shared/buffer_types.cuh
search 'DType out_dtype' include/core/shared/buffer_types.cuh
search 'transpose_b' include/core/shared/buffer_types.cuh
search 'sizeof\(Job\) <= 128' include/core/shared/buffer_types.cuh
search 'struct SOP' include/core/shared/buffer_types.cuh
search 'enum class FetchRule' include/core/shared/buffer_types.cuh
search 'enum class FanoutRule' include/core/shared/buffer_types.cuh
search 'enum class WeightSource' include/core/shared/buffer_types.cuh
search 'enum class JobHandlerMode' include/core/shared/buffer_types.cuh
search 'enum class OutputPcPolicy' include/core/shared/buffer_types.cuh
search 'struct CombineRule' include/core/shared/buffer_types.cuh
search 'MAX_BLOCK_CLASS' include/core/shared/sop_registry.cuh

# --- Step-2 touch is bounded: demand now reads declared SOP block-sets; the
#     Step-2 validator/seqlock/reservation machinery is otherwise untouched. ---
search 'SopWorkDemand' include/core/shared/pipeline_validate.cuh src/core/shared/registries.cu
search 'SopRegistered' include/core/shared/pipeline_validate.cuh src/core/shared/registries.cu
search 'ValidateAndUnrollProgram' include/core/shared/pipeline_validate.cuh
search 'ReservedSet' src/core/device_side/daemon/scheduler_daemons.cu

# --- Registration-time envelope validation is real and unit-testable. ---
search 'ValidateSopEnvelope' src/core/shared/registries.cu include/tapid/registry.cuh tests/st/core/sop_test.cu

# --- Registrar slice: shared mechanism + per-device upload before daemon launch. ---
search 'InitRegistries' src/core/shared/registries.cu src/core/host_side/host_scheduler.cu include/tapid/registry.cuh
search 'cudaMemcpyToSymbol\(g_sop_table' src/core/shared/registries.cu
search 'cudaMemcpyFromSymbol' include/tapid/worker_op.cuh

echo "phase5a step3 source contracts: OK"
