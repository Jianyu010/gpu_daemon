#!/usr/bin/env bash
set -euo pipefail

search() {
  local pattern="$1"; shift
  if command -v rg >/dev/null 2>&1; then
    rg -q "$pattern" "$@" || {
      echo "missing pattern: $pattern in $*" >&2
      exit 1
    }
  else
    grep -REq "$pattern" "$@" || {
      echo "missing pattern: $pattern in $*" >&2
      exit 1
    }
  fi
}

reject() {
  local pattern="$1"; shift
  if command -v rg >/dev/null 2>&1; then
    if rg -q "$pattern" "$@"; then
      echo "forbidden pattern: $pattern in $*" >&2
      exit 1
    fi
  elif grep -REq "$pattern" "$@"; then
    echo "forbidden pattern: $pattern in $*" >&2
    exit 1
  fi
}

# Public Computation SDK ABI.
search 'enum class KernelDimRule' include/tapid/worker_op.cuh
search 'KernelDimRule[[:space:]]+dim_rule' include/tapid/worker_op.cuh
search 'enum class WeightExtentRule' include/tapid/worker_op.cuh
search 'WeightExtentRule[[:space:]]+weight_extent' include/tapid/worker_op.cuh
search 'UsesStandardGemmWeightExtent' include/tapid/worker_op.cuh src/core/device_side/daemon/scheduler_daemons.cu
search 'struct KernelExtent' include/tapid/worker_op.cuh
search 'ApplyDimRule' include/tapid/worker_op.cuh
search 'uint32_t[[:space:]]+K' include/tapid/worker_op.cuh
search 'uint32_t[[:space:]]+N' include/tapid/worker_op.cuh
search 'emit_row' include/tapid/worker_op.cuh
search 'out_ref_for_device' include/tapid/worker_op.cuh
search 'set_route' include/tapid/worker_op.cuh
search 'route' include/tapid/worker_op.cuh

# FFN is the first real WorkerOP client and dogfoods only public SDK headers.
search '#include "tapid/worker_op.cuh"' models/workerop/common/expert_ffn.cu
search 'GateUpSwiGLUBody' models/workerop/common/expert_ffn.cu models/workerop/common/expert_ffn.cuh
search 'DownBody' models/workerop/common/expert_ffn.cu models/workerop/common/expert_ffn.cuh
search 'REGISTER_WORKER_OP\(gate_up_swiglu' models/workerop/common/expert_ffn.cu
search 'REGISTER_WORKER_OP\(down' models/workerop/common/expert_ffn.cu
reject 'scheduler_daemons\.cuh|device_config\.cuh|sop_registry\.cuh|workers\.cuh' models/workerop/common/expert_ffn.cu

# Worker-side semantic expert lookup leaves the worker entirely; JobIssuer's
# ResolveExpertWeightById is the only expert-map resolve on the issue path.
reject 'FindExpertById' src/core/device_side/worker/workers.cu include/core/device_side/worker/workers.cuh
search 'ResolveExpertWeightById' src/core/device_side/daemon/scheduler_daemons.cu

# No fixed-square descriptor mode: stage extents are runtime-derived once by
# JobIssuer, then BuildTileCtx copies the stamped layout.
reject 'LegacySquare' include/tapid/worker_op.cuh src/core/device_side/daemon/scheduler_daemons.cu models/sop/common/builtin_sops.cu
search 'ctx\.K = j\.inner_dim' include/tapid/worker_op.cuh
search 'ctx\.in_stride  = j\.input_stride' include/tapid/worker_op.cuh

# Scheduler uses per-stage descriptor extents, not one hardcoded square tile count.
search 'ComputeStageExtent' src/core/device_side/daemon/scheduler_daemons.cu
search 'stage_n_tiles\[MAX_PIPELINE_STAGES\]' src/core/device_side/daemon/scheduler_daemons.cu
search 'stage_n_tiles\[stage\]' src/core/device_side/daemon/scheduler_daemons.cu
search 'stage_runtime_shape\[stage\]' src/core/device_side/daemon/scheduler_daemons.cu
search 'ApplyDimRule' src/core/device_side/daemon/scheduler_daemons.cu
# The per-stage job counts come from the resolved shape and sum to the board's
# expected job count. (They used to also seed a per-stage expected counter;
# that counter was the promoter's readiness input and went with it.)
search 'n_jobs_total \+= stage_n_tiles\[s\]' src/core/device_side/daemon/scheduler_daemons.cu

# Dedicated Step-4 gates exist.
search '^workerop-test:' Makefile
search '^test-phase5a-step4-source-contracts:' Makefile
test -f tests/ut/core/workerop_test.cu

echo "phase5a step4 source contracts: OK"
