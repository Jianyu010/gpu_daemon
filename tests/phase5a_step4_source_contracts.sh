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
search 'struct KernelExtent' include/tapid/worker_op.cuh
search 'ApplyDimRule' include/tapid/worker_op.cuh
search 'uint32_t[[:space:]]+K' include/tapid/worker_op.cuh
search 'uint32_t[[:space:]]+N' include/tapid/worker_op.cuh
search 'emit_row' include/tapid/worker_op.cuh
search 'out_ref_for_device' include/tapid/worker_op.cuh
search 'set_route' include/tapid/worker_op.cuh
search 'route' include/tapid/worker_op.cuh

# FFN is the first real WorkerOP client and dogfoods only public SDK headers.
search '#include "tapid/worker_op.cuh"' src/kernels/expert_ffn.cu
search 'GateUpSwiGLUBody' src/kernels/expert_ffn.cu include/kernels/expert_ffn.cuh
search 'DownBody' src/kernels/expert_ffn.cu include/kernels/expert_ffn.cuh
search 'REGISTER_WORKER_OP\(gate_up_swiglu' src/kernels/expert_ffn.cu
search 'REGISTER_WORKER_OP\(down' src/kernels/expert_ffn.cu
reject 'scheduler_daemons\.cuh|device_config\.cuh|sop_registry\.cuh|workers\.cuh' src/kernels/expert_ffn.cu

# Worker-side semantic expert lookup leaves the worker entirely; JobIssuer's
# ResolveExpertWeightById is the only expert-map resolve on the issue path.
reject 'FindExpertById' src/workers.cu include/workers.cuh
search 'ResolveExpertWeightById' src/scheduler_daemons.cu

# LegacySquare descriptors must never reshape the issue grid (grid = token extent);
# only Identity/GemmLike descriptor rules may. Guards the 4096-vs-64-tiles regression.
search 'LegacySquare' src/scheduler_daemons.cu

# Scheduler uses per-stage descriptor extents, not one hardcoded square tile count.
search 'ComputeStageExtent' src/scheduler_daemons.cu
search 'stage_n_tiles\[MAX_PIPELINE_STAGES\]' src/scheduler_daemons.cu
search 'stage_n_tiles\[stage\]' src/scheduler_daemons.cu
search 'stage_rows_logical\[stage\]' src/scheduler_daemons.cu
search 'ApplyDimRule' src/scheduler_daemons.cu
search 'stage_jobs_expected\[stage\].*stage_n_tiles\[stage\]' src/scheduler_daemons.cu

# Dedicated Step-4 gates exist.
search '^workerop-test:' Makefile
search '^test-phase5a-step4-source-contracts:' Makefile
test -f tests/workerop_test.cu

echo "phase5a step4 source contracts: OK"
