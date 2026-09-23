#!/usr/bin/env bash
set -euo pipefail

search() {
    if command -v rg >/dev/null 2>&1; then
        rg -q "$1" "${@:2}"
    else
        grep -REq "$1" "${@:2}"
    fi
}

search 'struct PipelineFrontier' include/core/device_side/daemon/scheduler_daemons.cuh
search 'ClaimPipelineSource' src/core/device_side/daemon/scheduler_daemons.cu
search 'ClaimPipelineSink' src/core/device_side/daemon/scheduler_daemons.cu
search 'FetchHighestPcReady' src/core/device_side/daemon/scheduler_daemons.cu
# Step 3 replaces the temporary WorkerOP stub with SOP descriptor lookup; keep the
# Step-2 gate pinned to "there is still a program-path implementation" instead of
# the removed stub token.
search 'SopFor\(frontier\.step\.node_kind\)' src/core/device_side/daemon/scheduler_daemons.cu
# Trace ring is implemented (was STEP2_TRACE_STUB): flagged emit + shared ring types.
search 'TAPID_TEST_PIPELINE_TRACE' src/core/device_side/daemon/scheduler_daemons.cu include/core/shared/buffer_types.cuh include/core/shared/device_config.cuh
search 'EmitPipelineTrace' src/core/device_side/daemon/scheduler_daemons.cu
# Mode L traced fetch is implemented (was STEP2_MODE_L_STUB).
search 'ClaimPipelineSourceTraced' src/core/device_side/daemon/scheduler_daemons.cu
search 'MODE_L_AWAIT_TERMINAL' src/core/device_side/daemon/scheduler_daemons.cu
# B_DROPPED has a real producer (mark) + finalizer, not just the enum.
search 'DropSurplusReserved' src/core/device_side/daemon/scheduler_daemons.cu
search 'FinalizeDroppedReserved' src/core/device_side/daemon/scheduler_daemons.cu
search 'B_DROPPED' src/core/device_side/daemon/scheduler_daemons.cu
search 'TryClaimCleanBlock' src/core/device_side/daemon/scheduler_daemons.cu
search 'ReleaseIssueClaims' src/core/device_side/daemon/scheduler_daemons.cu
search 'ShouldZeroCompletedInput' src/core/device_side/daemon/scheduler_daemons.cu
search 'struct ReservedSet' include/core/shared/buffer_types.cuh
search 'work_pool_free' include/core/shared/device_config.cuh src/core/host_side/host_scheduler.cu src/core/host_side/device_agent.cu src/core/device_side/daemon/coordinate_daemons.cu src/core/device_side/daemon/scheduler_daemons.cu

# S5c: D2.10a's worker-queue rotation, WorkerQueueTarget and the rule against
# raw job_id modulo routing are all gone with the per-worker queues themselves.
# A worker is no longer routed to; it claims from whichever ScoreBoard frontier
# has work, starting at a worker-rotated board.


if ! awk '
  /__device__ void PersistentCore\(uint32_t worker_id\)/ { in_fn = 1 }
  in_fn && /d_config\.sb\[sb_idx\]/ { board = NR }
  in_fn && /in_use\.load.*!= 1u/ { live = NR }
  in_fn && /AcquireDynamicJob\(/ { acquire = NR }
  in_fn && /node_rt\[sb_idx\]\.proto/ { derive = NR }
  in_fn && /^}/ { if (in_fn) exit }
  END {
    if (!board || !live || !acquire || !derive) exit 1
    if (!(board < live && live < acquire && acquire < derive)) exit 2
  }
' src/core/device_side/worker/workers.cu; then
    echo "PersistentCore must scan live ScoreBoards, acquire a dynamic job, then clone its stage prototype" >&2
    exit 1
fi

if awk '
  /__device__ void JobIssuer\(\)/ { in_fn = 1 }
  in_fn && /WorkerQueueTarget\(j\)|try_enqueue\(|try_enqueue_waiting\(/ { bad = 1 }
  in_fn && /^}/ { if (in_fn) exit }
  END { exit bad ? 0 : 1 }
' src/core/device_side/daemon/scheduler_daemons.cu; then
    echo "S5b JobIssuer must publish stage prototypes without per-tile enqueue" >&2
    exit 1
fi

# S5c: PromoteReadyWaitingJobs is gone with the promoter daemon. What replaced
# it — RetireDynamicJob resolving dependencies at completion — is pinned by
# tests/ut/source_contracts/graph_completion_order_contract.sh and the graph runtime gate.

if ! awk '
  /__device__ void JobIssuer\(\)/ { in_fn = 1 }
  in_fn && /ClaimPipelineSource\(/ { source = NR }
  in_fn && /ClaimPipelineSink\(/ { sink = NR }
  in_fn && /InitOutBuffer\(/ { init = NR }
  in_fn && /FetchBuffer\(d_config\.term_out/ { bad_term_out = NR }
  in_fn && /^}/ { if (in_fn) exit }
  END {
    if (!source || !sink || !init) exit 1
    if (!(source < sink && sink < init)) exit 2
    if (bad_term_out) exit 3
  }
' src/core/device_side/daemon/scheduler_daemons.cu; then
    echo "JobIssuer must claim source, resolve pc_out, claim the correct sink pool, then InitOutBuffer; no unconditional term_out claim" >&2
    exit 1
fi

if ! awk '
  /__device__ bool ClaimPipelineSink/ { in_fn = 1 }
  in_fn && /frontier\.step\.flags.*STEP_FLAG_TERMINAL_META/ { flag = NR }
  in_fn && /d_config\.term_out/ { term = NR }
  in_fn && /d_config\.work_pool/ { work = NR }
  in_fn && /ReadProgramStep\(pc_out/ { bad_successor_lookup = NR }
  in_fn && /^}/ { if (in_fn) exit }
  END {
    if (!flag || !term || !work) exit 1
    if (bad_successor_lookup) exit 2
  }
' src/core/device_side/daemon/scheduler_daemons.cu; then
    echo "ClaimPipelineSink must route current-step TERMINAL_META to term_out and non-terminal output to work_pool; must not inspect successor pc_out" >&2
    exit 1
fi

if ! awk '
  /enum BufferStatus/ { in_enum = 1 }
  in_enum && /^[[:space:]]*B_DROPPED[[:space:]]*,/ { dropped = NR }
  in_enum && /^};/ { in_enum = 0 }
  END { if (!dropped) exit 1 }
' include/core/shared/buffer_types.cuh; then
    echo "BufferStatus must include concrete B_DROPPED enum value, not a TODO comment" >&2
    exit 1
fi

if ! awk '
  /struct DataBlock/ { in_struct = 1 }
  in_struct && /ScoreBoard\*[[:space:]]+bound_sb/ { bound = NR }
  in_struct && /^};/ { in_struct = 0 }
  END { if (!bound) exit 1 }
' include/core/shared/buffer_types.cuh; then
    echo "DataBlock must carry ScoreBoard* bound_sb for the bound ReservedSet ledger" >&2
    exit 1
fi

if search 'K_MAX_STUB|admission_credit_held|DeviceConfig\.credits|d_config\.credits' \
    include/core/shared/config.cuh include/core/shared/device_config.cuh include/core/shared/data_substrate.cuh \
    src/core/device_side/daemon/coordinate_daemons.cu src/core/device_side/daemon/scheduler_daemons.cu; then
    echo "Frozen Step 2 policy must not use scalar K_MAX_STUB/admission_credit_held/credits in live code" >&2
    exit 1
fi
