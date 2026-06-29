#!/usr/bin/env bash
set -euo pipefail

search() {
    if command -v rg >/dev/null 2>&1; then
        rg -q "$1" "${@:2}"
    else
        grep -REq "$1" "${@:2}"
    fi
}

search 'struct PipelineFrontier' src/scheduler_daemons.cu
search 'ClaimPipelineSource' src/scheduler_daemons.cu
search 'ClaimPipelineSink' src/scheduler_daemons.cu
search 'FetchHighestPcReady' src/scheduler_daemons.cu
search 'STEP3_WORKEROP_STUB' src/scheduler_daemons.cu
search 'STEP2_TRACE_STUB' src/scheduler_daemons.cu
search 'STEP2_MODE_L_STUB' src/scheduler_daemons.cu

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
' src/scheduler_daemons.cu; then
    echo "JobIssuer must claim source, resolve pc_out, claim the correct sink pool, then InitOutBuffer; no unconditional term_out claim" >&2
    exit 1
fi

if ! awk '
  /__device__ bool ClaimPipelineSink/ { in_fn = 1 }
  in_fn && /STEP_FLAG_TERMINAL_META/ { flag = NR }
  in_fn && /d_config\.term_out/ { term = NR }
  in_fn && /d_config\.work_pool/ { work = NR }
  in_fn && /^}/ { if (in_fn) exit }
  END { if (!flag || !term || !work) exit 1 }
' src/scheduler_daemons.cu; then
    echo "ClaimPipelineSink must route TERMINAL_META to term_out and non-terminal output to work_pool" >&2
    exit 1
fi

