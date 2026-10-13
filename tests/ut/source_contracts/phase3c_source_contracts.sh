#!/usr/bin/env bash
set -euo pipefail

search() {
    if command -v rg >/dev/null 2>&1; then
        rg -q --glob '!phase3c_source_contracts.sh' "$1" "${@:2}"
    else
        grep -REq --exclude=phase3c_source_contracts.sh "$1" "${@:2}"
    fi
}

# S5b: workers acquire from the graph frontier.  Queue declarations and the
# promoter remain until S5c, but PersistentCore must no longer read either
# per-worker queue.
search 'AcquireDynamicJob' src/core/device_side/worker/workers.cu
search 's_dynamic_job\.rect' src/core/device_side/worker/workers.cu
if search 'd_config\.(pq|jq)\[worker_id\]' src/core/device_side/worker/workers.cu; then
    echo "PersistentCore must acquire from ScoreBoard frontiers, not worker queues" >&2
    exit 1
fi
# S5c: the per-ScoreBoard WaitList is gone; dependencies are resolved by
# RetireDynamicJob against the graph, not by scanning a list of waiting jobs.
search 'StageDependency::RowStripe' src/core/device_side/daemon/scheduler_daemons.cu
if search 'StageDependency::CrossStripe' include src tests python; then
    echo "CrossStripe dependency must be removed" >&2
    exit 1
fi
search 'pipeline_snapshot\.n_stages' src/core/device_side/daemon/scheduler_daemons.cu
search 'TAPID_PHASE3_MULTISTAGE' tests/st/core/phase3_e2e_runner.cu
search 'TAPID_PHASE3_UPDATE_TWOSTAGE' tests/st/core/phase3_e2e_runner.cu
search 'phase3-e2e' tests/st/core/phase3_e2e_runner.cu
search 'PHASE3_E2E_SRCS' Makefile
search 'test-phase3-e2e-source' Makefile
if search 'TAPID_PHASE3_' tests/st/core/tapid_test_main.cu; then
    echo "Phase 3 E2E probes must live in tests/st/core/phase3_e2e_runner.cu, not tests/st/core/tapid_test_main.cu" >&2
    exit 1
fi
if search 'SampleFirstReadyOutput' src include tests/st/core/phase3_e2e_runner.cu; then
    echo "SampleFirstReadyOutput test scaffolding must be removed from runtime classes" >&2
    exit 1
fi
search 'multi_stage_accepted' tests/st/core/phase3_e2e_runner.cu
search 'ApplySetPipeline\(const SetPipelinePayload& payload\)' src/core/device_side/daemon/coordinate_daemons.cu
if search 'n_stages > 1' src/core/device_side/daemon/coordinate_daemons.cu; then
    echo "Phase 3C must remove the temporary n_stages > 1 decoder gate" >&2
    exit 1
fi
# The IPC multi-stage descriptor must satisfy the same WorkerOP shape contract
# as HostScheduler::set_pipeline's compatibility-graph build.  In particular,
# Softmax is registered as RowReduce rather than Uniform.
search 'const StageShape shapes\[3\]' tests/st/core/ipc_e2e_runner.cu
search 'StageShape::Uniform,[[:space:]]*StageShape::RowReduce,[[:space:]]*StageShape::Uniform' tests/st/core/ipc_e2e_runner.cu
search 'sp\.stages\[i\]\.shape[[:space:]]*=[[:space:]]*shapes\[i\]' tests/st/core/ipc_e2e_runner.cu
# P3-SW host admission-barrier contracts.
if search 'drain_pending' include src tests/st/core/phase3_e2e_runner.cu tests/ut/core/phase3_host_command_contracts.cu; then
    echo "Phase 3-SW must use host-side admission barrier, not PipelineDescriptor::drain_pending" >&2
    exit 1
fi
search 'input_admission_blocked_' include/core/host_side/host_scheduler.cuh
search 'BlockInputAdmission' include/core/host_side/host_scheduler.cuh
search 'WaitAcceptedInputDrained' include/core/host_side/host_scheduler.cuh
search 'HasUnissuedInput' include/core/host_side/device_agent.cuh
search 'B_READY' src/core/host_side/io_interface.cu
search 'B_FILLING' src/core/host_side/io_interface.cu
search 'RunPipelineSwitchDrain' tests/st/core/phase3_e2e_runner.cu
