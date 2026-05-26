#!/usr/bin/env bash
set -euo pipefail

search() {
    if command -v rg >/dev/null 2>&1; then
        rg -q "$1" "$2"
    else
        grep -Eq "$1" "$2"
    fi
}

search 'd_config\.pq\[worker_id\]' src/workers.cu
search 'PromotionQueue' src/workers.cu
search 'waiting_list' src/scheduler_daemons.cu
search 'StageDependency::RowStripe' src/scheduler_daemons.cu
search 'StageDependency::CrossStripe' src/scheduler_daemons.cu
search 'pipeline_snapshot\.n_stages' src/scheduler_daemons.cu
search 'TAPID_PHASE3_MULTISTAGE' src/main.cu
search 'multi_stage_accepted' src/main.cu
search 'ApplySetPipeline\(const SetPipelinePayload& payload\)' src/coordinate_daemons.cu
if search 'n_stages > 1' src/coordinate_daemons.cu; then
    echo "Phase 3C must remove the temporary n_stages > 1 decoder gate" >&2
    exit 1
fi
