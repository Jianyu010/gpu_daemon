#!/usr/bin/env bash
set -eu

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"

fail=0
check() {
    label="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        echo "  [PASS] $label"
    else
        echo "  [FAIL] $label" >&2
        fail=1
    fi
}

echo "=== dynamic production cutover contract ==="

check "ScoreBoard owns a dynamic graph instance" \
    grep -Eq 'DynamicGraphInstance\* dynamic_graph' include/core/shared/buffer_types.cuh
check "published graph carries stage groups" \
    grep -Eq 'const ListGroupTemplate\* groups' include/core/device_side/daemon/graph_orchestration.cuh
check "JobIssuer initializes the dynamic graph" \
    grep -Eq 'InitDynamicBatch\(' src/core/device_side/daemon/scheduler_daemons.cu
check "workers acquire dynamic jobs" \
    grep -Eq 'AcquireDynamicJob\(' src/core/device_side/worker/workers.cu
check "workers retire dynamic jobs" \
    grep -Eq 'RetireDynamicJob\(' src/core/device_side/worker/workers.cu
check "watchdog inspects dynamic lists" \
    grep -Eq 'FirstStuckDynamicList\(' src/core/device_side/daemon/graph_orchestration.cu
check "watchdog honors dynamic arrival waits" \
    grep -Eq 'sb->dynamic_graph->flags' src/core/device_side/daemon/graph_orchestration.cu

if [ "$fail" -ne 0 ]; then
    echo "dynamic production cutover contract: FAIL" >&2
    exit 1
fi
echo "dynamic production cutover contract: OK"
