#!/usr/bin/env bash
# graph_completion_order_contract.sh — the worker's completion claim.
#
# The race this pins down, found by a stress rerun and not by a single pass:
# MarkJobFinished publishes the batch counters, and an observer acts on them. If
# the worker's graph-side retire runs after that publication while nothing holds
# the board, the board can be recycled underneath it — the retire then reads a
# reset instance and reports a shadow violation that is not a scheduling bug at
# all.
#
# The fix is a claim that spans BOTH publications. active_workers[worker_id] is
# raised before the body runs and cleared only after the batch counters AND the
# graph retire are done. The ScoreBoardWatcher that used to consume that claim
# is gone (S6 moved cleanup onto the completing worker), so the remaining
# consumer is the watchdog: a board with an outstanding claim is RUNNING, and
# SampleHealth must not call it stalled. That scan sits behind the age test, so
# it costs nothing until a board is already past the stall threshold.
#
# Also pinned here: a worker's cached list is invalidated when it crosses to
# another board OR to another batch on the same board. A recycled board keeps
# the same list addresses with reset counters, so a stale cache would resume on
# a list the new batch has not unlocked.
set -eu

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"
fail=0
check() {
    local label="$1"; shift
    if "$@" >/dev/null 2>&1; then
        echo "  [PASS] $label"
    else
        echo "  [FAIL] $label" >&2
        fail=1
    fi
}

echo "=== graph completion-order contract ==="

# 1. Worker: claim spans body, legacy publication and graph retire.
check "worker claim spans MarkJobFinished and the graph retire" awk '
    /__device__ void PersistentCore\(uint32_t worker_id\)/ { in_fn = 1 }
    in_fn && /active_workers\[worker_id\][[:space:]]*=[[:space:]]*1/ { raise = NR }
    in_fn && /WorkerDispatch\(/ { dispatch = NR }
    in_fn && /MarkJobFinished\(/ { mark = NR }
    in_fn && /RetireDynamicJob\(/ { retire = NR }
    # The FIRST clear at or after the legacy publication is the one that ends
    # the claim. Taking the last would miss a clear inserted between
    # MarkJobFinished and the retire — which is precisely the race.
    in_fn && /active_workers\[worker_id\][[:space:]]*=[[:space:]]*0/ {
        if (mark && !release) release = NR
    }
    END {
        if (!raise || !dispatch || !mark || !retire || !release) exit 1
        exit !(raise < dispatch && dispatch < mark && mark < retire && retire < release)
    }
' src/core/device_side/worker/workers.cu

# 2. Watchdog: an outstanding claim means RUNNING, never stalled — and the
#    claim scan sits behind the age test, so a healthy sweep never pays for it
#    (issue #122 kept it off the hot path for exactly that reason).
check "SampleHealth treats an outstanding claim as running, behind the age test" awk '
    /__device__ void SampleHealth\(/ { in_fn = 1 }
    in_fn && /if \(age_ms < stall_report_ms\) continue;/ { age = NR }
    in_fn && /sb->active_workers\[w\] != 0u/ { scan = NR }
    in_fn && /if \(worker_active\) continue;/ { skip = NR }
    END { exit !(age && scan && skip && age < scan && scan < skip) }
' src/core/device_side/daemon/graph_orchestration.cu

# 2b. Nothing polls a board for completion any more: the promoter-era readiness
#     predicates are gone, and with them the per-stage completion bookkeeping.
check "no legacy completion predicate survives" sh -c '
    ! grep -REq "CheckJobDone\(ScoreBoard|StageDependencySatisfied\(|IsWaitingJobReady\(|IsStageTileDone\(" src include
'

# 3. Worker cache is stale across a board change AND across a batch on one board.
check "AcquireJob invalidates its cache on board or epoch change" awk '
    /__device__ bool AcquireJob\(/ { in_fn = 1 }
    in_fn && /w\.current_sb != sb/ { board = 1 }
    in_fn && /w\.current_epoch != inst\.epoch_id/ { epoch = 1 }
    in_fn && /w\.current_list = nullptr;/ && board && epoch { clear = 1 }
    in_fn && /^}/ { if (in_fn) exit }
    END { exit !(board && epoch && clear) }
' src/core/device_side/daemon/graph_orchestration.cu

check "WorkerCtx carries the owning board and batch" grep -Eq 'ScoreBoard\* current_sb;' include/core/device_side/daemon/graph_orchestration.cuh
check "WorkerCtx carries the owning epoch" grep -Eq 'int32_t current_epoch;' include/core/device_side/daemon/graph_orchestration.cuh

if [ "$fail" -ne 0 ]; then
    echo "graph completion-order contract: FAIL" >&2
    exit 1
fi
echo "graph completion-order contract: OK"
