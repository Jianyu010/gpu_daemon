#!/usr/bin/env bash
# graph_completion_order_contract.sh — the completion handshake between a
# worker and the ScoreBoardWatcher.
#
# The race this pins down, found by a stress rerun and not by a single pass:
# MarkJobFinished publishes the LEGACY completion counters, and the SBW acts on
# them. If the worker's graph-side retire runs after that publication while
# nothing holds the board, the SBW can recycle the ScoreBoard underneath it —
# the retire then reads a reset instance and reports a shadow violation that is
# not a scheduling bug at all.
#
# The fix is a claim that spans BOTH publications. active_workers[worker_id] is
# raised before the body runs and cleared only after the legacy counters AND
# the graph retire are done; CheckJobDone will not complete a board while any
# claim is outstanding. The scan sits behind the counter test, so it costs
# nothing until a board is otherwise ready to complete.
#
# Also pinned here: a worker's cached list is invalidated when it crosses to
# another board OR to another batch on the same board. A recycled board keeps
# the same list addresses with reset counters, so a stale cache would resume on
# a list the new batch has not unlocked.
set -eu

cd "$(dirname "$0")/.."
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
    in_fn && /ShadowRetireJob\(/ { retire = NR }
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
' src/workers.cu

# 2. Watcher: no completion while a claim is outstanding, and the scan is
#    behind the counter test so the idle poll does not pay for it (issue #122
#    removed it from the hot path for exactly that reason).
check "CheckJobDone gates completion on a zero claim set" awk '
    /__device__ bool CheckJobDone\(ScoreBoard\* sb\)/ { in_fn = 1 }
    in_fn && /const bool counters_done =/ { counters = NR }
    in_fn && /if \(!counters_done\) return false;/ { early = NR }
    in_fn && /check_all_zero\(sb->active_workers/ { scan = NR }
    in_fn && /^}/ { if (in_fn) exit }
    END { exit !(counters && early && scan && counters < early && early < scan) }
' src/scheduler_daemons.cu

# 3. Worker cache is stale across a board change AND across a batch on one board.
check "AcquireJob invalidates its cache on board or epoch change" awk '
    /__device__ bool AcquireJob\(/ { in_fn = 1 }
    in_fn && /w\.current_sb != sb/ { board = 1 }
    in_fn && /w\.current_epoch != inst\.epoch_id/ { epoch = 1 }
    in_fn && /w\.current_list = nullptr;/ && board && epoch { clear = 1 }
    in_fn && /^}/ { if (in_fn) exit }
    END { exit !(board && epoch && clear) }
' src/graph_orchestration.cu

check "WorkerCtx carries the owning board and batch" grep -Eq 'ScoreBoard\* current_sb;' include/graph_orchestration.cuh
check "WorkerCtx carries the owning epoch" grep -Eq 'int32_t current_epoch;' include/graph_orchestration.cuh

if [ "$fail" -ne 0 ]; then
    echo "graph completion-order contract: FAIL" >&2
    exit 1
fi
echo "graph completion-order contract: OK"
