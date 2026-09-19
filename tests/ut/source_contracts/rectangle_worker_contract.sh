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

echo "=== rectangle-only worker contract ==="

check "ThreadLayout exposes only linear coordinates" \
    awk '
        /struct ThreadLayout/ { in_layout = 1; next }
        in_layout && /^};/ { exit found != 2 }
        in_layout && /uint32_t linear_id/ { found++ }
        in_layout && /uint32_t stride/ { found++ }
        in_layout && /uint32_t x|uint32_t y/ { exit 1 }
        END { if (!in_layout) exit 1 }
    ' tools/thread_layout.cuh
check "production worker CTA is one-dimensional" \
    grep -Eq 'dim3 worker_block\(N_THREADS_PER_WORKER, 1, 1\)' src/core/host_side/device_agent.cu
check "worker wrapper copies the authoritative rectangle" \
    grep -Eq 'ctx\.row_beg[[:space:]]*=[[:space:]]*j\.output_row_beg' include/tapid/worker_op.cuh
check "worker wrapper publishes the linear layout" \
    grep -Eq 'ctx\.tl[[:space:]]*=[[:space:]]*t' include/tapid/worker_op.cuh

if [ "$fail" -ne 0 ]; then
    echo "rectangle-only worker contract: FAIL" >&2
    exit 1
fi
echo "rectangle-only worker contract: OK"
