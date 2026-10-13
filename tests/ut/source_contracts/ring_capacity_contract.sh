#!/usr/bin/env bash
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd))"
cpp="$root/include/core/shared/buffer_types.cuh"
py="$root/scripts/benchmark/prefill_core_profile.py"

fail() {
    echo "ring_capacity_contract: FAIL: $*" >&2
    exit 1
}

# Prefer the compiled ABI. Legacy branches still use the checked mirror below.
if grep -qE 'ring_capacity[[:space:]]*=[[:space:]]*(abi|session\.abi)\.trace_capacity' "$py"; then
    abi="$root/python/tapid/bench/abi.py"
    shim="$root/src/core/host_side/pyshim.cu"
    grep -qE '\(uint32_t\)N_TRACE,' "$shim" || fail "N_TRACE missing from native ABI"
    grep -q 'def trace_capacity' "$abi" || fail "ABI has no trace capacity accessor"
    grep -q 'self.values\[N_TRACE\]' "$abi" || fail "capacity is not read from the ABI"
    echo "ring_capacity_contract: OK (capacity supplied by compiled N_TRACE ABI)"
    exit 0
fi

cpp_value="$(grep -oE 'N_TRACE[[:space:]]*=[[:space:]]*[0-9]+' "$cpp" | head -1 | grep -oE '[0-9]+$')"
py_value="$(grep -oE 'ring_capacity[[:space:]]*=[[:space:]]*[0-9]+' "$py" | head -1 | grep -oE '[0-9]+$')"
[ -n "$cpp_value" ] || fail "could not parse N_TRACE"
[ -n "$py_value" ] || fail "could not parse legacy ring_capacity"
[ "$cpp_value" = "$py_value" ] || fail "N_TRACE=$cpp_value != ring_capacity=$py_value"
echo "ring_capacity_contract: OK (legacy mirror $cpp_value)"
