#!/usr/bin/env bash
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd))"
cpp="$root/include/core/shared/buffer_types.cuh"
py="$root/scripts/benchmark/prefill_core_profile.py"

fail() {
    echo "ring_capacity_contract: FAIL: $*" >&2
    exit 1
}

# The trace ring's capacity is defined once in C++ (N_TRACE, via the
# TAPID_N_TRACE default literal) and mirrored by a hardcoded Python constant.
# They must not drift: a stale Python value makes the wrap-detection in
# prefill_core_profile silently lie about whether the ring wrapped, which is
# the premise of the PR179 critical-path measurements. (Build-profile overrides
# via -DTAPID_N_TRACE bypass this contract by design — a reduced ring must be
# passed to the bench's own wrap detection explicitly.)
cpp_value="$(grep -oE 'TAPID_N_TRACE[[:space:]]+[0-9]+' "$cpp" | head -1 | grep -oE '[0-9]+')"
py_value="$(grep -oE 'ring_capacity[[:space:]]*=[[:space:]]*[0-9]+' "$py" | head -1 | grep -oE '[0-9]+$')"

[ -n "$cpp_value" ] || fail "could not parse N_TRACE value from $cpp"
[ -n "$py_value" ] || fail "could not parse ring_capacity value from $py"

echo "  N_TRACE (include/core/shared/buffer_types.cuh)          = $cpp_value"
echo "  ring_capacity (scripts/benchmark/prefill_core_profile.py) = $py_value"

[ "$cpp_value" = "$py_value" ] || fail "N_TRACE=$cpp_value != ring_capacity=$py_value"

echo "ring_capacity_contract: OK"
