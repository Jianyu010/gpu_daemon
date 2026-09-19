#!/usr/bin/env bash
# tile_strategy_host_contract.sh — every registered tile strategy must be
# host-callable.
#
# The load-time graph builder (include/core/host_side/graph_builder.cuh) runs a strategy's
# plan and decode functions ON THE HOST to derive a program's topology. A
# __device__-only function still compiles into REGISTER_TILE_STRATEGY's host
# payload, but the recorded address is not callable from the host, so the
# builder segfaults instead of rejecting the program. That is exactly how it
# failed once: sop_test died with no diagnostic the first time a code path
# reached a __device__-only drop-in strategy.
#
# This gate reads every REGISTER_TILE_STRATEGY invocation in the tree, resolves
# the two function names it names, and asserts each is declared
# __host__ __device__.
set -eu

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"
fail=0

# REGISTER_TILE_STRATEGY(tag, directive, plan_fn, decode_fn) — the macro may be
# wrapped across lines, so the arguments are collected from the whole call.
files=$(grep -rl 'REGISTER_TILE_STRATEGY(' --include='*.cu' --include='*.cuh' \
        src tests include 2>/dev/null | grep -v 'include/tapid/sop.cuh' || true)

for f in $files; do
    # Flatten each macro call onto one line, then take arguments 3 and 4.
    fns=$(tr '\n' ' ' < "$f" \
          | grep -o 'REGISTER_TILE_STRATEGY([^)]*)' \
          | sed 's/REGISTER_TILE_STRATEGY(//; s/)$//' \
          | awk -F',' '{gsub(/ /,"",$3); gsub(/ /,"",$4); if ($3 != "" ) print $3; if ($4 != "") print $4}')
    for fn in $fns; do
        [ -n "$fn" ] || continue
        # A definition of this name must carry __host__ __device__ somewhere in
        # the tree. Search every source file, not just this one: a strategy may
        # be defined in a header it includes.
        if ! grep -rqE "__host__[[:space:]]+__device__[^;]*[[:space:]*]$fn[[:space:]]*\(" \
             --include='*.cu' --include='*.cuh' src tests include 2>/dev/null; then
            echo "tile strategy '$fn' (registered in $f) is not __host__ __device__" >&2
            echo "  the load-time graph builder calls it on the host; see include/tapid/sop.cuh" >&2
            fail=1
        fi
    done
done

if [ "$fail" -ne 0 ]; then exit 1; fi
echo "tile strategy host contract: OK"
