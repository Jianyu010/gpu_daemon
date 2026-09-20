#!/usr/bin/env bash
# Phase 5a · Step 4.5 — source-contract gate (Gate-A extension; DESIGN_step4p5 §2.1).
# Run: bash tests/ut/source_contracts/phase5a_step4p5_source_contracts.sh   (or make test-phase5a-step4p5-source-contracts)
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"

sdk_tu=tests/st/core/wheel_e2e_sops.cu
harness=tests/st/core/tapid_e2e_harness.cuh
test_tu=tests/st/core/wheel_e2e_test.cu
movement_tu=tests/st/core/movement_e2e_test.cu

fail=0
check() {
    local name="$1"; shift
    if "$@" > /dev/null 2>&1; then
        echo "  [PASS] $name"
    else
        echo "  [FAIL] $name"
        fail=1
    fi
}
check_not() {
    local name="$1"; shift
    if "$@" > /dev/null 2>&1; then
        echo "  [FAIL] $name"
        fail=1
    else
        echo "  [PASS] $name"
    fi
}

echo "== Step 4.5 source contracts =="

# SDK-pure developer TU: public tapid/*.cuh only, no private scheduler headers.
check     "sops TU includes tapid/sop.cuh"            grep -q '#include "tapid/sop.cuh"' "$sdk_tu"
check     "sops TU includes tapid/worker_op.cuh"      grep -q '#include "tapid/worker_op.cuh"' "$sdk_tu"
check_not "sops TU has no private scheduler headers"  grep -qE '^#include .*(sop_registry\.cuh|scheduler_daemons\.cuh|device_config\.cuh|func_registry\.cuh|data_substrate\.cuh|host_scheduler\.cuh)' "$sdk_tu"
check     "sops TU registers SOPs"                    grep -q 'REGISTER_SOP' "$sdk_tu"
check     "sops TU registers WorkerOPs"               grep -q 'REGISTER_WORKER_OP' "$sdk_tu"
check_not "sops TU has no hardcoded model dims"       grep -qE 'EXPERT_DIM|N_ROWS_BUFFER|N_TOKEN_BUFFER' "$sdk_tu"

# Harness: host-side framework surface present (5b reuse surface).
check "harness declares BatchPlan/SeqSpec"            grep -q 'struct BatchPlan' "$harness"
check "harness has the exact-payload generator"       grep -q 'inline float payload' "$harness"
check "harness has ExpectClose-style tolerance hook"  grep -q 'expect_close' "$harness"
check "harness asserts are trace-based"               grep -q 'IssueTraceRecord' "$harness"
check "harness has TokenId witness checker"           grep -q 'expect_token_ids' "$harness"

# Test binary: T1.2 is an exact local dispatch/regroup/combine oracle, no blocked path.
check "T1.1 fetches terminal TokenId sidecars"        grep -q 'fetch_and_check_reverse_with_token_ids' "$test_tu"
check_not "T1.1 has no pending TokenId witness marker" grep -q 'PENDING.*TokenId sidecar witness' "$test_tu"
check "T1.2 has exact local dispatch-combine oracle"  grep -q 'expect_local_dispatch_combine_rows' "$test_tu"
check "movement T2.0 probes P2P matrix"               grep -q 'cudaDeviceCanAccessPeer' "$movement_tu"
check "movement T2.0 selects transport branch"        grep -q 'transport_branch' "$movement_tu"

# S5b retained-combine representation: one immutable stage-0 topology is
# reused for consume and emit; stage[1] is alternate directive storage, not a
# second graph stage.  JobIssuer may fall back on slab colouring, never on graph
# scheduling, for this phase split.
check "EmitPerSequence uses one topology + alternate emit directive" awk '
    /SOP RecombinePerSeq\(\)/ { in_fn=1 }
    in_fn && /SOP s = Single/ { single=1 }
    in_fn && /s\.n_stages[[:space:]]*=/ { bad=1 }
    in_fn && /s\.stage\[1\][[:space:]]*=[[:space:]]*s\.stage\[0\]/ { copy=1 }
    in_fn && /s\.stage\[1\]\.func/ { emit_func=1 }
    in_fn && /return s;/ { in_fn=0 }
    END { exit !(single && copy && emit_func && !bad) }
' "$sdk_tu"
check "EmitPerSequence keeps graph schedule, disables only colouring" awk '
    /sop->combine_rule\.emit == EmitRule::EmitPerSequence/ { in_phase=1; left=12 }
    in_phase && /graph_sched_ok[[:space:]]*=[[:space:]]*false/ { bad=1 }
    in_phase && /graph_colour_ok[[:space:]]*=[[:space:]]*false/ { colour=1 }
    in_phase && --left == 0 { in_phase=0 }
    END { exit !(colour && !bad) }
' src/core/device_side/daemon/scheduler_daemons.cu
check "EmitPerSequence reuses the firing-stage tiling slot" awk '
    /const uint32_t tiling_stage/ { in_select=1; left=3 }
    in_select && /win_emit_phase[[:space:]]*\?[[:space:]]*s[[:space:]]*\+[[:space:]]*1u[[:space:]]*:[[:space:]]*s/ { bad=1 }
    in_select && /const uint32_t tiling_stage[[:space:]]*=[[:space:]]*s;/ { good=1 }
    in_select && --left == 0 { in_select=0 }
    END { exit !(good && !bad) }
' src/core/device_side/daemon/scheduler_daemons.cu

# Build wiring.
check "Makefile has wheel-e2e-test target"            grep -q '^wheel-e2e-test:' Makefile
check "Makefile has movement-e2e-test target"         grep -q '^movement-e2e-test:' Makefile
check "Makefile has step4p5 source-contract target"   grep -q '^test-phase5a-step4p5-source-contracts:' Makefile

if [ "$fail" -eq 0 ]; then
    echo "== step4p5 source contracts: ALL PASS =="
else
    echo "== step4p5 source contracts: FAIL =="
fi
exit "$fail"
