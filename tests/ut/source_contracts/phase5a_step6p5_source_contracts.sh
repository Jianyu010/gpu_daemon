#!/usr/bin/env bash
# phase5a_step6p5_source_contracts.sh — Phase 5a · Step 6.5 source-contract gate
# (DESIGN_step6p5 §4 / IMPLEMENT_step6p5 §2 D1 + §5 T0).
#
# Run: bash tests/ut/source_contracts/phase5a_step6p5_source_contracts.sh
#   (or make test-phase5a-step6p5-source-contracts)
#
# Asserts the developer-SDK directory exists, each TU registers its vocabulary
# through the public macros, every TU includes only public tapid/*.cuh (+ the
# sibling public helper), and the extended sdk_boundary_lint gate passes over
# the whole directory. This is a source-only gate — no GPU, no daemon launch.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"

sdk_dir=tests/st/core/step6p5/phase5a_step6p5_kernels

workerops="$sdk_dir/step6p5_workerops.cu"
sops="$sdk_dir/step6p5_sops.cu"
coord="$sdk_dir/step6p5_coord.cu"
layer_shape="$sdk_dir/step6p5_layer_shape.cu"
vocab="$sdk_dir/step6p5_vocabulary.cuh"
full_test=tests/st/core/step6p5/phase5a_step6p5_full_procedure_test.cu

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

echo "== Step 6.5 source contracts =="

# D1: directory + files present.
check "developer directory exists"               test -d "$sdk_dir"
check "README.md present"                        test -f "$sdk_dir/README.md"
check "vocabulary public helper present"         test -f "$vocab"
check "WorkerOPs TU present"                     test -f "$workerops"
check "SOPs TU present"                          test -f "$sops"
check "coordination TU present"                  test -f "$coord"
check "layer-shape TU present"                   test -f "$layer_shape"
check "full procedure test present"              test -f "$full_test"

# D2-D5: each TU registers its vocabulary through the public macros.
check "WorkerOPs TU registers REGISTER_WORKER_OP" grep -q 'REGISTER_WORKER_OP' "$workerops"
check "SOPs TU registers REGISTER_SOP"           grep -q 'REGISTER_SOP' "$sops"
check "coord TU registers REGISTER_COORD_TRIGGER" grep -q 'REGISTER_COORD_TRIGGER' "$coord"
check "coord TU registers REGISTER_REQUEST_OP"   grep -q 'REGISTER_REQUEST_OP' "$coord"
check "coord TU registers REGISTER_GRANT_OP"     grep -q 'REGISTER_GRANT_OP' "$coord"
check "coord TU registers REGISTER_COORD_PROTOCOL" grep -q 'REGISTER_COORD_PROTOCOL' "$coord"
check "coord TU registers REGISTER_HOST_SIGNAL"  grep -q 'REGISTER_HOST_SIGNAL' "$coord"
check "layer-shape TU registers REGISTER_LAYER_SHAPE" grep -q 'REGISTER_LAYER_SHAPE' "$layer_shape"

# Boundary: every TU includes a public tapid/*.cuh header and the sibling vocab
# helper; none names a private core header (the extended sdk_boundary_lint gate
# enforces the full PRIVATE_CORE + runtime_api/pipeline reject surface).
check "WorkerOPs TU includes tapid/worker_op.cuh" grep -q '#include "tapid/worker_op.cuh"' "$workerops"
check "SOPs TU includes tapid/sop.cuh"           grep -q '#include "tapid/sop.cuh"' "$sops"
check "coord TU includes tapid/coordination.cuh" grep -q '#include "tapid/coordination.cuh"' "$coord"
check "layer-shape TU includes tapid/layer_shape.cuh" grep -q '#include "tapid/layer_shape.cuh"' "$layer_shape"
check_not "WorkerOPs TU has no private core headers" \
    grep -qE '^#include .*(host_scheduler\.cuh|scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|auxiliary\.cuh|func_registry\.cuh|control_registry\.cuh|result_store\.cuh|ipc_server\.cuh|ipc_protocol\.h)' "$workerops"
check_not "SOPs TU has no private core headers" \
    grep -qE '^#include .*(host_scheduler\.cuh|scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|auxiliary\.cuh|func_registry\.cuh|control_registry\.cuh|result_store\.cuh|ipc_server\.cuh|ipc_protocol\.h)' "$sops"
check_not "coord TU has no private core headers" \
    grep -qE '^#include .*(host_scheduler\.cuh|scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|auxiliary\.cuh|func_registry\.cuh|control_registry\.cuh|result_store\.cuh|ipc_server\.cuh|ipc_protocol\.h)' "$coord"
check_not "layer-shape TU has no private core headers" \
    grep -qE '^#include .*(host_scheduler\.cuh|scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|auxiliary\.cuh|func_registry\.cuh|control_registry\.cuh|result_store\.cuh|ipc_server\.cuh|ipc_protocol\.h)' "$layer_shape"
check_not "vocabulary helper has no private core headers" \
    grep -qE '^#include .*(host_scheduler\.cuh|scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|auxiliary\.cuh|func_registry\.cuh|control_registry\.cuh|result_store\.cuh|ipc_server\.cuh|ipc_protocol\.h)' "$vocab"

# Runtime-user facade: the integrated test must exercise the public runtime path
# and must not call HostScheduler::set_program directly.
check "full test uses load_model facade"          grep -q 'load_model' "$full_test"
check "full test uses feed facade"                grep -q 'feed(' "$full_test"
check "full test uses gather facade"              grep -q 'gather(' "$full_test"
check "full test uses dump_config facade"         grep -q 'dump_config' "$full_test"
check "full test uses enable_coord facade"        grep -q 'enable_coord' "$full_test"
check "full test uses disable_coord facade"       grep -q 'disable_coord' "$full_test"
check "full test uses update_coord_params facade" grep -q 'update_coord_params' "$full_test"
check "full test uses update_config facade"       grep -q 'update_config' "$full_test"
check_not "full test has no direct set_program call" \
    grep -qE '\.set_program\(' "$full_test"

# D1 lint reuse: the extended sdk_boundary_lint gate (Step-6.5 additive change)
# must pass over the hardcoded Step-6 drop-ins AND the developer directory.
check "sdk_boundary_lint --extra-dropin-dir passes" \
    bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir "$sdk_dir"

# Build wiring.
check "Makefile has phase5a-step6p5-test target" grep -q '^phase5a-step6p5-test:' Makefile
check "Makefile has step6p5 source-contract target" \
    grep -q '^test-phase5a-step6p5-source-contracts:' Makefile

if [ "$fail" -eq 0 ]; then
    echo "== step6p5 source contracts: ALL PASS =="
else
    echo "== step6p5 source contracts: FAIL =="
fi
exit "$fail"
