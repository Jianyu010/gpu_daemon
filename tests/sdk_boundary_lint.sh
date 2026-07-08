#!/usr/bin/env bash
# sdk_boundary_lint.sh — Phase 5a Step 6 boundary gate (DESIGN §5 "Boundary lint").
#
# A developer drop-in TU (sdk_dropin_*.cu) must include ONLY public tapid/*.cuh
# headers (plus standard <...> headers). Including a private core header
# (scheduler/coordination daemon/agent/pool/queue/scoreboard/registry-storage
# internals) must fail CI. The runtime_api_test.cu harness is NOT a drop-in TU
# (it legitimately drives HostScheduler) and is excluded from this lint.
set -euo pipefail

# search PATTERN FILE... — assert PATTERN is present (fail if missing).
search() {
  local pattern="$1"; shift
  if command -v rg >/dev/null 2>&1; then
    rg -q "$pattern" "$@" || { echo "missing pattern: $pattern in $*" >&2; exit 1; }
  else
    grep -REq "$pattern" "$@" || { echo "missing pattern: $pattern in $*" >&2; exit 1; }
  fi
}

# reject PATTERN FILE... — assert PATTERN is absent (fail if present).
reject() {
  local pattern="$1"; shift
  if command -v rg >/dev/null 2>&1; then
    if rg -q "$pattern" "$@"; then
      echo "forbidden pattern: $pattern in $*" >&2; exit 1
    fi
  elif grep -REq "$pattern" "$@"; then
    echo "forbidden pattern: $pattern in $*" >&2; exit 1
  fi
}

DROPIN_TUS=(
  tests/sdk_dropin_layer_shape_test.cu
  tests/sdk_dropin_workerop_test.cu
  tests/sdk_dropin_sop_test.cu
  tests/sdk_dropin_coord_test.cu
)

# Private core headers a developer drop-in TU must never include directly. The
# public tapid/*.cuh headers re-export the shared ABI (buffer_types.cuh /
# config.cuh) transitively, so a drop-in TU never needs to name a private core
# header itself.
PRIVATE_CORE='scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|host_scheduler\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|ipc_server\.cuh|ipc_protocol\.h|result_store\.cuh|control_registry\.cuh|func_registry\.cuh|auxiliary\.cuh|kernels/'

# 1. Every drop-in TU exists.
for f in "${DROPIN_TUS[@]}"; do
  test -f "$f" || { echo "missing drop-in TU: $f" >&2; exit 1; }
done

# 2. No drop-in TU includes any private core header.
reject "$PRIVATE_CORE" "${DROPIN_TUS[@]}"

# 3. Each drop-in TU includes its expected public tapid/*.cuh surface.
search '#include "tapid/layer_shape\.cuh"'    tests/sdk_dropin_layer_shape_test.cu
search '#include "tapid/worker_op\.cuh"'      tests/sdk_dropin_workerop_test.cu
search '#include "tapid/sop\.cuh"'            tests/sdk_dropin_sop_test.cu
search '#include "tapid/coordination\.cuh"'   tests/sdk_dropin_coord_test.cu

# 4. The drop-in TUs must NOT include tapid/runtime_api.cuh or tapid/pipeline.cuh
#    (those are runtime-mechanism / facade surfaces, not op-authoring surfaces).
reject 'tapid/runtime_api\.cuh|tapid/pipeline\.cuh' "${DROPIN_TUS[@]}"

# 5. The runtime_api_test harness exists and exercises the facade without a
#    public set_program call (D6.7 — no standalone set_program on TapidRuntime).
test -f tests/runtime_api_test.cu
search 'tapid/runtime_api\.cuh' tests/runtime_api_test.cu
search 'load_model'             tests/runtime_api_test.cu
search 'dump_config'            tests/runtime_api_test.cu
search 'feed\('                  tests/runtime_api_test.cu
search 'gather\('                tests/runtime_api_test.cu
reject '\.set_program\('        tests/runtime_api_test.cu

# 6. The new public headers exist and declare the new surface.
search 'REGISTER_LAYER_SHAPE'  include/tapid/layer_shape.cuh
search 'class TapidRuntime'     include/tapid/runtime_api.cuh
search 'ModelManifest'          include/tapid/runtime_api.cuh
search 'TapidConfigDump'        include/tapid/runtime_api.cuh

# 7. The stale "Building a model = author the program + load it via set_program"
#    wording in tapid/pipeline.cuh has been aligned to D6.7 (load_model is the
#    production path; the builder is internal mechanism).
reject 'Building a model = author the program \+ load it via set_program' include/tapid/pipeline.cuh
search 'INTERNAL MECHANISM'   include/tapid/pipeline.cuh
search 'load_model'           include/tapid/pipeline.cuh

echo "sdk boundary lint: OK"
