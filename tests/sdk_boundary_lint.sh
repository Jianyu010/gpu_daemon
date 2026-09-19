#!/usr/bin/env bash
# sdk_boundary_lint.sh — Phase 5a Step 6 boundary gate (DESIGN §5 "Boundary lint").
#
# A developer drop-in TU (sdk_dropin_*.cu) must include ONLY public tapid/*.cuh
# headers (plus standard <...> headers and the common op / node-kind ID
# vocabulary).
# Including a private core header
# (scheduler/coordination daemon/agent/pool/queue/scoreboard/registry-storage
# internals) must fail CI. The runtime_api_test.cu harness is NOT a drop-in TU
# (it legitimately drives HostScheduler) and is excluded from this lint.
#
# Step 6.5 additive extension (IMPLEMENT_step6p5 §2 D1): the gate accepts
# --extra-dropin-dir <dir> to extend the SAME reject surface (PRIVATE_CORE +
# tapid/runtime_api.cuh|tapid/pipeline.cuh) over every *.cu / *.cuh under <dir>,
# so the dedicated developer directory (tests/phase5a_step6p5_kernels/) inherits
# the Step-6 boundary without restating a weaker regex. The per-file search()
# checks (which public header each Step-6 drop-in includes) stay scoped to the
# hardcoded DROPIN_TUS; only the reject() gates extend. This is a gate-script
# edit, not a TAPID core edit.
set -eu
set -o pipefail 2>/dev/null || true   # bash≥3.0; older bash lacks pipefail and the
                                     # set -e above would make a hard -o pipefail
                                     # fatal — split out so it degrades gracefully.
                                     # This script has no pipelines anyway.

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

# Optional --extra-dropin-dir <dir>: append <dir>/*.cu and <dir>/*.cuh to the
# reject-scanned set. Step 6.5's dedicated developer directory inherits the
# same PRIVATE_CORE reject + the tapid/runtime_api.cuh|tapid/pipeline.cuh reject
# as the Step-6 drop-ins. The per-file search() checks below are NOT extended —
# they pin which public header each Step-6 drop-in includes, and that contract
# belongs to the hardcoded DROPIN_TUS only.
EXTRA_TUS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --extra-dropin-dir)
      [ $# -ge 2 ] || { echo "--extra-dropin-dir needs a dir argument" >&2; exit 1; }
      edir="$2"; shift 2
      [ -d "$edir" ] || { echo "--extra-dropin-dir: not a directory: $edir" >&2; exit 1; }
      _found=0
      for f in "$edir"/*.cu "$edir"/*.cuh; do
        [ -f "$f" ] || continue          # no-match: literal glob fails -f, skipped
        EXTRA_TUS+=("$f")
        _found=1
      done
      [ "$_found" -eq 1 ] || { echo "--extra-dropin-dir: no .cu/.cuh files under $edir" >&2; exit 1; }
      ;;
    --)
      shift; break
      ;;
    *)
      echo "unknown argument: $1" >&2; exit 1
      ;;
  esac
done

# Private core headers a developer drop-in TU must never include directly. The
# public tapid/*.cuh headers re-export the shared ABI (buffer_types.cuh /
# config.cuh) transitively, so a drop-in TU never needs to name a private core
# header itself.
PRIVATE_CORE='scheduler_daemons\.cuh|coordinate_daemons\.cuh|device_agent\.cuh|host_scheduler\.cuh|workers\.cuh|sop_registry\.cuh|device_config\.cuh|pipeline_validate\.cuh|data_substrate\.cuh|ipc_server\.cuh|ipc_protocol\.h|result_store\.cuh|control_registry\.cuh|func_registry\.cuh|auxiliary\.cuh'

# 1. Every drop-in TU exists.
for f in "${DROPIN_TUS[@]}"; do
  test -f "$f" || { echo "missing drop-in TU: $f" >&2; exit 1; }
done

# 2. No drop-in TU (Step-6 set + any --extra-dropin-dir) includes a private core header.
#    ${EXTRA_TUS[@]+"..."} is the bash-3.2-safe empty-array idiom (set -u nounset).
reject "$PRIVATE_CORE" "${DROPIN_TUS[@]}" ${EXTRA_TUS[@]+"${EXTRA_TUS[@]}"}
# Common ids temporarily live beside kernels until the Phase 3 layout move.
# Permit those exact ID-only includes (op ids, node-kind ids), with or without a
# trailing // comment; every other kernels/ dependency is private.
for f in "${DROPIN_TUS[@]}" ${EXTRA_TUS[@]+"${EXTRA_TUS[@]}"}; do
  if sed -E '/^[[:space:]]*#include "kernels\/(op_ids|node_ids)\.cuh"[[:space:]]*(\/\/.*)?$/d' "$f" | grep 'kernels/' >/dev/null; then
    echo "forbidden kernel dependency in $f" >&2; exit 1
  fi
done

# 3. Each drop-in TU includes its expected public tapid/*.cuh surface.
search '#include "tapid/layer_shape\.cuh"'    tests/sdk_dropin_layer_shape_test.cu
search '#include "tapid/worker_op\.cuh"'      tests/sdk_dropin_workerop_test.cu
search '#include "tapid/sop\.cuh"'            tests/sdk_dropin_sop_test.cu
search '#include "tapid/coordination\.cuh"'   tests/sdk_dropin_coord_test.cu

# 4. The drop-in TUs must NOT include tapid/runtime_api.cuh or tapid/pipeline.cuh
#    (those are runtime-mechanism / facade surfaces, not op-authoring surfaces).
#    Applies to the Step-6 drop-ins AND any --extra-dropin-dir developer TUs.
reject 'tapid/runtime_api\.cuh|tapid/pipeline\.cuh' "${DROPIN_TUS[@]}" ${EXTRA_TUS[@]+"${EXTRA_TUS[@]}"}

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

# 8. Public-header self-containment (issue #70): every public tapid/*.cuh must
#    compile as a LONE TU — a developer includes one header and nothing else,
#    so a header that silently leans on the includer's <cstdio> (or any other
#    accidental prior include) breaks the SDK contract at first contact.
#    Reject-lint (steps 2/4) covers what drop-ins must not include; this covers
#    the other half: what the public headers must provide for themselves.
#    Needs nvcc — skipped (with a notice) on hosts without it; CI/docker has it.
if command -v nvcc >/dev/null 2>&1; then
  _sc_tmp="$(mktemp -d)"
  trap 'rm -rf "$_sc_tmp"' EXIT
  for h in include/tapid/*.cuh; do
    hn="$(basename "$h")"
    printf '#include "tapid/%s"\n' "$hn" > "$_sc_tmp/lone.cu"
    if ! nvcc -Iinclude -I. -std=c++17 -arch="${ARCH:-sm_80}" -rdc=true -c "$_sc_tmp/lone.cu" \
         -o "$_sc_tmp/lone.o" > "$_sc_tmp/lone.log" 2>&1; then
      echo "public header not self-contained: $h" >&2
      cat "$_sc_tmp/lone.log" >&2
      exit 1
    fi
  done
else
  echo "sdk boundary lint: nvcc not found — self-containment check (step 8) skipped"
fi

echo "sdk boundary lint: OK"
