#!/usr/bin/env bash
# sdk_boundary_lint.sh — Phase 5a Step 6 boundary gate (DESIGN §5 "Boundary lint").
#
# A developer drop-in TU (sdk_dropin_*.cu) must include ONLY public tapid/*.cuh
# headers (plus standard <...> headers, fixture-local headers, and the common
# op ID vocabulary).
# Including a private core header
# (scheduler/coordination daemon/agent/pool/queue/scoreboard/registry-storage
# internals) must fail CI. The runtime_api_test.cu harness is NOT a drop-in TU
# (it legitimately drives HostScheduler) and is excluded from this lint.
#
# Step 6.5 additive extension (IMPLEMENT_step6p5 §2 D1): the gate accepts
# --extra-dropin-dir <dir> to extend the same normalized include policy plus
# the runtime_api/pipeline exclusion over every recursive *.cu / *.cuh under <dir>,
# so the dedicated developer directory (tests/st/core/step6p5/phase5a_step6p5_kernels/) inherits
# the Step-6 boundary without restating a weaker regex. The per-file search()
# checks (which public header each Step-6 drop-in includes) stay scoped to the
# hardcoded DROPIN_TUS; only the reject() gates extend. This is a gate-script
# edit, not a TAPID core edit.
set -eu
set -o pipefail 2>/dev/null || true   # bash≥3.0; older bash lacks pipefail and the
                                     # set -e above would make a hard -o pipefail
                                     # fatal — split out so it degrades gracefully.
                                     # This script has no pipelines anyway.

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"
BOUNDARY_PARSER=tests/ut/source_contracts/cpp_boundary_parser.py

source_tree_files() {
  find "$1" -type f \( -name '*.cu' -o -name '*.cuh' \) -print | LC_ALL=C sort
}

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

# Check quoted and angle includes on the model-authoring surface. Project
# includes must name a public namespace; the only bare quoted includes allowed
# are real companion files in the same directory. Unknown .cu/.cuh angle paths
# cannot masquerade as standard/CUDA headers.
check_model_includes() {
  local parsed source line kind inc target
  local failed=0
  parsed=$(python3 "$BOUNDARY_PARSER" includes "$@") || return 1
  [ -z "$parsed" ] && return 0
  while IFS=$'\t' read -r source line kind inc; do
      case "$inc" in
        tools/*)
          target="$inc"
          if [ ! -f "$target" ]; then
            echo "missing allowed model include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
        tapid/*)
          target="include/$inc"
          if [ ! -f "$target" ]; then
            echo "missing allowed model include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
        models/*)
          # Phase 3: models/** is a top-level tree (no longer include/models/**),
          # so a "models/..." include string is root-relative (-I. resolves it),
          # not include/-relative.
          target="$inc"
          if [ ! -f "$target" ]; then
            echo "missing allowed model include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
        core/*)
          # Phase 2: core/ is TAPID's private runtime tree (include/core/**,
          # src/core/**). A model-side or drop-in TU reaching in directly —
          # instead of through the public tapid/*.cuh surface — is a boundary
          # violation regardless of which core/ subpath it names, so this is
          # a blanket reject rather than an allow-list entry.
          echo "forbidden core include at $source:$line: $inc" >&2
          failed=1
          ;;
        tests/*)
          # Phase 4: a drop-in fixture's companion header (sop_test_ids.cuh)
          # now lives in another tests/ subtree, so it is spelled root-relative.
          # Only TUs under tests/ may use it (models/ depend on tapid/, tools/
          # and models/ only), and the fixture header must itself pass this
          # same check, so it cannot tunnel a core/ include into a drop-in.
          target="$inc"
          case "$source" in
            tests/*|*/tests/*) ;;
            *)
              echo "forbidden test include from non-test TU at $source:$line: $inc" >&2
              failed=1
              continue
              ;;
          esac
          if [ ! -f "$target" ]; then
            echo "missing allowed test fixture include at $source:$line: $inc" >&2
            failed=1
          elif ! check_model_includes "$target"; then
            echo "test fixture include breaks the boundary at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
        */*)
          if [ "$kind" = angle ] && ! printf '%s\n' "$inc" | grep -Eq '\.(cu|cuh)$'; then
            : # external standard/CUDA header namespace
          else
            echo "forbidden model include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
        *)
          if [ "$kind" = quote ] && [ -f "$(dirname "$source")/$inc" ]; then
            : # real same-directory companion
          elif [ "$kind" = angle ] && ! printf '%s\n' "$inc" | grep -Eq '\.(cu|cuh)$'; then
            : # standard/CUDA angle header
          else
            echo "forbidden non-companion model include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
      esac
  done <<< "$parsed"
  return "$failed"
}

# Leaf tools may depend only on standard/CUDA angle headers or other tools.
check_tools_includes() {
  local parsed source line kind inc
  local failed=0
  parsed=$(python3 "$BOUNDARY_PARSER" includes "$@") || return 1
  [ -z "$parsed" ] && return 0
  while IFS=$'\t' read -r source line kind inc; do
      case "$inc" in
        tools/*)
          if [ ! -f "$inc" ]; then
            echo "missing tools include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
        *)
          if [ "$kind" = angle ] && ! printf '%s\n' "$inc" | grep -Eq '\.(cu|cuh)$'; then
            : # standard/CUDA angle header
          else
            echo "forbidden tools include at $source:$line: $inc" >&2
            failed=1
          fi
          ;;
      esac
  done <<< "$parsed"
  return "$failed"
}

check_dropin_policy() {
  local parsed source line kind inc
  check_model_includes "$@" || return 1
  parsed=$(python3 "$BOUNDARY_PARSER" includes "$@") || return 1
  [ -z "$parsed" ] && return 0
  while IFS=$'\t' read -r source line kind inc; do
    case "$inc" in
      tapid/runtime_api.cuh|tapid/pipeline.cuh)
        echo "forbidden runtime include at $source:$line: $inc" >&2; return 1 ;;
    esac
  done <<< "$parsed"
}

check_base_dropin_kernel_policy() {
  local parsed source line kind inc
  parsed=$(python3 "$BOUNDARY_PARSER" includes "$@") || return 1
  [ -z "$parsed" ] && return 0
  while IFS=$'\t' read -r source line kind inc; do
    case "$inc" in
      kernels/op_ids.cuh) ;;
      kernels/*)
        echo "forbidden kernel dependency at $source:$line: $inc" >&2; return 1 ;;
    esac
  done <<< "$parsed"
}

DROPIN_TUS=(
  tests/ut/core/sdk/sdk_dropin_layer_shape_test.cu
  tests/ut/core/sdk/sdk_dropin_workerop_test.cu
  tests/ut/core/sdk/sdk_dropin_sop_test.cu
  tests/ut/core/sdk/sdk_dropin_coord_test.cu
)

# Optional --extra-dropin-dir <dir>: recursively append .cu/.cuh files to the
# reject-scanned set. Step 6.5's dedicated developer directory inherits the
# same PRIVATE_CORE reject + the tapid/runtime_api.cuh|tapid/pipeline.cuh reject
# as the Step-6 drop-ins. The per-file search() checks below are NOT extended —
# they pin which public header each Step-6 drop-in includes, and that contract
# belongs to the hardcoded DROPIN_TUS only.
EXTRA_TUS=()
RUN_SELF_TEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --extra-dropin-dir)
      [ $# -ge 2 ] || { echo "--extra-dropin-dir needs a dir argument" >&2; exit 1; }
      edir="$2"; shift 2
      [ -d "$edir" ] || { echo "--extra-dropin-dir: not a directory: $edir" >&2; exit 1; }
      _found=0
      while IFS= read -r f; do
        [ -n "$f" ] || continue
        EXTRA_TUS+=("$f")
        _found=1
      done < <(source_tree_files "$edir")
      [ "$_found" -eq 1 ] || { echo "--extra-dropin-dir: no .cu/.cuh files under $edir" >&2; exit 1; }
      ;;
    --self-test)
      RUN_SELF_TEST=1; shift
      ;;
    --)
      shift; break
      ;;
    *)
      echo "unknown argument: $1" >&2; exit 1
      ;;
  esac
done

# 1. Every drop-in TU exists.
for f in "${DROPIN_TUS[@]}"; do
  test -f "$f" || { echo "missing drop-in TU: $f" >&2; exit 1; }
done

# 2. All developer TUs use the normalized include parser, so comments,
# continuations, quoted includes, and angle includes share one policy.
check_dropin_policy "${DROPIN_TUS[@]}" ${EXTRA_TUS[@]+"${EXTRA_TUS[@]}"} || exit 1
check_base_dropin_kernel_policy "${DROPIN_TUS[@]}" || exit 1

# 3. Each drop-in TU includes its expected public tapid/*.cuh surface.
search '#include "tapid/layer_shape\.cuh"'    tests/ut/core/sdk/sdk_dropin_layer_shape_test.cu
search '#include "tapid/worker_op\.cuh"'      tests/ut/core/sdk/sdk_dropin_workerop_test.cu
search '#include "tapid/sop\.cuh"'            tests/ut/core/sdk/sdk_dropin_sop_test.cu
search '#include "tapid/coordination\.cuh"'   tests/ut/core/sdk/sdk_dropin_coord_test.cu

# 4. The drop-in TUs must NOT include tapid/runtime_api.cuh or tapid/pipeline.cuh
#    (those are runtime-mechanism / facade surfaces, not op-authoring surfaces).
#    Applies to the Step-6 drop-ins AND any --extra-dropin-dir developer TUs.
# Enforced by check_dropin_policy above.

# 4a. The complete model-authoring surface is allow-listed. This deliberately
# scans fixed repository paths in addition to caller-supplied drop-ins, so a
# new model/kernel file cannot silently evade the boundary gate. Parsing is
# limited to actual #include directives: comments and documentation may discuss
# private paths without becoming dependencies.
#
# Phase 3: all model-side code lives under models/** (models/workerop/{common,
# <model>}/, models/sop/{common,<model>}/, models/model_assembly/<model>/), so
# one recursive scan of models/ replaces the old fixed per-tree list.
MODEL_FILES=()
for model_dir in models; do
  [ -d "$model_dir" ] || { echo "missing model scan directory: $model_dir" >&2; exit 1; }
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    MODEL_FILES+=("$f")
  done < <(source_tree_files "$model_dir")
done
[ "${#MODEL_FILES[@]}" -gt 0 ] || { echo "model include scan set is empty" >&2; exit 1; }
check_model_includes "${MODEL_FILES[@]}" ${EXTRA_TUS[@]+"${EXTRA_TUS[@]}"} || exit 1

# 4b. tools/ is a leaf layer: only standard/CUDA angle headers and tools/*.
TOOLS_HEADERS=()
while IFS= read -r f; do
  [ -n "$f" ] || continue
  TOOLS_HEADERS+=("$f")
done < <(source_tree_files tools)
[ "${#TOOLS_HEADERS[@]}" -gt 0 ] || { echo "tools include scan set is empty" >&2; exit 1; }
check_tools_includes "${TOOLS_HEADERS[@]}" || exit 1

# Reproducible negative contracts for the allow-list helpers. These use
# temporary files and intentionally expect rejection; no repository file is
# modified. Run with: bash tests/ut/source_contracts/sdk_boundary_lint.sh --self-test
if [ "$RUN_SELF_TEST" -eq 1 ]; then
  _lint_tmp="$(mktemp -d)"
  trap 'rm -rf "$_lint_tmp"' EXIT
  mkdir -p "$_lint_tmp/model" "$_lint_tmp/tools"
  mkdir -p "$_lint_tmp/model/nested"
  for bad_include in \
      '#include "host_scheduler.cuh"' \
      '#include <other/private.cuh>' \
      '#include /* token comment */ "host_scheduler.cuh"' \
      '#inc\
lude "host_scheduler.cuh"' \
      '#include "core/host_side/host_scheduler.cuh"' \
      '#include <core/shared/registries.cuh>'; do
    printf '%s\n' "$bad_include" > "$_lint_tmp/model/bad.cuh"
    if check_model_includes "$_lint_tmp/model/bad.cuh" >/dev/null 2>&1; then
      echo "sdk boundary self-test: model violation was accepted: $bad_include" >&2; exit 1
    fi
  done
  printf '#include <cstdint>\n' > "$_lint_tmp/model/bad.cuh"
  printf '#include "host_scheduler.cuh"\n' > "$_lint_tmp/model/nested/bad.cu"
  _recursive_files=()
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    _recursive_files+=("$f")
  done < <(source_tree_files "$_lint_tmp/model")
  if check_model_includes "${_recursive_files[@]}" >/dev/null 2>&1; then
    echo "sdk boundary self-test: recursive model violation was accepted" >&2; exit 1
  fi
  for bad_include in '#include "tapid/sop.cuh"' '#include <other/private.cuh>'; do
    printf '%s\n' "$bad_include" > "$_lint_tmp/tools/bad.cuh"
    if check_tools_includes "$_lint_tmp/tools/bad.cuh" >/dev/null 2>&1; then
      echo "sdk boundary self-test: tools violation was accepted: $bad_include" >&2; exit 1
    fi
  done
  printf '#include "tests/st/core/sop_test_ids.cuh"\n' > "$_lint_tmp/model/bad.cuh"
  if check_model_includes "$_lint_tmp/model/bad.cuh" >/dev/null 2>&1; then
    echo "sdk boundary self-test: model TU including a tests/ fixture was accepted" >&2; exit 1
  fi
  mkdir -p "$_lint_tmp/tests"
  printf '#include "tests/st/core/tapid_e2e_harness.cuh"\n' > "$_lint_tmp/tests/bad.cu"
  if check_model_includes "$_lint_tmp/tests/bad.cu" >/dev/null 2>&1; then
    echo "sdk boundary self-test: tests/ fixture tunnelling a core include was accepted" >&2; exit 1
  fi
  printf '#include "tests/st/core/sop_test_ids.cuh"\n' > "$_lint_tmp/tests/good.cu"
  check_model_includes "$_lint_tmp/tests/good.cu" || {
    echo "sdk boundary self-test: legal tests/ fixture include was rejected" >&2; exit 1;
  }
  printf '// host_scheduler.cuh and kernels/private.cuh are documentation, not includes\n' > "$_lint_tmp/model/comment.cuh"
  check_model_includes "$_lint_tmp/model/comment.cuh" || {
    echo "sdk boundary self-test: a comment caused a false positive" >&2; exit 1;
  }
  printf '#include <cstdint>\n#include <tapid/worker_op.cuh>\n' > "$_lint_tmp/model/good.cuh"
  check_model_includes "$_lint_tmp/model/good.cuh" || {
    echo "sdk boundary self-test: legal angle include was rejected" >&2; exit 1;
  }
  echo "sdk boundary lint: negative self-test OK"
fi

# 5. The runtime_api_test harness exists and exercises the facade without a
#    public set_program call (D6.7 — no standalone set_program on TapidRuntime).
test -f tests/st/core/runtime_api_test.cu
search 'tapid/runtime_api\.cuh' tests/st/core/runtime_api_test.cu
search 'load_model'             tests/st/core/runtime_api_test.cu
search 'dump_config'            tests/st/core/runtime_api_test.cu
search 'feed\('                  tests/st/core/runtime_api_test.cu
search 'gather\('                tests/st/core/runtime_api_test.cu
reject '\.set_program\('        tests/st/core/runtime_api_test.cu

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
  _sc_include_args=()
  if [ -n "${CCCL_INCLUDE:-}" ]; then _sc_include_args+=("-I${CCCL_INCLUDE}"); fi
  _sc_tmp="$(mktemp -d)"
  trap 'rm -rf "$_sc_tmp"' EXIT
  for h in include/tapid/*.cuh; do
    hn="$(basename "$h")"
    printf '#include "tapid/%s"\n' "$hn" > "$_sc_tmp/lone.cu"
    if ! nvcc "${_sc_include_args[@]}" -Iinclude -I. -std=c++17 -arch="${ARCH:-sm_80}" -rdc=true -c "$_sc_tmp/lone.cu" \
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
