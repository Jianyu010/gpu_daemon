#!/usr/bin/env bash
# core_model_boundary.sh — project-layout plan Phase 1: core must NEVER
# include or name model code (docs/superpowers/plans/2026-09-18-project-layout-baseline.md).
#
# Scans the core surface (include/*.cuh, include/tapid/*.cuh, include/core/**
# {.cuh,.h}, src/*.cu, src/tapid/*.cu, src/core/**/*.cu — excluding the
# model-side files that have not moved out yet, see EXCLUDE_RE) for any of:
#   #include "models/          (a core file pulling in model headers)
#   #include "kernels/          (a core file pulling in op-kernel code: include/kernels +
#                               src/kernels are op-authoring surface, not core; ops reach
#                               the core only through REGISTER_WORKER_OP)
#   qwen27b::                  (a core file naming the Qwen model namespace)
#   model_config                (the pre-Phase-1 model-owned capacity namespace)
#   common_op/common_role/qwen27b and named FuncType/WeightRole vocabulary
#
# Any hit means core still depends on model code; print the offending lines
# and fail.
set -u

RUN_SELF_TEST=0
if [ "${1:-}" = "--self-test" ]; then
    RUN_SELF_TEST=1
    shift
fi
[ "$#" -eq 0 ] || { echo "unknown argument: $1" >&2; exit 1; }

cd "$(dirname "$0")/.."
BOUNDARY_PARSER=tests/cpp_boundary_parser.py

# Model-side files still living under core paths. src/sops_builtin.cu is the
# builtin SOP authoring TU (a developer TU on the public SDK that names the
# common op ids and private builtin node ids); it moves to models/sop/common in
# Phase 3.
EXCLUDE_RE='^(include/tapid/thin_gemm\.cuh|include/tapid/model_format_hf_qwen\.cuh|src/tapid/model_format_hf_qwen\.cu|src/sops_builtin\.cu)$'

# include/*.cuh and src/*.cu stay in the scan (glob-only, no recursion) in case
# a flat file lands there again before Phase 3; include/core/** and src/core/**
# are the Phase 2 core locations and are scanned recursively.
FILES=()
while IFS= read -r f; do
    [ -f "$f" ] || continue
    if printf '%s\n' "$f" | grep -Eq "$EXCLUDE_RE"; then continue; fi
    FILES+=("$f")
done < <(
    { find include -maxdepth 1 -type f -name '*.cuh'
      find include/tapid -maxdepth 1 -type f -name '*.cuh'
      find include/core -type f \( -name '*.cuh' -o -name '*.h' \)
      find src -maxdepth 1 -type f -name '*.cu'
      find src/tapid -maxdepth 1 -type f -name '*.cu'
      find src/core -type f -name '*.cu'
    } 2>/dev/null | sort
)

if [ "${#FILES[@]}" -eq 0 ]; then
    echo "core_model_boundary: FAIL (scan set is empty — glob(s) in tests/core_model_boundary.sh matched nothing; fix the globs, do not treat an empty scan as a pass)" >&2
    exit 1
fi

scan_core_files() {
    python3 "$BOUNDARY_PARSER" core "$@"
}

# ${FILES[@]+"${FILES[@]}"} is the bash-3.2-safe empty-array idiom under
# `set -u` (see tests/sdk_boundary_lint.sh); FILES is already checked non-empty
# above, but the idiom is kept so this line stays safe if that guard is ever
# refactored out from under it.
# No exemptions: since Phase 1c.6 no core file includes even the ID-only op
# header (kernels/op_ids.cuh). The last two named special cases are gone —
# scheduler_daemons.cu's Down branch (expert_matrix_base on the
# KernelDescriptor) and device_agent.cu's MatrixSum default pipeline (the
# startup PipelineDescriptor is empty; clients install what they run).
hits=$(scan_core_files ${FILES[@]+"${FILES[@]}"})
n_hits=0
if [ -n "$hits" ]; then
    n_hits=$(printf '%s\n' "$hits" | wc -l | tr -d ' ')
fi

if [ "$n_hits" -gt 0 ]; then
    printf '%s\n' "$hits"
    echo "core_model_boundary: FAIL (core->model dependency, $n_hits hit(s))" >&2
    exit 1
fi

# Reproducible negative contract for the vocabulary rule. It intentionally
# expects rejection and never modifies the repository:
#   bash tests/core_model_boundary.sh --self-test
if [ "$RUN_SELF_TEST" -eq 1 ]; then
    _boundary_tmp="$(mktemp -d)"
    trap 'rm -rf "$_boundary_tmp"' EXIT
    for bad_word in 'common_op::MatrixSum' 'common_op :: MatrixSum' \
                    'common_role/**/::ExpertGate' 'qwen27b :: role::QProj' \
                    'FuncType/**/::MatrixSum' 'WeightRole :: ExpertDown' \
                    'WeightRole::InvalidThing'; do
        printf 'auto bad = %s;\n' "$bad_word" > "$_boundary_tmp/bad.cu"
        if [ -z "$(scan_core_files "$_boundary_tmp/bad.cu")" ]; then
            echo "core_model_boundary self-test: vocabulary violation was accepted: $bad_word" >&2
            exit 1
        fi
    done
    printf '#/**/include/**/"models/private.cuh"\n' > "$_boundary_tmp/bad.cu"
    if [ -z "$(scan_core_files "$_boundary_tmp/bad.cu")" ]; then
        echo "core_model_boundary self-test: normalized model include was accepted" >&2
        exit 1
    fi
    printf 'auto ok = WeightRole /**/ :: Invalid; // common_op::CommentOnly\nconst char *s = "qwen27b::StringOnly";\n' > "$_boundary_tmp/ok.cu"
    if [ -n "$(scan_core_files "$_boundary_tmp/ok.cu")" ]; then
        echo "core_model_boundary self-test: Invalid sentinel was rejected" >&2
        exit 1
    fi
    echo "core_model_boundary: negative self-test OK"
fi

echo "core_model_boundary: OK"
