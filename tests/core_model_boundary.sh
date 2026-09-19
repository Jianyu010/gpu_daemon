#!/usr/bin/env bash
# core_model_boundary.sh — project-layout plan Phase 1: core must NEVER
# include or name model code (docs/superpowers/plans/2026-09-18-project-layout-baseline.md).
#
# Scans the core surface (include/*.cuh, include/tapid/*.cuh, src/*.cu,
# src/tapid/*.cu — excluding the model-side files that have not moved out yet,
# see EXCLUDE_RE) for any of:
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

# Model-side files still living under core paths. src/sops_builtin.cu is the
# builtin SOP authoring TU (a developer TU on the public SDK that names the
# common op ids and private builtin node ids); it moves to models/sop/common in
# Phase 3.
EXCLUDE_RE='^(include/tapid/thin_gemm\.cuh|include/tapid/model_format_hf_qwen\.cuh|src/tapid/model_format_hf_qwen\.cu|src/sops_builtin\.cu)$'

FILES=()
for f in include/*.cuh include/tapid/*.cuh src/*.cu src/tapid/*.cu; do
    [ -f "$f" ] || continue
    if printf '%s\n' "$f" | grep -Eq "$EXCLUDE_RE"; then continue; fi
    FILES+=("$f")
done

if [ "${#FILES[@]}" -eq 0 ]; then
    echo "core_model_boundary: FAIL (scan set is empty — glob(s) in tests/core_model_boundary.sh matched nothing; fix the globs, do not treat an empty scan as a pass)" >&2
    exit 1
fi

# #[[:space:]]*include[[:space:]]*["<]models/     (a core file pulling in model headers)
# #[[:space:]]*include[[:space:]]*["<]kernels/     (op-kernel code)
# qwen27b::                                       (Qwen model namespace)
# model_config                                    (pre-Phase-1 model-owned capacity namespace)
PATTERN='#[[:space:]]*include[[:space:]]*["<](models/|kernels/)|common_op::|common_role::|qwen27b::|FuncType::[A-Z]|model_config'

scan_core_files() {
    local hits weight_hits f one_file_hits
    hits=$(grep -nE "$PATTERN" "$@" 2>/dev/null || true)
    # Invalid is the one core-owned WeightRole sentinel. Remove every exact
    # allowed occurrence before checking for any remaining named role.
    weight_hits=''
    for f in "$@"; do
        one_file_hits=$(sed -E 's/WeightRole::Invalid([^[:alnum:]_]|$)/\1/g' "$f" | \
            grep -nE 'WeightRole::[A-Za-z_]' 2>/dev/null || true)
        if [ -n "$one_file_hits" ]; then
            one_file_hits=$(printf '%s\n' "$one_file_hits" | sed "s|^|$f:|")
            if [ -n "$weight_hits" ]; then weight_hits="$weight_hits
$one_file_hits"; else weight_hits="$one_file_hits"; fi
        fi
    done
    if [ -n "$weight_hits" ]; then
        if [ -n "$hits" ]; then hits="$hits
$weight_hits"; else hits="$weight_hits"; fi
    fi
    printf '%s' "$hits"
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
    for bad_word in 'common_op::MatrixSum' 'common_role::ExpertGate' \
                    'qwen27b::role::QProj' 'FuncType::MatrixSum' \
                    'WeightRole::ExpertDown'; do
        printf 'auto bad = %s;\n' "$bad_word" > "$_boundary_tmp/bad.cu"
        if [ -z "$(scan_core_files "$_boundary_tmp/bad.cu")" ]; then
            echo "core_model_boundary self-test: vocabulary violation was accepted: $bad_word" >&2
            exit 1
        fi
    done
    printf 'auto ok = WeightRole::Invalid;\n' > "$_boundary_tmp/ok.cu"
    if [ -n "$(scan_core_files "$_boundary_tmp/ok.cu")" ]; then
        echo "core_model_boundary self-test: Invalid sentinel was rejected" >&2
        exit 1
    fi
    echo "core_model_boundary: negative self-test OK"
fi

echo "core_model_boundary: OK"
