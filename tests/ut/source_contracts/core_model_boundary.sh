#!/usr/bin/env bash
# core_model_boundary.sh — project-layout plan Phase 1: core must NEVER
# include or name model code (docs/superpowers/plans/2026-09-18-project-layout-baseline.md).
#
# Scans the core surface (include/*.cuh, include/tapid/*.cuh, include/core/**
# {.cuh,.h}, src/*.cu, src/tapid/*.cu, src/core/**/*.cu) for any of:
#   #include "models/          (a core file pulling in model headers)
#   #include "kernels/          (a core file pulling in op-kernel code: models/workerop/**
#                               is op-authoring surface, not core; ops reach
#                               the core only through REGISTER_WORKER_OP)
#   qwen27b::                  (a core file naming the Qwen model namespace)
#   model_config                (the pre-Phase-1 model-owned capacity namespace)
#   common_op/common_role/qwen27b and named FuncType/WeightRole vocabulary
#
# Any hit means core still depends on model code; print the offending lines
# and fail.
#
# project-layout Phase 6 additive extension: the same rule for the Python
# side. python/tapid/ is the TAPID Python SDK -- core's host-side face -- and
# must not import or name model code (models.*) or test-owned code
# (pipeline_cases.*, tests.*); models/ python may import tapid.*, and tests
# may import anything. This half is a python `ast` check
# (cpp_boundary_parser.py's "pyboundary" mode), not a regex: a forbidden
# import nested inside a function body, or reached only via
# importlib.import_module("models...."), must be caught the same as a
# top-level import.
set -u

RUN_SELF_TEST=0
if [ "${1:-}" = "--self-test" ]; then
    RUN_SELF_TEST=1
    shift
fi
[ "$#" -eq 0 ] || { echo "unknown argument: $1" >&2; exit 1; }

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/../../.." && pwd))"
BOUNDARY_PARSER=tests/ut/source_contracts/cpp_boundary_parser.py

# Phase 3: thin_gemm.cuh, model_format_hf_qwen.{cuh,cu} and sops_builtin.cu
# (the builtin SOP authoring TU that names the common op ids and private
# builtin node ids) have all moved out of include/tapid, src/tapid and src/
# into models/**, so they no longer land in the scan globs below and the
# temporary exclusion list Phase 1/2 needed for them is gone.

# include/*.cuh and src/*.cu stay in the scan (glob-only, no recursion) in case
# a flat file lands there again; include/core/** and src/core/** are the
# Phase 2 core locations and are scanned recursively.
FILES=()
while IFS= read -r f; do
    [ -f "$f" ] || continue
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
    echo "core_model_boundary: FAIL (scan set is empty — glob(s) in tests/ut/source_contracts/core_model_boundary.sh matched nothing; fix the globs, do not treat an empty scan as a pass)" >&2
    exit 1
fi

scan_core_files() {
    python3 "$BOUNDARY_PARSER" core "$@"
}

# ${FILES[@]+"${FILES[@]}"} is the bash-3.2-safe empty-array idiom under
# `set -u` (see tests/ut/source_contracts/sdk_boundary_lint.sh); FILES is already checked non-empty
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

# ---- Python SDK half (project-layout Phase 6) --------------------------
# python/tapid/ (recursive; the phase5b subpackage and cases_dev/ live under
# it) is the whole Python SDK scan set. It has no C++ counterpart to the
# include/src split above -- one tree, scanned recursively.
PY_FILES=()
while IFS= read -r f; do
    [ -f "$f" ] || continue
    PY_FILES+=("$f")
done < <(find python/tapid -type f -name '*.py' -not -path '*/__pycache__/*' | sort)

if [ "${#PY_FILES[@]}" -eq 0 ]; then
    echo "core_model_boundary: FAIL (python scan set is empty — the python/tapid glob in tests/ut/source_contracts/core_model_boundary.sh matched nothing; fix the glob, do not treat an empty scan as a pass)" >&2
    exit 1
fi

scan_python_files() {
    python3 "$BOUNDARY_PARSER" pyboundary "$@"
}

py_hits=$(scan_python_files "${PY_FILES[@]}")
n_py_hits=0
if [ -n "$py_hits" ]; then
    n_py_hits=$(printf '%s\n' "$py_hits" | wc -l | tr -d ' ')
fi

if [ "$n_py_hits" -gt 0 ]; then
    printf '%s\n' "$py_hits"
    echo "core_model_boundary: FAIL (python SDK->model/test dependency, $n_py_hits hit(s))" >&2
    exit 1
fi

# Reproducible negative contract for the vocabulary rule. It intentionally
# expects rejection and never modifies the repository:
#   bash tests/ut/source_contracts/core_model_boundary.sh --self-test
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

    # Python half negatives. Each must be individually caught by the ast
    # check -- a forbidden import buried inside a function body (the shape
    # the pre-Phase-6 abi.py violation actually had: `from
    # tapid.phase5b.qwen27b import QWEN27B_WEIGHT_ROLES` at module level is
    # the easy case; a lazy import reached only when a function runs is the
    # one a naive top-of-file grep would miss), and a dynamic
    # importlib.import_module(...) string form.
    printf 'def f():\n    from models.model_assembly.qwen3_6_27b_dense import qwen27b\n    return qwen27b\n' \
        > "$_boundary_tmp/bad_nested_import.py"
    if [ -z "$(scan_python_files "$_boundary_tmp/bad_nested_import.py")" ]; then
        echo "core_model_boundary self-test: nested 'from models...' import was accepted" >&2
        exit 1
    fi
    printf 'import importlib\n\n\ndef f():\n    return importlib.import_module("models.model_assembly.qwen3_6_27b_dense")\n' \
        > "$_boundary_tmp/bad_import_module.py"
    if [ -z "$(scan_python_files "$_boundary_tmp/bad_import_module.py")" ]; then
        echo "core_model_boundary self-test: importlib.import_module(\"models...\") was accepted" >&2
        exit 1
    fi
    printf 'import importlib\nimport pipeline_cases\nfrom tests import fixtures_shadow_case\n\n\ndef g():\n    return importlib.import_module("tests.ut.python.fixtures_shadow_case")\n' \
        > "$_boundary_tmp/bad_pipeline_and_tests.py"
    if [ "$(scan_python_files "$_boundary_tmp/bad_pipeline_and_tests.py" | wc -l | tr -d ' ')" -lt 3 ]; then
        echo "core_model_boundary self-test: not every pipeline_cases/tests import form was caught" >&2
        exit 1
    fi
    printf 'from __future__ import annotations\n\nimport ctypes\nimport os\n\nfrom tapid.bench.case import Case\n' \
        > "$_boundary_tmp/ok.py"
    if [ -n "$(scan_python_files "$_boundary_tmp/ok.py")" ]; then
        echo "core_model_boundary self-test: a clean SDK file was rejected" >&2
        exit 1
    fi
    echo "core_model_boundary: python negative self-test OK"
fi

echo "core_model_boundary: OK"
