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
#
# Any hit means core still depends on model code; print the offending lines
# and fail.
set -u

cd "$(dirname "$0")/.."

# Model-side files still living under core paths. src/sops_builtin.cu is the
# builtin SOP authoring TU (a developer TU on the public SDK that names the
# common op / node-kind ids); it moves to models/sop/common in Phase 3.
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
PATTERN='#[[:space:]]*include[[:space:]]*["<](models/|kernels/)|qwen27b::|model_config'

# ${FILES[@]+"${FILES[@]}"} is the bash-3.2-safe empty-array idiom under
# `set -u` (see tests/sdk_boundary_lint.sh); FILES is already checked non-empty
# above, but the idiom is kept so this line stays safe if that guard is ever
# refactored out from under it.
hits=$(grep -nE "$PATTERN" ${FILES[@]+"${FILES[@]}"} 2>/dev/null)
# Phase 1c.3 moves common ids out of core before removing the named special
# cases in 1c.5/1c.6. scheduler_daemons.cu's Down special case is gone (Phase
# 1c.6: expert_matrix_base lives on the KernelDescriptor instead), so it no
# longer needs this exemption. Allow ONLY the ID header at the remaining site;
# kernel implementation/model includes stay banned.
hits=$(printf '%s\n' "$hits" | grep -vE '^src/device_agent\.cu:[0-9]+:#include "kernels/op_ids\.cuh"([[:space:]]*//.*)?$' || true)
n_hits=0
if [ -n "$hits" ]; then
    n_hits=$(printf '%s\n' "$hits" | wc -l | tr -d ' ')
fi

if [ "$n_hits" -gt 0 ]; then
    printf '%s\n' "$hits"
    echo "core_model_boundary: FAIL (core->model dependency, $n_hits hit(s))" >&2
    exit 1
fi

echo "core_model_boundary: OK"
