#!/usr/bin/env bash
# core_model_boundary.sh — project-layout plan Phase 1: core must NEVER
# include or name model code (docs/superpowers/plans/2026-09-18-project-layout-baseline.md).
#
# Scans the core surface (include/*.cuh, include/tapid/*.cuh, src/*.cu,
# src/tapid/*.cu — excluding the two model-side public headers that have not
# moved out yet) for any of:
#   #include "models/          (a core file pulling in model headers)
#   #include "kernels/expert_ffn   (a core file pulling in the model kernel pool)
#   qwen27b::                  (a core file naming the Qwen model namespace)
#   model_config                (the pre-Phase-1 model-owned capacity namespace)
#
# NOTE on scope: the ideal rule is "core includes nothing under kernels/" (all
# op-kernel code, include/kernels + src/kernels, is model/op-authoring surface,
# not core). That broader rule does NOT land yet — func_registry.cuh still
# includes kernels/matrix_sum.cuh, kernels/elem_mul.cuh, kernels/gemm.cuh,
# kernels/softmax.cuh and kernels/activations.cuh via its Tier-1 switch. The
# broader `kernels/` pattern lands in Phase 1b when that Tier-1 switch in
# func_registry.cuh is deleted; until then we keep the narrower
# `kernels/expert_ffn` hit (the model-specific kernel pool) so the gate stays
# green without masking the still-open Tier-1 dependency.
#
# Any hit means core still depends on model code; print the offending lines
# and fail.
set -u

cd "$(dirname "$0")/.."

EXCLUDE_RE='^(include/tapid/thin_gemm\.cuh|include/tapid/model_format_hf_qwen\.cuh|src/tapid/model_format_hf_qwen\.cu)$'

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
# #[[:space:]]*include[[:space:]]*["<]kernels/expert_ffn   (model kernel pool)
# qwen27b::                                       (Qwen model namespace)
# model_config                                    (pre-Phase-1 model-owned capacity namespace)
PATTERN='#[[:space:]]*include[[:space:]]*["<](models/|kernels/expert_ffn)|qwen27b::|model_config'

# ${FILES[@]+"${FILES[@]}"} is the bash-3.2-safe empty-array idiom under
# `set -u` (see tests/sdk_boundary_lint.sh); FILES is already checked non-empty
# above, but the idiom is kept so this line stays safe if that guard is ever
# refactored out from under it.
hits=$(grep -nE "$PATTERN" ${FILES[@]+"${FILES[@]}"} 2>/dev/null)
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
