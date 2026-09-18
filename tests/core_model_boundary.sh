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

PATTERN='#include "models/|#include "kernels/expert_ffn|qwen27b::|model_config'

hits=$(grep -nE "$PATTERN" "${FILES[@]}" 2>/dev/null)
n_hits=0
if [ -n "$hits" ]; then
    n_hits=$(printf '%s\n' "$hits" | wc -l | tr -d ' ')
fi

if [ "$n_hits" -gt 0 ]; then
    printf '%s\n' "$hits"
    echo "FAIL core->model dependency ($n_hits hit(s))" >&2
    exit 1
fi

echo "PASS core-model boundary"
