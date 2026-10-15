#!/usr/bin/env bash
set -euo pipefail
: "${TAPID_PRECISION_CONFIG:?set the config.json produced by prepare}"
TAPID_REPRO_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TAPID_REPRO_SCRIPT="$TAPID_REPRO_REPO/python/benchmarks/qwen35/precision/supplement.py"
"${TAPID_PYTHON:-python3}" -u "$TAPID_REPRO_SCRIPT" prepare-build
"${TAPID_PYTHON:-python3}" -u "$TAPID_REPRO_SCRIPT" run
