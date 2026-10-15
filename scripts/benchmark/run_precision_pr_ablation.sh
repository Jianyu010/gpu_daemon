#!/usr/bin/env bash
set -euo pipefail
TAPID_REPRO_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
exec "${TAPID_PYTHON:-python3}" "$TAPID_REPRO_REPO/python/benchmarks/qwen35/precision/reproduce.py" "$@"
