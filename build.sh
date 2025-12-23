#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./build.sh [DATA_DIR] [APP_PATH] [MAKE_TARGET]
#
# Examples:
#   ./build.sh
#   ./build.sh data ./bin/app
#   ./build.sh data ./a.out all

DATA_DIR="${1:-data}"
APP_PATH="${2:-./app}"

echo "[1/4] Generating input binaries into: ${DATA_DIR}"
python3 inputs/generate_data.py

echo "[2/4] Computing Python reference outputs into: ${DATA_DIR}"
python3 inputs/cpu_compute.py

echo "[3/4] Building with make target"
make

echo "[4/4] Running app: ${APP_PATH} ${DATA_DIR}"
if [[ ! -x "${APP_PATH}" ]]; then
  echo "ERROR: app not found or not executable: ${APP_PATH}"
  echo "Tip: pass the correct path as the 2nd argument, e.g. ./build.sh data ./your_exe"
  exit 1
fi

"${APP_PATH}" "${DATA_DIR}"