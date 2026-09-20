#!/usr/bin/env bash
# pdev.sh — one-line PIPELINE develop/test loop. The third loop.
#
#   ./scripts/pdev.sh                  # build + run every wired case
#   ./scripts/pdev.sh example          # build + run one case
#   ./scripts/pdev.sh --clean example  # force full rebuild first
#   ./scripts/pdev.sh --list           # what is wired up
#   ./scripts/pdev.sh --registry       # every REGISTER_* in the .so
#   ./scripts/pdev.sh --no-synthetic gdn_mlp_layer  # DenseWeight only
#
# kdev.sh benches ONE WorkerOP body with a hand-built TileCtx and no scheduler.
# sdev.sh runs ONE SOP through the real daemons, but a case costs a C++ row and a
# C++ oracle. pdev.sh runs the same real daemons from python: a case is one file
# under tests/st/models/pipeline_cases/ holding input, weights and oracle together,
# and the oracle can call torch or read a golden.
#
# It does NOT replace sdev.sh. The ported cases (example, chain, residual) exist
# to prove the two agree; if pdev.sh and sdev.sh disagree on those, the scaffold
# is wrong, not the SOP.
#
# TO ADD YOUR CASE:
#   1. tests/st/models/pipeline_cases/<your>.py with build(abi) -> [Case(...)]
#   2. ./scripts/pdev.sh <your case name>
# No Makefile edit, no recompile -- as long as your SOP TU is already in
# models/sop/$MODEL/ (and its bodies in models/workerop/$MODEL/), both of
# which the shim links.
#
# Env:
#   ARCH=sm_89     GPU arch (sm_89 = L20X; sm_80 = A100)
#   GPUS="0"       comma- or space-separated PHYSICAL gpu ids
#   TIMEOUT=900    seconds before the run is killed
#   MODEL=qwen3_6_27b_dense  which models/{workerop,sop}/<MODEL>/ tree to link
#
# Exit code is the runner's. It is NEVER taken through a pipe — piped exit codes
# have burned this project before (see the node memory note).

set -u -o pipefail

ARCH="${ARCH:-sm_89}"
GPUS="${GPUS:-0}"
TIMEOUT="${TIMEOUT:-900}"
MODEL="${MODEL:-qwen3_6_27b_dense}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

LIB="build/libtapid_py.so"
DO_CLEAN=0
PASSTHRU=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean)     DO_CLEAN=1 ;;
    --list|--registry|--no-synthetic) PASSTHRU+=("$1") ;;
    --dtype)
      if [[ $# -lt 2 ]]; then
        echo "--dtype needs case, f32, or bf16" >&2
        exit 2
      fi
      PASSTHRU+=("$1" "$2")
      shift
      ;;
    --dtype=*)   PASSTHRU+=("$1") ;;
    -h|--help)   sed -n '2,36p' "$0"; exit 0 ;;
    -*)          echo "unknown flag: $1" >&2; exit 2 ;;
    *)           PASSTHRU+=("$1") ;;
  esac
  shift
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

# ---- 1. build --------------------------------------------------------------
# Header dependencies ARE tracked (-MMD -MP + consumed .d files). --clean is for a
# build/ directory created before that landed: no .d beside those objects, so
# nothing knows they are stale.
if [[ $DO_CLEAN -eq 1 ]]; then
  say "make clean"
  make clean
fi

say "building tapid-pyshim (ARCH=$ARCH MODEL=$MODEL)"
make tapid-pyshim ARCH="$ARCH" MODEL="$MODEL"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo ""
  echo "BUILD FAILED (exit $rc)."
  echo "  - new SOP TU not picked up? it must be models/sop/$MODEL/*.cu (wildcard),"
  echo "    its bodies models/workerop/$MODEL/*.cu, and each basename unique across the"
  echo "    vpath directories."
  echo "  - changed a .cuh and it did not take effect? re-run with --clean once."
  exit $rc
fi

if [[ ! -f "$LIB" ]]; then
  echo "build succeeded but $LIB is missing — check the tapid-pyshim rule" >&2
  exit 1
fi

# ---- 2. run ----------------------------------------------------------------
# Normalise "0 1 2" and "0,1,2" to the comma form the runner takes.
GPU_CSV="$(echo "$GPUS" | tr ' ' ',' | sed 's/,,*/,/g; s/^,//; s/,$//')"

say "running (GPUS=$GPU_CSV, timeout=${TIMEOUT}s)"
CASES_DIR="$REPO/tests/st/models/pipeline_cases"
# The runner lives in python/; the cases under tests/st/models/pipeline_cases/
# import the model package (models.model_assembly...), so the repo root has to
# be on PYTHONPATH too -- without it every case dies with
# "ModuleNotFoundError: No module named 'models'".
cd python
PYTHONPATH="$PWD:$REPO${PYTHONPATH:+:$PYTHONPATH}" \
  timeout "$TIMEOUT" python3 -u -m tapid.bench --gpus "$GPU_CSV" --cases-dir "$CASES_DIR" \
    "${PASSTHRU[@]+"${PASSTHRU[@]}"}"
rc=$?

if [[ $rc -eq 124 ]]; then
  echo ""
  echo "TIMED OUT after ${TIMEOUT}s. For a pipeline that usually means a dependency"
  echo "edge that never clears: a stage dep too weak to gate the next stage leaves"
  echo "the WaitList holding tiles forever. Re-run with TIMEOUT=1800 to confirm it"
  echo "is a hang and not just a slow case."
  exit 124
fi
exit $rc
