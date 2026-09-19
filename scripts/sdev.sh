#!/usr/bin/env bash
# sdev.sh — one-line SOP develop/test loop, the companion to kdev.sh.
#
#   ./scripts/sdev.sh                  # build + run every wired SOP case
#   ./scripts/sdev.sh example          # build + run one case
#   ./scripts/sdev.sh --clean example  # force full rebuild first
#   ./scripts/sdev.sh --list           # what is wired up
#
# kdev.sh benches ONE WorkerOP body with a hand-built TileCtx and no scheduler.
# sdev.sh runs your SOP through the REAL daemons: SopFor resolution, per-stage
# extents, scratch claim/release, the dependency edges between stages, weight
# stamping, terminal publication. A green kdev.sh says your math is right; a
# green sdev.sh says your stage plan is too.
#
# TO ADD YOUR SOP:
#   1. models/sop/$MODEL/<your>.cu + <your>.cuh  (copy example_sop.*)
#   2. one row in kCases[] in tests/st/models/sop_gate_test.cu
#   3. ./scripts/sdev.sh <your case name>
#
# Env:
#   ARCH=sm_80     GPU arch (default sm_80 for A100; sm_89 for the older L20X node)
#   GPUS="0 1 2 3" physical GPU ids; the runner needs MAX_DEVICES of them
#   TIMEOUT=900    seconds before the run is killed
#   MODEL=qwen3_6_27b_dense  which models/{workerop,sop}/<MODEL>/ tree to link
#                  (matches the Makefile's MODEL ?= default; see MODEL_SOP_SRCS)
#
# Exit code is the test's. It is NEVER taken through a pipe — piped exit codes
# have burned this project before (see the node memory note).

set -u
set -o pipefail 2>/dev/null || true   # bash≥3.0; older bash lacks pipefail and
                                      # would warn. Split out so it degrades
                                      # gracefully (no -e here, so non-fatal either
                                      # way, but this keeps stderr quiet).

ARCH="${ARCH:-sm_80}"
GPUS="${GPUS:-0 1 2 3}"
TIMEOUT="${TIMEOUT:-900}"
MODEL="${MODEL:-qwen3_6_27b_dense}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

BIN="build/sop_gate_test"
DO_CLEAN=0
CASES=()

for arg in "$@"; do
  case "$arg" in
    --clean)    DO_CLEAN=1 ;;
    --list)     [[ -x "$BIN" ]] && exec "$BIN" --list
                echo "not built yet; run ./scripts/sdev.sh first" >&2; exit 1 ;;
    -h|--help)  sed -n '2,28p' "$0"; exit 0 ;;
    -*)         echo "unknown flag: $arg" >&2; exit 2 ;;
    *)          CASES+=("$arg") ;;
  esac
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

# ---- 1. boundary lint ------------------------------------------------------
# A SOP TU that reaches into the scheduler compiles fine and quietly stops being
# a drop-in. Cheaper to fail here than to find out at review.
say "boundary lint (models/sop/$MODEL must include public headers only)"
bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir "models/sop/$MODEL"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo ""
  echo "BOUNDARY LINT FAILED (exit $rc)."
  echo "  A file under models/sop/$MODEL/ names a private core header."
  echo "  The lint greps raw content, so a header name in a COMMENT trips it too."
  exit $rc
fi

# ---- 2. build --------------------------------------------------------------
# Header dependencies ARE tracked (-MMD -MP + consumed .d files). --clean is for
# a build/ directory created before that landed: no .d beside those objects, so
# nothing knows they are stale.
if [[ $DO_CLEAN -eq 1 ]]; then
  say "make clean"
  make clean
fi

say "building sop-gate-test (ARCH=$ARCH MODEL=$MODEL)"
make sop-gate-test ARCH="$ARCH" MODEL="$MODEL"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo ""
  echo "BUILD FAILED (exit $rc)."
  echo "  - new SOP TU not picked up? it must be models/sop/$MODEL/*.cu (wildcard),"
  echo "    and its basename must be unique across every vpath directory."
  echo "  - changed a .cuh and it did not take effect? re-run with --clean once."
  exit $rc
fi

# ---- 3. run ----------------------------------------------------------------
say "running (GPUS=$GPUS, timeout=${TIMEOUT}s)"
timeout "$TIMEOUT" "./$BIN" $GPUS "${CASES[@]+"${CASES[@]}"}"
rc=$?

if [[ $rc -eq 124 ]]; then
  echo ""
  echo "TIMED OUT after ${TIMEOUT}s. For a SOP that usually means a dependency edge"
  echo "that never clears: a stage[i].dep too weak to gate the next stage leaves the"
  echo "WaitList holding tiles forever. Re-run with TIMEOUT=1800 to confirm it is a"
  echo "hang and not just a slow case."
  exit 124
fi
exit $rc
