#!/usr/bin/env bash
# kdev.sh — one-line kernel develop/test loop for the Qwen3.6-27B port.
#
#   ./scripts/kdev.sh                    # build + run every wired kernel
#   ./scripts/kdev.sh rmsnorm            # build + run one kernel
#   ./scripts/kdev.sh --clean rmsnorm    # force full rebuild first
#   ./scripts/kdev.sh --list             # what is wired up
#   ./scripts/kdev.sh --goldens          # (re)generate golden vectors only
#   ./scripts/kdev.sh --real rmsnorm     # run against real 27B-width goldens
#
# Env:
#   ARCH=sm_80     GPU arch (default sm_80 = A100; L20X/Ada is sm_89)
#   GPU=0          CUDA_VISIBLE_DEVICES
#   TIMEOUT=300    seconds before the run is killed
#
# Exit code is the test's. It is NEVER taken through a pipe — piped exit codes
# have burned this project before (see the node memory note).

set -u -o pipefail

ARCH="${ARCH:-sm_80}"
GPU="${GPU:-0}"
TIMEOUT="${TIMEOUT:-300}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

BIN="build/qwen27b_kernel_test"
GOLDEN_TIER="tiny"
DO_CLEAN=0
ONLY_GOLDENS=0
KERNELS=()

for arg in "$@"; do
  case "$arg" in
    --clean)    DO_CLEAN=1 ;;
    --goldens)  ONLY_GOLDENS=1 ;;
    --real)     GOLDEN_TIER="real" ;;
    --list)     [[ -x "$BIN" ]] && exec "$BIN" --list
                echo "not built yet; run ./scripts/kdev.sh first" >&2; exit 1 ;;
    -h|--help)  sed -n '2,20p' "$0"; exit 0 ;;
    -*)         echo "unknown flag: $arg" >&2; exit 2 ;;
    *)          KERNELS+=("$arg") ;;
  esac
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

# ---- 1. goldens ------------------------------------------------------------
GOLDEN_DIR="tests/golden/$GOLDEN_TIER"
if [[ ! -d "$GOLDEN_DIR" || $ONLY_GOLDENS -eq 1 ]]; then
  say "generating goldens ($GOLDEN_TIER)"
  python3 scripts/gen_golden.py --tier "$GOLDEN_TIER" --out tests/golden
  rc=$?
  if [[ $rc -ne 0 ]]; then echo "golden generation failed" >&2; exit $rc; fi
fi
[[ $ONLY_GOLDENS -eq 1 ]] && exit 0

# ---- 2. build --------------------------------------------------------------
# Header dependencies ARE tracked (the Makefile compiles with -MMD -MP and consumes
# the .d files), so a .cuh edit rebuilds what depends on it. --clean is still the
# answer for a build/ directory created before that landed: those objects have no
# .d beside them, so nothing knows they are stale.
if [[ $DO_CLEAN -eq 1 ]]; then
  say "make clean"
  make clean
fi

say "building qwen27b-kernel-test (ARCH=$ARCH)"
make qwen27b-kernel-test ARCH="$ARCH"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo ""
  echo "BUILD FAILED (exit $rc)."
  echo "  - static_assert on TOKEN_COL_CAP/N_ROWS_BUFFER? config.cuh change has not landed;"
  echo "    that is the intended tripwire. Ask the Lead."
  echo "  - changed a .cuh and it did not take effect? build/ predates header-dep"
  echo "    tracking (no .d files beside the objects). Re-run with --clean once."
  exit $rc
fi

# ---- 3. run ----------------------------------------------------------------
say "running (GPU=$GPU, timeout=${TIMEOUT}s)"
CUDA_VISIBLE_DEVICES="$GPU" timeout "$TIMEOUT" \
  "./$BIN" --golden-dir "$GOLDEN_DIR" "${KERNELS[@]+"${KERNELS[@]}"}"
rc=$?

if [[ $rc -eq 124 ]]; then
  echo ""
  echo "TIMED OUT after ${TIMEOUT}s. A hang usually means a wrong StageDependency"
  echo "or an infinite loop in the body. Raise with TIMEOUT=600 to confirm."
  exit 124
fi
exit $rc
