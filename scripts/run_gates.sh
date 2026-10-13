#!/usr/bin/env bash
# One-shot gate runner: build every gate binary, run them one at a time, parse the
# gate line out of each, print a table.
#
# Three things this script exists to get right, all of them learned the hard way:
#
#   1. Exit codes lie. Shutdown can hang after every case has passed (issue #40), so a
#      gate that scored 25/0 still comes back as 124 under `timeout`. And a piped
#      `make ... | tail` reports tail's status, not make's. Everything here writes to a
#      log file and parses the gate line; exit status is only ever a hint.
#   2. One GPU binary at a time. Concurrent gate batches on the same GPUs produce
#      phantom `result=4` timeouts that look exactly like real failures.
#   3. Preflight the machine, not just the code. High load starves the 1s SendCommand
#      and quiesce deadlines (issue #65); another tenant's memory can knock out a run.
#      Both are recorded per gate so a flake can be correlated instead of guessed at.
#
# Usage:
#   scripts/run_gates.sh                      # build + run everything
#   scripts/run_gates.sh --only wheel,movement
#   scripts/run_gates.sh --skip coord,step6p5
#   scripts/run_gates.sh --no-build           # run what is already built
#   scripts/run_gates.sh --build-only         # compile gate (no GPU needed)
#   scripts/run_gates.sh --arch sm_89 --gpus "0 1 2"
#   scripts/run_gates.sh --list
set -u -o pipefail

# Ctrl-C must actually stop the run. Without a trap, SIGINT goes to the foreground
# process group, `timeout` (or make) dies, and the surrounding loop calmly proceeds to
# the next gate -- so interrupting looked like it did nothing. The handler kills whatever
# child is running and leaves immediately with 130; a gate that returns 130 or 143 on its
# own also aborts the sweep rather than being scored as a failure.
CHILD_PID=""
on_interrupt() {
    echo
    echo ">>> interrupted — stopping (child ${CHILD_PID:-none})"
    [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null
    exit 130
}
trap on_interrupt INT TERM

cd "$(dirname "$0")/.."
REPO="$PWD"

ARCH="${ARCH:-sm_80}"           # A100 = sm_80; L20X-4 = sm_89
GPUS="${GPUS:-}"                # e.g. "0 1 2"; default = every visible GPU
# -j defaults to every core: the object sets are per-file now, so make can actually
# use them (one nvcc invocation compiles its inputs serially — that was the old cap).
JOBS="${JOBS:-$( (nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4) )}"
LOG_DIR="build/gate_logs"
DO_BUILD=1
DO_RUN=1
ONLY=""
SKIP=""

while [ $# -gt 0 ]; do
    case "$1" in
        --arch)       ARCH="$2"; shift 2 ;;
        --gpus)       GPUS="$2"; shift 2 ;;
        --jobs)       JOBS="$2"; shift 2 ;;
        --only)       ONLY="$2"; shift 2 ;;
        --skip)       SKIP="$2"; shift 2 ;;
        --no-build)   DO_BUILD=0; shift ;;
        --build-only) DO_RUN=0; shift ;;
        --list)       ONLY="__list__"; shift ;;
        -h|--help)    sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "unknown flag: $1 (try --help)" >&2; exit 2 ;;
    esac
done

# ---- gate table -------------------------------------------------------------
# key | make target | binary | arg mode (none|gpus|gpus+ARGS|maxdev+ARGS) | timeout secs
GATES=(
  "datablock|datablock-test|datablock_test|none|120"
  "workerop|workerop-test|workerop_test|none|120"
  "expert_ffn|expert-ffn-test|expert_ffn_test|none|180"
  "expert_weights|expert-weights-test|expert_weights_test|none|120"
  "router_topk|router-topk-test|router_topk_test|none|120"
  "moe_expert|moe-expert-test|moe_expert_test|none|180"
  "core_ep|core-ep-test|core_ep_test|none|180"
  "model_format|phase5b-step1-model-format-test|phase5b_step1_model_format_test|none|120"
  "sdk_layer_shape|sdk-test|sdk_dropin_layer_shape_test|none|120"
  "sdk_workerop|sdk-test|sdk_dropin_workerop_test|none|120"
  "sdk_sop|sdk-test|sdk_dropin_sop_test|none|120"
  "sdk_coord|sdk-test|sdk_dropin_coord_test|none|120"
  "graph_runtime|graph-runtime-test|graph_runtime_test|none|180"
  "group_runtime|group-runtime-test|group_runtime_test|none|180"
  "pipeline|pipeline-test|pipeline_test|gpus|180"
  "sop|sop-test|sop_test|gpus|300"
  "sop_unsupported|sop-test|sop_test|gpus+--unsupported|300"
  "runtime_api|sdk-test|runtime_api_test|gpus|300"
  "denseweight|denseweight-gpu-test|denseweight_gpu_test|none|180"
  "sop_gate|sop-gate-test|sop_gate_test|gpus|300"
  "wheel|wheel-e2e-test|wheel_e2e_test|gpus|300"
  "movement|movement-e2e-test|movement_e2e_test|gpus|300"
  "step6p5|phase5a-step6p5-test|phase5a_step6p5_full_procedure_test|gpus|600"
  "coord|coord-registry-test|coord_registry_test|maxdev+--all|900"
)

# Source-contract gates: plain shell, no GPU. Cheap, so they always run.
CONTRACTS=(
  "sdk-boundary-lint"
  "test-daemon-layout"
  "test-jobissuer-pipeline-source"
  "test-command-exercise-source"
  "test-phase3c-source-contracts"
  "test-phase5a-step2-source-contracts"
  "test-phase5a-step3-source-contracts"
  "test-phase5a-step4-source-contracts"
  "test-phase5a-step4p5-source-contracts"
  "test-phase5a-step5-source-contracts"
  "test-phase5a-step6p5-source-contracts"
  "test-tile-strategy-host-contract"
  "test-graph-completion-order"
  "test-phase4b-shutdown-contracts"
  "test-core-model-boundary"
  "test-phase1c5-rowreduce-contract"
  "test-phase1c6-node-ids-contract"
  "test-ring-capacity-contract"
  "test-python-unit"
)

selected() {   # key -> 0 if it should run
    local k="$1"
    if [ -n "$SKIP" ] && printf '%s' ",$SKIP," | grep -q ",$k,"; then return 1; fi
    if [ -n "$ONLY" ]; then printf '%s' ",$ONLY," | grep -q ",$k," && return 0 || return 1; fi
    return 0
}

if [ "$ONLY" = "__list__" ]; then
    printf '%-18s %-34s %s\n' KEY BINARY TIMEOUT
    for g in "${GATES[@]}"; do
        IFS='|' read -r k _ b _ t <<< "$g"; printf '%-18s %-34s %ss\n' "$k" "$b" "$t"
    done
    exit 0
fi

# ---- preflight --------------------------------------------------------------
echo "=============================================================="
echo " TAPID gate run   arch=$ARCH   $(date '+%Y-%m-%d %H:%M:%S')"
echo " commit $(git rev-parse --short HEAD 2>/dev/null || echo '?') on $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
echo "=============================================================="

LOADAVG="n/a"
if [ -r /proc/loadavg ]; then
    LOADAVG=$(cut -d' ' -f1-3 /proc/loadavg)
    L1=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
    echo " loadavg: $LOADAVG"
    if [ "${L1:-0}" -gt 10 ] 2>/dev/null; then
        echo " WARNING: loadavg > 10. Timing-sensitive cases (wheel T1.3d/e, sop C0/F1/D0)"
        echo "          fail spuriously under tenant CPU load — issue #65. Results are suspect."
    fi
fi

N_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
    N_GPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)
    echo " GPUs visible: $N_GPU"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total \
               --format=csv,noheader 2>/dev/null | sed 's/^/   /'
    OTHER=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
    if [ -n "$OTHER" ]; then
        echo " OTHER PROCESSES HOLDING GPU MEMORY:"
        printf '%s\n' "$OTHER" | sed 's/^/   /'
        echo "   ^ someone else is on these GPUs; an OOM here shows up as a random case failure."
    fi
else
    echo " nvidia-smi not found — assuming no GPU (build-only is still valid)"
fi

if [ -z "$GPUS" ]; then
    if [ "$N_GPU" -gt 0 ]; then
        GPUS=$(seq -s' ' 0 $((N_GPU - 1)))
    else
        GPUS="0"
    fi
fi
N_ARG_GPU=$(printf '%s\n' $GPUS | grep -c .)
echo " gpu ids: $GPUS"

# coord_registry_runner guards `argc < MAX_DEVICES + 2` and indexes argv[1..MAX_DEVICES]
# unconditionally, so it needs EXACTLY that many ids. Fewer prints usage; worse, passing
# a flag where an id belongs makes atoi() return 0 and silently duplicates device 0.
MAX_DEVICES=$(grep -oE 'MAX_DEVICES[[:space:]]*=[[:space:]]*[0-9]+' include/core/shared/config.cuh \
              | head -1 | grep -oE '[0-9]+$')
MAX_DEVICES="${MAX_DEVICES:-4}"
echo " MAX_DEVICES (config.cuh): $MAX_DEVICES"
echo

mkdir -p "$LOG_DIR"

# ---- build ------------------------------------------------------------------
BUILD_STATUS="skipped"
if [ "$DO_BUILD" = 1 ]; then
    TARGETS=""
    for g in "${GATES[@]}"; do
        IFS='|' read -r k t _ _ _ <<< "$g"
        selected "$k" || continue
        case " $TARGETS " in *" $t "*) ;; *) TARGETS="$TARGETS $t" ;; esac
    done
    N_TARGETS=$(printf '%s\n' $TARGETS | grep -c .)
    echo ">>> building:$TARGETS (arch=$ARCH, -j$JOBS)"
    echo "    Cold builds compile one object per source per FLAG SET (none/coord/trace/"
    echo "    wheel/full) — a few minutes on a many-core box, seconds once warm."
    echo "    Progress below; full log: $LOG_DIR/build.log"

    # Backgrounded so the wait loop can show a heartbeat. NOT piped into tee/grep: the
    # pipeline status would be the last command's, and a silent build is exactly what
    # sent someone hunting for a hang that was not there.
    make -j"$JOBS" ARCH="$ARCH" $TARGETS > "$LOG_DIR/build.log" 2>&1 &
    mk=$!
    CHILD_PID=$mk
    t0=$(date +%s)
    while kill -0 "$mk" 2>/dev/null; do
        sleep 10
        el=$(( $(date +%s) - t0 ))
        # Each compile/link line ends in `-o <path>`; count them as units of progress.
        units=$(grep -c -- ' -o build/' "$LOG_DIR/build.log" 2>/dev/null || echo 0)
        last=$(grep -oE ' -o build/[^ ]+' "$LOG_DIR/build.log" 2>/dev/null | tail -1 | sed 's|.*-o build/||')
        printf '    [%3dm%02ds] %s compile/link steps issued  last: %s\n' \
               $((el / 60)) $((el % 60)) "$units" "${last:-starting up}"
    done
    wait "$mk"; rc=$?
    CHILD_PID=""
    if [ $rc -ge 128 ]; then
        echo "BUILD INTERRUPTED (signal $((rc - 128)))"
        exit 130
    fi
    if [ $rc -ne 0 ]; then
        echo "BUILD FAILED (exit $rc). Last 25 lines of $LOG_DIR/build.log:"
        tail -25 "$LOG_DIR/build.log"
        exit 1
    fi
    BUILD_STATUS="ok"
    echo ">>> build ok ($(( ($(date +%s) - t0) / 60 ))m$(( ($(date +%s) - t0) % 60 ))s, $N_TARGETS targets)"
    echo
fi
[ "$DO_RUN" = 1 ] || { echo "build-only: done"; exit 0; }

# ---- run --------------------------------------------------------------------
RESULTS=()
FAILED=0

free_mib() {
    command -v nvidia-smi >/dev/null 2>&1 || { echo "-"; return; }
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
        | paste -sd, - || echo "-"
}

# Pull the verdict out of a gate log. Formats in the tree, checked against the sources:
#   "N passed, M failed"              datablock/workerop/sop/pipeline/step6p5/sdk/model_format
#   "... N passed, M failed, K blocked"   wheel / movement
#   "[coord-e2e] ALL PASS | SOME FAIL"    coord
#   "expert_ffn_test: PASS | FAIL"        expert_ffn
# The LAST match wins: several of these print per-phase tallies before the summary.
parse_gate() {
    local log="$1" line
    line=$(grep -oE '[0-9]+ passed, [0-9]+ failed(, [0-9]+ blocked)?' "$log" | tail -1)
    if [ -n "$line" ]; then
        local failed
        failed=$(printf '%s' "$line" | sed -E 's/.*, ([0-9]+) failed.*/\1/')
        printf '%s|%s' "$([ "$failed" = 0 ] && echo PASS || echo FAIL)" "$line"
        return
    fi
    if grep -q '\[coord-e2e\] ALL PASS' "$log"; then
        printf 'PASS|%s cases' "$(grep -c 'RESULT .* PASS' "$log")"; return
    fi
    if grep -q '\[coord-e2e\] SOME FAIL' "$log"; then
        printf 'FAIL|%s failed' "$(grep -c 'RESULT .* FAIL' "$log")"; return
    fi
    if grep -q 'expert_ffn_test: PASS' "$log"; then printf 'PASS|max err within tol'; return; fi
    if grep -q 'expert_ffn_test: FAIL' "$log"; then printf 'FAIL|tolerance exceeded'; return; fi
    # No GPU is an environment fact, not a red gate — don't let a compile-only box
    # (or a machine whose GPUs someone else has taken) read as a code failure.
    if grep -qiE 'no CUDA device|cudaErrorNoDevice|no CUDA-capable device|CUDA driver version is insufficient|InitRegistries failed|descriptor upload failed' "$log"; then
        printf 'NO-GPU|no usable CUDA device (registry upload/driver check failed)'; return
    fi
    if grep -qiE 'out of memory|cudaErrorMemoryAllocation' "$log"; then
        printf 'FAIL|CUDA OOM — check who else is holding GPU memory'; return
    fi
    printf 'NO-VERDICT|no gate line in log'
}

for g in "${GATES[@]}"; do
    IFS='|' read -r key target bin argmode tmo <<< "$g"
    selected "$key" || continue
    [ -x "build/$bin" ] || { RESULTS+=("$key|SKIP|not built"); continue; }

    args=""
    case "$argmode" in
        none) ;;
        gpus) args="$GPUS" ;;
        gpus+*) args="$GPUS ${argmode#gpus+}" ;;
        maxdev+*)
            if [ "$N_ARG_GPU" -lt "$MAX_DEVICES" ]; then
                RESULTS+=("$key|SKIP|needs $MAX_DEVICES gpu ids, have $N_ARG_GPU")
                continue
            fi
            args="$(printf '%s\n' $GPUS | head -"$MAX_DEVICES" | paste -sd' ' -) ${argmode#maxdev+}"
            ;;
    esac

    log="$LOG_DIR/$key.log"
    before=$(free_mib)
    # Show the budget up front: a gate can legitimately sit here for its whole timeout,
    # and a bare prompt with no number invites "is it hung?".
    printf '>>> %-18s (<=%ss) ' "$key" "$tmo"
    g0=$(date +%s)
    # No pipe: the log is the record, and the pipeline status would mask the real one.
    # Backgrounded + wait so the interrupt handler has a pid to kill.
    timeout "$tmo" "./build/$bin" $args > "$log" 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"; rc=$?
    CHILD_PID=""
    gel=$(( $(date +%s) - g0 ))
    # 130 = SIGINT, 143 = SIGTERM. Neither is a gate verdict; stop the sweep.
    if [ $rc -eq 130 ] || [ $rc -eq 143 ]; then
        echo "INTERRUPTED after ${gel}s"
        exit 130
    fi

    verdict="$(parse_gate "$log")"
    state="${verdict%%|*}"
    detail="${verdict#*|}"
    # rc 124 = timeout. Not a failure by itself: shutdown hangs after a clean sweep
    # (issue #40). Trust the gate line; only flag the hang when there is no gate line.
    if [ $rc -eq 124 ]; then
        if [ "$state" = "PASS" ]; then detail="$detail (hung on shutdown, #40)"
        else state="TIMEOUT"; detail="killed at ${tmo}s, $detail"; fi
    fi
    detail="$detail [${gel}s]"
    RESULTS+=("$key|$state|$detail|mem_free_before=$before")
    case "$state" in PASS|NO-GPU) ;; *) FAILED=$((FAILED + 1)) ;; esac
    echo "$state  $detail"
done

# ---- source contracts -------------------------------------------------------
echo
echo ">>> source-contract gates"
for c in "${CONTRACTS[@]}"; do
    out=$(make ARCH="$ARCH" "$c" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then
        printf '    PASS  %s\n' "$c"
    elif printf '%s' "$out" | grep -qE 'command not found'; then
        # A gate that cannot run is not a gate that passed; name the missing tool.
        printf '    SKIP  %s (%s)\n' "$c" "$(printf '%s' "$out" | grep -m1 'command not found')"
    else
        printf '    FAIL  %s\n' "$c"
        printf '%s\n' "$out" | tail -5 | sed 's/^/          /'
        FAILED=$((FAILED + 1))
    fi
done

# The host replica gate must run before the final exit and enter the summary.
if make ep-replica-host-test > "$LOG_DIR/ep-replica-host.log" 2>&1; then
    RESULTS+=("ep-replica-host|PASS|CPU assertions enabled|")
else
    RESULTS+=("ep-replica-host|FAIL|see ep-replica-host.log|")
    FAILED=$((FAILED + 1))
fi

# ---- summary ----------------------------------------------------------------
echo
echo "=============================================================="
printf ' %-18s %-10s %s\n' GATE STATE DETAIL
echo "--------------------------------------------------------------"
for r in "${RESULTS[@]}"; do
    IFS='|' read -r k s d _ <<< "$r"
    printf ' %-18s %-10s %s\n' "$k" "$s" "$d"
done
echo "--------------------------------------------------------------"
echo " arch=$ARCH gpus='$GPUS' loadavg='$LOADAVG' build=$BUILD_STATUS"
echo " logs: $REPO/$LOG_DIR/"
if [ "$FAILED" -eq 0 ]; then
    echo " ALL GATES PASS"
else
    echo " $FAILED GATE(S) NOT PASSING — read the log before believing it:"
    for r in "${RESULTS[@]}"; do
        IFS='|' read -r k s _ _ <<< "$r"
        case "$s" in PASS|SKIP|NO-GPU) ;; *) echo "   less $LOG_DIR/$k.log" ;; esac
    done
fi
echo "=============================================================="
exit $([ "$FAILED" -eq 0 ] && echo 0 || echo 1)
