#!/usr/bin/env bash
set -euo pipefail

source_file="src/scheduler_daemons.cu"

fail() {
    echo "[FAIL] $1" >&2
    exit 1
}

grep -q 'TryClaimWaitListSlot' "$source_file" || \
    fail "try_enqueue_waiting must use bounded direct-index claim"
grep -q 'WaitKey::FromJob' "$source_file" || \
    fail "try_enqueue_waiting must publish a WaitKey sidecar"
grep -q 'WaitListSetOccupied' "$source_file" || \
    fail "try_enqueue_waiting must publish occupancy after ready"

producer_block=$(awk '/__device__ bool try_enqueue_waiting\(/,/^}/' "$source_file")
printf '%s\n' "$producer_block" | grep -q 'slots\[slot\]\.ready\.store(1u' || \
    fail "producer must publish ready before occupancy"
printf '%s\n' "$producer_block" | grep -q 'WaitListSetOccupied' || \
    fail "producer must set occupancy after ready publication"

promoter_block=$(sed -n '/__device__ void PromoteReadyWaitingJobs(/,/^\/\/ Issue #122 RFC/p' "$source_file")
printf '%s\n' "$promoter_block" | grep -q 'WaitListIsOccupied' || \
    fail "promoter must prune candidates with the occupancy hint"
first_occ=$(printf '%s\n' "$promoter_block" | grep -n -m1 'WaitListIsOccupied' | cut -d: -f1)
first_job=$(printf '%s\n' "$promoter_block" | grep -n -m1 'Job job =' | cut -d: -f1)
[ -n "$first_occ" ] && [ -n "$first_job" ] && [ "$first_occ" -lt "$first_job" ] || \
    fail "promoter must check occupancy before reading the Job payload"
printf '%s\n' "$promoter_block" | grep -q 'WaitListClearOccupied' || \
    fail "promoter must clear occupancy on successful promotion"

echo "issue136 waitlist source contracts: PASS"
