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

echo "issue136 waitlist source contracts: PASS"
