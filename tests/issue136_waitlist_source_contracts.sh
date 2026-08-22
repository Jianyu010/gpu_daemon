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
grep -q 'PrepareWaitListSnapshot' "$source_file" || \
    fail "JobPromoter must fill a block-uniform waitlist snapshot"
grep -q 'WaitListScanSnapshot' "$source_file" || \
    fail "promoter must consume the waitlist snapshot ABI"
grep -q 'ReadyFromWaitListSnapshot' "$source_file" || \
    fail "promoter must use snapshot readiness as a pruning hint"

producer_block=$(awk '/__device__ bool try_enqueue_waiting\(/,/^}/' "$source_file")
printf '%s\n' "$producer_block" | grep -q 'slots\[slot\]\.ready\.store(1u' || \
    fail "producer must publish ready before occupancy"
printf '%s\n' "$producer_block" | grep -q 'WaitListSetOccupied' || \
    fail "producer must set occupancy after ready publication"

promoter_block=$(sed -n '/__device__ uint32_t PromoteReadyWaitingJobs(/,/^\/\/ Issue #122 RFC/p' "$source_file")
printf '%s\n' "$promoter_block" | grep -q 'snapshot->occ' || \
    fail "promoter must prune candidates with the occupancy snapshot"
printf '%s\n' "$promoter_block" | grep -q 'ReadyFromWaitListSnapshot' || \
    fail "promoter must prune candidates with snapshot counters"
first_occ=$(printf '%s\n' "$promoter_block" | grep -n -m1 'snapshot->occ' | cut -d: -f1)
first_job=$(printf '%s\n' "$promoter_block" | grep -n -m1 'Job job =' | cut -d: -f1)
[ -n "$first_occ" ] && [ -n "$first_job" ] && [ "$first_occ" -lt "$first_job" ] || \
    fail "promoter must check snapshot occupancy before reading the Job payload"
printf '%s\n' "$promoter_block" | grep -q 'WaitListClearOccupied' || \
    fail "promoter must clear occupancy on successful promotion"

snapshot_block=$(sed -n '/__device__ void PrepareWaitListSnapshot(/,/^__device__ void SnapshotWaitCounterPlane/p' "$source_file")
printf '%s\n' "$snapshot_block" | grep -q 'LoadWaitKey(&wl->keys\[slot\])' || \
    fail "snapshot must atomically load occupied WaitKeys during slot reuse"
printf '%s\n' "$producer_block" | grep -q 'StoreWaitKey(&wl->keys\[slot\]' || \
    fail "producer must atomically publish the WaitKey sidecar"

job_promoter=$(sed -n '/__device__ void JobPromoter()/,/^__device__ void ScoreBoardWatcher/p' "$source_file")
printf '%s\n' "$job_promoter" | grep -q '__shared__ WaitListScanSnapshot' || \
    fail "JobPromoter must keep one shared snapshot per CTA"
printf '%s\n' "$job_promoter" | grep -q '__syncthreads()' || \
    fail "JobPromoter snapshot path must be block-uniform"

echo "issue136 waitlist source contracts: PASS"
