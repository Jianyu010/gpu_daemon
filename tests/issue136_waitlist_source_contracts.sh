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

# --- issue #136 rework contracts -------------------------------------------
# D2: production must prune with the SAME two hints, with no shared state, so
# the barrier-free promoter #127 measured at ~15% of prefill stays barrier-free.
printf '%s\n' "$promoter_block" | grep -q 'WaitListIsOccupied(wl, slot)' || \
    fail "production promoter must prune on the live occupancy bitmap"
printf '%s\n' "$promoter_block" | grep -q 'IsWaitKeyReady(sb, LoadWaitKey(&wl->keys\[slot\]))' || \
    fail "production promoter must prune on a live WaitKey before reading the Job"
first_live_occ=$(printf '%s\n' "$promoter_block" | grep -n -m1 'WaitListIsOccupied' | cut -d: -f1)
[ -n "$first_live_occ" ] && [ -n "$first_job" ] && [ "$first_live_occ" -lt "$first_job" ] || \
    fail "production promoter must prune before reading the Job payload"
grep -q '^__device__ uint32_t PromoteReadyWaitingJobs(ScoreBoard\* sb, ThreadLayout t)$' "$source_file" || \
    fail "production promoter must take no snapshot argument"

# The production variant is the SECOND JobPromoter body; take it from its own
# signature (not its comment block, which quotes __syncthreads in prose).
prod_promoter=$(awk '/^\/\/ Production build: #125.s barrier-free loop/,/^#endif$/' "$source_file" |
                awk '/^__device__ void JobPromoter\(\)$/,/^}$/')
[ -n "$prod_promoter" ] || \
    fail "production JobPromoter variant must exist behind #else"
if printf '%s\n' "$prod_promoter" | grep -q '__syncthreads'; then
    fail "production JobPromoter must stay barrier-free"
fi
printf '%s\n' "$prod_promoter" | grep -q 'round_promoted += PromoteReadyWaitingJobs(sb, t)' || \
    fail "production JobPromoter must keep the per-thread promoted count (#134)"

# D1: the snapshot validity gate must not depend on the WaitList being
# enqueue-quiet, or a zero-promoted round feeds #134's idle backoff.
snapshot_block=$(sed -n '/__device__ void PrepareWaitListSnapshot(/,/^__device__ void SnapshotWaitCounterPlane/p' "$source_file")
if printf '%s\n' "$snapshot_block" | grep -q 'snapshot->valid = .*tail'; then
    fail "snapshot validity must not gate on tail stability"
fi

# D3: no atomic read-modify-write may be used as a WaitKey load or store.
key_ops=$(awk '/^__device__ inline void StoreWaitKey/,/^}/' include/buffer_types.cuh; \
          awk '/^__device__ inline WaitKey LoadWaitKey/,/^}/' include/buffer_types.cuh)
if printf '%s\n' "$key_ops" | grep -qE 'atomicCAS|atomicExch'; then
    fail "WaitKey load/store must not use an atomic RMW as a plain access"
fi

# D4: the per-round HBM key mirror must stay deleted.
if grep -q 'snapshot_keys\[' include/buffer_types.cuh; then
    fail "JobWaitingList must not carry an HBM WaitKey mirror"
fi

echo "issue136 waitlist source contracts: PASS"
