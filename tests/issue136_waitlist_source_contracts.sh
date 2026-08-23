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
grep -q 'IsWaitKeyReady' "$source_file" || \
    fail "promoter must decide candidacy from the WaitKey sidecar"

producer_block=$(awk '/__device__ bool try_enqueue_waiting\(/,/^}/' "$source_file")
printf '%s\n' "$producer_block" | grep -q 'slots\[slot\]\.ready\.store(1u' || \
    fail "producer must publish ready before occupancy"
printf '%s\n' "$producer_block" | grep -q 'WaitListSetOccupied' || \
    fail "producer must set occupancy after ready publication"
printf '%s\n' "$producer_block" | grep -q 'StoreWaitKey(&wl->keys\[slot\]' || \
    fail "producer must publish the WaitKey sidecar"

promoter_block=$(sed -n '/__device__ uint32_t PromoteReadyWaitingJobs(/,/^\/\/ Issue #122 RFC/p' "$source_file")
printf '%s\n' "$promoter_block" | grep -q 'WaitListIsOccupied(wl, slot)' || \
    fail "promoter must prune on the live occupancy bitmap"
printf '%s\n' "$promoter_block" | grep -q 'IsWaitKeyReady(sb, LoadWaitKey(&wl->keys\[slot\]))' || \
    fail "promoter must prune on a live WaitKey before reading the Job"
first_occ=$(printf '%s\n' "$promoter_block" | grep -n -m1 'WaitListIsOccupied' | cut -d: -f1)
first_job=$(printf '%s\n' "$promoter_block" | grep -n -m1 'Job job =' | cut -d: -f1)
[ -n "$first_occ" ] && [ -n "$first_job" ] && [ "$first_occ" -lt "$first_job" ] || \
    fail "promoter must prune before reading the 128 B Job payload"
printf '%s\n' "$promoter_block" | grep -q 'WaitListClearOccupied' || \
    fail "promoter must clear occupancy on successful promotion"

# --- issue #136 rework invariants ------------------------------------------
# The single most important one: there is exactly ONE promoter body and it is
# barrier-free in BOTH builds. The profile build must measure what production
# runs -- #136 shipped a block-uniform snapshot promoter that wedged 1024-token
# prefill, and #127 had measured that same shape at ~15% of prefill.
[ "$(grep -c '^__device__ void JobPromoter()$' "$source_file")" -eq 1 ] || \
    fail "there must be exactly one JobPromoter body (no profile/production split)"
[ "$(grep -c '^__device__ uint32_t PromoteReadyWaitingJobs(' "$source_file")" -eq 1 ] || \
    fail "there must be exactly one PromoteReadyWaitingJobs body"

job_promoter=$(sed -n '/^__device__ void JobPromoter()$/,/^}$/p' "$source_file")
if printf '%s\n' "$job_promoter" | grep -q '__syncthreads'; then
    fail "JobPromoter must stay barrier-free in both builds"
fi
if printf '%s\n' "$job_promoter" | grep -q '__shared__'; then
    fail "JobPromoter must hold no shared state (shared state forces barriers)"
fi
printf '%s\n' "$job_promoter" | grep -q 'round_promoted += PromoteReadyWaitingJobs' || \
    fail "JobPromoter must keep the per-thread promoted count (#134)"
printf '%s\n' "$job_promoter" | grep -q 'CoreSbwAtomicAccumulatePromotion' || \
    fail "JobPromoter must flush a thread-local probe straight into CoreSbwProfile"

if printf '%s\n' "$promoter_block" | grep -q 'atomicAdd.*probe->'; then
    fail "the promotion probe is thread-local; atomics on it are the #128 bug"
fi

# The snapshot machinery must stay deleted, in source and in the ABI.
# Comments may still narrate why these were removed, so strip comment lines first.
code_only=$(grep -hv '^[[:space:]]*//' "$source_file" include/buffer_types.cuh)
for sym in WaitListScanSnapshot WaitCounterPlane ReadyFromSnapshot \
           ReadyFromWaitListSnapshot PrepareWaitListSnapshot \
           SnapshotWaitCounterPlane snapshot_keys snapshot_counter; do
    if printf '%s\n' "$code_only" | grep -qE "(^|[^A-Za-z_])$sym[^A-Za-z_]"; then
        fail "$sym must stay deleted -- the snapshot promoter wedged 1024-token prefill"
    fi
done

# No atomic read-modify-write may be used as a WaitKey load or store.
key_ops=$(awk '/^__device__ inline void StoreWaitKey/,/^}/' include/buffer_types.cuh; \
          awk '/^__device__ inline WaitKey LoadWaitKey/,/^}/' include/buffer_types.cuh)
if printf '%s\n' "$key_ops" | grep -qE 'atomicCAS|atomicExch'; then
    fail "WaitKey load/store must not use an atomic RMW as a plain access"
fi

# The Job form and the WaitKey form of the readiness test must share one body.
grep -q '__device__ bool StageDependencySatisfied(' "$source_file" || \
    fail "IsWaitingJobReady and IsWaitKeyReady must share one live readiness body"

echo "issue136 waitlist source contracts: PASS"
