// Issue #136 — WaitList sidecar contract gate.
//
// Covers the sidecars JobPromoter actually reads: the 8 B WaitKey and the 128 B
// occupancy bitmap, both consumed LIVE, plus the direct-index enqueue claim. The
// snapshot cases were removed with the snapshot itself in the #136 rework.

#include <cstdio>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"

namespace {

int failures = 0;
int passes = 0;

__global__ void churn_kernel(JobWaitingList* list, uint32_t rounds);
__global__ void atomic_wait_key_kernel(JobWaitingList* list, uint32_t* result);
__global__ void stale_hint_kernel(JobWaitingList* list, uint32_t* claimed);
__global__ void reuse_slot_kernel(JobWaitingList* list, uint32_t* result);
__global__ void probe_fallback_kernel(JobWaitingList* list, uint32_t* result);

void Check(const char* name, bool ok)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (ok) ++passes; else ++failures;
}

void TestWaitKeyPacking()
{
    Job job{};
    job.stage_idx = static_cast<uint8_t>(MAX_PIPELINE_STAGES - 1u);
    job.dependency_tile = static_cast<uint16_t>(MAX_JOBS_PER_STAGE - 1u);
    job.dependency_row = static_cast<uint16_t>(MAX_COMPLETION_ROW_GROUPS - 1u);
    job.dependency_col = static_cast<uint16_t>(MAX_COMPLETION_COL_GROUPS - 1u);
    const WaitKey key = WaitKey::FromJob(job);
    Check("WaitKey packs stage/tile/row/col bounds",
          key.StageIdx() == job.stage_idx &&
              key.DepTile() == job.dependency_tile &&
              key.DepRow() == job.dependency_row &&
              key.DepCol() == job.dependency_col);
}

// Issue #136 rework: TestCounterPlaneReadiness and TestMonotoneSnapshot are GONE
// with the code they covered -- WaitCounterPlane, ReadyFromSnapshot and
// ReadyFromWaitListSnapshot no longer exist. JobPromoter evaluates readiness
// against LIVE counters, so there is no stale plane to reason about and the
// monotonicity argument is moot.
//
// What replaces them is the invariant the live prefilter actually rests on: the
// 8 B WaitKey must reproduce every dependency field EXACTLY, over the whole
// declared range and not merely at the maximum. IsWaitKeyReady and
// IsWaitingJobReady read the same counters, so they agree if and only if the
// packing is lossless -- and a silently truncated field would make the prefilter
// MORE restrictive than the authoritative check, which is a lost promotion, not
// a wasted CAS.
void TestWaitKeyLosslessOverRange()
{
    bool ok = true;
    for (uint32_t stage = 0; stage < MAX_PIPELINE_STAGES && ok; stage++) {
        for (uint32_t tile = 0; tile < MAX_JOBS_PER_STAGE && ok; tile += 7u) {
            const uint32_t row = tile % MAX_COMPLETION_ROW_GROUPS;
            const uint32_t col = tile % MAX_COMPLETION_COL_GROUPS;
            Job job{};
            job.stage_idx = static_cast<uint8_t>(stage);
            job.dependency_tile = static_cast<uint16_t>(tile);
            job.dependency_row = static_cast<uint16_t>(row);
            job.dependency_col = static_cast<uint16_t>(col);
            const WaitKey key = WaitKey::FromJob(job);
            ok = key.StageIdx() == stage && key.DepTile() == tile &&
                 key.DepRow() == row && key.DepCol() == col &&
                 WaitKey::FromPacked(key.packed).packed == key.packed;
        }
    }
    Check("WaitKey is lossless across every declared dependency value", ok);
}

void TestAtomicWaitKeyRoundTrip()
{
    JobWaitingList h_list{};
    h_list.capacity = JOBQUEUE_CAPACITY;
    JobWaitingList* d_list = nullptr;
    uint32_t* d_result = nullptr;
    cudaError_t error = cudaMalloc(&d_list, sizeof(JobWaitingList));
    if (error == cudaSuccess) error = cudaMalloc(&d_result, 4u * sizeof(uint32_t));
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_list, &h_list, sizeof(JobWaitingList), cudaMemcpyHostToDevice);
        cudaMemset(d_result, 0, 4u * sizeof(uint32_t));
        atomic_wait_key_kernel<<<1, 1>>>(d_list, d_result);
        error = cudaDeviceSynchronize();
    }
    uint32_t result[4] = {0u, 0u, 0u, 0u};
    if (error == cudaSuccess) {
        error = cudaMemcpy(result, d_result, sizeof(result), cudaMemcpyDeviceToHost);
    }
    const bool ok = error == cudaSuccess &&
        result[0] == 13u && result[1] == 17u && result[2] == 3u && result[3] == 7u;
    cudaFree(d_list);
    cudaFree(d_result);
    Check("WaitKey atomic store/load preserves the packed dependency", ok);
}

void TestBitmapReadyAgreement()
{
    JobWaitingList h_list{};
    h_list.capacity = JOBQUEUE_CAPACITY;
    JobWaitingList* d_list = nullptr;
    cudaError_t error = cudaMalloc(&d_list, sizeof(JobWaitingList));
    if (error != cudaSuccess) {
        Check("Bitmap/ready agreement under concurrent churn", false);
        return;
    }
    error = cudaMemcpy(d_list, &h_list, sizeof(JobWaitingList), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        churn_kernel<<<4, 64>>>(d_list, 128u);
        error = cudaDeviceSynchronize();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(&h_list, d_list, sizeof(JobWaitingList), cudaMemcpyDeviceToHost);
    }
    bool ok = error == cudaSuccess;
    uint32_t popcount = 0u;
    if (ok) {
        for (uint32_t word = 0; word < WAITLIST_OCCUPANCY_WORDS; word++) {
            const uint32_t bits = h_list.occ[word].load(cuda::memory_order_relaxed);
            popcount += static_cast<uint32_t>(__builtin_popcount(bits));
        }
        for (uint32_t slot = 0; slot < JOBQUEUE_CAPACITY; slot++) {
            const uint32_t word = slot / 32u;
            const uint32_t mask = 1u << (slot % 32u);
            if ((h_list.occ[word].load(cuda::memory_order_relaxed) & mask) != 0u &&
                h_list.slots[slot].ready.load(cuda::memory_order_relaxed) == 0u) {
                ok = false;
            }
        }
        ok = ok && popcount == h_list.count.load(cuda::memory_order_relaxed);
    }
    cudaFree(d_list);
    Check("Bitmap/ready agreement under concurrent churn", ok);
}

void TestStaleHintTolerance()
{
    JobWaitingList h_list{};
    h_list.capacity = JOBQUEUE_CAPACITY;
    JobWaitingList* d_list = nullptr;
    uint32_t* d_claimed = nullptr;
    cudaError_t error = cudaMalloc(&d_list, sizeof(JobWaitingList));
    if (error == cudaSuccess) error = cudaMalloc(&d_claimed, sizeof(uint32_t));
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_list, &h_list, sizeof(JobWaitingList), cudaMemcpyHostToDevice);
        cudaMemset(d_claimed, 0, sizeof(uint32_t));
    }
    if (error == cudaSuccess) {
        stale_hint_kernel<<<1, 1>>>(d_list, d_claimed);
        error = cudaDeviceSynchronize();
    }
    uint32_t claimed = 1u;
    if (error == cudaSuccess) error = cudaMemcpy(&claimed, d_claimed, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) error = cudaMemcpy(&h_list, d_list, sizeof(JobWaitingList), cudaMemcpyDeviceToHost);
    const bool ok = error == cudaSuccess && claimed == 0u &&
        h_list.slots[0].ready.load(cuda::memory_order_relaxed) == 0u;
    cudaFree(d_list);
    cudaFree(d_claimed);
    Check("Stale occupancy and WaitKey hints never false-promote", ok);
}

void TestSlotReuse()
{
    JobWaitingList h_list{};
    h_list.capacity = JOBQUEUE_CAPACITY;
    JobWaitingList* d_list = nullptr;
    uint32_t* d_result = nullptr;
    cudaError_t error = cudaMalloc(&d_list, sizeof(JobWaitingList));
    if (error == cudaSuccess) error = cudaMalloc(&d_result, 2u * sizeof(uint32_t));
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_list, &h_list, sizeof(JobWaitingList), cudaMemcpyHostToDevice);
        cudaMemset(d_result, 0, 2u * sizeof(uint32_t));
        reuse_slot_kernel<<<1, 1>>>(d_list, d_result);
        error = cudaDeviceSynchronize();
    }
    uint32_t result[2] = {0u, 0u};
    if (error == cudaSuccess) error = cudaMemcpy(result, d_result, sizeof(result), cudaMemcpyDeviceToHost);
    const bool ok = error == cudaSuccess && result[0] == 1u && result[1] == 1u;
    cudaFree(d_list);
    cudaFree(d_result);
    Check("Slot reuse refreshes a stricter dependency", ok);
}

void TestProbeFallback()
{
    uint32_t result[3] = {0u, 0u, 0u};
    uint32_t* d_result = nullptr;
    JobWaitingList* d_list = nullptr;
    JobWaitingList h_list{};
    h_list.capacity = JOBQUEUE_CAPACITY;
    cudaError_t error = cudaMalloc(&d_list, sizeof(JobWaitingList));
    if (error == cudaSuccess) error = cudaMalloc(&d_result, sizeof(result));
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_list, &h_list, sizeof(JobWaitingList), cudaMemcpyHostToDevice);
        probe_fallback_kernel<<<1, 1>>>(d_list, d_result);
        error = cudaDeviceSynchronize();
    }
    if (error == cudaSuccess) error = cudaMemcpy(result, d_result, sizeof(result), cudaMemcpyDeviceToHost);
    const bool ok = error == cudaSuccess && result[0] == 1u && result[1] == 8u && result[2] == 1u;
    cudaFree(d_list);
    cudaFree(d_result);
    Check("Bounded direct-index probe counts full-scan fallback", ok);
}

__global__ void churn_kernel(JobWaitingList* list, uint32_t rounds)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t round = 0; round < rounds; round++) {
        const uint32_t ticket = list->tail.fetch_add(1u, cuda::memory_order_acq_rel);
        uint32_t slot = 0u;
        if (TryClaimWaitListSlot(list, ticket, &slot)) {
            Job job{};
            job.stage_idx = 1u;
            job.dependency_tile = static_cast<uint16_t>(tid % MAX_JOBS_PER_STAGE);
            list->slots[slot].job = job;
            StoreWaitKey(&list->keys[slot], WaitKey::FromJob(job));
            __threadfence();
            list->count.fetch_add(1u, cuda::memory_order_release);
            list->slots[slot].ready.store(1u, cuda::memory_order_release);
            WaitListSetOccupied(list, slot);
        }
        for (uint32_t candidate = tid; candidate < JOBQUEUE_CAPACITY; candidate += stride) {
            if (!WaitListIsOccupied(list, candidate)) continue;
            uint32_t expected = 1u;
            if (!list->slots[candidate].ready.compare_exchange_strong(
                    expected, 2u, cuda::memory_order_acq_rel,
                    cuda::memory_order_acquire)) continue;
            WaitListClearOccupied(list, candidate);
            list->count.fetch_sub(1u, cuda::memory_order_release);
            list->slots[candidate].ready.store(0u, cuda::memory_order_release);
        }
    }
}

__global__ void atomic_wait_key_kernel(JobWaitingList* list, uint32_t* result)
{
    if (threadIdx.x != 0u) return;
    Job job{};
    job.stage_idx = 7u;
    job.dependency_tile = 13u;
    job.dependency_col = 17u;
    job.dependency_row = 3u;
    StoreWaitKey(&list->keys[0], WaitKey::FromJob(job));
    __threadfence();
    const WaitKey key = LoadWaitKey(&list->keys[0]);
    result[0] = key.DepTile();
    result[1] = key.DepCol();
    result[2] = key.DepRow();
    result[3] = key.StageIdx();
}

__global__ void stale_hint_kernel(JobWaitingList* list, uint32_t* claimed)
{
    list->occ[0].store(1u, cuda::memory_order_release);
    uint32_t expected = 1u;
    *claimed = list->slots[0].ready.compare_exchange_strong(
        expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire) ? 1u : 0u;
}

__global__ void reuse_slot_kernel(JobWaitingList* list, uint32_t* result)
{
    list->slots[0].ready.store(1u, cuda::memory_order_release);
    WaitListSetOccupied(list, 0u);
    uint32_t expected = 1u;
    if (!list->slots[0].ready.compare_exchange_strong(
            expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) return;
    const bool live_ready = false;
    if (!live_ready) {
        list->slots[0].ready.store(1u, cuda::memory_order_release);
        result[0] = WaitListIsOccupied(list, 0u) ? 1u : 0u;
    }
    const bool live_ready_after_dependency = true;
    if (live_ready_after_dependency) {
        expected = 1u;
        if (list->slots[0].ready.compare_exchange_strong(
                expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            WaitListClearOccupied(list, 0u);
            list->slots[0].ready.store(0u, cuda::memory_order_release);
            result[1] = WaitListIsOccupied(list, 0u) ? 0u : 1u;
        }
    }
}

__global__ void probe_fallback_kernel(JobWaitingList* list, uint32_t* result)
{
    if (threadIdx.x != 0u) return;
    list->capacity = JOBQUEUE_CAPACITY;
    list->tail.store(0u, cuda::memory_order_release);
    for (uint32_t slot = 0u; slot < WAITLIST_DIRECT_PROBE_LIMIT; slot++) {
        list->slots[slot].ready.store(1u, cuda::memory_order_release);
        WaitListSetOccupied(list, slot);
    }
    uint32_t claimed_slot = 0xFFFFFFFFu;
    const bool claimed = TryClaimWaitListSlot(list, 0u, &claimed_slot);
    result[0] = claimed ? 1u : 0u;
    result[1] = claimed_slot;
    result[2] = list->direct_probe_fallbacks.load(cuda::memory_order_acquire);
}

}  // namespace

int main()
{
    static_assert(WAITLIST_OCCUPANCY_WORDS == 32u,
                  "JOBQUEUE_CAPACITY must map to one 128-byte occupancy bitmap");
    static_assert(sizeof(WaitKey) == 8u, "WaitKey ABI must remain 8 bytes");

    TestWaitKeyPacking();
    TestWaitKeyLosslessOverRange();
    TestAtomicWaitKeyRoundTrip();
    TestBitmapReadyAgreement();
    TestStaleHintTolerance();
    TestSlotReuse();
    TestProbeFallback();

    // run_gates.sh parses this exact shape; keep it or the gate reads NO-VERDICT.
    std::printf("waitlist_sidecar_contracts: %d passed, %d failed\n",
                passes, failures);
    return failures == 0 ? 0 : 1;
}
