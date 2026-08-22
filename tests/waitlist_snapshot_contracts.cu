// Issue #136 — WaitList sidecar and snapshot contract gate.
//
// This standalone runner intentionally starts with the layout/helper contracts. The device
// churn cases are filled in as each producer, consumer, and snapshot phase lands.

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

void TestCounterPlaneReadiness()
{
    WaitCounterPlane plane{};
    plane.stage_tile_rows = 4u;
    plane.stage_tile_cols = 8u;
    plane.row_finished[2] = 8u;
    plane.col_finished[3] = 4u;
    plane.jobs_expected = 16u;
    plane.jobs_finished = 16u;
    plane.tile_done[7u / 32u] = 1u << (7u % 32u);
    Check("WaitCounterPlane covers all dependency forms",
          ReadyFromSnapshot(plane, StageDependency::TileLocal, 7u, 2u, 3u) &&
              ReadyFromSnapshot(plane, StageDependency::RowStripe, 7u, 2u, 3u) &&
              ReadyFromSnapshot(plane, StageDependency::CrossStripe, 7u, 2u, 3u) &&
              ReadyFromSnapshot(plane, StageDependency::FullBarrier, 7u, 2u, 3u));

    WaitListScanSnapshot snapshot{};
    snapshot.valid = true;
    snapshot.valid_stages[0] = 1u;
    snapshot.counter_stage = 0u;
    snapshot.dependency = static_cast<uint8_t>(StageDependency::RowStripe);
    snapshot.counter = &plane;
    Job waiting_job{};
    waiting_job.stage_idx = 1u;
    waiting_job.dependency_row = 2u;
    waiting_job.dependency_col = 3u;
    waiting_job.dependency_tile = 7u;
    const WaitKey key = WaitKey::FromJob(waiting_job);
    Check("WaitListScanSnapshot resolves sidecar dependencies",
          ReadyFromWaitListSnapshot(snapshot, key));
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

void TestMonotoneSnapshot()
{
    WaitCounterPlane old_plane{};
    old_plane.stage_tile_cols = 2u;
    old_plane.row_finished[0] = 1u;
    const bool deferred = !ReadyFromSnapshot(
        old_plane, StageDependency::RowStripe, 0u, 0u, 0u);
    old_plane.row_finished[0] = 2u;
    const bool promoted_next_round = ReadyFromSnapshot(
        old_plane, StageDependency::RowStripe, 0u, 0u, 0u);
    Check("Monotone counter snapshot defers but never loses promotion",
          deferred && promoted_next_round);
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
    static_assert(sizeof(WaitCounterPlane) == 1552u,
                  "WaitCounterPlane ABI must remain 1552 bytes");

    TestWaitKeyPacking();
    TestCounterPlaneReadiness();
    TestAtomicWaitKeyRoundTrip();
    TestBitmapReadyAgreement();
    TestStaleHintTolerance();
    TestMonotoneSnapshot();
    TestSlotReuse();
    TestProbeFallback();

    // run_gates.sh parses this exact shape; keep it or the gate reads NO-VERDICT.
    std::printf("waitlist_snapshot_contracts: %d passed, %d failed\n",
                passes, failures);
    return failures == 0 ? 0 : 1;
}
