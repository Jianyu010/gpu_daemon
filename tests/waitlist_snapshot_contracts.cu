// Issue #136 — WaitList sidecar and snapshot contract gate.
//
// This standalone runner intentionally starts with the layout/helper contracts. The device
// churn cases are filled in as each producer, consumer, and snapshot phase lands.

#include <cstdio>
#include <cstdint>

#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"

namespace {

int failures = 0;

void Check(const char* name, bool ok)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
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
          key.stage_idx == job.stage_idx &&
              key.dep_tile == job.dependency_tile &&
              key.dep_row == job.dependency_row &&
              key.dep_col == job.dependency_col);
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
}

void TestBitmapReadyAgreement()
{
    Check("Bitmap/ready agreement under concurrent churn", false);
}

void TestStaleHintTolerance()
{
    Check("Stale occupancy and WaitKey hints never false-promote", false);
}

void TestMonotoneSnapshot()
{
    Check("Monotone counter snapshot defers but never loses promotion", false);
}

void TestSlotReuse()
{
    Check("Slot reuse refreshes a stricter dependency", false);
}

void TestProbeFallback()
{
    Check("Bounded direct-index probe counts full-scan fallback", false);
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
    TestBitmapReadyAgreement();
    TestStaleHintTolerance();
    TestMonotoneSnapshot();
    TestSlotReuse();
    TestProbeFallback();

    std::printf("waitlist_snapshot_contracts: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
