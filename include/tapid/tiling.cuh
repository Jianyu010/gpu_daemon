#ifndef TAPID_TILING_CUH
#define TAPID_TILING_CUH

#include <cstdint>

#include "core/shared/buffer_types.cuh"

namespace tapid {

// One contiguous row range whose rows share a routing/expert identity.
struct RowSegment {
    uint32_t row_beg;
    uint32_t row_end;
    uint32_t expert_id;
};

struct RowSegmentView {
    const RowSegment* data;
    uint32_t count;
};

// Qwen 122B has 256 routed experts, one shared expert, and one SELF segment.
inline constexpr uint32_t kMaxExpertSegments =
    (uint32_t)MAX_EXPERTS_PER_LAYER + 2u;

// SOP-authored tiling policy input. The core supplies realized facts and,
// when available, a row-segment view. Op authors choose the worker rectangle
// and can request per-segment row tiling.
struct TileQuery {
    StageShape shape;
    StageDependency dep;
    uint32_t rows;
    uint32_t cols;
    uint32_t inner_k;
    uint32_t n_workers;
    RowSegmentView row_segments{};
};

struct TileChoice {
    uint32_t tile_rows;
    uint32_t tile_cols;
    bool segment_rows;
};

using StageTilingFn = bool (*)(const TileQuery&, TileChoice*);

// One strategy per SOP stage, keyed by node kind through the registry.  The
// fixed array keeps the descriptor host/device-copyable like the other SDK
// registries; n_stages is validated against the registered SOP.
struct SopTiling {
    uint16_t n_stages;
    uint16_t _pad;
    StageTilingFn stage[MAX_PIPELINE_STAGES];
};

// Compatibility strategy for SOPs that do not register a policy. It lives in
// the public SOP SDK rather than the graph core: 128x128 for ordinary stages,
// widened to 128x256 only when 128x128 would exceed the stage-job envelope;
// full width for row reductions, and all rows for sequences.
__host__ __device__ inline bool DefaultStageTiling(
    const TileQuery& query, TileChoice* out)
{
    if (out == nullptr || query.cols == 0u ||
        (uint8_t)query.shape > (uint8_t)StageShape::Sequence) {
        return false;
    }
    switch (query.shape) {
        case StageShape::Uniform: {
            const uint64_t row_tiles = (query.rows + 127u) / 128u;
            const uint64_t col_tiles_128 = (query.cols + 127u) / 128u;
            const uint32_t tile_cols =
                row_tiles * col_tiles_128 > capacity::kMaxJobsPerStage ? 256u : 128u;
            *out = TileChoice{128u, tile_cols};
            return true;
        }
        case StageShape::RowReduce:
            *out = TileChoice{128u, query.cols};
            return true;
        case StageShape::Sequence:
            *out = TileChoice{query.rows, 128u};
            return true;
        default:
            return false;
    }
}

__host__ __device__ inline SopTiling DefaultSopTiling(uint16_t n_stages)
{
    SopTiling out{};
    out.n_stages = n_stages;
    for (uint32_t i = 0u; i < n_stages && i < MAX_PIPELINE_STAGES; ++i)
        out.stage[i] = DefaultStageTiling;
    return out;
}

}  // namespace tapid

#endif  // TAPID_TILING_CUH
