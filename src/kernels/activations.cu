#include "kernels/op_ids.cuh"
#include "kernels/activations.cuh"

// Shared tile-iteration macro — identical structure across all element-wise activations.
// Calls APPLY(x) on each element and writes the result to `out`. Expects the caller to
// have bound `ctx` (the TileCtx), `t` (its ThreadLayout) and the FP32 operand pointers
// `in` / `out`.
#define ACTIVATION_TILE_LOOP(APPLY)                                             \
    do {                                                                         \
        const uint32_t tile_row_offset = ctx.row_beg;                           \
        const uint32_t tile_col_offset = ctx.col_beg;                           \
        const uint32_t tile_height = ctx.row_end - ctx.row_beg;                 \
        const uint32_t tile_width  = ctx.col_end - ctx.col_beg;                 \
        const uint64_t tile_elements = (uint64_t)tile_height * tile_width;       \
        for (uint64_t linear = t.linear_id; linear < tile_elements;              \
             linear += t.stride) {                                               \
            const uint32_t local_row = (uint32_t)(linear / tile_width);          \
            const uint32_t local_col = (uint32_t)(linear % tile_width);          \
            const uint32_t global_row = tile_row_offset + local_row;            \
            const uint32_t global_col = tile_col_offset + local_col;            \
            const uint64_t in_idx =                                             \
                (uint64_t)global_row * ctx.in_stride + global_col;               \
            const uint64_t out_idx =                                            \
                (uint64_t)global_row * ctx.out_stride + global_col;              \
            const float x = in[in_idx];                                          \
            out[out_idx] = (APPLY);                                              \
        }                                                                        \
    } while (0)

__device__ bool ReLUBody(tapid::TileCtx& ctx)
{
    // FP32-only: the guarded accessors return nullptr for a non-F32 operand.
    const float* in  = ctx.in(0);
    float*       out = ctx.out();
    if (in == nullptr || out == nullptr) return false;
    const ThreadLayout& t = ctx.tl;
    ACTIVATION_TILE_LOOP(fmaxf(0.f, x));
    return true;
}

__device__ bool GELUBody(tapid::TileCtx& ctx)
{
    const float* in  = ctx.in(0);
    float*       out = ctx.out();
    if (in == nullptr || out == nullptr) return false;
    const ThreadLayout& t = ctx.tl;
    // Tanh approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    ACTIVATION_TILE_LOOP(
        x * 0.5f * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)))
    );
    return true;
}

__device__ bool SiLUBody(tapid::TileCtx& ctx)
{
    const float* in  = ctx.in(0);
    float*       out = ctx.out();
    if (in == nullptr || out == nullptr) return false;
    const ThreadLayout& t = ctx.tl;
    // x * sigmoid(x) = x / (1 + exp(-x))
    ACTIVATION_TILE_LOOP(x / (1.f + expf(-x)));
    return true;
}

namespace {

constexpr tapid::KernelDescriptor ACTIVE_UNARY_DESC{
    1u, 0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};

}  // namespace

REGISTER_WORKER_OP(relu, common_op::ReLU, ReLUBody, ACTIVE_UNARY_DESC);
REGISTER_WORKER_OP(gelu, common_op::GELU, GELUBody, ACTIVE_UNARY_DESC);
REGISTER_WORKER_OP(silu, common_op::SiLU, SiLUBody, ACTIVE_UNARY_DESC);
