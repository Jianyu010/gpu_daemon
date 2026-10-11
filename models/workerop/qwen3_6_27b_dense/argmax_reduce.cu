// models/workerop/qwen3_6_27b_dense/argmax_reduce.cu
//
// ArgmaxReduce WorkerOP: reduces the LmHead sub-block partials row to the
// final (max logit, token id) pair.
//
// Input  [rows, kLmHeadPartialCols]: per-sub-block (max, argmax) pairs
//        written by the LmHead stage, sub-block s at columns 2s/2s+1.
// Output [rows, 2]: (max, token id).
//
// GemmLike: K = tile_k = kLmHeadPartialCols is the read width, N = tile_n = 2
// the write width. One job covers a row tile's full 2-column output, so the
// job sees every partial of its rows; no cross-job combine exists.
#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

constexpr unsigned kFull = 0xFFFFFFFFu;

__device__ __forceinline__ void WarpArgMax(float& v, uint32_t& idx)
{
    #pragma unroll
    for (int off = warpSize / 2; off > 0; off /= 2) {
        const float ov = __shfl_down_sync(kFull, v, off);
        const uint32_t oi = __shfl_down_sync(kFull, idx, off);
        // Tie-break toward the LOWEST token id, matching torch.argmax's
        // first-occurrence contract. Within a lane the scan walks sub-blocks
        // in ascending vocab order, so a strict > already keeps the lowest;
        // across lanes it does NOT — lane L owns sub-blocks L, L+32, L+64,
        // ..., so a later round's index can be larger than a higher lane's
        // first-round index, and a plain strict > would hand an exact float
        // tie to the wrong (higher) vocab position. Compare (value, index)
        // lexicographically instead.
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

__device__ bool ArgmaxReduceBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.out_ == nullptr || ctx.n_wt != 0u ||
        !tapid::RuntimeTileStorageSupported(ctx, 0u) ||
        // The op reduces LmHead sub-block partials and nothing else: pin the
        // read width to the declared contract rather than accepting any even
        // width (kLmHeadPartialCols = 2 x sub-block count, always even).
        ctx.K != qwen27b::kLmHeadPartialCols ||
        ctx.col_beg != 0u || ctx.col_end - ctx.col_beg != 2u ||
        ctx.tl.stride == 0u || ctx.tl.stride % warpSize != 0u) {
        return false;
    }

    const uint32_t lane   = ctx.tl.linear_id & (warpSize - 1u);
    const uint32_t warp   = ctx.tl.linear_id / warpSize;
    const uint32_t n_warps = ctx.tl.stride / warpSize;
    const tapid::RuntimeInput x(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeOutput out(ctx.out_, ctx.out_dtype);

    for (uint32_t row = ctx.row_beg + warp; row < ctx.row_end; row += n_warps) {
        // One (max, idx) pair per 2 columns; lane L owns column pairs at
        // 2L, 2L+1. Lanes past K/2 stay at -inf and never win the reduce.
        float v = -INFINITY;
        uint32_t idx = 0u;
        const uint64_t base = (uint64_t)row * ctx.in_stride;
        for (uint32_t col = 2u * lane; col + 1u < ctx.K; col += 2u * warpSize) {
            const float candidate = x[base + col];
            const uint32_t cand_idx = (uint32_t)x[base + col + 1u];
            if (candidate > v) {
                v = candidate;
                idx = cand_idx;
            }
        }
        WarpArgMax(v, idx);
        v = __shfl_sync(kFull, v, 0);
        idx = __shfl_sync(kFull, idx, 0);
        const uint64_t o = (uint64_t)row * ctx.out_stride;
        out[o] = v;
        out[o + 1u] = (float)idx;
    }
    return true;
}

}  // namespace

// {1 input, 0 weights, RowStripe, GemmLike} — descriptor frozen in the
// contract header §4.
REGISTER_WORKER_OP(qwen27b_argmax_reduce,
                   qwen27b::op::Argmax,
                   ArgmaxReduceBody,
                   qwen27b::desc::Argmax);
