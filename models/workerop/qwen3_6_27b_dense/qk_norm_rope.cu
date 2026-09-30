// models/workerop/qwen3_6_27b_dense/qk_norm_rope.cu
//
// Stage 1 of the FullMixer (FA) SOP: per-head QK RMSNorm + partial RoPE.
//
// Input:  packed QKV [rows, PACKED]  layout:
//           [0,           q_dim):  q     — n_q_heads  × head_dim
//           [q_dim,      2*q_dim):  gate  — n_q_heads  × head_dim (pass through)
//           [2*q_dim,      +k_dim):  k     — n_kv_heads × head_dim
//           [2*q_dim+k_dim, ...):  v     — n_kv_heads × head_dim (pass through)
// Weights: wt(0)=q_norm_scale[head_dim], wt(1)=k_norm_scale[head_dim]
//          (already include the +1 offset; ref_rms_norm multiplies by weight directly)
// Output:  same shape, q/k normed + RoPE'd, gate/v passed through unchanged.
//
// RoPE: partial_rotary_factor=0.25 → only first rotary_dim=head_dim/4 dims per head.
//   Matches ref_partial_rope (rotate_half form): for dim d in [0, rotary_dim):
//     j    = (d < half) ? d : (d - half)
//     ang  = pos * 1/theta^(2*j/rotary_dim)
//     out[d] = d < half ? x[d]*cos - x[d+half]*sin
//                       : x[d]*cos + x[d-half]*sin
//   theta = 1e7 (matches golden_cases._rope_tables).
//
// SIMT: warp-level reduction for per-head RMSNorm (shuffle), inv_rms in smem,
// then all threads apply norm + RoPE to their output elements.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "fa_prefill_e2e.cuh"
#include "core/kv_cache/kv_cache_mgr.cuh"

namespace {

static constexpr float EPS   = 1e-6f;
static constexpr float THETA = 10000000.0f;   // 1e7, matches golden_cases._rope_tables

__device__ __forceinline__ float WarpSum(float v)
{
    constexpr unsigned kFull = 0xFFFFFFFFu;
    for (int off = warpSize / 2; off > 0; off /= 2)
        v += __shfl_down_sync(kFull, v, off);
    return v;
}

// cos/sin for dim d (0..rotary_dim-1) at position pos.
__device__ __forceinline__ void RoPEAngle(
    uint32_t pos, uint32_t d, uint32_t rotary_dim, float& cos_out, float& sin_out)
{
    const uint32_t half = rotary_dim / 2u;
    const uint32_t j = (d < half) ? d : (d - half);
    float freq = 1.0f / __powf(THETA, (float)(2 * j) / (float)rotary_dim);
    float ang = (float)pos * freq;
    cos_out = __cosf(ang);
    sin_out = __sinf(ang);
}

// Issue #190 §3.1: single-element store into an FA kv region. Region row
// layout: K at cols [0, K_DIM), V at cols [K_DIM, 2*K_DIM); stride_elems is
// the row pitch in elements (2*KV_DIM). Called only by the CTA that owns the
// (row, col) output element — single writer per element, no RMW needed.
// Paged KV: `kv_row` is the token's paged row base, resolved ONCE per input
// row via tapid::KvFaTokenPtr (page lookup is per row, not per element); a
// null row (pos past cap / unconfigured) drops the store, exactly like the
// pre-paging bounds guard.
__device__ __forceinline__ void KvStoreElem(
    void* kv_row, const tapid::KvRegionDesc& reg, uint32_t col, float v)
{
    if (kv_row == nullptr) return;
    if (reg.dtype == DType::BF16) {
        ((__nv_bfloat16*)kv_row)[col] = __float2bfloat16(v);
    } else if (reg.dtype == DType::F32) {
        ((float*)kv_row)[col] = v;
    }
}

__device__ bool QkNormRopeBody(tapid::TileCtx& ctx)
{
    qwen27b::fa_e2e::Dims dims{};
    const bool has_dims = qwen27b::fa_e2e::DecodeParams(
        ctx.params.extended.metadata, &dims);
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr ||
        ctx.wt_[1] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 2u)) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput q_scale(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeInput k_scale(ctx.wt_[1], ctx.weight_dtype(1));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t NQ   = has_dims ? dims.nq  : qwen27b::kNumQHeads;
    const uint32_t NKV  = has_dims ? dims.nkv : qwen27b::kNumKVHeads;
    const uint32_t HD   = has_dims ? dims.hd  : qwen27b::kHeadDim;
    const uint32_t ROT  = HD / 4u;   // partial_rotary_factor 0.25
    const uint32_t Q_DIM   = NQ * HD;
    const uint32_t K_DIM   = NKV * HD;
    const uint32_t K_OFF   = 2u * Q_DIM;              // k starts after q+gate
    const uint32_t N_HEADS = NQ + NKV;

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t in_stride  = ctx.in_stride;
    const uint32_t out_stride = ctx.out_stride;
    const uint32_t tile_h = row_end - row_beg;
    const uint32_t tid   = ctx.tl.linear_id;
    const uint32_t n_thr = ctx.tl.stride;
    const uint32_t lane  = tid & 31u;
    const uint32_t warp  = tid >> 5u;
    const uint32_t n_warps = (n_thr + 31u) >> 5u;

    extern __shared__ float smem[];
    float* head_inv_rms = smem;   // [tile_h * N_HEADS]

    for (uint32_t ri = 0; ri < tile_h; ri++) {
        const uint32_t row = row_beg + ri;
        const auto in_row = input + (uint64_t)row * in_stride;

        // Issue #190 §3.3 decode kv: this row's position and slot come from
        // the TokenId sidecar (host feeder stamps pos=row-index; the decode
        // daemon stamps pos=absolute sequence position). The region exists
        // only when KvConfigure armed the slot AND this layer is an FA layer —
        // golden/probe runs see reg == nullptr and keep the exact pre-decode
        // behavior (RoPE pos = row index, no region writes).
        const TokenId* side = ctx.token_in_[0];
        const tapid::KvRegionDesc* reg = nullptr;
        uint32_t pos_row = row;
        void* kv_row = nullptr;   // paged FA row base for this input row
        if (side != nullptr) {
            reg = tapid::KvLookup((uint32_t)side[row].seq_id, ctx.layer_idx);
            if (reg != nullptr) {
                pos_row = (uint32_t)side[row].pos;
                kv_row = tapid::KvFaTokenPtr(*reg, (uint32_t)side[row].seq_id,
                                             pos_row);
            }
        }

        // Pass 1: per-head RMSNorm via warp reduction
        for (uint32_t h = warp; h < N_HEADS; h += n_warps) {
            const bool is_q = (h < NQ);
            const uint32_t head_beg = is_q ? (h * HD) : (K_OFF + (h - NQ) * HD);
            float sq = 0.0f;
            for (uint32_t d = lane; d < HD; d += warpSize) {
                float v = in_row[head_beg + d];
                sq += v * v;
            }
            sq = WarpSum(sq);
            if (lane == 0u) {
                float rms = __fsqrt_rn(sq / (float)HD + EPS);
                head_inv_rms[ri * N_HEADS + h] = 1.0f / rms;
            }
        }
        __syncthreads();

        // Pass 2: apply norm + RoPE, write output (tile-aware: only this tile's columns)
        const auto out_row = output + (uint64_t)row * out_stride;
        for (uint32_t c = col_beg + tid; c < col_end; c += n_thr) {
            float v = in_row[c];
            float result;

            if (c < Q_DIM) {
                // q
                uint32_t h = c / HD, d = c % HD;
                float inv_rms = head_inv_rms[ri * N_HEADS + h];
                float scale = q_scale[d];
                v = v * inv_rms * scale;
                if (d < ROT) {
                    float ca, sa;
                    RoPEAngle(pos_row, d, ROT, ca, sa);
                    uint32_t half = ROT / 2u;
                    if (d < half) {
                        uint32_t d2 = d + half;
                        float v2 = in_row[h * HD + d2] * inv_rms * q_scale[d2];
                        result = v * ca - v2 * sa;
                    } else {
                        uint32_t d2 = d - half;
                        float v2 = in_row[h * HD + d2] * inv_rms * q_scale[d2];
                        result = v2 * sa + v * ca;
                    }
                } else {
                    result = v;
                }
            } else if (c < 2u * Q_DIM) {
                // gate: pass through
                result = v;
            } else if (c < K_OFF + K_DIM) {
                // k
                uint32_t c_off = c - K_OFF;
                uint32_t h = c_off / HD, d = c_off % HD;
                float inv_rms = head_inv_rms[ri * N_HEADS + NQ + h];
                float scale = k_scale[d];
                v = v * inv_rms * scale;
                if (d < ROT) {
                    float ca, sa;
                    RoPEAngle(pos_row, d, ROT, ca, sa);
                    uint32_t half = ROT / 2u;
                    if (d < half) {
                        uint32_t d2 = d + half;
                        float v2 = in_row[K_OFF + h * HD + d2] * inv_rms * k_scale[d2];
                        result = v * ca - v2 * sa;
                    } else {
                        uint32_t d2 = d - half;
                        float v2 = in_row[K_OFF + h * HD + d2] * inv_rms * k_scale[d2];
                        result = v2 * sa + v * ca;
                    }
                } else {
                    result = v;
                }
                // §3.1: commit the normed+RoPE'd K into the slot's region
                // (cols [0, K_DIM) of the row at pos_row).
                if (reg != nullptr) KvStoreElem(kv_row, *reg, c_off, result);
            } else {
                // v: pass through
                result = v;
                // §3.1: commit V into the region (cols [K_DIM, 2*K_DIM)).
                if (reg != nullptr) {
                    KvStoreElem(kv_row, *reg, K_DIM + (c - (K_OFF + K_DIM)),
                                result);
                }
            }
            out_row[c] = result;
        }
        __syncthreads();
    }
    return true;
}

constexpr tapid::KernelDescriptor QK_NORM_ROPE_DESC = qwen27b::desc::QkNormRope;

}  // namespace

REGISTER_WORKER_OP(qwen27b_qk_norm_rope,
                   qwen27b::op::QkNormRope,
                   QkNormRopeBody,
                   QK_NORM_ROPE_DESC);
