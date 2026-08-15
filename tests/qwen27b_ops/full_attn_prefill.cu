// tests/qwen27b_ops/full_attn_prefill.cu
//
// Stage 2 of the FullMixer (FA) SOP: causal GQA attention + sigmoid output gate.
//
// Input (in(0)): packed QKV after QkNormRope [rows, PACKED]
//   [0,           q_dim):  q     — n_q_heads  × head_dim (normed, RoPE'd)
//   [q_dim,      2*q_dim):  gate  — n_q_heads  × head_dim (raw)
//   [2*q_dim,      +k_dim):  k     — n_kv_heads × head_dim (normed, RoPE'd)
//   [2*q_dim+k_dim, ...):  v     — n_kv_heads × head_dim (raw)
// in(1): residual (SOP source) — unused here; OutProjAccum adds it.
// Output: gated attention output [rows, q_dim].
//
// GQA: n_q_heads / n_kv_heads ratio. Transformers Qwen3.6 applies
//   out = attn_out * sigmoid(gate).
//
// SIMT: online softmax per output element. Each thread computes its tile's
// output elements independently; for each (row, col) it walks causal positions
// 0..row with a running softmax.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/fa_prefill_e2e.cuh"

namespace {

__device__ __forceinline__ float SigmoidGate(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ bool FullAttnPrefillBody(tapid::TileCtx& ctx)
{
    qwen27b::fa_e2e::Dims dims{};
    const bool has_dims = qwen27b::fa_e2e::DecodeParams(
        ctx.params.extended.metadata, &dims);
    if (ctx.in_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 0u)) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t NQ  = has_dims ? dims.nq  : qwen27b::kNumQHeads;
    const uint32_t NKV = has_dims ? dims.nkv : qwen27b::kNumKVHeads;
    const uint32_t HD  = has_dims ? dims.hd  : qwen27b::kHeadDim;
    const uint32_t GQA = NQ / NKV;
    const uint32_t Q_DIM  = NQ * HD;
    const uint32_t K_OFF  = 2u * Q_DIM;          // k after q+gate
    const uint32_t V_OFF  = K_OFF + NKV * HD;    // v after q+gate+k

    const uint32_t row_beg = ctx.row_beg, row_end = ctx.row_end;
    const uint32_t col_beg = ctx.col_beg, col_end = ctx.col_end;
    const uint32_t in_stride  = ctx.in_stride;
    const uint32_t out_stride = ctx.out_stride;
    const uint32_t tid   = ctx.tl.linear_id;
    const uint32_t n_thr = ctx.tl.stride;
    const uint32_t tile_h = row_end - row_beg;
    const uint32_t tile_w = col_end - col_beg;

    const float inv_sqrt_dk = rsqrtf((float)HD);

    const uint32_t total = tile_h * tile_w;
    for (uint32_t idx = tid; idx < total; idx += n_thr) {
        const uint32_t ri = idx / tile_w;
        const uint32_t ci = idx % tile_w;
        const uint32_t r = row_beg + ri;
        const uint32_t c = col_beg + ci;

        const uint32_t head_idx = c / HD;          // 0..NQ-1
        const uint32_t dim_idx  = c % HD;          // 0..HD-1
        const uint32_t kv_head  = head_idx / GQA;

        const auto q_vec = input + (uint64_t)r * in_stride + head_idx * HD;

        // Online softmax over causal positions 0..r
        float max_val = -1e30f;
        float sum_exp = 0.0f;
        float acc     = 0.0f;
        for (uint32_t p = 0; p <= r; p++) {
            const auto k_vec = input + (uint64_t)p * in_stride
                               + K_OFF + kv_head * HD;
            float score = 0.0f;
            for (uint32_t d = 0; d < HD; d++)
                score += q_vec[d] * k_vec[d];
            score *= inv_sqrt_dk;

            float new_max = (score > max_val) ? score : max_val;
            float er = expf(max_val - new_max);
            float e = expf(score - new_max);
            sum_exp = sum_exp * er + e;
            acc = acc * er + e * input[(uint64_t)p * in_stride
                                           + V_OFF + kv_head * HD + dim_idx];
            max_val = new_max;
        }
        float attn_out = acc / sum_exp;

        // Transformers Qwen3.6 output gate: attn_out * sigmoid(gate)
        float gate_val = input[(uint64_t)r * in_stride + Q_DIM + head_idx * HD + dim_idx];
        attn_out *= SigmoidGate(gate_val);

        output[(uint64_t)r * out_stride + c] = attn_out;
    }
    return true;
}

constexpr tapid::KernelDescriptor FULL_ATTN_PREFILL_DESC = qwen27b::desc::FullAttnPrefill;

}  // namespace

REGISTER_WORKER_OP(qwen27b_full_attn_prefill,
                   qwen27b::op::FullAttnPrefill,
                   FullAttnPrefillBody,
                   FULL_ATTN_PREFILL_DESC);
