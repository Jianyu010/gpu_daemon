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
// SIMT: online softmax with cooperative score computation. For each (head,
// query row) pair, all threads in the block cooperatively compute the attention
// scores (q[r] · k[p]) for every causal position p in [0, r], caching them in
// shared memory. Each thread then accumulates its output element using the
// cached scores. The score depends only on (r, p, head), not on dim_idx, so
// this eliminates the HD-fold redundant dot product that arose when the loop
// was keyed on the output element (r, c) with c carrying dim_idx. The head
// loop handles tiles that span multiple heads (e.g. the reduced-width fixture
// where HD=32 < COL_DIM_PER_BLOCK=128).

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

    // A Standard2D tile may span one or more heads. In production
    // (COL_DIM_PER_BLOCK=128, HD=256) each tile is within one head; the tiny
    // fixture (HD=32) spans several. The head loop handles both.
    const uint32_t first_head = col_beg / HD;
    const uint32_t last_head  = (col_beg + tile_w - 1) / HD;

    const float inv_sqrt_dk = rsqrtf((float)HD);

    // s_scores[p] caches the attention score for position p (absolute index).
    // The persistent worker launch reserves EXPERT_FFN_MAX_SMEM_BYTES of
    // dynamic shared memory (24 KB); N_ROWS_BUFFER floats (4 KB at 1024) fits.
    extern __shared__ char smem_raw[];
    float* s_scores = reinterpret_cast<float*>(smem_raw);

    for (uint32_t hi = first_head; hi <= last_head; hi++) {
        const uint32_t head_idx = hi;
        const uint32_t kv_head  = head_idx / GQA;

        // Column range within this tile that belongs to head `hi`.
        const uint32_t h_col_beg = max(col_beg, head_idx * HD);
        const uint32_t h_col_end = min(col_beg + tile_w, (head_idx + 1) * HD);
        const uint32_t h_tile_w  = h_col_end - h_col_beg;
        const uint32_t dim_off   = h_col_beg - head_idx * HD;

        for (uint32_t ri = 0; ri < tile_h; ri++) {
            const uint32_t r = row_beg + ri;
            const auto q_vec = input + (uint64_t)r * in_stride + head_idx * HD;

            // --- Phase 1: cooperatively compute attention scores for p in [0, r] ---
            for (uint32_t p = tid; p <= r; p += n_thr) {
                const auto k_vec = input + (uint64_t)p * in_stride
                                   + K_OFF + kv_head * HD;
                float score = 0.0f;
                for (uint32_t d = 0; d < HD; d++)
                    score += q_vec[d] * k_vec[d];
                s_scores[p] = score * inv_sqrt_dk;
            }
            __syncthreads();

            // --- Phase 2: each thread accumulates its output element using cached scores ---
            for (uint32_t ci = tid; ci < h_tile_w; ci += n_thr) {
                const uint32_t dim_idx = dim_off + ci;

                float max_val = -1e30f;
                float sum_exp = 0.0f;
                float acc     = 0.0f;
                for (uint32_t p = 0; p <= r; p++) {
                    float score = s_scores[p];

                    float new_max = (score > max_val) ? score : max_val;
                    float er = expf(max_val - new_max);
                    float e = expf(score - new_max);
                    sum_exp = sum_exp * er + e;
                    acc = acc * er + e * input[(uint64_t)p * in_stride
                                                  + V_OFF + kv_head * HD + dim_idx];
                    max_val = new_max;
                }
                float attn_out = acc / sum_exp;

                float gate_val = input[(uint64_t)r * in_stride + Q_DIM + head_idx * HD + dim_idx];
                attn_out *= SigmoidGate(gate_val);

                output[(uint64_t)r * out_stride + h_col_beg + ci] = attn_out;
            }
            __syncthreads();
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor FULL_ATTN_PREFILL_DESC = qwen27b::desc::FullAttnPrefill;

}  // namespace

REGISTER_WORKER_OP(qwen27b_full_attn_prefill,
                   qwen27b::op::FullAttnPrefill,
                   FullAttnPrefillBody,
                   FULL_ATTN_PREFILL_DESC);
