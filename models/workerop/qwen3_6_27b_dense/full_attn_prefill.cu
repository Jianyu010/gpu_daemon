// models/workerop/qwen3_6_27b_dense/full_attn_prefill.cu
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
// Each CTA owns one 128-row completion stripe for one complete query head and
// processes it in 16-row register chunks. Eight warps split each chunk; the 32
// lanes reduce q·k across head_dim and then retain disjoint output dimensions
// for P@V. K and V are staged once per Bc key block within each query chunk.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "fa_prefill_e2e.cuh"
#include "tapid/kv_state.cuh"

namespace {

__device__ __forceinline__ float SigmoidGate(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ bool FullAttnPrefillMicroBody(tapid::TileCtx& ctx)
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
    constexpr uint32_t kWarps = 8u;
    constexpr uint32_t kRowsPerWarp =
        qwen27b::fa_e2e::kQueryRowsPerChunk / kWarps;
    constexpr uint32_t kDimsPerLane =
        (qwen27b::kHeadDim + 31u) / 32u;

    // The flash-style body is valid only for the strategy registered with the
    // FA SOP: one complete, head-aligned head and at most Br rows.
    if (NQ == 0u || NKV == 0u || NQ % NKV != 0u ||
        HD == 0u || HD > qwen27b::kHeadDim ||
        tile_h == 0u || tile_h > qwen27b::fa_e2e::kQueryRowsPerBlock ||
        tile_w != HD || col_beg % HD != 0u || col_end != col_beg + HD ||
        col_end > Q_DIM || n_thr != 256u) return false;

    const uint32_t head_idx = col_beg / HD;
    const uint32_t kv_head = head_idx / GQA;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float inv_sqrt_dk = rsqrtf((float)HD);

    // ------------------------------------------------------------------
    // Issue #190 §3.4: decode attention. Each query row (absolute position
    // from the TokenId sidecar) attends the whole history 0..pos of ITS OWN
    // sequence from that sequence's FA region — stage 1 (QkNormRope) has
    // already committed this step's K/V at pos, and the stage barrier makes
    // those writes visible here, so the input row's own K/V is not read.
    //
    // Review 1.6: a row is a decode row when its sidecar seq_rows == 1
    // (one real row per sequence in the block). The old single-row decode
    // block is the M==1 case of this loop and executes the identical
    // instruction sequence. A batched-decode block runs the loop once per
    // row, each against its own region view. A row whose view is invalid
    // (!reg.valid(), golden run) or whose pos is past cap is not a live
    // decode row: it falls back to self-attention — exactly what the old
    // prefill path computed for a one-row block (softmax over the single
    // in-block key is exactly v * gate), bit-for-bit.
    // ------------------------------------------------------------------
    const TokenId* dec_side = ctx.token_in_[0];
    if (dec_side != nullptr && HD == qwen27b::kHeadDim) {
        bool all_decode = true;
        for (uint32_t r = row_beg; r < row_end; r++)
            all_decode = all_decode && (dec_side[r].seq_rows == 1u);
        if (all_decode) {
            for (uint32_t row = row_beg; row < row_end; row++) {
            const tapid::KvStateView& reg = ctx.state_for_row(row);
            const uint32_t dec_pos = (uint32_t)dec_side[row].pos;
            if (reg.valid() && reg.is_paged() && dec_pos < reg.cap) {
            const uint32_t pos = dec_pos;
            const uint32_t n_keys = pos + 1u;   // keys 0..pos inclusive

            float q[kDimsPerLane] = {};
            #pragma unroll
            for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                const uint32_t d = lane + dd * 32u;
                if (d < HD) {
                    q[dd] = input[(uint64_t)row * in_stride +
                                  head_idx * HD + d];
                }
            }

            const bool reg_is_bf16 = (reg.dtype == DType::BF16);
            const uint64_t stride = reg.stride_elems;
            const uint32_t k_col = kv_head * HD;                  // K [0, K_DIM)
            const uint32_t v_col = (uint32_t)(stride / 2u) + kv_head * HD;

            float m_w = -1e30f;
            float s_w = 0.0f;
            float acc_w[kDimsPerLane] = {};

            for (uint32_t p = warp; p < n_keys; p += kWarps) {
                // Paged KV: resolve this key position's token row once per
                // position (page id is L1-friendly: consecutive p share a
                // page for KV_PAGE_SIZE positions). A null row (unmapped
                // page) reads as 0.0 — the pos-mask arithmetic identity.
                const char* kvrow = (const char*)reg.token_row(p);
                float score = 0.0f;
                #pragma unroll
                for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                    const uint32_t d = lane + dd * 32u;
                    if (d < HD) {
                        const float kv = (kvrow == nullptr)
                            ? 0.0f
                            : (reg_is_bf16
                                ? __bfloat162float(
                                      ((__nv_bfloat16*)kvrow)[k_col + d])
                                : ((const float*)kvrow)[k_col + d]);
                        score += q[dd] * kv;
                    }
                }
                #pragma unroll
                for (uint32_t offset = 16u; offset != 0u; offset >>= 1u)
                    score += __shfl_down_sync(0xffffffffu, score, offset);
                score = __shfl_sync(0xffffffffu, score, 0) * inv_sqrt_dk;

                const float new_max = score > m_w ? score : m_w;
                const float old_scale = expf(m_w - new_max);
                const float weight = expf(score - new_max);
                s_w = s_w * old_scale + weight;
                #pragma unroll
                for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                    const uint32_t d = lane + dd * 32u;
                    if (d < HD) {
                        const float vv = (kvrow == nullptr)
                            ? 0.0f
                            : (reg_is_bf16
                                ? __bfloat162float(
                                      ((__nv_bfloat16*)kvrow)[v_col + d])
                                : ((const float*)kvrow)[v_col + d]);
                        acc_w[dd] = acc_w[dd] * old_scale + weight * vv;
                    }
                }
                m_w = new_max;
            }

            // Cross-warp merge: partials to shared, then every thread
            // rescales against the global max and reduces.
            extern __shared__ float dsmem[];
            float* s_m   = dsmem;                 // [kWarps]
            float* s_l   = s_m + kWarps;          // [kWarps]
            float* s_acc = s_l + kWarps;          // [kWarps * HD]
            if (lane == 0u) { s_m[warp] = m_w; s_l[warp] = s_w; }
            #pragma unroll
            for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                const uint32_t d = lane + dd * 32u;
                if (d < HD) s_acc[warp * HD + d] = acc_w[dd];
            }
            __syncthreads();

            float m = -1e30f;
            for (uint32_t w = 0u; w < kWarps; w++) m = fmaxf(m, s_m[w]);
            float denom = 0.0f;
            for (uint32_t w = 0u; w < kWarps; w++)
                denom += s_l[w] * expf(s_m[w] - m);
            #pragma unroll
            for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                const uint32_t d = lane + dd * 32u;
                if (d < HD) {
                    float a = 0.0f;
                    for (uint32_t w = 0u; w < kWarps; w++)
                        a += s_acc[w * HD + d] * expf(s_m[w] - m);
                    float value = a / denom;
                    const float gate = input[(uint64_t)row * in_stride +
                                             Q_DIM + head_idx * HD + d];
                    value *= SigmoidGate(gate);
                    output[(uint64_t)row * out_stride + col_beg + d] =
                        value;
                }
            }
            } else {
                // Not a live decode row (golden run: invalid view; or pos
                // past cap): self-attention fallback — softmax over exactly
                // this row's own K is exactly v * gate, which is what the
                // old prefill path computed for a one-row block,
                // bit-for-bit.
                #pragma unroll
                for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                    const uint32_t d = lane + dd * 32u;
                    if (d < HD) {
                        const float v = input[(uint64_t)row * in_stride +
                                              V_OFF + kv_head * HD + d];
                        const float gate =
                            input[(uint64_t)row * in_stride +
                                  Q_DIM + head_idx * HD + d];
                        output[(uint64_t)row * out_stride + col_beg + d] =
                            v * SigmoidGate(gate);
                    }
                }
            }
            // The merge smem is reused across row iterations; the barrier
            // keeps row r's merge reads ahead of row r+1's partial writes.
            __syncthreads();
            }
            return true;
        }
        // Some row carries more than one real sequence row: a prefill
        // block — the plain causal path below.
    }

    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = sK + qwen27b::fa_e2e::kKeyRowsPerBlock * HD;

    // Schedule at the 128-row granularity used by the following projection,
    // but retain the 16-row register shape from the blocked kernel. This keeps
    // RowStripe expressible and removes 8x scheduler/job overhead.
    for (uint32_t query_beg = row_beg; query_beg < row_end;
         query_beg += qwen27b::fa_e2e::kQueryRowsPerChunk) {
        const uint32_t query_end = min(
            query_beg + qwen27b::fa_e2e::kQueryRowsPerChunk, row_end);
        const uint32_t query_count = query_end - query_beg;

        float q[kRowsPerWarp][kDimsPerLane] = {};
        float acc[kRowsPerWarp][kDimsPerLane] = {};
        float max_val[kRowsPerWarp];
        float sum_exp[kRowsPerWarp] = {};

        #pragma unroll
        for (uint32_t rr = 0u; rr < kRowsPerWarp; rr++) {
            const uint32_t ri = warp + rr * kWarps;
            max_val[rr] = -1e30f;
            if (ri < query_count) {
                const uint32_t r = query_beg + ri;
                #pragma unroll
                for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                    const uint32_t d = lane + dd * 32u;
                    if (d < HD) {
                        q[rr][dd] = input[(uint64_t)r * in_stride +
                                          head_idx * HD + d];
                    }
                }
            }
        }

        for (uint32_t key_beg = 0u;;
             key_beg += qwen27b::fa_e2e::kKeyRowsPerBlock) {
            // A key block wholly above this query chunk's diagonal has no work
            // and is not staged. The row-level count clips the one diagonal
            // block without paying a causal branch for every key element.
            const uint32_t key_count = qwen27b::fa_e2e::CausalTileKeyCount(
                query_end, key_beg, qwen27b::fa_e2e::kKeyRowsPerBlock);
            if (key_count == 0u) break;
            const uint32_t stage_elems = key_count * HD;

            StageTile(stage_elems, ctx.tl,
                [&](uint32_t i) -> float {
                    const uint32_t p = key_beg + i / HD;
                    const uint32_t d = i % HD;
                    return input[(uint64_t)p * in_stride + K_OFF + kv_head * HD + d];
                },
                [&](uint32_t i, float v) { sK[i] = v; });
            StageTile(stage_elems, ctx.tl,
                [&](uint32_t i) -> float {
                    const uint32_t p = key_beg + i / HD;
                    const uint32_t d = i % HD;
                    return input[(uint64_t)p * in_stride + V_OFF + kv_head * HD + d];
                },
                [&](uint32_t i, float v) { sV[i] = v; });
            __syncthreads();

            #pragma unroll
            for (uint32_t rr = 0u; rr < kRowsPerWarp; rr++) {
                const uint32_t ri = warp + rr * kWarps;
                if (ri >= query_count) continue;
                const uint32_t r = query_beg + ri;
                const uint32_t causal_count =
                    qwen27b::fa_e2e::CausalRowKeyCount(r, key_beg, key_count);
                if (causal_count == 0u) continue;

                for (uint32_t pi = 0u; pi < causal_count; pi++) {
                    float score = 0.0f;
                    #pragma unroll
                    for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                        const uint32_t d = lane + dd * 32u;
                        if (d < HD) score += q[rr][dd] * sK[pi * HD + d];
                    }
                    #pragma unroll
                    for (uint32_t offset = 16u; offset != 0u; offset >>= 1u)
                        score += __shfl_down_sync(0xffffffffu, score, offset);
                    score = __shfl_sync(0xffffffffu, score, 0) * inv_sqrt_dk;

                    const float new_max = score > max_val[rr] ? score : max_val[rr];
                    const float old_scale = expf(max_val[rr] - new_max);
                    const float weight = expf(score - new_max);
                    sum_exp[rr] = sum_exp[rr] * old_scale + weight;
                    #pragma unroll
                    for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                        const uint32_t d = lane + dd * 32u;
                        if (d < HD) {
                            acc[rr][dd] = acc[rr][dd] * old_scale +
                                          weight * sV[pi * HD + d];
                        }
                    }
                    max_val[rr] = new_max;
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t rr = 0u; rr < kRowsPerWarp; rr++) {
            const uint32_t ri = warp + rr * kWarps;
            if (ri >= query_count) continue;
            const uint32_t r = query_beg + ri;
            #pragma unroll
            for (uint32_t dd = 0u; dd < kDimsPerLane; dd++) {
                const uint32_t d = lane + dd * 32u;
                if (d < HD) {
                    float value = acc[rr][dd] / sum_exp[rr];
                    const float gate = input[(uint64_t)r * in_stride + Q_DIM +
                                             head_idx * HD + d];
                    value *= SigmoidGate(gate);
                    output[(uint64_t)r * out_stride + col_beg + d] = value;
                }
            }
        }
    }
    return true;
}

__device__ bool FullAttnPrefillBody(tapid::TileCtx& ctx)
{
    qwen27b::fa_e2e::Dims dims{};
    const bool has_dims = qwen27b::fa_e2e::DecodeParams(
        ctx.params.extended.metadata, &dims);
    const uint32_t head_dim = has_dims ? dims.hd : qwen27b::kHeadDim;
    if (head_dim == 0u) return false;
    bool ok = true;
    for (uint32_t cb = ctx.col_beg; cb < ctx.col_end; cb += head_dim) {
        tapid::TileCtx tile = ctx;
        tile.col_beg = cb;
        tile.col_end = min(cb + head_dim, ctx.col_end);
        ok = FullAttnPrefillMicroBody(tile) && ok;
    }
    return ok;
}

constexpr tapid::KernelDescriptor FULL_ATTN_PREFILL_DESC = qwen27b::desc::FullAttnPrefill;

}  // namespace

REGISTER_WORKER_OP(qwen27b_full_attn_prefill,
                   qwen27b::op::FullAttnPrefill,
                   FullAttnPrefillBody,
                   FULL_ATTN_PREFILL_DESC);
