// models/workerop/qwen3_5_122b_moe/router_topk.cu
//
// router_topk WorkerOP for Qwen3.5-122B-A10B (issue #188, spec §8.6).
//
// One body produces the routed carrier (spec §8.3) from the mixer residual h1:
//   x_norm   = RMSNorm(h1, post_attention_layernorm scale)      (scale = 1+w, loader-materialized)
//   logits   = x_norm @ router_w^T                              ([256])
//   probs    = softmax(logits) fp32
//   top-8    = topk(probs, 8), renormed
//   shared_g = sigmoid(x_norm @ shared_gate_w^T)               (scalar per row)
//   carrier  = payload[ x_norm | h1 ] + 10 slots
//                slots 0..7 = routed (expert, renormed w, payload 0)
//                slot  8   = shared (id 256, shared_g, payload 0)
//                slot  9   = residual (EXPERT_SELF, 1.0, payload 1)
//
// Kernel-developer surface: public tapid/*.cuh + the frozen 122B contract header.
//
// The reference arithmetic candidate uses one warp per row. The legacy
// one-thread FP64 candidate is retained for controlled comparisons.

#include <math_constants.h>

#include "tapid/worker_op.cuh"
#include "hf_topk.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"

#ifndef TAPID_ROUTER_ACCUMULATION
#define TAPID_ROUTER_ACCUMULATION 5
#endif
static_assert(TAPID_ROUTER_ACCUMULATION>=0 && TAPID_ROUTER_ACCUMULATION<=6,
              "router accumulation: 0 FP64, 1 FP32 slices, 2 HF probability/order, 3 HF mixer norm, 4 exact HF splits, 5 HF gated norm");

namespace {

using namespace qwen35_122b;

__device__ __forceinline__ float LoadW(const float* p, uint32_t i) { return p[i]; }
__device__ __forceinline__ float LoadW(const __nv_bfloat16* p, uint32_t i)
{
    return __bfloat162float(p[i]);
}

// Streaming top-8 by VALUE (largest first). `vals` is a descending-ordered list.
__device__ __forceinline__ void TopKInsert(float v, uint32_t idx, float* vals, uint32_t* ids)
{
    #pragma unroll
    for (uint32_t i = 0; i < kTopK; i++) {
        if (v > vals[i]) {
            #pragma unroll
            for (uint32_t j = kTopK - 1u; j > i; j--) {
                vals[j] = vals[j - 1u];
                ids[j]  = ids[j - 1u];
            }
            vals[i] = v;
            ids[i]  = idx;
            return;
        }
    }
}

// The norm scale is kept FP32 by the loader (HF exact `float(w) + 1` widening),
// while the router and shared-gate matrices stay BF16. Norm and projection may
// therefore carry different storage dtypes, so they are templated independently.
template <typename TWN, typename TWP>
__device__ __forceinline__ void RouterTopkRow(
    const float* h1, uint64_t h1row, uint32_t in_stride,
    const TWN* norm_w, const TWP* router_w, const TWP* sg_w,
    float* out, uint64_t outrow, uint32_t out_stride)
{
    // ---- RMSNorm -> x_norm (payload 0) + copy h1 (payload 1) ----
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < kHidden; c++) {
        const float v = h1[h1row + c];
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(sum_sq / (float)kHidden + kRmsNormEps);

    for (uint32_t c = 0; c < kHidden; c++) {
        const float x = h1[h1row + c] * inv_rms * LoadW(norm_w, c);
        out[outrow + c] = x;                              // payload 0
        out[outrow + kHidden + c] = h1[h1row + c];        // payload 1
    }

    // ---- router GEMM (3072 -> 256) + streaming top-8 by logit ----
    float top_val[kTopK]; uint32_t top_id[kTopK];
    #pragma unroll
    for (uint32_t i = 0; i < kTopK; i++) { top_val[i] = -CUDART_INF_F; top_id[i] = 0u; }
    for (uint32_t e = 0; e < kNumExperts; e++) {
        // Router decisions are discontinuous: serial FP32 accumulation flipped
        // the eighth expert at layer 2/token 462 of the 1024-token fixture.
        // Accumulate exact widened inputs in FP64, round only the final logit.
        double dot = 0.0;
        const TWP* we = router_w + (uint64_t)e * kHidden;
        for (uint32_t c = 0; c < kHidden; c++) {
            dot += (double)out[outrow + c] * (double)LoadW(we, c);
        }
        TopKInsert((float)dot, e, top_val, top_id);
    }

    // ---- renorm over the selected top-8 ----
    const float m = top_val[0];
    float denom = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < kTopK; i++) denom += expf(top_val[i] - m);

    const uint32_t payload_cols = kCarrierPayloads * kHidden;
    #pragma unroll
    for (uint32_t i = 0; i < kTopK; i++) {
        const float w = expf(top_val[i] - m) / denom;
        WriteRouteSlot(out + outrow, RoutedSlotCol(payload_cols, i),
                       top_id[i], w, /*payload_idx=*/0u);
    }

    // ---- shared gate: sigmoid(x_norm @ sg_w) ----
    float sg_dot = 0.0f;
    for (uint32_t c = 0; c < kHidden; c++) sg_dot += out[outrow + c] * LoadW(sg_w, c);
    const float shared_g = 1.0f / (1.0f + expf(-sg_dot));
    WriteRouteSlot(out + outrow, RoutedSlotCol(payload_cols, kSharedSlot),
                   SHARED_EXPERT_ID, shared_g, /*payload_idx=*/0u);

    // ---- residual self-lane slot ----
    WriteRouteSlot(out + outrow, RoutedSlotCol(payload_cols, kResidualSlot),
                   EXPERT_SELF, 1.0f, /*payload_idx=*/1u);
}

template <typename TWN, typename TWP>
__device__ __forceinline__ void RouterTopkWarp(
    const float* h1,uint64_t hrow,const TWN* nw,const TWP* rw,const TWP* sw,
    float* out,uint64_t orow,uint32_t lane,float* logits)
{
    // Match the contiguous HF FP32 mean: four independent vector lanes,
    // left-to-right combine, then ascending warp shuffles. Explicit rounding
    // keeps pow(2) separate from the sum and prevents a fused multiply-add.
    float accum[4]={};
    for(uint32_t base=4u*lane;base<kHidden;base+=128u) {
        #pragma unroll
        for(uint32_t i=0;i<4u;i++) {
            float v=h1[hrow+base+i];
            accum[i]=__fadd_rn(accum[i],__fmul_rn(v,v));
        }
    }
    float sum=__fadd_rn(__fadd_rn(__fadd_rn(accum[0],accum[1]),accum[2]),accum[3]);
    #pragma unroll
    for(uint32_t delta=1;delta<32;delta*=2u)
        sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,delta));
    sum=__shfl_sync(0xffffffffu,sum,0);
    const float inv=rsqrtf(__fadd_rn(__fmul_rn(sum,1.0f/(float)kHidden),kRmsNormEps));
    for(uint32_t c=lane;c<kHidden;c+=32u) {
        out[orow+c]=__fmul_rn(__fmul_rn(h1[hrow+c],inv),LoadW(nw,c));
        out[orow+kHidden+c]=h1[hrow+c];
    }
    __syncwarp();
    // The pinned A800 HF T1024 FP32 GEMM uses five K slices of ceil(K/5),
    // WITHOUT vector alignment rounding (3072 -> 615, not 616 or 640).
    // Public launch-parameter inspection confirms this, and the standalone
    // generic reduction reproduces all 48 saved layer logits bitwise.
    // Keep the previous aligned candidate for explicit controlled comparisons.
    // This is a generic reduction over the model width, independent of token
    // contents, checkpoint layer, logits or selected expert IDs.
    constexpr uint32_t slice=TAPID_ROUTER_ACCUMULATION>=4 ?
        (kHidden+4u)/5u : ((kHidden+4u)/5u+31u)/32u*32u;
    for(uint32_t e=lane;e<kNumExperts;e+=32u) {
        const TWP* we=rw+(uint64_t)e*kHidden;
        float dot=0;
#if TAPID_ROUTER_ACCUMULATION == 6
        // Diagnostic: retain HF normalization/probability arithmetic while
        // evaluating the projection in FP64, without reference route inputs.
        double precise = 0.0;
        for(uint32_t c=0;c<kHidden;c++)
            precise += (double)out[orow+c] * (double)LoadW(we,c);
        dot = (float)precise;
#else
        for(uint32_t begin=0;begin<kHidden;begin+=slice) {
            float partial=0;
            for(uint32_t c=begin;c<kHidden&&c<begin+slice;c++)
                partial=__fmaf_rn(out[orow+c],LoadW(we,c),partial);
            dot=__fadd_rn(dot,partial);
        }
#endif
        logits[e]=dot;
    }
    __syncwarp();
#if TAPID_ROUTER_ACCUMULATION >= 2
    // HF forms probabilities over every expert before selecting and renormalizing
    // the top eight. The warp reduction order follows PersistentSoftmax.cuh;
    // renormalizing exp(top8) alone is equivalent over reals, but not over FP32.
    float maximum=-CUDART_INF_F;
    for(uint32_t e=lane;e<kNumExperts;e+=32u)maximum=fmaxf(maximum,logits[e]);
    #pragma unroll
    for(uint32_t d=16u;d;d/=2u)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,d));
    float p[8];float total=0;
    #pragma unroll
    for(uint32_t i=0;i<8u;i++) {
        p[i]=expf(__fsub_rn(logits[lane+32u*i],maximum));
        total=__fadd_rn(total,p[i]);
    }
    #pragma unroll
    for(uint32_t d=16u;d;d/=2u)total=__fadd_rn(total,__shfl_xor_sync(0xffffffffu,total,d));
    #pragma unroll
    for(uint32_t i=0;i<8u;i++)logits[lane+32u*i]=__fdiv_rn(p[i],total);
    __syncwarp();
#endif
    float hf_shared=0.0f;
#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
    for(uint32_t c=lane;c<kHidden;c+=32u)
        hf_shared=__fmaf_rn(out[orow+c],LoadW(sw,c),hf_shared);
    #pragma unroll
    for(uint32_t d=16u;d;d/=2u)hf_shared=__fadd_rn(hf_shared,__shfl_down_sync(0xffffffffu,hf_shared,d));
#endif
    if(lane==0) {
        float top_val[kTopK];uint32_t top_id[kTopK];
        #pragma unroll
        for(uint32_t i=0;i<kTopK;i++){top_val[i]=-CUDART_INF_F;top_id[i]=0;}
        for(uint32_t e=0;e<kNumExperts;e++)TopKInsert(logits[e],e,top_val,top_id);
#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
        qwen35_122b::accuracy::Topk256Eight(logits,top_val,top_id);
#endif
#if TAPID_ROUTER_ACCUMULATION >= 2
        // The HF sum over eight contiguous values reduces across eight lanes:
        // shfl_down offsets 1,2,4. Preserve this tree, not a serial sum.
        float v[kTopK];
        #pragma unroll
        for(uint32_t i=0;i<kTopK;i++)v[i]=top_val[i];
        #pragma unroll
        for(uint32_t stride=1;stride<kTopK;stride*=2u) {
            #pragma unroll
            for(uint32_t i=0;i<kTopK;i+=2u*stride)v[i]=__fadd_rn(v[i],v[i+stride]);
        }
        #pragma unroll
        for(uint32_t i=0;i<kTopK;i++)top_val[i]=__fdiv_rn(top_val[i],v[0]);
        // The fallback HF loop adds ascending expert IDs. The full model's
        // grouped_mm backend instead sums in original top-k probability order;
        // the matching build preserves these ordinals for a strided prefix sum.
#if !defined(TAPID_MOE_HF_FFN) || !TAPID_MOE_HF_FFN
        for(uint32_t i=1;i<kTopK;i++) {
            uint32_t id=top_id[i];float weight=top_val[i];uint32_t j=i;
            while(j && top_id[j-1u]>id) {
                top_id[j]=top_id[j-1u];top_val[j]=top_val[j-1u];j--;
            }
            top_id[j]=id;top_val[j]=weight;
        }
#endif
        const uint32_t payload=kCarrierPayloads*kHidden;
        #pragma unroll
        for(uint32_t i=0;i<kTopK;i++)WriteRouteSlot(out+orow,RoutedSlotCol(payload,i),top_id[i],top_val[i],0u);
#else
        float denom=0;
        #pragma unroll
        for(uint32_t i=0;i<kTopK;i++)denom+=expf(top_val[i]-top_val[0]);
        const uint32_t payload=kCarrierPayloads*kHidden;
        #pragma unroll
        for(uint32_t i=0;i<kTopK;i++)WriteRouteSlot(out+orow,RoutedSlotCol(payload,i),
            top_id[i],expf(top_val[i]-top_val[0])/denom,0u);
#endif
        float shared=0;
#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
        shared=hf_shared;
#else
        for(uint32_t c=0;c<kHidden;c++)shared+=out[orow+c]*LoadW(sw,c);
#endif
        WriteRouteSlot(out+orow,RoutedSlotCol(payload,kSharedSlot),SHARED_EXPERT_ID,
            1.0f/(1.0f+expf(-shared)),0u);
        WriteRouteSlot(out+orow,RoutedSlotCol(payload,kResidualSlot),EXPERT_SELF,1.0f,1u);
    }
    __syncwarp();
}

template <typename TWN, typename TWP>
__device__ __forceinline__ void RouterTopkRows(
    const float* h1, uint32_t in_stride, uint32_t row_beg, uint32_t row_end,
    uint32_t tid, uint32_t stride, const TWN* nw, const TWP* rw, const TWP* sw,
    float* out, uint32_t out_stride)
{
#if TAPID_ROUTER_ACCUMULATION >= 1
    extern __shared__ float router_smem[];
    const uint32_t warp=tid/32u,lane=tid%32u;
    for(uint32_t row=row_beg+warp;row<row_end;row+=stride/32u)
        RouterTopkWarp(h1,(uint64_t)row*in_stride,nw,rw,sw,out,(uint64_t)row*out_stride,
                      lane,router_smem+warp*kNumExperts);
#else
    for (uint32_t row = row_beg + tid; row < row_end; row += stride) {
        RouterTopkRow(h1, (uint64_t)row * in_stride, in_stride,
                      nw, rw, sw, out, (uint64_t)row * out_stride, out_stride);
    }
#endif
}

__device__ bool RouterTopkBody(tapid::TileCtx& ctx)
{
    // Must see the whole hidden vector per row (norm statistic + full GEMM).
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.wt_[1] == nullptr ||
        ctx.wt_[2] == nullptr || ctx.out_ == nullptr ||
        ctx.N != kCarrierWidth || ctx.K != kHidden ||
        ctx.col_beg != 0u || ctx.col_end != kCarrierWidth ||
        ctx.in_dtype != DType::F32 || ctx.out_dtype != DType::F32) {
        return false;
    }
    if (ctx.row_beg == 0u && ctx.col_beg == 0u && ctx.tl.linear_id == 0u)
        ctx.set_routed_carrier_shape(kCarrierPayloads * kHidden, kCarrierSlots);
    const uint32_t out_stride = ctx.out_stride;
    const uint32_t in_stride  = ctx.in_stride;
    const float* h1 = static_cast<const float*>(ctx.in_[0]);
    float* out = static_cast<float*>(ctx.out_);

    // The norm scale (wt 0) dtype is independent of the router/shared-gate
    // projection weights (wt 1/2). The loader keeps the norm scale FP32 while
    // the router and shared-gate matrices stay BF16; the two projections must
    // still share one dtype so their GEMM pass is homogeneous.
    const DType wd_n = ctx.weight_dtype(0);
    const DType wd_p = ctx.weight_dtype(1);
    if (wd_p != ctx.weight_dtype(2)) return false;
    if ((wd_n != DType::F32 && wd_n != DType::BF16) ||
        (wd_p != DType::F32 && wd_p != DType::BF16)) return false;

    const uint32_t tid = ctx.tl.linear_id, stride = ctx.tl.stride;
    if (wd_n == DType::BF16) {
        const __nv_bfloat16* nw = static_cast<const __nv_bfloat16*>(ctx.wt_[0]);
        if (wd_p == DType::BF16) {
            const __nv_bfloat16* rw = static_cast<const __nv_bfloat16*>(ctx.wt_[1]);
            const __nv_bfloat16* sw = static_cast<const __nv_bfloat16*>(ctx.wt_[2]);
            RouterTopkRows(h1, in_stride, ctx.row_beg, ctx.row_end, tid, stride,
                           nw, rw, sw, out, out_stride);
        } else {
            const float* rw = static_cast<const float*>(ctx.wt_[1]);
            const float* sw = static_cast<const float*>(ctx.wt_[2]);
            RouterTopkRows(h1, in_stride, ctx.row_beg, ctx.row_end, tid, stride,
                           nw, rw, sw, out, out_stride);
        }
    } else {
        const float* nw = static_cast<const float*>(ctx.wt_[0]);
        if (wd_p == DType::BF16) {
            const __nv_bfloat16* rw = static_cast<const __nv_bfloat16*>(ctx.wt_[1]);
            const __nv_bfloat16* sw = static_cast<const __nv_bfloat16*>(ctx.wt_[2]);
            RouterTopkRows(h1, in_stride, ctx.row_beg, ctx.row_end, tid, stride,
                           nw, rw, sw, out, out_stride);
        } else {
            const float* rw = static_cast<const float*>(ctx.wt_[1]);
            const float* sw = static_cast<const float*>(ctx.wt_[2]);
            RouterTopkRows(h1, in_stride, ctx.row_beg, ctx.row_end, tid, stride,
                           nw, rw, sw, out, out_stride);
        }
    }
    return true;
}

}  // namespace

// 1 input (h1), 3 weights (norm scale, router, shared gate). Identity dims:
// rows = runtime, cols = inner_K = kHidden; the carrier width is N = kCarrierWidth.
constexpr tapid::KernelDescriptor ROUTER_TOPK_DESC{
    1u, 3u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::RowReduce,
    /*smem_bytes=*/TAPID_ROUTER_ACCUMULATION >= 1
        ? (tapid::capacity::kThreadsPerWorker / 32u) * kNumExperts * sizeof(float) : 0u,
    /*max_job_rows=*/0u, /*max_job_cols=*/0u, /*max_job_elems=*/0u};

REGISTER_WORKER_OP(qwen35_122b_router_topk, qwen35_122b::op::RouterTopk,
                   RouterTopkBody, ROUTER_TOPK_DESC);

#if defined(TAPID_MOE_HF_FFN) && TAPID_MOE_HF_FFN
static_assert(TAPID_ROUTER_ACCUMULATION >= 2, "HF top-k ties require softmax probabilities");
#endif
