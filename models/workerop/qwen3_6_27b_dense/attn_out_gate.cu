// models/workerop/qwen3_6_27b_dense/attn_out_gate.cu
//
// Transformers Qwen3.6 output gate: attn_out *= sigmoid(gate).
// Elementwise, TileLocal.
//
// n_inputs=2: in(0)=attn_output, in(1)=gate (kdev binds both as golden tensors).
// In the SOP, in(1) is the residual carrier, so this op is NOT used as a separate
// stage — the gate is applied inside FullAttnPrefill instead.
// This body exists for kdev numerical verification.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

__device__ __forceinline__ float SigmoidGate(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ bool AttnOutGateBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.in_[1] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 0u))
        return false;
    const tapid::RuntimeInput attn_in(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput gate_in(ctx.in_[1], ctx.in_dtype);
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        const float attn = attn_in[(uint64_t)r * ctx.in_stride + c];
        const float gate = gate_in[(uint64_t)r * ctx.in_stride + c];
        output[(uint64_t)r * ctx.out_stride + c] = attn * SigmoidGate(gate);
    }
    return true;
}

constexpr tapid::KernelDescriptor ATTN_OUT_GATE_DESC = qwen27b::desc::AttnOutGate;

}  // namespace

REGISTER_WORKER_OP(qwen27b_attn_out_gate,
                   qwen27b::op::AttnOutGate,
                   AttnOutGateBody,
                   ATTN_OUT_GATE_DESC);
