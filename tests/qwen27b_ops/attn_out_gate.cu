// tests/qwen27b_ops/attn_out_gate.cu
//
// Swish output gate: attn_out *= silu(gate).  Elementwise, TileLocal.
//   output_gate_type="swish" → silu(gate) = gate * sigmoid(gate).
//
// n_inputs=2: in(0)=attn_output, in(1)=gate (kdev binds both as golden tensors).
// In the SOP, in(1) is the residual carrier, so this op is NOT used as a separate
// stage — the gate is applied inside FullAttnPrefill instead.
// This body exists for kdev numerical verification.

#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

__device__ __forceinline__ float Silu(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ bool AttnOutGateBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.in(1) == nullptr || ctx.out() == nullptr)
        return false;

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        const float attn = ctx.in(0)[(uint64_t)r * ctx.in_stride + c];
        const float gate = ctx.in(1)[(uint64_t)r * ctx.in_stride + c];
        ctx.out()[(uint64_t)r * ctx.out_stride + c] = attn * Silu(gate);
    }
    return true;
}

constexpr tapid::KernelDescriptor ATTN_OUT_GATE_DESC = qwen27b::desc::AttnOutGate;

}  // namespace

REGISTER_WORKER_OP(qwen27b_attn_out_gate,
                   qwen27b::op::AttnOutGate,
                   AttnOutGateBody,
                   ATTN_OUT_GATE_DESC);