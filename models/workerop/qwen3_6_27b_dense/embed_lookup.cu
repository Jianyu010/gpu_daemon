// models/workerop/qwen3_6_27b_dense/embed_lookup.cu
//
// Embed WorkerOP (issue #190 review 1.3): the model's ENTRY op. The decode
// back edge and
// the host feeder submit [T, 1] F32 token ids; this body gathers each row's
// vocabulary-table row and widens it to F32, symmetric with the head SOP's
// lm_head/argmax tail. Core stays model-agnostic: no core code ever touches the
// table again.
//
// Kernel-developer surface: public `tapid/*.cuh` headers + the frozen contract
// header only (sdk_boundary_lint clean).

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

// Bit-exactness note: the pre-1.3 host-side gather fed
//   dst[i] = __bfloat162float(row[i])   (BF16 table row -> F32 feed)
// BF16 -> F32 widening is exact, so this body reproduces the old feed
// bit-for-bit and the decode_smoke baseline must not move.
__device__ bool EmbedLookupBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        ctx.in_dtype != DType::F32 || ctx.out_dtype != DType::F32 ||
        ctx.weight_stride == 0u || ctx.row_beg >= ctx.row_end ||
        ctx.col_beg >= ctx.col_end) {
        return false;
    }

    const tapid::RuntimeInput table(ctx.wt_[0], ctx.weight_dtype(0));
    if (table.dtype() != DType::BF16 && table.dtype() != DType::F32) return false;

    const float* ids = (const float*)ctx.in_[0];
    float* out = (float*)ctx.out_;

    // Validate EVERY row's id before writing anything: a job must fail whole
    // (the framework parks the stage), not half-gather. The tile holds at most
    // a handful of rows, so the pre-pass is one load per row.
    for (uint32_t r = ctx.row_beg; r < ctx.row_end; r++) {
        const float v = ids[(uint64_t)r * ctx.in_stride];
        // !(v >= 0) also rejects NaN; the cast below is then safe.
        if (!(v >= 0.0f) || v >= (float)qwen27b::kVocab) return false;
    }

    const uint32_t width = ctx.col_end - ctx.col_beg;
    const uint64_t work = (uint64_t)(ctx.row_end - ctx.row_beg) * width;
    for (uint64_t i = ctx.tl.linear_id; i < work; i += ctx.tl.stride) {
        const uint32_t r   = (uint32_t)(i / width);
        const uint32_t c   = (uint32_t)(i % width);
        const uint32_t row = ctx.row_beg + r;
        const uint32_t tok = (uint32_t)ids[(uint64_t)row * ctx.in_stride];
        out[(uint64_t)row * ctx.out_stride + ctx.col_beg + c] =
            table[(uint64_t)tok * ctx.weight_stride + ctx.col_beg + c];
    }
    return true;
}

}  // namespace

// The descriptor lives in the contract header §4: {1 input, 1 weight,
// TileLocal, GemmLike with tile_k = 1 (the id column) and tile_n = kHidden
// (the table row width)}.
REGISTER_WORKER_OP(qwen27b_embed,
                   qwen27b::op::EmbedLookup,
                   EmbedLookupBody,
                   qwen27b::desc::EmbedLookup);
