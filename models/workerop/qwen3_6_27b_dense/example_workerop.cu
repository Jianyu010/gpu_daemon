// models/workerop/qwen3_6_27b_dense/example_workerop.cu
//
// TEMPLATE — copy this file to write a real kernel. It is not part of the model.
//
// This is the kernel-developer surface for the Qwen3.6-27B port. Files here may
// include ONLY public `tapid/*.cuh` headers plus the frozen contract header.
// Private core headers (the scheduler, daemon, device-agent, worker, substrate
// and in-tree kernel headers) are rejected by the boundary lint:
//
//   bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/workerop/qwen3_6_27b_dense
//
// NOTE: the lint greps raw file content, not just #include lines — so do not
// spell a private header's filename even inside a comment. It will fail.
//
// A WorkerOP is exactly two things:
//   1. a __device__ body   `bool Body(tapid::TileCtx&)`
//   2. a KernelDescriptor  (arity + dependency + dim rule)
// plus one REGISTER_WORKER_OP line. Nothing else. You never touch the
// scheduler, the queue, or any daemon.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

// ---------------------------------------------------------------------
// The body.
//
// Everything you need arrives pre-stamped on TileCtx:
//   ctx.in_[i] / ctx.in_dtype       input address + storage dtype
//   ctx.wt_[i] / ctx.weight_dtype   weight address + per-tensor storage dtype
//   ctx.out_ / ctx.out_dtype        output address + storage dtype
//   ctx.row_beg/row_end, col_beg/col_end   your tile
//   ctx.K, ctx.N                    runtime inner/output dims
//   ctx.in_stride, ctx.out_stride, ctx.weight_stride
//   ctx.tl                          block-parallel loop coordinates
//
// You must NOT resolve a weight, decode an address, pick a transport, or flip a
// block status — the core wrapper owns all of that. Return false only on a real
// precondition failure.
// ---------------------------------------------------------------------

__device__ bool ExampleScaleBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u)) {
        return false;
    }
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput scale(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;

    // Standard grid-stride loop over the tile. `ctx.tl.linear_id` / `.stride`
    // are the block-parallel coordinates the harness set up for you.
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        output[(uint64_t)r * ctx.out_stride + c] =
            input[(uint64_t)r * ctx.in_stride + c] * scale[c];
    }
    return true;
}

// ---------------------------------------------------------------------
// The descriptor. See contract header §4 for how to choose these two enums —
// they are not free parameters.
//
//   n_inputs, n_weights — how many pointers the wrapper stamps.
//   produces_dep        — what the NEXT stage must wait for. Weakest legal
//                         value. Elementwise -> TileLocal.
//   dim_rule            — Identity: same in/out width. GemmLike: distinct.
// ---------------------------------------------------------------------

constexpr tapid::KernelDescriptor EXAMPLE_SCALE_DESC{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::Identity};

}  // namespace

// One line. `tapid::InitRegistries()` picks it up at startup; no core file
// changes, no switch statement to edit.
REGISTER_WORKER_OP(qwen27b_example_scale,
                   qwen27b::op::ExampleScale,
                   ExampleScaleBody,
                   EXAMPLE_SCALE_DESC);
