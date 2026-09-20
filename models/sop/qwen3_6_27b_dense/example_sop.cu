// models/sop/qwen3_6_27b_dense/example_sop.cu
//
// TEMPLATE — copy this file to write a real SOP. It is not part of the model.
//
// This is the SOP-developer surface. Files here may include ONLY public
// `tapid/*.cuh` headers plus a companion header of your own. Private core
// headers (scheduler, daemon, device-agent, worker, substrate, registry storage)
// are rejected by the boundary lint:
//
//   bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/sop/qwen3_6_27b_dense
//
// NOTE: the lint greps raw file content, not just #include lines — so do not
// spell a private header's filename even inside a comment. It will fail.
//
// ---------------------------------------------------------------------
// WHAT A SOP IS
// ---------------------------------------------------------------------
// A WorkerOP is one tile of math. A SOP is the STAGE PLAN that gets tiles of
// math executed in the right order against the right buffers: how many stages,
// what each stage runs, what the next stage must wait for, and how much scratch
// the whole thing needs. JobIssuer reads it; you never edit JobIssuer.
//
// The two pieces you write:
//   1. one `__device__ bool Body(tapid::TileCtx&)` per stage, each with a
//      KernelDescriptor, registered with REGISTER_WORKER_OP
//   2. one SOP descriptor naming those stages, registered with REGISTER_SOP
//
// The five SOP fields that actually decide behaviour:
//   n_stages    how many entries of stage[] are live
//   n_pingpong  scratch blocks to claim. A 2-stage chain where stage 1 reads
//               stage 0's output needs 1: stage 0 writes scratch, stage 1 reads
//               it and writes the real sink. Declared demand is charged against
//               N_WORK_SLABS at load time — over-declaring makes set_program
//               reject the program, which is the intended failure.
//   stage[i].dep  what the NEXT stage waits for. WEAKEST legal value:
//                 TileLocal   — same tile only (elementwise)
//                 RowStripe   — the whole row stripe (a GEMM reducing over K)
//                 FullBarrier — all of the previous stage (softmax, norm)
//                 Too strong costs throughput; too weak is a race.
//   fetch/fanout  Single / SingleSink for a plain local chain.
//   weight_src    RoutedExpert if a stage reads expert weights, else None.
//
// ---------------------------------------------------------------------
// THIS EXAMPLE
// ---------------------------------------------------------------------
// Two stages over one ping-pong scratch:
//   stage 0  out = 2 * in     -> lands in claimed scratch, RowStripe edge
//   stage 1  out = in + 5     -> reads the scratch, writes the terminal sink
// Net: out = 2*in + 5, which is the oracle the "example" row of
// tests/st/models/sop_gate_test.cu asserts.
//
// To watch the harness catch a real error, change the 5.0f below to 6.0f and
// re-run ./scripts/sdev.sh example — it reports the first bad element with the
// value it got and the value it wanted.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

#include "example_sop.cuh"

namespace {

// ---- stage 0 body: out = 2 * in --------------------------------------------
__device__ bool ExampleScaleStageBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.out() == nullptr) return false;

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        ctx.out()[(uint64_t)r * ctx.out_stride + c] =
            2.0f * ctx.in(0)[(uint64_t)r * ctx.in_stride + c];
    }
    return true;
}

// ---- stage 1 body: out = in + 5 --------------------------------------------
__device__ bool ExampleBiasStageBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.out() == nullptr) return false;

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        ctx.out()[(uint64_t)r * ctx.out_stride + c] =
            ctx.in(0)[(uint64_t)r * ctx.in_stride + c] + 5.0f;
    }
    return true;
}

// Both stages are elementwise and same-width in/out, so: 1 input, 0 weights,
// Identity dim rule. `produces_dep` here is the descriptor's own declaration;
// the SOP's stage[i].dep below is what the issuer actually gates on.
constexpr tapid::KernelDescriptor EXAMPLE_SCALE_STAGE_DESC{
    /*n_inputs=*/1u, /*n_weights=*/0u, StageDependency::RowStripe,
    tapid::KernelDimRule::Identity};

constexpr tapid::KernelDescriptor EXAMPLE_BIAS_STAGE_DESC{
    /*n_inputs=*/1u, /*n_weights=*/0u, StageDependency::TileLocal,
    tapid::KernelDimRule::Identity};

SOP MakeExampleSop()
{
    SOP s{};
    s.n_stages   = 2u;
    s.n_pingpong = 1u;    // stage 0 writes scratch, stage 1 reads it
    s.n_pinned   = 0u;    // reserved in the 5a slice; must stay 0
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;      // neither stage reads expert weights
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;

    s.stage[0].func      = qwen27b_sopdev::kExampleScaleOp;
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep       = StageDependency::RowStripe;   // gates stage-1 tiles per row stripe

    s.stage[1].func      = qwen27b_sopdev::kExampleBiasOp;
    s.stage[1].shape = StageShape::Uniform;
    s.stage[1].dep       = StageDependency::TileLocal;
    return s;
}

const SOP EXAMPLE_SOP = MakeExampleSop();

}  // namespace

// Three lines. tapid::InitRegistries() picks them up at startup; no core file
// changes, no switch statement to edit.
REGISTER_WORKER_OP(qwen27b_example_scale_stage,
                   qwen27b_sopdev::kExampleScaleOp,
                   ExampleScaleStageBody,
                   EXAMPLE_SCALE_STAGE_DESC);

REGISTER_WORKER_OP(qwen27b_example_bias_stage,
                   qwen27b_sopdev::kExampleBiasOp,
                   ExampleBiasStageBody,
                   EXAMPLE_BIAS_STAGE_DESC);

REGISTER_SOP(qwen27b_example_sop, qwen27b_sopdev::kExampleNodeKind, EXAMPLE_SOP);
