// sop_test_sops.cu — Step-3 Gate B/C/D developer TU.
//
// This TU plays the role of an EXTERNAL op author: it includes ONLY the public
// tapid/*.cuh SDK headers and registers through the public macros (Gate A source
// contract enforces this). It must never include private scheduler / scoreboard /
// queue / pool headers or touch registry tables directly.
//
// Registered here (this binary does NOT link src/sops_builtin.cu):
//   TestA — SOP_A: 1 stage, MatrixSum (Single/SingleSink, no scratch)  [Gate B]
//   MatrixSum WorkerOP — descriptor-only registration for the core Tier-1 body;
//           this binary deliberately excludes sops_builtin.cu, so the external
//           vocabulary must declare the WorkerOP dependency its SOP references
//   TestB — SOP_B: 2 stages, StageTag with a RowStripe edge, 1 ping-pong scratch
//           [Gate B/C: exercises WaitList/PromotionQueue + claimed-scratch path]
//   StageTag WorkerOP — TileCtx body via REGISTER_WORKER_OP, dispatched through
//           the Tier-2 fallback table (drop-in op, no core edit)  [Gate C]
//   FatDemand (BlockClass 3) — 3-stage, so 2 interior buffers → demand 4 >
//           N_WORK_SLABS: loads must reject at the entry budget floor  [Gate D]
//   Reserved (BlockClass 4) — GatherByKeyWindow + LocalScatter (MIXED gather/scatter)
//           remains a declaration-tag-only capability; registration accepts it, RUNTIME must hit
//           the explicit D_SOP_UNSUPPORTED path (never silent success)  [Gate D --unsupported]
//           (Single+LocalScatter is now live — 5a substrate pull-forward 2026-07-07)
//   FullBarrier (BlockClass 5) — 2-stage StageTag behind a FullBarrier edge:
//           exercises the M4 whole-stage predicate through the real WaitList  [Gate C]
//   FFN (BlockClass 6) — GateUpSwiGLU→Down with non-square per-stage descriptor
//           extents: the Step-4 daemon-level WorkerOP client (per-stage grids,
//           cross-extent RowStripe promotion, issuer weight stamping)  [Gate F]
//   Residual (BlockClass 7) — StageTag→ResidualAdd: the stage-1 body declares
//           n_inputs=2 and reads the SOP SOURCE through ctx.in(1) (issue #68
//           residual carrier: fork-join inside one SOP, no passenger column,
//           no combine window)  [Gate R]
//   GateExpand (BlockClass 8) — one-stage GateUpSwiGLU 80→140, proving the
//           terminal DataBlock is stamped from the final stage rather than the source
//   Legacy — deliberately NOT registered: a vocabulary-valid program step whose
//           SOP is absent → runtime "SOP not available" error  [Gate D]
//
// Value oracle (Gate C): TestA adds the expert matrix (+1.0 with expert 1);
// StageTag stage 0 adds 10, stage 1 adds 100.
// Program TestA→TestB→FullBarrier(5)→TestA(TERM): out = in + 1 + 110 + 110 + 1 = in + 222.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

__device__ bool StageTagBody(tapid::TileCtx& ctx)
{
    const float tag = (ctx.stage_idx == 0u) ? 10.0f : 100.0f;
    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    const uint32_t total  = n_rows * n_cols;
    for (uint32_t k = ctx.tl.linear_id; k < total; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] + tag;
    }
    return true;
}

// Issue #68 residual carrier: a stage>0 body that declares n_inputs=2 receives
// the SOP SOURCE block as ctx.in(1) (the source is held B_INUSE for the SOP's
// whole duration; the issuer stamps it for opted-in bodies). out = f(scratch) +
// source is the transformer fork-join h = x + Mixer(RMSNorm(x)) in miniature.
__device__ bool ResidualAddBody(tapid::TileCtx& ctx)
{
    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    const uint32_t total  = n_rows * n_cols;
    for (uint32_t k = ctx.tl.linear_id; k < total; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        ctx.out()[r * ctx.out_stride + c] =
            ctx.in(0)[r * ctx.in_stride + c] +      // prev-stage scratch
            ctx.in(1)[r * ctx.in_stride + c];       // SOP source (the residual x)
    }
    return true;
}

namespace {

constexpr uint16_t TEST_WIDE_TILE_STRATEGY = 201u;

__host__ __device__ bool TestWidePlan(const tapid::TileStrategyInput& input,
                             tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols, 64u, 256u);
    return out.job_count != 0u;
}

__host__ __device__ bool TestWideDecode(const tapid::TileStrategyInput& input,
                               const tapid::StageTilePlan& plan,
                               uint32_t tile_idx, tapid::DecodedTile& out)
{
    return tapid::DecodeRect2D(input.rows, input.cols, 64u, 256u,
                               plan, tile_idx, &out) &&
           tapid::ResolveRectDependencies(
               input.previous_plan, input.previous_stage, &out);
}

constexpr tapid::KernelDescriptor STAGE_TAG_DESC{
    /*n_inputs=*/1u, /*n_weights=*/0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};

constexpr tapid::KernelDescriptor RESIDUAL_ADD_DESC{
    /*n_inputs=*/2u, /*n_weights=*/0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity};

constexpr tapid::KernelDescriptor MATRIX_SUM_DESC{
    /*n_inputs=*/1u, /*n_weights=*/1u, StageDependency::TileLocal,
    tapid::KernelDimRule::Identity, tapid::WeightLayoutRule::ExpertMatrix};

SOP MakeSopA()
{
    SOP s{};
    s.n_stages   = 1u;
    s.n_pingpong = 0u;
    s.n_pinned   = 0u;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::RoutedExpert;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.stage[0].func      = FuncType::MatrixSum;
    s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep       = StageDependency::TileLocal;
    return s;
}

SOP MakeSopB()
{
    SOP s{};
    s.n_stages   = 2u;
    s.n_pingpong = 1u;    // stage-0 output lands in claimed scratch, stage 1 reads it
    s.n_pinned   = 0u;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.stage[0].func      = FuncType::StageTag;
    s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep       = StageDependency::RowStripe;   // gates stage-1 tiles per row-stripe (M1/M4)
    s.stage[1].func      = FuncType::StageTag;
    s.stage[1].directive = DirectiveType::Standard2D;
    s.stage[1].dep       = StageDependency::TileLocal;
    return s;
}

// Demand is DERIVED from the stage chain now, so over-demanding means being a
// longer chain, not declaring a bigger number: three stages need two interior
// buffers, so 1 source + 1 sink + 2 scratch = 4 > N_WORK_SLABS(3) and the load
// must reject. Declaring n_pingpong = 2 on a 2-stage SOP no longer says
// anything -- it is now a registration error, because it contradicts the chain.
SOP MakeFatDemandSop()
{
    SOP s = MakeSopB();
    s.n_stages   = 3u;
    s.n_pingpong = 2u;
    s.stage[1].dep       = StageDependency::RowStripe;
    s.stage[2].func      = FuncType::StageTag;
    s.stage[2].directive = DirectiveType::Standard2D;
    s.stage[2].dep       = StageDependency::TileLocal;
    return s;
}

SOP MakeReservedFetchSop()
{
    SOP s = MakeSopA();
    s.fetch = FetchRule::GatherByKeyWindow;
    s.fanout = FanoutRule::LocalScatter;      // MIXED gather/scatter — still unsupported
                                              // (Single+LocalScatter is live; this mix is not)
                                              // JobIssuer must refuse to RUN it
    return s;
}

SOP MakeFullBarrierSop()
{
    SOP s = MakeSopB();
    s.stage[0].dep = StageDependency::FullBarrier;   // stage-1 tiles gate on the WHOLE
                                                     // stage 0 (M4 softmax/norm shape)
    return s;
}

// FFN (BlockClass 6) — Step-4 first-client SOP: GateUpSwiGLU(X→H) → Down(H→Y)
// behind a RowStripe edge, with NON-SQUARE per-stage descriptor extents
// (M=130, d_model=80, d_ffn=140). Stage grids differ (2x2 vs 2x1 tiles), so the
// gate falsifies per-stage extent plumbing, cross-extent RowStripe promotion,
// and JobIssuer Wg/Wu/Wd offset stamping — none observable with equal extents.
SOP MakeFfnSop()
{
    SOP s{};
    s.n_stages   = 2u;
    s.n_pingpong = 1u;    // H lands in claimed scratch, Down reads it
    s.n_pinned   = 0u;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::RoutedExpert;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.stage[0].func      = FuncType::GateUpSwiGLU;
    s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep       = StageDependency::RowStripe;
    s.stage[0].params.gemm.tile_m = 130u;
    s.stage[0].params.gemm.tile_k = 80u;
    s.stage[0].params.gemm.tile_n = 140u;
    s.stage[1].func      = FuncType::Down;
    s.stage[1].directive = DirectiveType::Standard2D;
    s.stage[1].dep       = StageDependency::TileLocal;
    s.stage[1].params.gemm.tile_m = 130u;
    s.stage[1].params.gemm.tile_k = 140u;
    s.stage[1].params.gemm.tile_n = 80u;
    return s;
}

SOP MakeGateExpandSop()
{
    SOP s{};
    s.n_stages   = 1u;
    s.n_pingpong = 0u;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::RoutedExpert;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.stage[0].func      = FuncType::GateUpSwiGLU;
    s.stage[0].directive = (DirectiveType)TEST_WIDE_TILE_STRATEGY;
    s.stage[0].dep       = StageDependency::TileLocal;
    s.stage[0].params.gemm.tile_m = 130u;
    s.stage[0].params.gemm.tile_k = 80u;
    s.stage[0].params.gemm.tile_n = 140u;
    return s;
}

// Residual (BlockClass 7) — issue #68 acceptance: 2-stage fork-join whose
// stage-1 body opts into the source via n_inputs=2. Stage 0 is the proven
// StageTag (+10 into scratch); stage 1 adds the SOP source back:
// out = (in + 10) + in = 2*in + 10.
SOP MakeResidualSop()
{
    SOP s = MakeSopB();
    s.stage[1].func = (FuncType)24;   // ResidualAdd (Tier-2 drop-in, free id < MAX_WORKER_OP)
    return s;
}

const SOP SOP_A        = MakeSopA();
const SOP SOP_B        = MakeSopB();
const SOP SOP_FAT      = MakeFatDemandSop();
const SOP SOP_RESERVED = MakeReservedFetchSop();
const SOP SOP_FULLBAR  = MakeFullBarrierSop();
const SOP SOP_FFN      = MakeFfnSop();
const SOP SOP_RESIDUAL = MakeResidualSop();
const SOP SOP_GATE_EXPAND = MakeGateExpandSop();

}  // namespace

REGISTER_SOP(sop_a, BlockClass::TestA, SOP_A);
REGISTER_SOP(sop_b, BlockClass::TestB, SOP_B);
REGISTER_SOP(sop_fat, (BlockClass)3, SOP_FAT);
REGISTER_SOP(sop_reserved, (BlockClass)4, SOP_RESERVED);
REGISTER_SOP(sop_fullbar, (BlockClass)5, SOP_FULLBAR);
REGISTER_SOP(sop_ffn, (BlockClass)6, SOP_FFN);
REGISTER_SOP(sop_residual, (BlockClass)7, SOP_RESIDUAL);
REGISTER_SOP(sop_gate_expand, (BlockClass)8, SOP_GATE_EXPAND);

REGISTER_TILE_STRATEGY(test_wide_64x256, TEST_WIDE_TILE_STRATEGY,
                       TestWidePlan, TestWideDecode);

REGISTER_WORKER_OP(stage_tag, FuncType::StageTag, StageTagBody, STAGE_TAG_DESC);
REGISTER_WORKER_OP(residual_add, (FuncType)24, ResidualAddBody, RESIDUAL_ADD_DESC);
REGISTER_WORKER_OP(matrix_sum_dependency, FuncType::MatrixSum, nullptr, MATRIX_SUM_DESC);
