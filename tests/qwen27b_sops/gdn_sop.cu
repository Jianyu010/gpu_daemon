// tests/qwen27b_sops/gdn_sop.cu
//
// GDN LinearMixer SOP — 7 stages from RMSNorm through out_proj+residual.
// Intern A owns stages 1..6 (GdnInputProj through OutProjAccum); Intern B owns
// stage 0 (RMSNorm). This file registers only the stages we own, using the
// contract op ids from models/qwen27b_contract.cuh.
//
// Run: ./scripts/sdev.sh gdn

#include "tapid/sop.cuh"
#include "models/qwen27b_contract.cuh"

#include "gdn_sop.cuh"

namespace {

using qwen27b::op::RmsNorm;
using qwen27b::op::GdnInputProj;
using qwen27b::op::GdnConvSiLU;
using qwen27b::op::GdnScanPrep;
using qwen27b::op::GdnScan;
using qwen27b::op::GdnGateNorm;
using qwen27b::op::OutProjAccum;

inline KernelParams gemm_p(uint32_t k, uint32_t n) {
    KernelParams p{};
    p.gemm.tile_m = 0u;
    p.gemm.tile_n = n;
    p.gemm.tile_k = k;
    return p;
}
inline KernelParams ident_p(uint32_t cols) {
    KernelParams p{};
    p.gemm.tile_k = cols;
    return p;
}

// GDN stages need FULL-ROW tiles. Standard2D cuts columns at
// COL_DIM_PER_BLOCK=128, but several GDN bodies reduce over a whole row or a
// whole head: RmsNormBody REFUSES a partial-column job, ScanPrep L2-norms each
// complete q/k head, GateNorm RMS-reduces each whole head, and the recurrent
// scan is sequential over rows. One tile per (ROW_DIM_PER_BLOCK x full width)
// gives every body a complete row; the wider tiles cost nothing extra because
// the bodies are grid-strided or micro-tiled internally.
__device__ bool GdnFullRowPlan(const tapid::TileStrategyInput& input,
                               tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols,
                            (uint32_t)ROW_DIM_PER_BLOCK,
                            input.cols);
    return out.job_count != 0u;
}

__device__ bool GdnFullRowDecode(const tapid::TileStrategyInput& input,
                                 const tapid::StageTilePlan& plan,
                                 uint32_t tile_idx,
                                 tapid::DecodedTile& out)
{
    return tapid::DecodeRect2D(input.rows, input.cols,
                               plan.tile_rows, plan.tile_cols,
                               plan, tile_idx, &out) &&
           tapid::ResolveRectDependencies(input.previous_plan,
                                          input.previous_stage, &out);
}

// The StageDirective directive id for the full-row strategy above. It rides a
// DirectiveType value beyond the built-in Standard2D/SplitK so no core table
// needs editing; TileStrategyFor indexes the registered strategy by this id.
constexpr DirectiveType kGdnFullRow2D = (DirectiveType)2;

// Real Qwen3.6-27B widths
constexpr uint32_t HIDDEN   = qwen27b::kHidden;       // 5120
constexpr uint32_t QKV      = qwen27b::kLinQkvDim;     // 10240 (q+k+v)
constexpr uint32_t VDIM     = qwen27b::kLinVDim;       // 6144
constexpr uint32_t BA       = qwen27b::kLinValueHeads * 2u; // 96
constexpr uint32_t QKVZ     = QKV + VDIM;               // 16384
constexpr uint32_t S1_OUT   = QKVZ + BA;                // 16480
constexpr uint32_t S3_OUT   = QKV + VDIM + BA + 4u;     // 16484  (+4 tail: NK,DK,NV,DV)
constexpr uint32_t S4_OUT   = VDIM + VDIM;              // 12288

SOP MakeGdnSop()
{
    SOP s{};
    s.n_stages   = 7u;
    s.n_pingpong = 1u;
    s.n_pinned   = 0u;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;

    // Stage 0: RMSNorm  (Intern B)
    s.stage[0].func      = RmsNorm;
    s.stage[0].directive = kGdnFullRow2D;
    s.stage[0].dep       = StageDependency::RowStripe;
    s.stage[0].params    = ident_p(HIDDEN);

    // Stage 1: GdnInputProj  [5120] → [16480]
    s.stage[1].func      = GdnInputProj;
    s.stage[1].directive = kGdnFullRow2D;
    s.stage[1].dep       = StageDependency::RowStripe;
    s.stage[1].params    = gemm_p(HIDDEN, S1_OUT);

    // Stage 2: GdnConvSiLU  [16480] → [16480]  (conv first QKV, pass rest)
    s.stage[2].func      = GdnConvSiLU;
    s.stage[2].directive = kGdnFullRow2D;
    s.stage[2].dep       = StageDependency::FullBarrier;
    s.stage[2].params    = ident_p(S1_OUT);

    // Stage 3: GdnScanPrep  [16480] → [16484]  (L2 norm + g/beta + tail)
    s.stage[3].func      = GdnScanPrep;
    s.stage[3].directive = kGdnFullRow2D;
    s.stage[3].dep       = StageDependency::FullBarrier;
    s.stage[3].params    = gemm_p(S1_OUT, S3_OUT);

    // Stage 4: GdnScan  [16484] → [12288]  (recurrence + pass z)
    s.stage[4].func      = GdnScan;
    s.stage[4].directive = kGdnFullRow2D;
    s.stage[4].dep       = StageDependency::FullBarrier;
    s.stage[4].params    = gemm_p(S3_OUT, S4_OUT);

    // Stage 5: GdnGateNorm  [12288] → [6144]
    s.stage[5].func      = GdnGateNorm;
    s.stage[5].directive = kGdnFullRow2D;
    s.stage[5].dep       = StageDependency::RowStripe;
    s.stage[5].params    = gemm_p(S4_OUT, VDIM);

    // Stage 6: OutProjAccum  [6144] → [5120]  (out_proj + residual)
    s.stage[6].func      = OutProjAccum;
    s.stage[6].directive = kGdnFullRow2D;
    s.stage[6].dep       = StageDependency::RowStripe;
    s.stage[6].params    = gemm_p(VDIM, HIDDEN);

    return s;
}

const SOP GDN_SOP = MakeGdnSop();

}  // namespace

REGISTER_TILE_STRATEGY(qwen27b_gdn_fullrow, kGdnFullRow2D,
                       GdnFullRowPlan, GdnFullRowDecode);

REGISTER_SOP(qwen27b_gdn, qwen27b::node::LinearMixer, GDN_SOP);
