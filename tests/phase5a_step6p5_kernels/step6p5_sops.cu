// step6p5_sops.cu — Phase 5a · Step 6.5 SDK-only SOP TU
// (DESIGN_step6p5 §2.1 / IMPLEMENT_step6p5 §2 D3).
//
// A developer TU includes ONLY tapid/sop.cuh (plus the sibling public helper
// step6p5_vocabulary.cuh). It registers the Job-Handling descriptors (SOPs) the
// Step-6.5 pipeline runs. Each SOP is pure data (D3.1): fetch/fanout/weight/
// handler/out_pc/combine_rule enums + per-stage StageDirective. Registering an
// SOP never edits JobIssuer — the generic driver reads the descriptor and its
// enums select prebuilt strategy hooks (closed 5a library).
//
// The descriptor shapes mirror the proven Step-4.5 wheel_e2e_sops.cu vocabulary
// (Single / RowThenBarrier / BulkRouteMask / Recombine) so the substrate's
// budget + issue paths are exercised through known-good SOP configurations.

#include "tapid/sop.cuh"

#include "step6p5_vocabulary.cuh"

namespace {

using step6p5_ids::Affine;
using step6p5_ids::MultiAffine;
using step6p5_ids::Route;
using step6p5_ids::DevWeighted;
using step6p5_ids::Combine;
using step6p5_ids::Terminal;
using step6p5_ids::FnAffineExact;
using step6p5_ids::FnRouteBySeq;
using step6p5_ids::FnDeviceTag;
using step6p5_ids::FnCombineBySeq;
using step6p5_ids::FnTerminalPass;
using step6p5_params::affine_params;
using step6p5_params::route_params_local;
using step6p5_params::devtag_params;
using step6p5_params::combine_params;
using step6p5_params::terminal_params;

// Single: one stage, SingleSink, no combine. The minimal SOP shape.
SOP Single(FuncType f, StageDependency dep = StageDependency::TileLocal,
           KernelParams params = {}) {
    SOP s{};
    s.n_stages   = 1;
    s.n_pingpong = 0;
    s.n_pinned   = 0;
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.has_combine = 0;
    s.stage[0].func      = f;
    s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep       = dep;
    s.stage[0].params    = params;
    return s;
}

// Multi-stage stress SOP: RowStripe stage then FullBarrier stage (SBW WaitList
// mix). Mirrors wheel_e2e RowThenBarrier: stage[0]=stage[1]=AffineExact, the
// stage_idx field distinguishes the two transforms (+1 then +2).
SOP MultiStageAffine() {
    SOP s = Single(FnAffineExact, StageDependency::RowStripe, affine_params());
    s.n_stages = 2;
    s.n_pingpong = 1;
    s.stage[1] = s.stage[0];
    s.stage[1].dep = StageDependency::FullBarrier;
    return s;
}

// BulkByDevice route (local flavor): destinations = device bitmask 1u<<0 in
// split_k. expected_static = 1 (one destination => one remote sink per row, the
// receiver ring capacity, NOT local work demand — same semantics as wheel_e2e
// BulkRouteMask).
SOP RouteLocal() {
    SOP s = Single(FnRouteBySeq, StageDependency::RowStripe, route_params_local());
    s.fanout = FanoutRule::BulkByDevice;
    s.combine_rule.expected_static = 1;
    return s;
}

// Per-sequence sum combine: GatherByKeyWindow source set + SeqKey + Sum +
// EmitForwardBlock. expected_static = 1 for the local flavor (one contributor).
// Mirrors wheel_e2e Recombine.
SOP CombineSeq() {
    SOP s = Single(FnCombineBySeq, StageDependency::RowStripe, combine_params());
    s.fetch = FetchRule::GatherByKeyWindow;
    s.has_combine = 1;
    s.combine_rule.key_rule        = CombineKeyRule::SeqKey;
    s.combine_rule.op              = CombineOp::Sum;
    s.combine_rule.emit            = EmitRule::EmitForwardBlock;
    s.combine_rule.expected_static = 1;
    return s;
}

const SOP SOP_STRAIGHT_AFFINE = Single(FnAffineExact, StageDependency::TileLocal,
                                       affine_params());
const SOP SOP_MULTI_AFFINE    = MultiStageAffine();
const SOP SOP_ROUTE           = RouteLocal();
const SOP SOP_DEV_WEIGHTED    = Single(FnDeviceTag, StageDependency::RowStripe,
                                       devtag_params());
const SOP SOP_COMBINE         = CombineSeq();
const SOP SOP_TERMINAL        = Single(FnTerminalPass, StageDependency::TileLocal,
                                       terminal_params());

}  // namespace

REGISTER_SOP(step6p5_straight_affine, Affine,      SOP_STRAIGHT_AFFINE);
REGISTER_SOP(step6p5_multi_affine,    MultiAffine, SOP_MULTI_AFFINE);
REGISTER_SOP(step6p5_route,           Route,       SOP_ROUTE);
REGISTER_SOP(step6p5_dev_weighted,    DevWeighted, SOP_DEV_WEIGHTED);
REGISTER_SOP(step6p5_combine,         Combine,     SOP_COMBINE);
REGISTER_SOP(step6p5_terminal,        Terminal,    SOP_TERMINAL);
