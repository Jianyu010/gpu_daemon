// sops_builtin.cu — in-tree SOP + WorkerOP-descriptor registrations (Step 3 dogfood).
//
// This TU is a DEVELOPER TU: it includes only the public tapid/*.cuh SDK headers
// and registers through the public macros — exactly the drop-in path an external
// op author uses (Step 6 test gate "dogfood regression"). Private registry tables
// are never touched here.
//
// Legacy / TestA / TestB register the same recipe the Step-2 bring-up stub
// synthesized inline (one MatrixSum stage, Single fetch, SingleSink fanout, no
// scratch): the Step-2 pipeline oracle (out = in + n_steps * expert) is preserved
// byte-for-byte while the DISPATCH PATH moves from the inlined stub to
// SopFor(node_kind). Real model node-kinds are 5b client registrations.

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

namespace {

SOP MakeSingleStageMatSum()
{
    SOP s{};
    s.n_stages   = 1u;
    s.n_pingpong = 0u;
    s.n_pinned   = 0u;                       // no held blocks (see n_pinned naming note)
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::RoutedExpert;  // MatrixSum adds the expert matrix
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;
    s.stage[0].func      = FuncType::MatrixSum;
    s.stage[0].directive = DirectiveType::Standard2D;
    s.stage[0].dep       = StageDependency::TileLocal;
    return s;
}

const SOP LEGACY_SOP = MakeSingleStageMatSum();
const SOP TESTA_SOP  = MakeSingleStageMatSum();
const SOP TESTB_SOP  = MakeSingleStageMatSum();

constexpr tapid::KernelDescriptor EXPERT_ELEMENTWISE_DESC{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::ExpertMatrix, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};
constexpr tapid::KernelDescriptor EXPERT_GEMM_DESC{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::ExpertMatrix, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};
constexpr tapid::KernelDescriptor ACTIVE_UNARY_DESC{
    1u, 0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u};
constexpr tapid::KernelDescriptor ROW_REDUCE_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::RowReduce, 0u};

}  // namespace

REGISTER_SOP(legacy, BlockClass::Legacy, LEGACY_SOP);
REGISTER_SOP(test_a, BlockClass::TestA, TESTA_SOP);
REGISTER_SOP(test_b, BlockClass::TestB, TESTB_SOP);

REGISTER_WORKER_OP(matrix_sum, FuncType::MatrixSum, nullptr, EXPERT_ELEMENTWISE_DESC);
REGISTER_WORKER_OP(elem_mul,   FuncType::ElemMul,   nullptr, EXPERT_ELEMENTWISE_DESC);
REGISTER_WORKER_OP(gemm,       FuncType::Gemm,      nullptr, EXPERT_GEMM_DESC);
REGISTER_WORKER_OP(softmax,    FuncType::Softmax,   nullptr, ROW_REDUCE_DESC);
REGISTER_WORKER_OP(relu,       FuncType::ReLU,      nullptr, ACTIVE_UNARY_DESC);
REGISTER_WORKER_OP(gelu,       FuncType::GELU,      nullptr, ACTIVE_UNARY_DESC);
REGISTER_WORKER_OP(silu,       FuncType::SiLU,      nullptr, ACTIVE_UNARY_DESC);
