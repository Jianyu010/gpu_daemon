// builtin_sops.cu — in-tree SOP registrations (Step 3 dogfood).
//
// This TU is a DEVELOPER TU: it includes public tapid/*.cuh SDK headers plus
// common op ids and registers through the public macros — the path an external
// op author uses (Step 6 test gate "dogfood regression"). Private registry tables
// are never touched here.
//
// The WorkerOPs these SOPs name (MatrixSum, ...) are NOT registered here: each
// builtin op registers its body + descriptor in its own kernel TU
// (models/workerop/common/{matrix_sum,elem_mul,gemm,softmax,activations}.cu).
//
// Legacy / TestA / TestB register the same recipe the Step-2 bring-up stub
// synthesized inline (one MatrixSum stage, Single fetch, SingleSink fanout, no
// scratch): the Step-2 pipeline oracle (out = in + n_steps * expert) is preserved
// byte-for-byte while the DISPATCH PATH moves from the inlined stub to
// SopFor(node_kind). Real model node-kinds are 5b client registrations.

#include "models/workerop/common/op_ids.cuh"
#include "tapid/sop.cuh"

namespace {

// These ids are private to this registrar. BlockClass is intentionally opaque
// in core; clients and test fixtures own their node-kind vocabularies.
namespace builtin_node {
inline constexpr BlockClass Legacy{0};
inline constexpr BlockClass TestA{1};
inline constexpr BlockClass TestB{2};
}  // namespace builtin_node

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
    s.stage[0].func      = common_op::MatrixSum;
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep       = StageDependency::TileLocal;
    return s;
}

const SOP LEGACY_SOP = MakeSingleStageMatSum();
const SOP TESTA_SOP  = MakeSingleStageMatSum();
const SOP TESTB_SOP  = MakeSingleStageMatSum();

}  // namespace

REGISTER_SOP(legacy, builtin_node::Legacy, LEGACY_SOP);
REGISTER_SOP(test_a, builtin_node::TestA, TESTA_SOP);
REGISTER_SOP(test_b, builtin_node::TestB, TESTB_SOP);
