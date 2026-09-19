// sops_builtin.cu — in-tree SOP registrations (Step 3 dogfood).
//
// This TU is a DEVELOPER TU: it includes public tapid/*.cuh SDK headers plus
// common op ids and registers through the public macros — the path an external
// op author uses (Step 6 test gate "dogfood regression"). Private registry tables
// are never touched here.
//
// The WorkerOPs these SOPs name (MatrixSum, ...) are NOT registered here: each
// builtin op registers its body + descriptor in its own kernel TU
// (src/kernels/{matrix_sum,elem_mul,gemm,softmax,activations}.cu).
//
// Legacy / TestA / TestB register the same recipe the Step-2 bring-up stub
// synthesized inline (one MatrixSum stage, Single fetch, SingleSink fanout, no
// scratch): the Step-2 pipeline oracle (out = in + n_steps * expert) is preserved
// byte-for-byte while the DISPATCH PATH moves from the inlined stub to
// SopFor(node_kind). Real model node-kinds are 5b client registrations.

#include "kernels/op_ids.cuh"
#include "kernels/node_ids.cuh"
#include "tapid/sop.cuh"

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
    s.stage[0].func      = common_op::MatrixSum;
    s.stage[0].shape = StageShape::Uniform;
    s.stage[0].dep       = StageDependency::TileLocal;
    return s;
}

const SOP LEGACY_SOP = MakeSingleStageMatSum();
const SOP TESTA_SOP  = MakeSingleStageMatSum();
const SOP TESTB_SOP  = MakeSingleStageMatSum();

}  // namespace

REGISTER_SOP(legacy, common_node::Legacy, LEGACY_SOP);
REGISTER_SOP(test_a, common_node::TestA, TESTA_SOP);
REGISTER_SOP(test_b, common_node::TestB, TESTB_SOP);
