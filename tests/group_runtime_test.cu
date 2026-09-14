#include <cassert>
#include <cstdio>

#include "graph_builder.cuh"
#include "models/qwen27b_contract.cuh"
#include "qwen27b_sops/mlp_sop.cuh"

namespace {

using tapid::graph::GroupNodeStorage;

SOP MakeSop()
{
    SOP sop{};
    sop.n_stages = 3u;
    sop.stage[0].func = qwen27b::op::RmsNorm;
    SetStageDirectiveShape(sop.stage[0], StageShape::RowReduce);
    sop.stage[0].dep = StageDependency::RowStripe;
    sop.stage[0].params.gemm.tile_n = qwen27b::kHidden;
    sop.stage[0].params.gemm.tile_k = qwen27b::kHidden;
    sop.stage[1].func = FuncType::GateUpSwiGLU;
    SetStageDirectiveShape(sop.stage[1], StageShape::Uniform);
    sop.stage[1].dep = StageDependency::RowStripe;
    sop.stage[1].params.gemm.tile_n = qwen27b::kIntermediate;
    sop.stage[1].params.gemm.tile_k = qwen27b::kHidden;
    sop.stage[2].func = qwen27b::op::DownAccum;
    SetStageDirectiveShape(sop.stage[2], StageShape::Uniform);
    sop.stage[2].dep = StageDependency::FullBarrier;
    sop.stage[2].params.gemm.tile_n = qwen27b::kHidden;
    sop.stage[2].params.gemm.tile_k = qwen27b::kIntermediate;
    return sop;
}

}  // namespace

int main()
{
    const Step step{qwen27b_sopdev::kMlpNodeKind, 0u, 0u, 0u, 0u,
                    {0u, 0u}};
    GroupNodeStorage program{};
    assert(tapid::graph::BuildNodeGroups(
               step, MakeSop(), 10240u, qwen27b::kHidden, &program, 4u) ==
           tapid::graph::GraphBuildStatus::Ok);

    tapid::graph::DynamicGraphInstance instance{};
    assert(tapid::graph::InitializeDynamicGraph(
               program, 10240u, qwen27b::kHidden, &instance) ==
           tapid::graph::DynamicInitStatus::Ok);
    assert(instance.n_groups == 3u);
    assert(instance.n_lists == 161u);
    assert(instance.groups[0].shape.row_tiles == 80u);
    assert(instance.groups[0].shape.jobs_per_row_tile == 1u);
    assert(instance.groups[1].shape.row_tiles == 80u);
    assert(instance.groups[1].shape.jobs_per_row_tile == 68u);
    assert(instance.groups[2].shape.lists_used == 1u);
    assert(instance.lists[0].jobs_expected == 1u);
    assert(instance.lists[80u].deps.load(cuda::memory_order_relaxed) == 1u);
    assert(instance.lists[160u].deps.load(cuda::memory_order_relaxed) == 80u);
    assert((instance.frontier.ready[0].load(cuda::memory_order_relaxed) & 1u) != 0u);

    uint32_t rotation = 0u;
    uint32_t idle_polls = 0u;
    tapid::graph::DynamicJob job{};
    while (idle_polls < 256u) {
        if (!tapid::graph::AcquireDynamicJob(instance, rotation++, &job)) {
            ++idle_polls;
            continue;
        }
        idle_polls = 0u;
        assert(tapid::graph::RetireDynamicJob(instance, job) ||
               instance.jobs_finished_total.load(cuda::memory_order_relaxed) <
                   instance.jobs_expected_total.load(cuda::memory_order_relaxed));
    }
    std::printf("dynamic jobs finished=%u expected=%u idle=%u\n",
                instance.jobs_finished_total.load(cuda::memory_order_acquire),
                instance.jobs_expected_total.load(cuda::memory_order_acquire),
                idle_polls);
    assert(instance.jobs_finished_total.load(cuda::memory_order_acquire) ==
           instance.jobs_expected_total.load(cuda::memory_order_acquire));

    tapid::StageJobRect last{};
    assert(tapid::DecodeStageJob(
               instance.groups[1].shape, 79u, 67u, &last));
    assert(last.row_beg == 10112u && last.row_end == 10240u);
    assert(last.col_beg == 17152u && last.col_end == 17408u);
    std::puts("dynamic group runtime: PASS");
    return 0;
}
