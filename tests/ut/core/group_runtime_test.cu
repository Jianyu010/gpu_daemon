#include "models/workerop/common/op_ids.cuh"
#include <cassert>
#include <cstdio>

#include "core/host_side/graph_builder.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/mlp_sop.cuh"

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
    sop.stage[1].func = common_op::GateUpSwiGLU;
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

// A one-list barrier group in the MIDDLE of a node (full attention's
// QkvProj / QkNormRope): its list covers every row, so each row-striped
// successor list depends on it, not only the rows of whichever job finished
// last.
SOP MakeMidBarrierSop()
{
    SOP sop = MakeSop();
    sop.stage[1].dep = StageDependency::FullBarrier;
    sop.stage[2].dep = StageDependency::RowStripe;
    return sop;
}

void DrainNode(tapid::graph::DynamicGraphInstance& instance)
{
    uint32_t rotation = 0u;
    uint32_t idle_polls = 0u;
    uint32_t sop_complete = 0u;
    tapid::graph::DynamicJob job{};
    while (idle_polls < 256u) {
        if (!tapid::graph::AcquireDynamicJob(instance, rotation++, &job)) {
            ++idle_polls;
            continue;
        }
        idle_polls = 0u;
        if (tapid::graph::RetireDynamicJob(instance, job)) ++sop_complete;
    }
    assert(instance.jobs_finished_total.load(cuda::memory_order_acquire) ==
           instance.jobs_expected_total.load(cuda::memory_order_acquire));
    assert(sop_complete == 1u);
}

void TestMidBarrierUnlocksEveryRow(uint32_t rows)
{
    const Step step{qwen27b_sopdev::kMlpNodeKind, 0u, 0u, 0u, 0u,
                    {0u, 0u}};
    GroupNodeStorage program{};
    assert(tapid::graph::BuildNodeGroups(
               step, MakeMidBarrierSop(), rows, qwen27b::kHidden, &program,
               4u) == tapid::graph::GraphBuildStatus::Ok);
    tapid::graph::DynamicGraphInstance instance{};
    assert(tapid::graph::InitializeDynamicGraph(
               program, rows, qwen27b::kHidden, &instance) ==
           tapid::graph::DynamicInitStatus::Ok);
    const tapid::graph::DynamicGroupState& barrier = instance.groups[1];
    const tapid::graph::DynamicGroupState& striped = instance.groups[2];
    assert(barrier.list_count == 1u);
    assert(striped.list_count == striped.shape.row_tiles);
    for (uint32_t list = 0u; list < striped.list_count; ++list) {
        assert(instance.lists[striped.list_base + list].deps.load(
                   cuda::memory_order_relaxed) == 1u);
    }
    DrainNode(instance);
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

    const tapid::graph::DynamicGroupState& norm = instance.groups[0];
    const tapid::graph::DynamicGroupState& gate = instance.groups[1];
    const tapid::graph::DynamicGroupState& down = instance.groups[2];
    assert(norm.list_count == norm.shape.row_tiles);
    assert(gate.list_count == gate.shape.row_tiles);
    assert(down.list_count == 1u);
    assert(instance.n_lists ==
           norm.list_count + gate.list_count + down.list_count);

    assert(norm.shape.jobs_per_row_tile == 1u);
    assert(gate.shape.jobs_per_row_tile == 136u);
    assert(down.shape.lists_used == 1u);
    assert(instance.lists[norm.list_base].jobs_expected == 1u);
    assert(instance.lists[gate.list_base].deps.load(
               cuda::memory_order_relaxed) ==
           tapid::CeilDivU32(gate.shape.tile_rows, norm.shape.tile_rows));
    assert(instance.lists[down.list_base].deps.load(
               cuda::memory_order_relaxed) == gate.list_count);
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
    assert(instance.jobs_finished_total.load(cuda::memory_order_acquire) ==
           instance.jobs_expected_total.load(cuda::memory_order_acquire));

    tapid::StageJobRect last{};
    assert(tapid::DecodeStageJob(
               gate.shape, gate.shape.row_tiles - 1u,
               gate.shape.jobs_per_row_tile - 1u, &last));
    assert(last.row_beg == (gate.shape.row_tiles - 1u) * gate.shape.tile_rows &&
           last.row_end == gate.shape.rows);
    assert(last.col_beg ==
               (gate.shape.jobs_per_row_tile - 1u) * gate.shape.tile_cols &&
           last.col_end == gate.shape.cols);

    TestMidBarrierUnlocksEveryRow(4u);
    TestMidBarrierUnlocksEveryRow(1024u);
    // run_gates.sh parses the "N passed, M failed" line; any failure aborted above.
    std::puts("dynamic group runtime: 3 passed, 0 failed");
    return 0;
}
