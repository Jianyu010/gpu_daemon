#include "models/workerop/common/op_ids.cuh"
#include "tests/st/core/sop_test_ids.cuh"
#include <cstddef>
#include <cstdint>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "core/device_side/daemon/graph_orchestration.cuh"
#include "core/host_side/graph_builder.cuh"
#include "core/shared/capacity.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/mlp_sop.cuh"
#include "models/sop/qwen3_6_27b_dense/qwen_tiling.cuh"
#include "core/shared/sop_registry.cuh"

namespace {

static_assert(tapid::capacity::kThreadsPerWorker == 256u);
static_assert(tapid::capacity::kMaxTokens == 10240u);
static_assert(tapid::capacity::kListGroupCap == tapid::capacity::kWorkersPerDevice);
static_assert(tapid::capacity::kMaxStagesPerNode == 7u);
static_assert(tapid::capacity::kMaxJobsPerStage >= 10880u);
static_assert(tapid::capacity::kMaxJobsPerStage <= UINT16_MAX);
static_assert(tapid::capacity::kMaxDataBlockBytes == (1ull << 30));
static_assert(sizeof(float) * (uint64_t)tapid::capacity::kMaxTokens *
                  TOKEN_COL_CAP <= tapid::capacity::kMaxDataBlockBytes);

using tapid::graph::GraphProgram;
using tapid::graph::GraphBuildStatus;
using tapid::graph::GraphProgramHost;
using tapid::graph::LogicalBufferRange;
using tapid::graph::SlabColorStatus;
using tapid::graph::AssignStaticSlabs;
using tapid::graph::ColorSlabIntervals;
using tapid::graph::BuildNodeGroups;
using tapid::graph::GroupNodeStorage;
using tapid::graph::ListGroupTemplate;

constexpr uint32_t kRows = 1024u;

__host__ __device__ bool TestDefaultTiling(
    const tapid::TileQuery& query, tapid::TileChoice* out)
{
    return tapid::DefaultStageTiling(query, out);
}

__host__ __device__ bool BadRowReduceTiling(
    const tapid::TileQuery&, tapid::TileChoice* out)
{
    *out = tapid::TileChoice{128u, 128u};
    return true;
}

__host__ __device__ bool BadSequenceTiling(
    const tapid::TileQuery&, tapid::TileChoice* out)
{
    *out = tapid::TileChoice{128u, 128u};
    return true;
}

__host__ __device__ bool TooManyListsTiling(
    const tapid::TileQuery& query, tapid::TileChoice* out)
{
    *out = tapid::TileChoice{1u, query.cols};
    return true;
}

__host__ __device__ bool TooLargeWorkerTiling(
    const tapid::TileQuery&, tapid::TileChoice* out)
{
    *out = tapid::TileChoice{16u, 16u};
    return true;
}

__device__ bool TestBoundedBody(tapid::TileCtx&) { return true; }

constexpr tapid::KernelDescriptor TEST_SEQUENCE_DESC{
    1u, 0u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Sequence, 0u, 0u, 128u, 0u};
constexpr tapid::KernelDescriptor TEST_BOUNDED_DESC{
    1u, 0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 8u, 8u, 64u};
constexpr tapid::KernelDescriptor TEST_SEGMENT_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 256u, 16384u};

// Mirror of Qwen3.5 moe_expert: both stages request a segment-rows tile whose
// ordinary row-tile count (10240/32 = 320) exceeds kListGroupCap (120). The
// load-time template has no route sidecar, so it must validate the worst-case
// segmented job count rather than reject the tile as a too-wide rectangle.
__host__ __device__ bool SegmentExpertTiling(
    const tapid::TileQuery& q, tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u) return false;
    *out = tapid::TileChoice{32u, 256u, true};
    return true;
}

REGISTER_WORKER_OP(graph_test_sequence_worker, (FuncType)124,
                   TestBoundedBody, TEST_SEQUENCE_DESC);
REGISTER_WORKER_OP(graph_test_bounded_worker, (FuncType)125,
                   TestBoundedBody, TEST_BOUNDED_DESC);
REGISTER_WORKER_OP(graph_test_segment_worker, (FuncType)126,
                   TestBoundedBody, TEST_SEGMENT_DESC);
REGISTER_SOP_TILING(graph_segment_expert, (BlockClass)58,
                    SegmentExpertTiling, SegmentExpertTiling);

REGISTER_SOP_TILING(graph_wrong_count, (BlockClass)52,
                    TestDefaultTiling);
REGISTER_SOP_TILING(graph_bad_row_reduce, (BlockClass)53,
                    BadRowReduceTiling);
REGISTER_SOP_TILING(graph_bad_sequence, (BlockClass)54,
                    BadSequenceTiling);
REGISTER_SOP_TILING(graph_too_many_lists, (BlockClass)55,
                    TooManyListsTiling, TestDefaultTiling, TestDefaultTiling);
REGISTER_SOP_TILING(graph_worker_bound, (BlockClass)56,
                    TooLargeWorkerTiling);
REGISTER_SOP_TILING(graph_duplicate_a, (BlockClass)57,
                    TestDefaultTiling, TestDefaultTiling, TestDefaultTiling);
REGISTER_SOP_TILING(graph_duplicate_b, (BlockClass)57,
                    TestDefaultTiling, TestDefaultTiling, TestDefaultTiling);

static_assert(tapid::capacity::kListGroupCap == tapid::capacity::kWorkersPerDevice);
static_assert(tapid::capacity::kMaxStagesPerNode == 7u);

SOP MakeGroupSop()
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
    sop.stage[2].dep = StageDependency::RowStripe;
    sop.stage[2].params.gemm.tile_n = qwen27b::kHidden;
    sop.stage[2].params.gemm.tile_k = qwen27b::kIntermediate;
    return sop;
}

SOP MakeSegmentExpertSop()
{
    SOP sop{};
    sop.n_stages = 2u;
    sop.stage[0].func = (FuncType)126;
    SetStageDirectiveShape(sop.stage[0], StageShape::Uniform);
    sop.stage[0].dep = StageDependency::RowStripe;
    sop.stage[0].params.gemm.tile_n = 1024u;    // moe intermediate
    sop.stage[0].params.gemm.tile_k = 3072u;    // hidden
    sop.stage[1].func = (FuncType)126;
    SetStageDirectiveShape(sop.stage[1], StageShape::Uniform);
    sop.stage[1].dep = StageDependency::FullBarrier;
    sop.stage[1].params.gemm.tile_n = 3073u;    // hidden + route-weight tail
    sop.stage[1].params.gemm.tile_k = 1024u;
    return sop;
}

void TestSegmentExpertSopTemplatesAtCarrierEnvelope()
{
    const SOP sop = MakeSegmentExpertSop();
    const Step step{(BlockClass)58, 0u, 0u, 0u, 0u, {0u, 0u}};
    GroupNodeStorage graph{};
    // kMaxTokens == N_ROWS_BUFFER is the width the production graph is templated
    // at, not a live batch. A segment-rows stage whose ordinary row-tile count
    // (10240/32 = 320) exceeds kListGroupCap (120) must still template because
    // it buckets its segments into at most kListGroupCap lists at issue time.
    assert(BuildNodeGroups(step, sop, tapid::capacity::kMaxTokens,
                           3072u, &graph, 1u) == GraphBuildStatus::Ok);
    assert(graph.node.group_count == 2u);
}

void TestWideStageFitsJobEnvelope()
{
    // Qwen3.5-122B's GdnInputProj writes a 20612-column intermediate; at the
    // 10240-row carrier envelope its 128x128 cost-driven tile yields
    // 80 * 162 = 12960 jobs, which must fit within kMaxJobsPerStage (the 27B
    // 10880 cap rejected it — the second InvalidTileChoice the G2.1 program hit).
    const tapid::TileChoice choice{128u, 128u, false};
    const tapid::RuntimeStageShape shape = tapid::ResolveStageShape(
        StageShape::Uniform, StageDependency::FullBarrier,
        tapid::capacity::kMaxTokens, 20612u, choice);
    assert(shape.valid);
    assert(shape.row_tiles == 80u);
    assert(shape.jobs_per_row_tile == 162u);
    assert(shape.total_jobs == 80u * 162u);
    assert(shape.total_jobs <= tapid::capacity::kMaxJobsPerStage);
}

void TestGroupBuilderContracts()
{
    const Step step{qwen27b_sopdev::kMlpNodeKind, 7u, 0u,
                    0u, 0u, {0u, 0u}};
    const SOP sop = MakeGroupSop();
    GroupNodeStorage graph{};
    assert(BuildNodeGroups(step, sop, tapid::capacity::kMaxTokens,
                           qwen27b::kHidden, &graph, 4u) ==
           GraphBuildStatus::Ok);
    assert(graph.node.group_count == sop.n_stages);
    assert(graph.node.n_slabs == 4u);
    for (uint32_t stage = 0u; stage < sop.n_stages; ++stage) {
        const ListGroupTemplate& group = graph.groups[stage];
        assert(group.group_id == stage);
        assert(group.stage_idx == stage);
        assert(group.stage.func == sop.stage[stage].func);
        assert(StageDirectiveShape(group.stage) ==
               StageDirectiveShape(sop.stage[stage]));
        assert(group.input_slot == stage);
        assert(group.output_slot == stage + 1u);
    }
    assert(graph.groups[2].residual_slot == 0u);

    GroupNodeStorage zero{};
    assert(BuildNodeGroups(step, sop, 0u, qwen27b::kHidden, &zero, 4u) ==
           GraphBuildStatus::Ok);
    assert(zero.node.group_count == sop.n_stages);
}

void TestGroupBuilderRejectsInvalidContractsTransactionally()
{
    const Step step{sop_test_node::TestA, 0u, 0u, 0u, 0u, {0u, 0u}};
    GroupNodeStorage graph{};
    graph.node.group_count = 0xA5A5A5A5u;

    SOP mismatch = MakeGroupSop();
    SetStageDirectiveShape(mismatch.stage[0], StageShape::Uniform);
    assert(BuildNodeGroups(step, mismatch, 1u, qwen27b::kHidden,
                           &graph, 1u) == GraphBuildStatus::ShapeMismatch);
    assert(graph.node.group_count == 0xA5A5A5A5u);

    SOP cross = MakeGroupSop();
    cross.stage[0].dep = static_cast<StageDependency>(3u);
    assert(BuildNodeGroups(step, cross, 1u, qwen27b::kHidden,
                           &graph, 1u) == GraphBuildStatus::InvalidDependency);
    assert(graph.node.group_count == 0xA5A5A5A5u);

    assert(BuildNodeGroups(step, MakeGroupSop(),
                           tapid::capacity::kMaxTokens + 1u,
                           qwen27b::kHidden, &graph, 1u) ==
           GraphBuildStatus::CarrierCapacityExceeded);
    assert(graph.node.group_count == 0xA5A5A5A5u);

    SOP too_many = MakeGroupSop();
    too_many.n_stages = tapid::capacity::kMaxStagesPerNode + 1u;
    assert(BuildNodeGroups(step, too_many, 1u, qwen27b::kHidden,
                           &graph, 1u) == GraphBuildStatus::StageCapacityExceeded);

    tapid::KernelDescriptor oversized{};
    oversized.shape = StageShape::Uniform;
    oversized.smem_bytes = tapid::capacity::kWorkerSmemBytes + 1u;
    StageDirective stage{};
    SetStageDirectiveShape(stage, StageShape::Uniform);
    stage.dep = StageDependency::TileLocal;
    assert(tapid::graph::ValidateGroupStageContract(stage, oversized) ==
           GraphBuildStatus::SharedMemoryCapacityExceeded);
}

SOP MakeSingleStageSop(FuncType func, StageShape shape,
                       StageDependency dep, uint32_t width)
{
    SOP sop{};
    sop.n_stages = 1u;
    sop.stage[0].func = func;
    SetStageDirectiveShape(sop.stage[0], shape);
    sop.stage[0].dep = dep;
    sop.stage[0].params.gemm.tile_k = width;
    return sop;
}

void TestRegisteredTilingValidation()
{
    GroupNodeStorage graph{};
    const SOP mlp = MakeGroupSop();
    assert(BuildNodeGroups(
               Step{(BlockClass)52, 0u, 0u, 0u, 0u, {0u, 0u}}, mlp,
               1u, qwen27b::kHidden, &graph, 1u) ==
           GraphBuildStatus::TilingStrategyCountMismatch);
    assert(BuildNodeGroups(
               Step{(BlockClass)53, 0u, 0u, 0u, 0u, {0u, 0u}},
               MakeSingleStageSop(qwen27b::op::RmsNorm,
                                  StageShape::RowReduce,
                                  StageDependency::RowStripe,
                                  qwen27b::kHidden),
               1u, qwen27b::kHidden, &graph, 1u) ==
           GraphBuildStatus::InvalidTileChoice);
    assert(BuildNodeGroups(
               Step{(BlockClass)54, 0u, 0u, 0u, 0u, {0u, 0u}},
               MakeSingleStageSop((FuncType)124, StageShape::Sequence,
                                  StageDependency::FullBarrier, 128u),
               1u, 128u, &graph, 1u) ==
           GraphBuildStatus::InvalidTileChoice);
    // Called with one row on purpose: only the mandatory 0..kMaxTokens load
    // sweep can discover that this policy exceeds the 80-list envelope.
    assert(BuildNodeGroups(
               Step{(BlockClass)55, 0u, 0u, 0u, 0u, {0u, 0u}}, mlp,
               1u, qwen27b::kHidden, &graph, 1u) ==
           GraphBuildStatus::InvalidTileChoice);
    assert(BuildNodeGroups(
               Step{(BlockClass)56, 0u, 0u, 0u, 0u, {0u, 0u}},
               MakeSingleStageSop((FuncType)125, StageShape::Uniform,
                                  StageDependency::TileLocal, 128u),
               1u, 128u, &graph, 1u) ==
           GraphBuildStatus::WorkerTileCapacityExceeded);
    assert(BuildNodeGroups(
               Step{(BlockClass)57, 0u, 0u, 0u, 0u, {0u, 0u}}, mlp,
               1u, qwen27b::kHidden, &graph, 1u) ==
           GraphBuildStatus::DuplicateSopTiling);
}

void TestQwenCostChoices()
{
    tapid::TileChoice choice{};
    tapid::TileQuery q{StageShape::Uniform, StageDependency::RowStripe,
                       4u, qwen27b::kIntermediate, qwen27b::kHidden,
                       tapid::capacity::kWorkersPerDevice};
    assert(qwen27b_sopdev::GateUpTiling(q, &choice));
    assert(choice.tile_rows == 4u && choice.tile_cols == 256u);
    q.rows = 32u;
    assert(qwen27b_sopdev::GateUpTiling(q, &choice));
    // A 32-row batch must still pick a thin 256-column tile over the 128x128
    // staged job; the exact thin row extent (8 vs 16) follows the worker-count
    // wave quantization, so pin only the column geometry and the list cap.
    assert(choice.tile_cols == 256u);
    assert(tapid::CeilDivU32(q.rows, choice.tile_rows) <=
           tapid::capacity::kListGroupCap);

    q = tapid::TileQuery{StageShape::Uniform, StageDependency::RowStripe,
                         4u, qwen27b::kHidden,
                         qwen27b::kIntermediate, tapid::capacity::kWorkersPerDevice};
    assert(qwen27b_sopdev::DownTiling(q, &choice));
    assert(choice.tile_rows == 1u && choice.tile_cols == 256u);
    q.rows = 32u;
    assert(qwen27b_sopdev::DownTiling(q, &choice));
    assert(choice.tile_rows == 8u && choice.tile_cols == 256u);

    // At 1024 rows the 80-list cap forces tm >= 13, and the staged 128 x 128
    // job is the cheaper candidate for both bodies.
    q.rows = 1024u;
    assert(qwen27b_sopdev::DownTiling(q, &choice));
    assert(choice.tile_rows == 128u && choice.tile_cols == 128u);
    q = tapid::TileQuery{StageShape::Uniform, StageDependency::RowStripe,
                         1024u, qwen27b::kIntermediate, qwen27b::kHidden,
                         tapid::capacity::kWorkersPerDevice};
    assert(qwen27b_sopdev::GateUpTiling(q, &choice));
    assert(choice.tile_rows == 128u && choice.tile_cols == 128u);
}

void DrainDynamicInstance(tapid::graph::DynamicGraphInstance& instance)
{
    tapid::graph::DynamicJob job{};
    uint32_t rotation = 0u;
    uint32_t idle = 0u;
    while (idle < 256u) {
        if (!tapid::graph::AcquireDynamicJob(instance, rotation++, &job)) {
            ++idle;
            continue;
        }
        idle = 0u;
        tapid::graph::RetireDynamicJob(instance, job);
    }
    assert(instance.jobs_finished_total.load(cuda::memory_order_relaxed) ==
           instance.jobs_expected_total.load(cuda::memory_order_relaxed));
}

void TestEveryDynamicQwenSopDrainsAtAcceptanceRows()
{
    constexpr uint32_t rows_to_scan[] = {
        1u, 4u, 13u, 32u, 64u,
        tapid::capacity::kListGroupCap, tapid::capacity::kListGroupCap + 1u,
        2u * tapid::capacity::kListGroupCap,
        1024u, 4096u, 10240u};
    // This target also links models/sop/common/builtin_sops.cu (for
    // TestUniformPlanUsesRegisteredDescriptorShape's registry-wide audit),
    // which registers the fixture SOPs Legacy/TestA/TestB (node kinds
    // 0/1/2): a 1-stage MatrixSum body with params.gemm left entirely zero.
    // Those trip the dynamic_rows filter below the same way a real dynamic
    // Qwen SOP would (tile_m == 0 reads as "dynamic"), but their tile_k is
    // also 0 — not a Qwen SOP forgetting to set it, just a non-Qwen fixture
    // this scan was never meant to visit. Scope the scan to Qwen SOPs by
    // registration name: every REGISTER_SOP in models/sop/qwen3_6_27b_dense/*.cu tags
    // itself with a "qwen27b_" prefix (REGISTER_SOP(qwen27b_gdn, ...),
    // REGISTER_SOP(qwen27b_fa, ...), etc.) while the builtins register as
    // bare "legacy"/"test_a"/"test_b". Filtering on the name prefix keeps
    // the input_cols != 0 assertion strict for every Qwen SOP — unlike
    // skipping tile_k == 0 entries, which would hide a Qwen SOP that itself
    // forgot to set tile_k.
    constexpr char kQwenSopPrefix[] = "qwen27b_";
    constexpr size_t kQwenSopPrefixLen = sizeof(kQwenSopPrefix) - 1u;
    const tapid::RegistrationList& registrations = tapid::RegistryList();
    uint32_t qwen_sop_total = 0u;
    uint32_t scanned = 0u;
    for (uint32_t i = 0u; i < registrations.n; ++i) {
        const tapid::Registration& reg = registrations.items[i];
        if (reg.plane != tapid::Plane::Sop) continue;
        if (std::strncmp(reg.name, kQwenSopPrefix, kQwenSopPrefixLen) != 0) {
            continue;
        }
        ++qwen_sop_total;
        const SOP& sop = *(const SOP*)reg.payload;
        bool dynamic_rows = true;
        for (uint32_t stage = 0u; stage < sop.n_stages; ++stage) {
            const uint32_t declared = sop.stage[stage].params.gemm.tile_m;
            if (declared != 0u &&
                (declared & KERNEL_PARAM_METADATA_FLAG) == 0u) {
                dynamic_rows = false;
            }
        }
        if (!dynamic_rows) continue;
        const uint32_t input_cols = sop.stage[0].params.gemm.tile_k;
        assert(input_cols != 0u);
        for (uint32_t rows : rows_to_scan) {
            GroupNodeStorage program{};
            const Step step{(BlockClass)reg.id, 0u, 0u, 0u, 0u, {0u, 0u}};
            assert(BuildNodeGroups(step, sop, rows, input_cols,
                                   &program, 4u) == GraphBuildStatus::Ok);
            tapid::graph::DynamicGraphInstance instance{};
            assert(tapid::graph::InitializeDynamicGraph(
                       program, rows, input_cols, &instance) ==
                   tapid::graph::DynamicInitStatus::Ok);
            DrainDynamicInstance(instance);
        }
        ++scanned;
    }
    // Every REGISTER_SOP(qwen27b_*, ...) linked into this target must be
    // visited by the name filter above, so a prefix typo (or a future SOP
    // registered under a name that doesn't match) can't silently shrink
    // this scan: gdn_sop.cu contributes 6 (base, bf16, e2e, e2e_bf16, tp2,
    // tp4), fa_sop.cu contributes 6 (base, bf16, e2e, e2e_bf16, tp2, tp4),
    // mlp_sop.cu contributes 7 (base, bf16, e2e, e2e_bf16, tp2, tp4,
    // gate_test), and final_norm_sop.cu contributes 1 == 20 total.
    assert(qwen_sop_total == 20u);
    // MLP/FA/GDN production F32+BF16 and final norm are all dynamic.
    assert(scanned >= 7u);
}

void TestAssignStaticSlabs()
{
    const SOP* sop = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(sop != nullptr);
    assert(tapid::HostWorkerDescriptorFor(qwen27b::op::RmsNorm) != nullptr);
    assert(tapid::HostWorkerDescriptorFor(common_op::GateUpSwiGLU) != nullptr);
    assert(tapid::HostWorkerDescriptorFor(qwen27b::op::DownAccum) != nullptr);

    uint16_t in_slot[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t out_slot[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t res_slot[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t n_slabs = 0u, n_fanout = 0u;
    assert(AssignStaticSlabs(*sop, in_slot, out_slot, res_slot,
                             &n_slabs, &n_fanout, (uint32_t)MAX_DEVICES) ==
           SlabColorStatus::Ok);
    assert(n_slabs == 4u);
    assert(n_fanout == 0u);

    // 3-stage MLP chain: rms(0->1), gate(1->2), down(2->3, residual 0).
    assert(in_slot[0] == 0u && out_slot[0] == 1u);
    assert(in_slot[1] == 1u && out_slot[1] == 2u);
    assert(in_slot[2] == 2u && out_slot[2] == 3u);
    assert(res_slot[2] == 0u);
    assert(res_slot[0] == tapid::graph::kInvalidSlabSlot);
    assert(res_slot[1] == tapid::graph::kInvalidSlabSlot);
    assert(out_slot[2] != res_slot[2]);
}

// The fan-out's extra sinks are ledger capacity, so the colouring owns them.
// Everything else a fan-out or a gather touches is not: a masked route's
// destinations are receiver ring slots claimed on the peer, and a gather's
// additional sources are arrivals out of the global work pool. Design section 10.
void TestFanoutSinkColoring()
{
    const SOP* base = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(base != nullptr);

    uint16_t in_slot[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t out_slot[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t res_slot[tapid::capacity::kMaxStagesPerNode]{};
    uint16_t n_slabs = 0u, n_fanout = 0u;

    // The chain alone: source + two interior + dedicated sink.
    assert(tapid::graph::SopLocalSinkSlabs(*base, 4u) == 1u);

    // Unmasked BulkByDevice to three devices: two EXTRA sinks, and they are the
    // last two colours. A ROUTE node is what actually fans out, and a route is
    // single-stage — source + sink + 2 extra = 4 is the whole M_MAX budget, and
    // a fan-out bolted onto the 3-stage MLP would (correctly) not fit at all.
    // split_k must be cleared: for a non-fan-out SOP that word carries packed
    // DenseWeight roles, and the mask test reads it exactly the way
    // SopFanoutDeviceMask does at runtime.
    SOP fan = *base;
    fan.n_stages = 1u;
    fan.n_pingpong = 0u;
    fan.fanout = FanoutRule::BulkByDevice;
    fan.combine_rule.expected_static = 3u;
    fan.stage[0].params.gemm.split_k = 0u;
    assert(tapid::graph::SopLocalSinkSlabs(fan, 4u) == 3u);
    {
        assert(AssignStaticSlabs(fan, in_slot, out_slot, res_slot,
                                 &n_slabs, &n_fanout, 4u) == SlabColorStatus::Ok);
        assert(n_fanout == 2u);
        assert(n_slabs == 2u + 2u);
        // The runtime finds them as [n_slabs - n_fanout, n_slabs) and nothing
        // else may land there: every chain colour stays below that base.
        const uint16_t base_colour = (uint16_t)(n_slabs - n_fanout);
        for (uint32_t i = 0u; i < fan.n_stages; ++i) {
            assert(in_slot[i] < base_colour);
            assert(out_slot[i] < base_colour);
            assert(res_slot[i] == tapid::graph::kInvalidSlabSlot ||
                   res_slot[i] < base_colour);
        }
    }

    // Bounded by the LAUNCHED topology, not by what the SOP declares.
    assert(tapid::graph::SopLocalSinkSlabs(fan, 2u) == 2u);
    {
        assert(AssignStaticSlabs(fan, in_slot, out_slot, res_slot,
                                 &n_slabs, &n_fanout, 2u) == SlabColorStatus::Ok);
        assert(n_fanout == 1u);
    }

    // Masked: the destinations are the peers' ring slots, so this node takes
    // exactly one sink from its own ledger.
    SOP masked = fan;
    masked.stage[0].params.gemm.split_k = 0x6u;   // devices 1 and 2
    assert(tapid::graph::SopLocalSinkSlabs(masked, 4u) == 1u);
    {
        assert(AssignStaticSlabs(masked, in_slot, out_slot, res_slot,
                                 &n_slabs, &n_fanout, 4u) == SlabColorStatus::Ok);
        assert(n_fanout == 0u);
        assert(n_slabs == 2u);
    }

    // A colouring wider than the linear ledger is refused AT LOAD, so
    // set_program rejects the program instead of leaving the issuer to read
    // block pressure that never clears. The 3-stage MLP chain already uses all
    // four slabs; any fan-out on top of it does not fit.
    {
        SOP too_wide = *base;
        too_wide.fanout = FanoutRule::BulkByDevice;
        too_wide.combine_rule.expected_static = 2u;
        too_wide.stage[0].params.gemm.split_k = 0u;
        assert(AssignStaticSlabs(too_wide, in_slot, out_slot, res_slot,
                                 &n_slabs, &n_fanout, 4u) ==
               SlabColorStatus::CapacityExceeded);
    }

    // A gather takes no extra LEDGER slab at all -- its extra sources are
    // arrivals -- so its colouring is the plain chain.
    SOP gather = *base;
    gather.fetch = FetchRule::GatherByKeyWindow;
    gather.combine_rule.expected_static = 3u;
    assert(tapid::graph::SopLocalSinkSlabs(gather, 4u) == 1u);
    // (the full 3-stage chain, so this also pins that a gather changes nothing)
    {
        assert(AssignStaticSlabs(gather, in_slot, out_slot, res_slot,
                                 &n_slabs, &n_fanout, 4u) == SlabColorStatus::Ok);
        assert(n_fanout == 0u);
        assert(n_slabs == 4u);
    }

    // The demand charged at load derives from the chain, not from n_pingpong.
    assert(SopChainScratchSlabs(*base) == 2u);      // 3 stages
    SOP two = *base; two.n_stages = 2u;
    assert(SopChainScratchSlabs(two) == 1u);
    SOP one = *base; one.n_stages = 1u;
    assert(SopChainScratchSlabs(one) == 0u);
}

void TestIntervalColoringFanoutAndMalformedRead()
{
    const LogicalBufferRange fanout[] = {
        {0u, 3u, false},
        {0u, 2u, false},
        {1u, 3u, false},
        {3u, 4u, true},
    };
    uint16_t slots[4]{};
    uint16_t n_slabs = 0u;
    assert(ColorSlabIntervals(fanout, 4u, slots, &n_slabs) ==
           SlabColorStatus::Ok);
    assert(n_slabs == 4u);
    assert(slots[0] == 0u && slots[1] == 1u &&
           slots[2] == 2u && slots[3] == 3u);

    const LogicalBufferRange malformed[] = {{3u, 2u, false}};
    assert(ColorSlabIntervals(malformed, 1u, slots, &n_slabs) ==
           SlabColorStatus::ReadBeforeWrite);

    const LogicalBufferRange dedicated_then_disjoint[] = {
        {0u, 0u, true}, {2u, 2u, false}};
    assert(ColorSlabIntervals(dedicated_then_disjoint, 2u, slots, &n_slabs) ==
           SlabColorStatus::Ok);
    assert(n_slabs == 2u && slots[0] == 0u && slots[1] == 1u);
}

void TestProgramBuildGroupsAndSlabSlots()
{
    ProgramUnroll unroll{};
    unroll.n_steps = 2u;
    unroll.entry_pc = 0u;
    unroll.staging[0] = Step{qwen27b_sopdev::kMlpNodeKind, 0u, 1u,
                             0u, 0u, {0u, 0u}};
    unroll.staging[1] = Step{qwen27b_sopdev::kMlpNodeKind, 1u, 1u,
                             STEP_FLAG_TERMINAL, 0u, {0u, 0u}};
    GraphProgramHost dynamic;
    assert(tapid::graph::BuildDynamicGraphProgram(
               unroll, kRows, qwen27b::kHidden, &dynamic,
               (uint32_t)MAX_DEVICES) == GraphBuildStatus::Ok);
    assert(dynamic.group_nodes.size() == 2u && dynamic.groups.size() == 6u);
    assert(dynamic.group_nodes[0].group_off == 0u);
    assert(dynamic.group_nodes[0].group_count == 3u);
    assert(dynamic.group_nodes[1].group_off == 3u);
    assert(dynamic.group_nodes[1].group_count == 3u);

    const GraphProgram view = dynamic.View();
    assert(view.n_group_nodes == 2u && view.n_groups == 6u);
    assert(view.group_nodes != nullptr && view.groups != nullptr);
    assert(view.entry_pc == 0u);

    // The issuer binds work slabs from these colours; the production graph
    // publishes no per-tile lists, so they must come from the groups.
    for (uint32_t pc = 0u; pc < 2u; ++pc) {
        tapid::graph::NodeSlabSlots slots{};
        assert(tapid::graph::ReadNodeSlabSlots(&view, pc, slots));
        assert(slots.valid && slots.n_stages == 3u);
        assert(slots.n_slabs == dynamic.group_nodes[pc].n_slabs);
        assert(slots.n_fanout == dynamic.group_nodes[pc].n_fanout_slabs);
        const uint32_t group_off = dynamic.group_nodes[pc].group_off;
        for (uint32_t stage = 0u; stage < 3u; ++stage) {
            const ListGroupTemplate& group = dynamic.groups[group_off + stage];
            assert(slots.in_slot[stage] == group.input_slot);
            assert(slots.out_slot[stage] == group.output_slot);
            assert(slots.res_slot[stage] == group.residual_slot);
        }
    }
    tapid::graph::NodeSlabSlots missing{};
    assert(!tapid::graph::ReadNodeSlabSlots(&view, 2u, missing));
    assert(!missing.valid);
}

}  // namespace

int main()
{
    TestGroupBuilderContracts();
    TestSegmentExpertSopTemplatesAtCarrierEnvelope();
    TestWideStageFitsJobEnvelope();
    TestGroupBuilderRejectsInvalidContractsTransactionally();
    TestRegisteredTilingValidation();
    TestQwenCostChoices();
    TestEveryDynamicQwenSopDrainsAtAcceptanceRows();
    TestAssignStaticSlabs();
    TestFanoutSinkColoring();
    TestIntervalColoringFanoutAndMalformedRead();
    TestProgramBuildGroupsAndSlabSlots();
    std::puts("graph ABI and qwen capacity contracts: PASS");
    return 0;
}
