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

static_assert(tapid::capacity::kWorkersPerDevice == 80u);
static_assert(tapid::capacity::kThreadsPerWorker == 256u);
static_assert(tapid::capacity::kMaxTokens == 10240u);
static_assert(tapid::capacity::kListGroupCap == 80u);
static_assert(tapid::capacity::kMaxStagesPerNode == 7u);
static_assert(tapid::capacity::kMaxJobsPerStage >= 10880u);
static_assert(tapid::capacity::kMaxJobsPerStage <= UINT16_MAX);
static_assert(tapid::capacity::kMaxDataBlockBytes == (1ull << 30));
static_assert(sizeof(float) * (uint64_t)tapid::capacity::kMaxTokens *
                  TOKEN_COL_CAP <= tapid::capacity::kMaxDataBlockBytes);

using tapid::graph::DependencyList;
using tapid::graph::GraphFrontier;
using tapid::graph::GraphNodeTemplate;
using tapid::graph::GraphProgram;
using tapid::graph::ListTemplate;
using tapid::graph::Retire;
using tapid::graph::WorkerCtx;
using tapid::graph::BuildNodeGraph;
using tapid::graph::BuildGraphProgram;
using tapid::graph::GraphBuildStatus;
using tapid::graph::GraphProgramHost;
using tapid::graph::LogicalBufferRange;
using tapid::graph::NodeGraphStorage;
using tapid::graph::SlabColorStatus;
using tapid::graph::AssignStaticSlabs;
using tapid::graph::ColorSlabIntervals;
using tapid::graph::BuildNodeGroups;
using tapid::graph::GroupNodeStorage;
using tapid::graph::ListGroupTemplate;

constexpr StageShape kOverlapDirective = (StageShape)250;
constexpr StageShape kSparseDirective = (StageShape)251;
constexpr uint32_t kLegacyRows = 1024u;
constexpr uint32_t kLegacyRowGroups = 8u;

__host__ __device__ bool BadTwoRowPlan(
    const tapid::TileStrategyInput& input, tapid::StageTilePlan& out)
{
    out = tapid::StageTilePlan{2u, 2u, 1u, 128u, (uint16_t)input.cols};
    return input.rows == 256u && input.cols <= UINT16_MAX;
}

__host__ __device__ bool OverlapDecode(
    const tapid::TileStrategyInput& input, const tapid::StageTilePlan&,
    uint32_t tile_idx, tapid::DecodedTile& out)
{
    if (tile_idx >= 2u) return false;
    out = tapid::DecodedTile{0u, 128u, 0u, input.cols,
                             (uint16_t)tile_idx, 0u, tile_idx,
                             (uint16_t)tile_idx, 0u};
    return true;
}

__host__ __device__ bool SparseDecode(
    const tapid::TileStrategyInput& input, const tapid::StageTilePlan&,
    uint32_t tile_idx, tapid::DecodedTile& out)
{
    if (tile_idx >= 2u) return false;
    const uint32_t row_beg = tile_idx == 0u ? 0u : 128u;
    const uint32_t row_end = tile_idx == 0u ? 64u : 256u;
    out = tapid::DecodedTile{row_beg, row_end, 0u, input.cols,
                             (uint16_t)tile_idx, 0u, tile_idx,
                             (uint16_t)tile_idx, 0u};
    return true;
}

REGISTER_TILE_STRATEGY(graph_test_overlap, kOverlapDirective,
                       BadTwoRowPlan, OverlapDecode);
REGISTER_TILE_STRATEGY(graph_test_sparse, kSparseDirective,
                       BadTwoRowPlan, SparseDecode);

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
constexpr FuncType kGraphRowReduceOp = static_cast<FuncType>(123);
constexpr tapid::KernelDescriptor TEST_ROW_REDUCE_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::RowReduce, 0u, 128u, 0u, 0u};

// Test-local stand-in for "some op with the Identity dim rule sitting in a
// StageShape::Uniform stage". TestBuilderUsesRegisteredDimensionRule needs
// that combination to check that BuildNodeGraph resolves width from the
// descriptor's dim_rule (tile_k) with ordinary COL_DIM_PER_BLOCK tiling;
// qwen27b::op::RmsNorm used to serve as that stand-in, but its registered
// descriptor (qwen27b::desc::RmsNorm) declares StageShape::RowReduce, so
// since 6ffcb34 (registry-derived row-reduce tiling) UniformPlan gives it a
// single full-row column group instead of the COL_DIM_PER_BLOCK split this
// test is checking. Register a dedicated op with the same arity/dep/dim_rule
// as RmsNorm but StageShape::Uniform, so only the shape differs.
constexpr FuncType kIdentityUniformOp = static_cast<FuncType>(126);
constexpr tapid::KernelDescriptor TEST_IDENTITY_UNIFORM_DESC{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};

REGISTER_WORKER_OP(graph_test_row_reduce_worker, kGraphRowReduceOp,
                   TestBoundedBody, TEST_ROW_REDUCE_DESC);
REGISTER_WORKER_OP(graph_test_sequence_worker, (FuncType)124,
                   TestBoundedBody, TEST_SEQUENCE_DESC);
REGISTER_WORKER_OP(graph_test_bounded_worker, (FuncType)125,
                   TestBoundedBody, TEST_BOUNDED_DESC);
REGISTER_WORKER_OP(graph_test_identity_uniform_worker, kIdentityUniformOp,
                   TestBoundedBody, TEST_IDENTITY_UNIFORM_DESC);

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

static_assert(tapid::capacity::kListGroupCap == 80u);
static_assert(tapid::capacity::kMaxStagesPerNode == 7u);
static_assert(tapid::capacity::kMaxListsPerNode == 560u);
static_assert(tapid::capacity::kMaxEdgesPerNode == 560u);

static_assert(std::is_standard_layout<ListTemplate>::value);
static_assert(std::is_standard_layout<GraphNodeTemplate>::value);
static_assert(std::is_standard_layout<GraphProgram>::value);
static_assert(offsetof(ListTemplate, succ_off) % alignof(uint32_t) == 0u);
static_assert(sizeof(((DependencyList*)nullptr)->in) /
                  sizeof(((DependencyList*)nullptr)->in[0]) ==
              MAX_JOB_INPUTS);
static_assert(sizeof(((GraphFrontier*)nullptr)->ready) /
                  sizeof(((GraphFrontier*)nullptr)->ready[0]) == 18u);
static_assert(sizeof(((GraphFrontier*)nullptr)->summary) /
                  sizeof(((GraphFrontier*)nullptr)->summary[0]) == 1u);
// WorkerCtx is a CACHE, not state: the list a worker is draining plus exactly
// enough owner identity to know when that cache went stale — the board was
// swapped, or the board was recycled into a new batch under the same address.
// It must stay small enough to live in registers on the acquisition path.
static_assert(sizeof(WorkerCtx) <= 3u * sizeof(void*));
static_assert(sizeof(WorkerCtx{}.current_list) == sizeof(DependencyList*));
static_assert(sizeof(WorkerCtx{}.current_sb) == sizeof(ScoreBoard*));
static_assert(sizeof(WorkerCtx{}.current_epoch) == sizeof(int32_t));
static_assert((uint8_t)Retire::Continue == 0u);
static_assert((uint8_t)Retire::SopComplete == 1u);
static_assert(sizeof(ListGroupTemplate{}.group_id) == sizeof(uint32_t));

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
                       4u, qwen27b::kIntermediate, qwen27b::kHidden, 80u};
    assert(qwen27b_sopdev::GateUpTiling(q, &choice));
    assert(choice.tile_rows == 4u && choice.tile_cols == 256u);
    q.rows = 32u;
    assert(qwen27b_sopdev::GateUpTiling(q, &choice));
    assert(choice.tile_rows == 16u && choice.tile_cols == 256u);

    q = tapid::TileQuery{StageShape::Uniform, StageDependency::RowStripe,
                         4u, qwen27b::kHidden,
                         qwen27b::kIntermediate, 80u};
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
                         1024u, qwen27b::kIntermediate, qwen27b::kHidden, 80u};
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
        1u, 4u, 13u, 32u, 64u, 80u, 81u, 160u,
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
    // this scan: gdn_sop.cu contributes 4 (qwen27b_gdn[_bf16],
    // qwen27b_gdn_e2e[_bf16]), fa_sop.cu contributes 4 (qwen27b_fa[_bf16],
    // qwen27b_fa_e2e[_bf16]), mlp_sop.cu contributes 5 (qwen27b_mlp[_bf16],
    // qwen27b_mlp_gdn_e2e[_bf16], qwen27b_mlp_gate_test), and
    // final_norm_sop.cu contributes 1 (qwen27b_final_norm) == 14 total.
    assert(qwen_sop_total == 14u);
    // MLP/FA/GDN production F32+BF16 and final norm are all dynamic.
    assert(scanned >= 7u);
}

void TestHostTileStrategyMirror()
{
    StageDirective standard_stage{};
    standard_stage.func = common_op::Gemm;
    standard_stage.shape = StageShape::Uniform;
    const tapid::TileStrategyInput standard_input{
        nullptr, &standard_stage, 257u, 5120u, nullptr, nullptr};
    tapid::StageTilePlan standard_plan{};
    const tapid::TileStrategy* standard =
        tapid::HostTileStrategyFor(StageShape::Uniform);
    assert(standard != nullptr);
    assert(standard->plan(standard_input, standard_plan));
    const tapid::StageTilePlan standard_expected = tapid::PlanRect2D(
        257u, 5120u, (uint32_t)ROW_DIM_PER_BLOCK,
        (uint32_t)COL_DIM_PER_BLOCK);
    assert(standard_plan.job_count == standard_expected.job_count);
    assert(standard_plan.completion_rows == standard_expected.completion_rows);
    assert(standard_plan.completion_cols == standard_expected.completion_cols);

    StageDirective mlp_stage{};
    mlp_stage.func = qwen27b::op::RmsNorm;
    mlp_stage.shape = qwen27b_sopdev::kMlpFullRowDirective;
    const tapid::TileStrategyInput mlp_input{
        nullptr, &mlp_stage, 257u, qwen27b::kHidden, nullptr, nullptr};
    tapid::StageTilePlan mlp_plan{};
    const tapid::TileStrategy* mlp =
        tapid::HostTileStrategyFor(qwen27b_sopdev::kMlpFullRowDirective);
    assert(mlp != nullptr);
    assert(mlp->plan(mlp_input, mlp_plan));
    const tapid::StageTilePlan mlp_expected = tapid::PlanRect2D(
        257u, qwen27b::kHidden, (uint32_t)ROW_DIM_PER_BLOCK,
        qwen27b::kHidden);
    assert(mlp_plan.job_count == mlp_expected.job_count);
    assert(mlp_plan.completion_rows == mlp_expected.completion_rows);
    assert(mlp_plan.completion_cols == mlp_expected.completion_cols);
}

void TestUniformPlanUsesRegisteredDescriptorShape()
{
    bool row_reduce_op[MAX_WORKER_OP]{};
    const tapid::RegistrationList& registrations = tapid::RegistryList();
    uint32_t row_reduce_descriptors = 0u;
    for (uint32_t i = 0u; i < registrations.n; ++i) {
        const tapid::Registration& reg = registrations.items[i];
        if (reg.plane != tapid::Plane::WorkerOp ||
            reg.payload_bytes != sizeof(tapid::KernelDescriptor) ||
            reg.id >= MAX_WORKER_OP) {
            continue;
        }
        const auto& desc =
            *static_cast<const tapid::KernelDescriptor*>(reg.payload);
        if (desc.shape != StageShape::RowReduce) continue;
        assert(!row_reduce_op[reg.id]);
        row_reduce_op[reg.id] = true;
        ++row_reduce_descriptors;
        std::printf("  RowReduce WorkerOP: id=%u name=%s\n", reg.id, reg.name);
    }

    // This target links every in-tree common/Qwen WorkerOP.  The first four
    // are production registrations; kGraphRowReduceOp is the non-Softmax
    // fixture which proves the strategy follows descriptor metadata, not an
    // op-name allowlist.
    assert(row_reduce_op[(uint8_t)common_op::Softmax]);
    assert(row_reduce_op[(uint8_t)qwen27b::op::RmsNorm]);
    assert(row_reduce_op[(uint8_t)qwen27b::op::QkNormRope]);
    assert(row_reduce_op[(uint8_t)qwen27b::op::GdnGateNorm]);
    assert(row_reduce_op[(uint8_t)kGraphRowReduceOp]);
    assert(row_reduce_descriptors == 5u);

    // Audit every registered SOP stage.  Before changing UniformPlan, prove
    // that replacing the old Softmax predicate by descriptor.shape selects
    // exactly the same in-tree (op, SOP, stage) set.
    uint32_t old_selected = 0u;
    uint32_t descriptor_selected = 0u;
    for (uint32_t i = 0u; i < registrations.n; ++i) {
        const tapid::Registration& reg = registrations.items[i];
        if (reg.plane != tapid::Plane::Sop ||
            reg.payload_bytes != sizeof(SOP)) {
            continue;
        }
        const SOP& sop = *static_cast<const SOP*>(reg.payload);
        for (uint32_t stage_idx = 0u; stage_idx < sop.n_stages; ++stage_idx) {
            const StageDirective& stage = sop.stage[stage_idx];
            const uint16_t op = static_cast<uint16_t>(stage.func);
            const bool old_match =
                stage.shape == StageShape::Uniform &&
                stage.func == common_op::Softmax;
            const bool descriptor_match =
                stage.shape == StageShape::Uniform && op < MAX_WORKER_OP &&
                row_reduce_op[op];
            assert(old_match == descriptor_match);
            old_selected += old_match ? 1u : 0u;
            descriptor_selected += descriptor_match ? 1u : 0u;
        }
    }
    assert(old_selected == descriptor_selected);

    const tapid::TileStrategy* uniform =
        tapid::HostTileStrategyFor(StageShape::Uniform);
    assert(uniform != nullptr && uniform->plan != nullptr);

    const tapid::StageTilePlan expected = tapid::PlanRect2D(
        257u, 5120u, (uint32_t)ROW_DIM_PER_BLOCK, 5120u);
    const FuncType full_row_ops[] = {common_op::Softmax, kGraphRowReduceOp};
    for (FuncType op : full_row_ops) {
        StageDirective stage{};
        stage.func = op;
        stage.shape = StageShape::Uniform;
        const tapid::TileStrategyInput input{
            nullptr, &stage, 257u, 5120u, nullptr, nullptr};
        tapid::StageTilePlan plan{};
        assert(uniform->plan(input, plan));
        assert(plan.job_count == expected.job_count);
        assert(plan.completion_rows == expected.completion_rows);
        assert(plan.completion_cols == expected.completion_cols);
        assert(plan.tile_cols == expected.tile_cols);
    }
}

SOP MakeBarrierSop(uint16_t n_stages)
{
    SOP sop{};
    sop.n_stages = n_stages;
    for (uint32_t i = 0; i < n_stages && i < MAX_PIPELINE_STAGES; ++i) {
        sop.stage[i].func = common_op::GateUpSwiGLU;
        sop.stage[i].shape = StageShape::Uniform;
        sop.stage[i].dep = StageDependency::FullBarrier;
        sop.stage[i].params.gemm.tile_m = 0u;
        sop.stage[i].params.gemm.tile_n = 512u;
        sop.stage[i].params.gemm.tile_k = 512u;
    }
    return sop;
}

void TestMlpTopologyAndCsr()
{
    const SOP* sop = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(sop != nullptr);
    const Step step{qwen27b_sopdev::kMlpNodeKind, 7u, 0u, 0u, 0u, {0u, 0u}};
    NodeGraphStorage graph{};
    assert(BuildNodeGraph(step, *sop, kLegacyRows, qwen27b::kHidden, &graph) ==
           GraphBuildStatus::Ok);
    assert(graph.node.list_count == 24u);
    assert(graph.node.succ_count == 16u);
    for (uint32_t stage = 0u; stage < 3u; ++stage) {
        for (uint32_t row = 0u; row < kLegacyRowGroups; ++row) {
            const ListTemplate& list =
                graph.lists[stage * kLegacyRowGroups + row];
            assert(list.tmpl_id == stage * kLegacyRowGroups + row);
            assert(list.stage_idx == stage);
            assert(list.row_group == row);
            assert(list.col_group == 0u);
            assert(list.n_deps == (stage == 0u ? 0u : 1u));
            assert(list.n_succ == (stage == 2u ? 0u : 1u));
        }
    }
    for (uint32_t row = 0u; row < kLegacyRowGroups; ++row) {
        assert(graph.succ_pool[row] == kLegacyRowGroups + row);
        assert(graph.succ_pool[kLegacyRowGroups + row] ==
               2u * kLegacyRowGroups + row);
    }
}

void TestBarrierAndZeroRows()
{
    const Step step{sop_test_node::TestA, 0u, 0u, 0u, 0u, {0u, 0u}};
    const SOP barrier = MakeBarrierSop(2u);
    NodeGraphStorage graph{};
    assert(BuildNodeGraph(step, barrier, kLegacyRows, 512u, &graph) ==
           GraphBuildStatus::Ok);
    assert(graph.node.list_count == 16u);
    assert(graph.node.succ_count == 64u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        assert(graph.lists[i].n_succ == 8u);
        assert(graph.lists[8u + i].n_deps == 8u);
    }

    NodeGraphStorage zero{};
    assert(BuildNodeGraph(step, barrier, 0u, 512u, &zero) ==
           GraphBuildStatus::Ok);
    assert(zero.node.list_count == 0u);
    assert(zero.node.succ_count == 0u);
}

void TestLocalDependenciesAndInvalidTopologies()
{
    const Step step{sop_test_node::TestA, 0u, 0u, 0u, 0u, {0u, 0u}};
    for (StageDependency dep : {StageDependency::TileLocal,
                                StageDependency::RowStripe}) {
        SOP sop = MakeBarrierSop(2u);
        sop.stage[0].dep = dep;
        NodeGraphStorage graph{};
        assert(BuildNodeGraph(step, sop, kLegacyRows, 512u, &graph) ==
               GraphBuildStatus::Ok);
        assert(graph.node.succ_count == kLegacyRowGroups);
        for (uint32_t row = 0u; row < kLegacyRowGroups; ++row) {
            assert(graph.lists[row].n_succ == 1u);
            assert(graph.lists[kLegacyRowGroups + row].n_deps == 1u);
        }
    }

    for (StageShape directive : {kOverlapDirective, kSparseDirective}) {
        SOP bad = MakeBarrierSop(1u);
        bad.stage[0].shape = directive;
        NodeGraphStorage graph{};
        assert(BuildNodeGraph(step, bad, 256u, 512u, &graph) ==
               GraphBuildStatus::InvalidTopology);
    }
}

void TestBuilderUsesRegisteredDimensionRule()
{
    SOP identity = MakeBarrierSop(1u);
    identity.stage[0].func = kIdentityUniformOp;
    identity.stage[0].params.gemm.tile_n = 1024u;
    identity.stage[0].params.gemm.tile_k = 512u;
    const Step step{sop_test_node::TestA, 0u, 0u, 0u, 0u, {0u, 0u}};
    NodeGraphStorage graph{};
    uint32_t out_cols = 0u;
    assert(BuildNodeGraph(step, identity, kLegacyRows, 512u, &graph, true,
                          nullptr, &out_cols) == GraphBuildStatus::Ok);
    // kIdentityUniformOp's registered descriptor (TEST_IDENTITY_UNIFORM_DESC)
    // uses KernelDimRule::Identity, so the resolved width must come from
    // tile_k (512) and ignore the decoy tile_n (1024) — this is the
    // "registered dimension rule" the test name refers to: BuildNodeGraph
    // must consult the descriptor's dim_rule rather than defaulting to a
    // GEMM-shaped (tile_n) read.
    assert(out_cols == 512u);
    // kIdentityUniformOp's descriptor declares StageShape::Uniform, unlike
    // RmsNorm's (StageShape::RowReduce). Since 6ffcb34 (registry-derived
    // row-reduce tiling), UniformPlan reads that shape off the registered
    // descriptor: a RowReduce op would get a single full-row column group
    // regardless of width, which is the RmsNorm-specific behavior this test
    // is NOT about. With StageShape::Uniform, UniformPlan keeps the ordinary
    // COL_DIM_PER_BLOCK-tiled split — 512 / 128 = 4 — which is what this
    // test is actually checking (dim_rule resolves width from tile_k).
    assert(graph.lists[0].plan.completion_cols == 4u);
}

void TestProgramBuildUsesGlobalCsrOffsets()
{
    ProgramUnroll unroll{};
    unroll.n_steps = 2u;
    unroll.entry_pc = 0u;
    unroll.staging[0] = Step{qwen27b_sopdev::kMlpNodeKind, 0u, 1u,
                             0u, 0u, {0u, 0u}};
    unroll.staging[1] = Step{qwen27b_sopdev::kMlpNodeKind, 1u, 1u,
                             STEP_FLAG_TERMINAL, 0u, {0u, 0u}};
    GraphProgramHost graph;
    assert(BuildGraphProgram(unroll, kLegacyRows, qwen27b::kHidden, &graph,
                             (uint32_t)MAX_DEVICES) ==
           GraphBuildStatus::Ok);
    assert(graph.nodes.size() == 2u);
    assert(graph.lists.size() == 48u);
    assert(graph.succ_pool.size() == 32u);
    assert(graph.nodes[0].list_off == 0u);
    assert(graph.nodes[1].list_off == 24u);
    assert(graph.nodes[0].succ_off == 0u);
    assert(graph.nodes[1].succ_off == 16u);
    assert(graph.lists[24].tmpl_id == 24u);
    assert(graph.succ_pool[16] >= 24u && graph.succ_pool[16] < 48u);
    assert(graph.group_nodes.size() == 2u);
    assert(graph.groups.size() == 6u);
    assert(graph.group_nodes[0].group_off == 0u);
    assert(graph.group_nodes[0].group_count == 3u);
    assert(graph.group_nodes[1].group_off == 3u);
    assert(graph.group_nodes[1].group_count == 3u);
    const GraphProgram view = graph.View();
    assert(view.n_nodes == 2u && view.n_lists == 48u && view.n_edges == 32u);
    assert(view.n_group_nodes == 2u && view.n_groups == 6u);
    assert(view.group_nodes != nullptr && view.groups != nullptr);
    assert(view.entry_pc == 0u);

    GraphProgramHost dynamic;
    assert(tapid::graph::BuildDynamicGraphProgram(
               unroll, kLegacyRows, qwen27b::kHidden, &dynamic,
               (uint32_t)MAX_DEVICES) == GraphBuildStatus::Ok);
    assert(dynamic.nodes.size() == 2u);
    assert(dynamic.lists.empty() && dynamic.succ_pool.empty());
    assert(dynamic.group_nodes.size() == 2u && dynamic.groups.size() == 6u);
    assert(dynamic.group_nodes[1].group_off == 3u);

    // The issuer binds work slabs from these colours. The production graph
    // publishes no per-tile lists, so they must come from the groups — and
    // match what the legacy lists carried for the same node.
    const GraphProgram dynamic_view = dynamic.View();
    for (uint32_t pc = 0u; pc < 2u; ++pc) {
        tapid::graph::NodeSlabSlots slots{};
        assert(tapid::graph::ReadNodeSlabSlots(&dynamic_view, pc, slots));
        assert(slots.valid && slots.n_stages == 3u);
        assert(slots.n_slabs == graph.nodes[pc].n_slabs);
        assert(slots.n_fanout == graph.nodes[pc].n_fanout_slabs);
        const uint32_t per_stage = graph.nodes[pc].list_count / 3u;
        for (uint32_t stage = 0u; stage < 3u; ++stage) {
            const ListTemplate& legacy =
                graph.lists[graph.nodes[pc].list_off + stage * per_stage];
            assert(legacy.stage_idx == stage);
            assert(slots.in_slot[stage] == legacy.input_slot);
            assert(slots.out_slot[stage] == legacy.output_slot);
            assert(slots.res_slot[stage] == legacy.residual_slot);
        }
    }
    tapid::graph::NodeSlabSlots missing{};
    assert(!tapid::graph::ReadNodeSlabSlots(&dynamic_view, 2u, missing));
    assert(!missing.valid);
}

void TestMlpStaticSlabPlan()
{
    const SOP* sop = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(sop != nullptr);
    assert(tapid::HostWorkerDescriptorFor(qwen27b::op::RmsNorm) != nullptr);
    assert(tapid::HostWorkerDescriptorFor(common_op::GateUpSwiGLU) != nullptr);
    assert(tapid::HostWorkerDescriptorFor(qwen27b::op::DownAccum) != nullptr);

    const Step step{qwen27b_sopdev::kMlpNodeKind, 0u, 0u,
                    0u, 0u, {0u, 0u}};
    NodeGraphStorage graph{};
    assert(BuildNodeGraph(step, *sop, kLegacyRows, qwen27b::kHidden, &graph) ==
           GraphBuildStatus::Ok);
    assert(AssignStaticSlabs(*sop, &graph, (uint32_t)MAX_DEVICES) ==
           SlabColorStatus::Ok);
    assert(graph.node.n_slabs == 4u);

    for (uint32_t row = 0u; row < kLegacyRowGroups; ++row) {
        const ListTemplate& rms = graph.lists[row];
        const ListTemplate& gate = graph.lists[8u + row];
        const ListTemplate& down = graph.lists[16u + row];
        assert(rms.input_slot == 0u && rms.output_slot == 1u);
        assert(gate.input_slot == 1u && gate.output_slot == 2u);
        assert(down.input_slot == 2u && down.output_slot == 3u);
        assert(down.residual_slot == 0u);
        assert(down.output_slot != down.residual_slot);
    }
}

// The fan-out's extra sinks are ledger capacity, so the colouring owns them.
// Everything else a fan-out or a gather touches is not: a masked route's
// destinations are receiver ring slots claimed on the peer, and a gather's
// additional sources are arrivals out of the global work pool. Design section 10.
void TestFanoutSinkColoring()
{
    const SOP* base = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(base != nullptr);
    const Step step{qwen27b_sopdev::kMlpNodeKind, 0u, 0u, 0u, 0u, {0u, 0u}};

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
        NodeGraphStorage g{};
        assert(BuildNodeGraph(step, fan, kLegacyRows, qwen27b::kHidden, &g) ==
               GraphBuildStatus::Ok);
        assert(AssignStaticSlabs(fan, &g, 4u) == SlabColorStatus::Ok);
        assert(g.node.n_fanout_slabs == 2u);
        assert(g.node.n_slabs == 2u + 2u);
        // The runtime finds them as [n_slabs - n_fanout, n_slabs) and nothing
        // else may land there: every chain colour stays below that base.
        const uint16_t base_colour = (uint16_t)(g.node.n_slabs - g.node.n_fanout_slabs);
        for (uint32_t i = 0u; i < g.node.list_count; ++i) {
            assert(g.lists[i].input_slot < base_colour);
            assert(g.lists[i].output_slot < base_colour);
            assert(g.lists[i].residual_slot == tapid::graph::kInvalidSlabSlot ||
                   g.lists[i].residual_slot < base_colour);
        }
    }

    // Bounded by the LAUNCHED topology, not by what the SOP declares.
    assert(tapid::graph::SopLocalSinkSlabs(fan, 2u) == 2u);
    {
        NodeGraphStorage g{};
        assert(BuildNodeGraph(step, fan, kLegacyRows, qwen27b::kHidden, &g) ==
               GraphBuildStatus::Ok);
        assert(AssignStaticSlabs(fan, &g, 2u) == SlabColorStatus::Ok);
        assert(g.node.n_fanout_slabs == 1u);
    }

    // Masked: the destinations are the peers' ring slots, so this node takes
    // exactly one sink from its own ledger.
    SOP masked = fan;
    masked.stage[0].params.gemm.split_k = 0x6u;   // devices 1 and 2
    assert(tapid::graph::SopLocalSinkSlabs(masked, 4u) == 1u);
    {
        NodeGraphStorage g{};
        assert(BuildNodeGraph(step, masked, kLegacyRows, qwen27b::kHidden, &g) ==
               GraphBuildStatus::Ok);
        assert(AssignStaticSlabs(masked, &g, 4u) == SlabColorStatus::Ok);
        assert(g.node.n_fanout_slabs == 0u);
        assert(g.node.n_slabs == 2u);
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
        NodeGraphStorage g{};
        assert(BuildNodeGraph(step, too_wide, kLegacyRows, qwen27b::kHidden, &g) ==
               GraphBuildStatus::Ok);
        assert(AssignStaticSlabs(too_wide, &g, 4u) ==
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
        NodeGraphStorage g{};
        assert(BuildNodeGraph(step, gather, kLegacyRows, qwen27b::kHidden, &g) ==
               GraphBuildStatus::Ok);
        assert(AssignStaticSlabs(gather, &g, 4u) == SlabColorStatus::Ok);
        assert(g.node.n_fanout_slabs == 0u);
        assert(g.node.n_slabs == 4u);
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

void TestCapacityFailuresAreTransactional()
{
    const Step step{sop_test_node::TestA, 0u, 0u, 0u, 0u, {0u, 0u}};
    NodeGraphStorage graph{};
    graph.node.list_count = 0xA5A5A5A5u;

    SOP too_many_stages = MakeBarrierSop(8u);
    assert(BuildNodeGraph(step, too_many_stages, kLegacyRows, 512u, &graph) ==
           GraphBuildStatus::StageCapacityExceeded);
    assert(graph.node.list_count == 0xA5A5A5A5u);

    SOP too_many_edges = MakeBarrierSop(7u);
    for (uint32_t i = 0u; i < too_many_edges.n_stages; ++i)
        too_many_edges.stage[i].params.gemm.tile_n = 1280u;
    assert(BuildNodeGraph(step, too_many_edges, 2048u, 512u, &graph) ==
           GraphBuildStatus::EdgeCapacityExceeded);
    assert(graph.node.list_count == 0xA5A5A5A5u);

    const SOP* mlp = tapid::HostSopFor((uint16_t)qwen27b_sopdev::kMlpNodeKind);
    assert(mlp != nullptr);
    assert(BuildNodeGraph(step, *mlp, tapid::capacity::kMaxTokens +
                          ROW_DIM_PER_BLOCK,
                          qwen27b::kHidden, &graph) ==
           GraphBuildStatus::RowCapacityExceeded);
    assert(graph.node.list_count == 0xA5A5A5A5u);
}

}  // namespace

int main()
{
    TestGroupBuilderContracts();
    TestGroupBuilderRejectsInvalidContractsTransactionally();
    TestRegisteredTilingValidation();
    TestQwenCostChoices();
    TestEveryDynamicQwenSopDrainsAtAcceptanceRows();
    TestHostTileStrategyMirror();
    TestUniformPlanUsesRegisteredDescriptorShape();
    TestMlpTopologyAndCsr();
    TestBarrierAndZeroRows();
    TestLocalDependenciesAndInvalidTopologies();
    TestBuilderUsesRegisteredDimensionRule();
    TestCapacityFailuresAreTransactional();
    TestProgramBuildUsesGlobalCsrOffsets();
    TestMlpStaticSlabPlan();
    TestFanoutSinkColoring();
    TestIntervalColoringFanoutAndMalformedRead();
    std::puts("graph ABI and qwen capacity contracts: PASS");
    return 0;
}
