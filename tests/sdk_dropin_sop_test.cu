// sdk_dropin_sop_test.cu — Phase 5a Step 6 SDK drop-in gate (DESIGN §5).
//
// A BRAND-NEW developer TU includes tapid/sop.cuh, common op ids and standard headers,
// defines a static SOP descriptor, and registers a node kind with REGISTER_SOP.
// The Step-3 gate (sop_test.cu) already proves a Pipeline step resolves the SOP
// on a GPU without editing JobIssuer; this drop-in test proves the narrower
// Step-6 boundary contract: a fresh TU compiles public-header-only and the
// descriptor lands in the host SOP mirror (HostSopFor) so load-time budget
// derivation sees it, and its REGISTER_SOP_TILING strategy lands next to it.
// No GPU launch — registration smoke only.
//
// Build: single-shot nvcc with src/core/shared/registries.cu (Registrar ctor + HostSopFor).

#include "models/workerop/common/op_ids.cuh"
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "tapid/sop.cuh"   // the ONLY tapid header this TU includes

namespace {
// A test node kind outside the canonical Legacy/TestA/TestB range but inside
// MAX_BLOCK_CLASS (64). Distinct from the wheel_e2e/sop_test kinds so this
// drop-in TU's SOP never collides with a built-in in the same binary.
enum : uint16_t { SDK_DROPIN_NODE_KIND = 40, SDK_WIDE_TILE_STRATEGY = 200 };

__host__ __device__ bool WidePlan(const tapid::TileStrategyInput& input,
                         tapid::StageTilePlan& out)
{
    out = tapid::PlanRect2D(input.rows, input.cols, 64u, 256u);
    return out.job_count != 0u;
}

__host__ __device__ bool WideDecode(const tapid::TileStrategyInput& input,
                           const tapid::StageTilePlan& plan,
                           uint32_t tile_idx, tapid::DecodedTile& out)
{
    return tapid::DecodeRect2D(input.rows, input.cols, 64u, 256u,
                               plan, tile_idx, &out);
}

SOP MakeSdkDropinSop()
{
    SOP s{};
    s.n_stages = 1u;
    s.n_pingpong = 0u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::DenseWeight;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;
    s.combine_rule = CombineRule{CombineKeyRule::SeqKey, CombineOp::Sum,
                                  EmitRule::EmitForwardBlock, 0, 0, 0};
    s.stage[0].func = common_op::MatrixSum;
    s.stage[0].shape = (StageShape)SDK_WIDE_TILE_STRATEGY;
    s.stage[0].dep = StageDependency::FullBarrier;
    return s;
}

const SOP SDK_DROPIN_SOP = MakeSdkDropinSop();

// The SOP author's job geometry: 64-row, at most 256-column jobs.
__host__ __device__ bool DropinTiling(const tapid::TileQuery& query,
                                      tapid::TileChoice* out)
{
    *out = tapid::TileChoice{64u, query.cols < 256u ? query.cols : 256u};
    return true;
}
}  // namespace

REGISTER_TILE_STRATEGY(sdk_wide_64x256, SDK_WIDE_TILE_STRATEGY,
                       WidePlan, WideDecode);
REGISTER_SOP(sdk_dropin_sop, (BlockClass)SDK_DROPIN_NODE_KIND, SDK_DROPIN_SOP);
REGISTER_SOP_TILING(sdk_dropin_sop_tiling, (BlockClass)SDK_DROPIN_NODE_KIND,
                    DropinTiling);

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

int main()
{
    std::printf("sdk_dropin_sop_test:\n");

    // The host SOP mirror is filled at static-init by the Registrar ctor, so
    // load-time reserve_peak derivation (SopWorkDemand) sees the declared
    // block-set with no InitRegistries ordering and no device round-trip.
    const SOP* s = tapid::HostSopFor((uint16_t)SDK_DROPIN_NODE_KIND);
    report("S1 HostSopFor(dropin_kind) found", s != nullptr);
    report("S1 mirror points at the author's descriptor",
           s == &SDK_DROPIN_SOP);
    report("S1 n_stages == 1", s != nullptr && s->n_stages == 1u);
    report("S1 fanout == SingleSink", s != nullptr && s->fanout == FanoutRule::SingleSink);
    report("S1 handler == WORKER (5a slice)", s != nullptr && s->handler == JobHandlerMode::WORKER);

    // S2: the declared block-set fields that drive load_model's global reserve_peak
    // suffix-max (computed inside the program validator from declared SOP demand).
    // The demand helper itself lives in a private core header (not included by a
    // drop-in TU); the PUBLIC proof is that the descriptor's declared fields are
    // visible through the shared ABI and the mirror reflects them honestly.
    bool decl_ok = s != nullptr &&
                   s->n_pingpong == 0u &&
                   s->n_pinned == 0u &&
                   s->fetch == FetchRule::Single &&
                   s->fanout == FanoutRule::SingleSink;
    report("S2 declared block-set fields visible on the public SOP descriptor", decl_ok);

    // Unregistered kinds return nullptr (runtime SopFor is the availability
    // authority; the mirror honestly reports absence).
    report("S3 HostSopFor(unregistered kind) is null",
           tapid::HostSopFor(63u) == nullptr);

    bool strategy_registered = false;
    const tapid::RegistrationList& registrations = tapid::RegistryList();
    for (uint32_t i = 0; i < registrations.n; ++i) {
        if (registrations.items[i].plane == tapid::Plane::TileStrategy &&
            registrations.items[i].id == SDK_WIDE_TILE_STRATEGY) {
            strategy_registered = true;
        }
    }
    const tapid::StageTilePlan custom = tapid::PlanRect2D(129u, 257u, 64u, 256u);
    report("S4 drop-in compiled tile strategy is registered independently",
           strategy_registered && custom.completion_rows == 3u &&
               custom.completion_cols == 2u);

    // S5: a drop-in SOP tiling strategy lands in the host mirror at static
    // init, keyed by the SOP's node kind, one strategy per stage.
    const tapid::SopTiling* tiling =
        tapid::HostSopTilingFor((uint16_t)SDK_DROPIN_NODE_KIND);
    tapid::TileChoice choice{};
    report("S5 drop-in SOP tiling is registered for its node kind",
           tiling != nullptr && tiling->n_stages == 1u &&
               tiling->stage[0] != nullptr &&
               tiling->stage[0](
                   tapid::TileQuery{StageShape::Uniform,
                                    StageDependency::FullBarrier,
                                    129u, 257u, 64u, 80u},
                   &choice) &&
               choice.tile_rows == 64u && choice.tile_cols == 256u);
    report("S5 unregistered kind has no explicit tiling before InitRegistries",
           tapid::HostSopTilingFor(63u) == nullptr &&
               !tapid::HostSopTilingDuplicate(63u));

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
