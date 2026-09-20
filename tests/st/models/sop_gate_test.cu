// tests/st/models/sop_gate_test.cu — table-driven acceptance runner for registered SOPs.
//
//   ./build/sop_gate_test 0 1 2 3            # every wired SOP case
//   ./build/sop_gate_test 0 1 2 3 ffn        # one case
//   ./build/sop_gate_test --list
//
// Or, the way you actually run it:  ./scripts/sdev.sh [case]
//
// WHAT THIS IS FOR
// ----------------
// kdev.sh (tests/ut/models/qwen27b_kernel_test.cu) benches ONE WorkerOP body in isolation:
// it hand-builds a TileCtx and calls the body directly. That is the right shape
// for kernel math, and it deliberately never starts the scheduler — so it also
// never proves your SOP. Everything between "a stage exists" and "a body runs"
// is untested there: SopFor resolution, per-stage extents through ApplyDimRule,
// scratch claim/release, the WaitList/PromotionQueue dependency edges, weight
// stamping, terminal publication.
//
// This binary is the other half. It brings up the REAL daemons through
// HostScheduler, installs a pc-program made of your node kinds, submits a batch,
// and diffs the terminal output against your oracle. A row in kCases below is a
// full acceptance test for one SOP.
//
// TO ADD YOUR SOP:
//   1. Write the SOP + its WorkerOP bodies in a new TU under models/sop/qwen3_6_27b_dense/
//      (copy example_sop.cu). Public tapid/*.cuh headers only — the boundary lint
//      enforces it. The Makefile picks the file up by wildcard; no build edit.
//   2. Append one row to kCases below.
//   3. ./scripts/sdev.sh <your case name>
//
// Nothing else. You do not touch the scheduler, this runner's plumbing, or the
// Makefile.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "tests/st/core/sop_test_ids.cuh"
#include "core/shared/device_config.cuh"
#include "core/host_side/graph_builder.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "core/shared/pipeline_validate.cuh"
#include "tapid/pipeline.cuh"
#include "tapid/registry.cuh"
#include "tapid/weights.cuh"
#ifdef TAPID_TEST_CORE_PROFILE
#include "core/shared/core_profile.cuh"
#endif

// Developer SOP id headers. One line per TU under models/sop/qwen3_6_27b_dense/.
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh"
#include "tests/common/golden_loader.cuh"
#include "models/sop/qwen3_6_27b_dense/example_sop.cuh"
#include "models/sop/qwen3_6_27b_dense/gdn_sop.cuh"
#include "models/sop/qwen3_6_27b_dense/mlp_sop.cuh"
#include "models/sop/qwen3_6_27b_dense/fa_sop.cuh"

// Per-device __constant__ (src/core/host_side/device_agent.cu), populated by HostScheduler::Initialize.
// Read back host-side so a case can stamp weights into the expert region before its run.
extern __constant__ DeviceConfig d_config;

// ---------------------------------------------------------------------
// Case description
// ---------------------------------------------------------------------

struct SopCase;

// Optional pre-run hook: stamp weights, set device state. Return false to fail
// the case before the program is installed. gpu0 is the first physical GPU id.
using SetupFn = std::function<bool(int gpu0)>;
// Fill the rows x cols prefix of `in` (already sized to kNElems and zeroed).
using InputFn = std::function<void(const SopCase&, std::vector<float>& in)>;
// Produce the expected rows x cols block from the submitted input.
using ExpectFn = std::function<void(const SopCase&, const std::vector<float>& in,
                                    std::vector<float>& want)>;
struct DenseBundle {
    std::vector<std::vector<float>> values;
    std::vector<tapid::HostWeightBinding> tensors;
};
using DenseSetupFn = std::function<std::shared_ptr<DenseBundle>()>;

struct SopCase {
    const char* name;                    // CLI selector
    const char* blurb;                   // what a pass actually proves
    std::vector<BlockClass> steps;       // pc-program; the last step becomes TERMINAL
    uint32_t    rows;                    // rows of the output block to check
    uint32_t    cols;                    // cols per row to check
    uint32_t    expert_hint;             // routing + (for RoutedExpert SOPs) weight selection
    double      tol;
    SetupFn     setup;                   // may be nullptr
    InputFn     make_input;
    ExpectFn    expect;
    DenseSetupFn dense_setup;            // may be nullptr
};

// ---------------------------------------------------------------------
// Row helpers — so the common shapes are one-liners
// ---------------------------------------------------------------------

// Every element of the checked block gets the same value.
static InputFn UniformInput(float v)
{
    return [v](const SopCase& c, std::vector<float>& in) {
        for (uint32_t r = 0; r < c.rows; r++) {
            for (uint32_t k = 0; k < c.cols; k++) in[(size_t)r * c.cols + k] = v;
        }
    };
}

// Elementwise oracle: want[i] = f(in[i]). Covers any SOP whose net effect on a
// value does not depend on its neighbours (tags, residual adds, activations).
static ExpectFn ElementwiseOracle(std::function<double(double)> f)
{
    return [f](const SopCase& c, const std::vector<float>& in, std::vector<float>& want) {
        for (size_t i = 0; i < (size_t)c.rows * c.cols; i++) want[i] = (float)f((double)in[i]);
    };
}

// ---------------------------------------------------------------------
// Weight staging — for SOPs with weight_src = RoutedExpert
// ---------------------------------------------------------------------

// Overwrite the first `vals.size()` packed weight regions of `expert` with
// distinct constants. Distinct is the point: a swapped or misoffset weight
// pointer changes the result, so the oracle can falsify issuer stamping rather
// than just "some weights were read".
static float* FindResidentExpert(int gpu0, uint32_t expert)
{
    if (cudaSetDevice(gpu0) != cudaSuccess) return nullptr;
    DeviceConfig h_cfg{};
    if (cudaMemcpyFromSymbol(&h_cfg, d_config, sizeof(DeviceConfig)) != cudaSuccess ||
        h_cfg.local_eml == nullptr) {
        std::printf("    (weights: d_config.local_eml unavailable on gpu %d)\n", gpu0);
        return nullptr;
    }
    ExpertMapLocal h_eml{};
    if (cudaMemcpy(&h_eml, h_cfg.local_eml, sizeof(ExpertMapLocal),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return nullptr;
    }
    for (int i = 0; i < (int)N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (h_eml.ids[i] == expert) {
            return h_eml.matrices + h_eml.offsets[i];
        }
    }
    std::printf("    (weights: expert %u not resident on gpu %d)\n", expert, gpu0);
    return nullptr;
}

static bool PokePackedWeights(int gpu0, uint32_t expert, size_t stride_elems,
                              const std::vector<float>& vals)
{
    float* w = FindResidentExpert(gpu0, expert);
    if (w == nullptr) return false;
    std::vector<float> region(stride_elems);
    for (size_t wi = 0; wi < vals.size(); wi++) {
        std::fill(region.begin(), region.end(), vals[wi]);
        if (cudaMemcpy(w + wi * stride_elems, region.data(), stride_elems * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

static const tapid_golden::GoldenCase& LoadGdnGolden()
{
    static const tapid_golden::GoldenCase golden =
        tapid_golden::LoadGoldenCase("tests/golden/tiny/gdn_prefill_e2e.tapidgold");
    return golden;
}

static tapid::HostWeightBinding MakeDenseBinding(
    std::vector<float>& values, uint16_t layer, WeightRole role,
    uint32_t rows, uint32_t cols)
{
    tapid::HostWeightBinding out{};
    out.data = values.data();
    out.binding.ref.layer_idx = layer;
    out.binding.ref.role = role;
    out.binding.ref.expert_id = WEIGHT_EXPERT_NONE;
    TensorDesc& td = out.binding.desc;
    td.dtype = DType::F32;
    td.shape.rank = rows == 1u ? 1u : 2u;
    td.shape.dim[0] = rows == 1u ? cols : rows;
    if (rows != 1u) td.shape.dim[1] = cols;
    td.stride.dim[0] = rows == 1u ? 1u : cols;
    if (rows != 1u) td.stride.dim[1] = 1u;
    td.nbytes = (uint64_t)values.size() * sizeof(float);
    return out;
}

static std::shared_ptr<DenseBundle> BuildGdnDenseWeights()
{
    const auto& golden = LoadGdnGolden();
    if (!golden.has("packed_weights")) return {};
    const auto& packed = golden.at("packed_weights");
    if (packed.dtype != tapid_golden::GoldenDType::F32) return {};
    const auto layout = qwen27b::gdn_e2e::MakeWeightLayout(
        qwen27b::gdn_e2e::kHidden, qwen27b::gdn_e2e::kDims);
    if (packed.numel() < layout.used) return {};

    const size_t offsets[] = {
        layout.rms, layout.qkvz, layout.ba, layout.conv, layout.a_log,
        layout.dt_bias, layout.gate_norm, layout.out_proj, layout.used};
    auto bundle = std::make_shared<DenseBundle>();
    bundle->values.resize(8u);
    bundle->tensors.resize(8u);
    for (uint32_t i = 0u; i < 8u; i++) {
        bundle->values[i].assign(packed.f32() + offsets[i],
                                 packed.f32() + offsets[i + 1u]);
    }
    const uint32_t hidden = qwen27b::gdn_e2e::kHidden;
    const uint32_t qkv = qwen27b::gdn_e2e::kQkv;
    const uint32_t value = qwen27b::gdn_e2e::kValue;
    const uint32_t nv = qwen27b::gdn_e2e::kValueHeads;
    const WeightRole roles[] = {
        qwen27b::role::GdnNormScale, qwen27b::role::GdnInputQkvz,
        qwen27b::role::GdnInputBa, qwen27b::role::GdnConv,
        qwen27b::role::GdnALog, qwen27b::role::GdnDtBias,
        qwen27b::role::GdnGateNorm, qwen27b::role::GdnOut};
    const uint32_t dims[][2] = {
        {1u, hidden}, {hidden, qkv + value}, {hidden, 2u * nv},
        {qkv, qwen27b::gdn_e2e::kConvWidth}, {1u, nv}, {1u, nv},
        {1u, qwen27b::gdn_e2e::kValueHeadDim}, {value, hidden}};
    for (uint32_t i = 0u; i < 8u; i++) {
        bundle->tensors[i] = MakeDenseBinding(
            bundle->values[i], 0u, roles[i], dims[i][0], dims[i][1]);
    }
    return bundle;
}

static const tapid_golden::GoldenCase& LoadFaGolden()
{
    static const tapid_golden::GoldenCase golden =
        tapid_golden::LoadGoldenCase("tests/golden/tiny/fa_prefill_e2e.tapidgold");
    return golden;
}

static std::shared_ptr<DenseBundle> BuildFaDenseWeights()
{
    const auto& golden = LoadFaGolden();
    if (!golden.has("packed_weights")) return {};
    const auto& packed = golden.at("packed_weights");
    if (packed.dtype != tapid_golden::GoldenDType::F32 ||
        packed.numel() != qwen27b::fa_e2e::kPaddedWeightElements) {
        std::printf("    (fa: packed weight golden has wrong dtype/size)\n");
        return {};
    }
    const auto layout = qwen27b::fa_e2e::MakeWeightLayout(
        qwen27b::fa_e2e::kHidden, qwen27b::fa_e2e::kDims);
    if (packed.numel() < layout.used) return {};

    const size_t offsets[] = {
        layout.rms, layout.wq, layout.wk, layout.wv, layout.q_norm,
        layout.k_norm, layout.wo, layout.used};
    auto bundle = std::make_shared<DenseBundle>();
    bundle->values.resize(7u);
    bundle->tensors.resize(7u);
    for (uint32_t i = 0u; i < 7u; i++) {
        bundle->values[i].assign(packed.f32() + offsets[i],
                                 packed.f32() + offsets[i + 1u]);
    }

    const uint32_t hidden = qwen27b::fa_e2e::kHidden;
    const uint32_t q_dim = qwen27b::fa_e2e::kQDim;
    const uint32_t kv_dim = qwen27b::fa_e2e::kKvDim;
    const uint32_t head_dim = qwen27b::fa_e2e::kHeadDim;
    const WeightRole roles[] = {
        qwen27b::role::NormScale, qwen27b::role::AttnQ, qwen27b::role::AttnK,
        qwen27b::role::AttnV, qwen27b::role::AttnQNorm, qwen27b::role::AttnKNorm,
        qwen27b::role::AttnO};
    const uint32_t dims[][2] = {
        {1u, hidden}, {hidden, 2u * q_dim}, {hidden, kv_dim},
        {hidden, kv_dim}, {1u, head_dim}, {1u, head_dim},
        {q_dim, hidden}};
    for (uint32_t i = 0u; i < 7u; i++) {
        bundle->tensors[i] = MakeDenseBinding(
            bundle->values[i], 0u, roles[i], dims[i][0], dims[i][1]);
    }
    return bundle;
}

// ---------------------------------------------------------------------
// The case table — THE ONLY THING YOU EDIT TO ADD A SOP
// ---------------------------------------------------------------------

// FFN case constants (ported from the Step-3 Gate F oracle): non-square per-stage
// extents, so a wrong stage grid or a premature RowStripe promotion fails loudly.
static constexpr uint32_t kFfnM      = 130u;
static constexpr uint32_t kFfnDModel = 80u;
static constexpr uint32_t kFfnDFfn   = 140u;
static constexpr uint32_t kFfnExpert = 2u;
static constexpr float    kFfnWg     = 0.5f;
static constexpr float    kFfnWu     = -0.25f;
static constexpr float    kFfnWd     = 0.125f;

static float ffn_row_x(uint32_t m) { return 0.002f * (float)(1u + (m % 5u)); }

static constexpr uint32_t kMlpM      = 8u;
static constexpr uint32_t kMlpDModel = 16u;
static constexpr uint32_t kMlpDFfn   = 32u;
static constexpr float    kMlpEps    = 1.0e-6f;
static constexpr float    kMlpScale  = 1.0f;
static constexpr float    kMlpWg     = 0.0625f;
static constexpr float    kMlpWu     = -0.03125f;
static constexpr float    kMlpWd     = 0.0625f;

// final_norm SOP: 1-stage RmsNorm over the production hidden width. The SOP
// uses qwen27b::role::GdnNormScale at layer 0 and a [1, kHidden] scale vector.
static constexpr uint32_t kFnRows    = 8u;
static constexpr float    kFnEps     = 1.0e-6f;
static constexpr float    kFnScale   = 1.0f;

static const std::vector<SopCase>& AllCases()
{
    // Function-local static: the lambdas below run at first call, never at static
    // init, so this cannot race the REGISTER_SOP registrars.
    static const std::vector<SopCase> kCases = {

        // -------- ported from the Step-3 gates --------

        // Gate C's value oracle. Four stages over three registered SOPs, including
        // a RowStripe edge and a FullBarrier edge: proves SopFor drives the stage
        // lists, both M4 predicate shapes clear, and claimed scratch chains.
        //   TestA(+1 expert) -> TestB(+10,+100) -> FullBarrier(+10,+100) -> TestA(+1)
        SopCase{
            "chain",
            "multi-SOP program: RowStripe + FullBarrier edges, claimed-scratch chaining",
            {sop_test_node::TestA, sop_test_node::TestB, (BlockClass)5, sop_test_node::TestA},
            (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
            /*expert_hint=*/1u, /*tol=*/1e-5,
            /*setup=*/nullptr,
            UniformInput(TEST_INPUT_VALUE),
            ElementwiseOracle([](double x) { return x + 222.0; }),
        },

        // Gate F. The one case with genuinely different per-stage extents
        // (130x140 then 130x80) and three distinct weight regions.
        SopCase{
            "ffn",
            "GateUpSwiGLU->Down: per-stage extents, cross-extent RowStripe, Wg/Wu/Wd stamping",
            {(BlockClass)6},
            kFfnM, kFfnDModel,
            kFfnExpert, /*tol=*/1e-4,
            [](int gpu0) {
                return PokePackedWeights(gpu0, kFfnExpert,
                                         (size_t)kFfnDModel * kFfnDFfn,
                                         {kFfnWg, kFfnWu, kFfnWd});
            },
            [](const SopCase& c, std::vector<float>& in) {
                for (uint32_t m = 0; m < c.rows; m++) {
                    for (uint32_t k = 0; k < c.cols; k++) {
                        in[(size_t)m * c.cols + k] = ffn_row_x(m);
                    }
                }
            },
            [](const SopCase& c, const std::vector<float>& in, std::vector<float>& want) {
                // Closed form: every row is constant, so both GEMMs collapse to a
                // scalar multiply by the reduced dimension.
                for (uint32_t m = 0; m < c.rows; m++) {
                    const double x = (double)in[(size_t)m * c.cols];
                    const double g = (double)kFfnDModel * x * (double)kFfnWg;
                    const double u = (double)kFfnDModel * x * (double)kFfnWu;
                    const double h = (g / (1.0 + std::exp(-g))) * u;   // SiLU(g) * u
                    const double y = (double)kFfnDFfn * (double)kFfnWd * h;
                    for (uint32_t n = 0; n < c.cols; n++) want[(size_t)m * c.cols + n] = (float)y;
                }
            },
        },

        // Gate R. The stage-1 body declares n_inputs=2 and reads the SOP SOURCE
        // through ctx.in(1) — the transformer fork-join h = x + Mixer(x).
        SopCase{
            "residual",
            "fork-join inside one SOP: stage-1 body reads the SOP source via ctx.in(1)",
            {(BlockClass)7},
            (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
            /*expert_hint=*/1u, /*tol=*/1e-5,
            /*setup=*/nullptr,
            UniformInput(TEST_INPUT_VALUE),
            ElementwiseOracle([](double x) { return 2.0 * x + 10.0; }),
        },

        // -------- developer SOPs (models/sop/qwen3_6_27b_dense/) --------

        // The template. Copy models/sop/qwen3_6_27b_dense/example_sop.cu and this row.
        SopCase{
            "example",
            "template: 2-stage SOP over a ping-pong scratch, out = 2*in + 5",
            {qwen27b_sopdev::kExampleNodeKind},
            (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
            /*expert_hint=*/1u, /*tol=*/1e-5,
            /*setup=*/nullptr,
            UniformInput(TEST_INPUT_VALUE),
            ElementwiseOracle([](double x) { return 2.0 * x + 5.0; }),
        },

        SopCase{
            "mlp",
            "DenseWeight MLP: RmsNorm->GateUpSwiGLU(Wg,Wu)->DownAccum(Wd,residual)",
            {qwen27b_sopdev::kMlpGateTestNodeKind},
            kMlpM, kMlpDModel,
            /*expert_hint=*/1u, /*tol=*/1e-4,
            /*setup=*/nullptr,
            UniformInput(TEST_INPUT_VALUE),
            [](const SopCase& c, const std::vector<float>&, std::vector<float>& want) {
                const double v = (double)TEST_INPUT_VALUE;
                const double norm = v / std::sqrt(v * v + (double)kMlpEps) * kMlpScale;
                const double gate = (double)kMlpDModel * norm * kMlpWg;
                const double up = (double)kMlpDModel * norm * kMlpWu;
                const double hidden = (gate / (1.0 + std::exp(-gate))) * up;
                const double y = (double)kMlpDFfn * hidden * kMlpWd + v;
                std::fill(want.begin(), want.begin() + (size_t)c.rows * c.cols, (float)y);
            },
            []() {
                auto b = std::make_shared<DenseBundle>();
                b->values.resize(4u);
                b->tensors.resize(4u);
                b->values[0].assign(kMlpDModel, kMlpScale);
                b->values[1].assign((size_t)kMlpDModel * kMlpDFfn, kMlpWg);
                b->values[2].assign((size_t)kMlpDModel * kMlpDFfn, kMlpWu);
                b->values[3].assign((size_t)kMlpDFfn * kMlpDModel, kMlpWd);
                const WeightRole roles[4] = {qwen27b::role::MlpNormScale,
                                             qwen27b::role::MlpGate,
                                             qwen27b::role::MlpUp,
                                             qwen27b::role::MlpDown};
                const uint32_t dims[4][2] = {{kMlpDModel, 0u},
                                             {kMlpDModel, kMlpDFfn},
                                             {kMlpDModel, kMlpDFfn},
                                             {kMlpDFfn, kMlpDModel}};
                for (uint32_t i = 0u; i < 4u; i++) {
                    auto& t = b->tensors[i];
                    t.data = b->values[i].data();
                    t.binding.ref.layer_idx = 0u;
                    t.binding.ref.role = roles[i];
                    t.binding.ref.expert_id = WEIGHT_EXPERT_NONE;
                    TensorDesc& td = t.binding.desc;
                    td.dtype = DType::F32;
                    td.shape.rank = i == 0u ? 1u : 2u;
                    td.shape.dim[0] = dims[i][0];
                    td.shape.dim[1] = dims[i][1];
                    td.stride.dim[0] = i == 0u ? 1u : dims[i][1];
                    td.stride.dim[1] = i == 0u ? 0u : 1u;
                    td.nbytes = (uint64_t)b->values[i].size() * sizeof(float);
                }
                return b;
            },
        },

        SopCase{
            "gdn",
            "GDN 7-stage reduced-width prefill against shared PyTorch golden",
            {qwen27b::gdn_e2e::kNodeKind},
            qwen27b::gdn_e2e::kRows, qwen27b::gdn_e2e::kHidden,
            /*expert_hint=*/1u, /*tol=*/3e-4,
            /*setup=*/nullptr,
            [](const SopCase&, std::vector<float>& in) {
                const auto& x = LoadGdnGolden().at("x");
                std::copy(x.f32(), x.f32() + x.numel(), in.begin());
            },
            [](const SopCase&, const std::vector<float>&, std::vector<float>& want) {
                const auto& expected = LoadGdnGolden().at("expected");
                std::copy(expected.f32(), expected.f32() + expected.numel(), want.begin());
            },
            []() { return BuildGdnDenseWeights(); },
        },

        SopCase{
            "fa",
            "DenseWeight FA 5-stage reduced-width prefill against shared PyTorch golden",
            {qwen27b::fa_e2e::kNodeKind},
            qwen27b::fa_e2e::kRows, qwen27b::fa_e2e::kHidden,
            /*expert_hint=*/1u, /*tol=*/3e-4,
            /*setup=*/nullptr,
            [](const SopCase&, std::vector<float>& in) {
                const auto& x = LoadFaGolden().at("x");
                std::copy(x.f32(), x.f32() + x.numel(), in.begin());
            },
            [](const SopCase&, const std::vector<float>&, std::vector<float>& want) {
                const auto& expected = LoadFaGolden().at("expected");
                std::copy(expected.f32(), expected.f32() + expected.numel(), want.begin());
            },
            []() { return BuildFaDenseWeights(); },
        },

        SopCase{
            "final_norm",
            "model-wide final RMSNorm (1-stage, full hidden width)",
            {qwen27b::node::FinalNorm},
            kFnRows, qwen27b::kHidden,
            /*expert_hint=*/1u, /*tol=*/1e-4,
            /*setup=*/nullptr,
            UniformInput(TEST_INPUT_VALUE),
            [](const SopCase& c, const std::vector<float>&, std::vector<float>& want) {
                const double v = (double)TEST_INPUT_VALUE;
                const double norm = v / std::sqrt(v * v + (double)kFnEps) * (double)kFnScale;
                std::fill(want.begin(), want.begin() + (size_t)c.rows * c.cols, (float)norm);
            },
            []() {
                auto b = std::make_shared<DenseBundle>();
                b->values.resize(1u);
                b->tensors.resize(1u);
                b->values[0].assign((size_t)qwen27b::kHidden, kFnScale);
                auto& t = b->tensors[0];
                t.data = b->values[0].data();
                t.binding.ref.layer_idx = 0u;
                t.binding.ref.role = qwen27b::role::GdnNormScale;
                t.binding.ref.expert_id = WEIGHT_EXPERT_NONE;
                TensorDesc& td = t.binding.desc;
                td.dtype = DType::F32;
                td.shape.rank = 2u;
                td.shape.dim[0] = 1u;
                td.shape.dim[1] = qwen27b::kHidden;
                td.stride.dim[0] = qwen27b::kHidden;
                td.stride.dim[1] = 1u;
                td.nbytes = (uint64_t)b->values[0].size() * sizeof(float);
                return b;
            },
        },
    };
    return kCases;
}

// ---------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------

static int g_pass = 0, g_fail = 0;

static void report(const char* name, const char* blurb, bool ok)
{
    std::printf("  [%s] %-12s %s\n", ok ? "PASS" : "FAIL", name, blurb);
    if (ok) g_pass++; else g_fail++;
}

// One step per node kind, running straight through; the last step terminates and
// claims its sink from the host-output pool so FetchResult sees it.
static SetProgramPayload BuildProgram(const std::vector<BlockClass>& kinds)
{
    std::vector<Step> steps(kinds.size());
    for (size_t i = 0; i < kinds.size(); i++) {
        steps[i].node_kind = kinds[i];
        steps[i].layer_idx = (uint16_t)i;
        steps[i].next_pc   = (uint32_t)((i + 1u < kinds.size()) ? i + 1u : i);
        steps[i].flags     = 0u;
    }
    steps.back().flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    tapid::PipelineBuilder bld;
    bld.set_entry_pc(0).add_flat_tail(steps.data(), (uint8_t)steps.size());
    return bld.build();
}

// --- `--dump-graph` — what set_program would install, without a GPU ---------
//
// The graph is the acquisition authority: a list with jobs whose deps never
// reach zero is a hang, and a list whose n_jobs_expected is wrong at this
// batch's row count is a wrong answer. Both are decided here, at load, from
// the SOP and the tile strategies alone — so both are inspectable here, with
// no scheduler, no devices and no weights.
//
// `rows` is the batch shape to evaluate ListJobsExpected at; the TEMPLATE is
// always built at the carrier envelope, which is exactly the distinction that
// makes a row-group suffix go to zero jobs.
static void DumpCaseGraph(const SopCase& c, uint32_t rows)
{
    std::printf("=== %s — load-time graph (template at %u rows x %u cols, "
                "evaluated at %u rows) ===\n",
                c.name, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP, rows);

    ProgramUnroll unroll;
    const HostCommandResult vr =
        ValidateAndUnrollProgram(BuildProgram(c.steps), unroll);
    if (vr != HostCommandResult::Ok) {
        std::printf("  payload validation REJECTED (result %u)\n", (uint32_t)vr);
        return;
    }

    tapid::graph::GraphProgramHost g;
    const tapid::graph::GraphBuildStatus gs = tapid::graph::BuildGraphProgram(
        unroll, (uint32_t)N_ROWS_BUFFER, (uint32_t)TOKEN_COL_CAP, &g,
        (uint32_t)MAX_DEVICES);
    if (gs != tapid::graph::GraphBuildStatus::Ok) {
        std::printf("  graph build REJECTED (status %u) — set_program would "
                    "refuse this program\n", (uint32_t)gs);
        return;
    }
    std::printf("  %zu node(s), %zu list(s), %zu edge(s), entry_pc %u\n",
                g.nodes.size(), g.lists.size(), g.succ_pool.size(), g.entry_pc);

    for (size_t pc = 0; pc < g.nodes.size(); pc++) {
        const tapid::graph::GraphNodeTemplate& n = g.nodes[pc];
        std::printf("  pc %zu  kind %u  layer %u  lists [%u,%u)  edges [%u,%u)  "
                    "slabs %u\n",
                    pc, (uint32_t)n.node_kind, (uint32_t)n.layer_idx,
                    n.list_off, n.list_off + n.list_count,
                    n.succ_off, n.succ_off + n.succ_count, (uint32_t)n.n_slabs);
        std::printf("    %-6s %-5s %-5s %-5s %-5s  %-9s %-9s %-6s  %-4s %s\n",
                    "tmpl", "stage", "row", "col", "deps",
                    "tile r x c", "compl r x c", "jobs", "slot", "flags");
        for (uint32_t i = 0; i < n.list_count; i++) {
            const tapid::graph::ListTemplate& t = g.lists[n.list_off + i];
            const uint32_t expected = tapid::graph::ListJobsExpected(
                t, rows, (uint32_t)TOKEN_COL_CAP);
            char flags[64];
            std::snprintf(flags, sizeof(flags), "%s%s%s",
                          (t.flags & tapid::graph::kListRootFlag) ? "root " : "",
                          (t.flags & tapid::graph::kListTerminalFlag) ? "term " : "",
                          (t.flags & tapid::graph::kListColsFromInput) ? "cols-from-input" : "");
            std::printf("    %-6u %-5u %-5u %-5u %-5u  %4u x %-4u %4u x %-4u %-6u  "
                        "%u/%u/%u %s\n",
                        (uint32_t)t.tmpl_id, (uint32_t)t.stage_idx,
                        (uint32_t)t.row_group, (uint32_t)t.col_group,
                        (uint32_t)t.n_deps,
                        (uint32_t)t.plan.tile_rows, (uint32_t)t.plan.tile_cols,
                        (uint32_t)t.plan.completion_rows,
                        (uint32_t)t.plan.completion_cols,
                        expected,
                        (uint32_t)t.input_slot, (uint32_t)t.output_slot,
                        (uint32_t)t.residual_slot, flags);
            if (t.n_succ != 0u) {
                std::printf("           succ:");
                for (uint32_t e = 0; e < t.n_succ; e++) {
                    std::printf(" %u", (uint32_t)g.succ_pool[t.succ_off + e]);
                }
                std::printf("\n");
            }
        }
    }

    // The one property that turns a topology into a hang: after zero-job lists
    // retire at init and propagate, every list that still owes work must become
    // reachable. Replay InitBatch's cascade exactly — a jobless list retires
    // whatever its deps say, because it will never run a job for anyone to wait
    // on — and then discharge the live lists in topological order.
    std::vector<uint32_t> deps(g.lists.size());
    std::vector<uint32_t> expected(g.lists.size());
    for (size_t i = 0; i < g.lists.size(); i++) {
        deps[i] = g.lists[i].n_deps;
        expected[i] = tapid::graph::ListJobsExpected(
            g.lists[i], rows, (uint32_t)TOKEN_COL_CAP);
    }
    std::vector<uint8_t> retired(g.lists.size(), 0u);
    auto discharge = [&](size_t i) {
        retired[i] = 1u;
        const tapid::graph::ListTemplate& t = g.lists[i];
        for (uint32_t e = 0; e < t.n_succ; e++) {
            const uint32_t sidx = g.succ_pool[t.succ_off + e];
            if (sidx < deps.size() && deps[sidx] != 0u) deps[sidx]--;
        }
    };
    // InitBatch: one ascending pass, because a successor index always exceeds
    // its source.
    uint32_t n_zero = 0u;
    for (size_t i = 0; i < g.lists.size(); i++) {
        if (expected[i] != 0u) continue;
        discharge(i);
        n_zero++;
    }
    // Execution: a live list runs once its deps reach zero.
    uint32_t n_run = 0u;
    bool progress = true;
    while (progress) {
        progress = false;
        for (size_t i = 0; i < g.lists.size(); i++) {
            if (retired[i] || deps[i] != 0u) continue;
            discharge(i);
            n_run++;
            progress = true;
        }
    }
    uint32_t blocked = 0u;
    for (size_t i = 0; i < g.lists.size(); i++) {
        if (retired[i]) continue;
        std::printf("  ** list %zu (stage %u row %u) owes %u job(s) and still "
                    "has %u undischarged dep(s) — DEADLOCK\n",
                    i, (uint32_t)g.lists[i].stage_idx,
                    (uint32_t)g.lists[i].row_group, expected[i], deps[i]);
        blocked++;
    }
    std::printf("  at %u rows: %u jobless list(s) retired at init, %u list(s) "
                "run, %s\n", rows, n_zero, n_run,
                blocked == 0u ? "every list reachable"
                              : "UNREACHABLE LISTS ABOVE");
}

static bool RunCase(HostScheduler& s, const SopCase& c, int gpu0, uint64_t req_id)
{
    if (c.setup && !c.setup(gpu0)) {
        std::printf("    (%s: setup failed — weights not staged, oracle would be meaningless)\n",
                    c.name);
        return false;
    }

    // Keep host storage alive through FetchResult: the explicit convenience
    // API enqueues H2D copies before returning from its event wait.
    std::shared_ptr<DenseBundle> dense;
    if (c.dense_setup) {
        dense = c.dense_setup();
        if (!dense || dense->tensors.empty()) {
            std::printf("    (%s: dense weight fixture is missing/invalid)\n",
                        c.name);
            return false;
        }
        for (uint32_t logical_id = 0u;
             logical_id < s.active_device_count(); logical_id++) {
            const tapid::HostWeightPoolDesc desc{
                dense->tensors.data(), (uint32_t)dense->tensors.size(),
                1ull << logical_id};
            std::string error;
            if (!s.BindDenseWeightsFromHost(
                    (int)logical_id, desc, std::chrono::milliseconds(10000),
                    &error)) {
                std::printf("    (%s: bind_weights_from_host failed on logical "
                            "gpu %u: %s)\n",
                            c.name, logical_id, error.c_str());
                return false;
            }
        }
    }

    const HostCommandResult r =
        s.set_program(BuildProgram(c.steps), std::chrono::milliseconds(10000));
    if (r != HostCommandResult::Ok) {
        std::printf("    (%s: set_program rejected the program — is every node kind "
                    "REGISTER_SOP'd, and does its declared demand fit N_WORK_SLABS=%u?)\n",
                    c.name, (unsigned)N_WORK_SLABS);
        return false;
    }

    const size_t n_elements = (size_t)c.rows * c.cols;
    std::vector<float> in(n_elements, 0.0f);
    c.make_input(c, in);
    s.SubmitToken(req_id, in.data(), in.size(), c.rows, c.cols, c.expert_hint);

    TensorResult out = s.FetchResult(req_id, std::chrono::milliseconds(120000));
    if (out.size() != n_elements) {
        std::printf("    (%s: no result / timeout, size=%zu — the daemons printed the "
                    "refusal reason above if there was one)\n", c.name, out.size());
        return false;
    }

    std::vector<float> want((size_t)c.rows * c.cols, 0.0f);
    c.expect(c, in, want);

    double max_err = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < want.size(); i++) {
        const double err = std::fabs((double)out[i] - (double)want[i]);
        if (err > max_err) { max_err = err; worst = i; }
    }
    const bool ok = max_err <= c.tol;
    if (!ok) {
        std::printf("    (%s: row %zu col %zu got %f want %f; max|err| = %.3e > tol %.3e)\n",
                    c.name, worst / c.cols, worst % c.cols,
                    out[worst], want[worst], max_err, c.tol);
    } else {
        std::printf("    %s oracle max|err| = %.3e over %ux%u\n",
                    c.name, max_err, c.rows, c.cols);
    }
    return ok;
}

int main(int argc, char** argv)
{
    std::vector<std::string> selected;
    std::string profile_bin_path;
    bool dump_graph = false;
    int gpu_ids[MAX_DEVICES];
    int gi = 0;

    for (int a = 1; a < argc; a++) {
        const std::string arg = argv[a];
        if (arg == "--list") {
            for (const SopCase& c : AllCases()) {
                std::printf("%-12s %s\n", c.name, c.blurb);
            }
            return 0;
        }
        if (arg == "--profile-bin" && a + 1 < argc) {
            profile_bin_path = argv[++a];
            continue;
        }
        if (arg == "--dump-graph") { dump_graph = true; continue; }
        // A bare integer is a GPU id; anything else is a case selector.
        if (!arg.empty() && arg.find_first_not_of("0123456789") == std::string::npos) {
            if (gi < (int)MAX_DEVICES) gpu_ids[gi++] = std::atoi(arg.c_str());
        } else {
            selected.push_back(arg);
        }
    }

    // Host-only: no scheduler, no devices, no weights.
    if (dump_graph) {
        for (const SopCase& c : AllCases()) {
            if (!selected.empty()) {
                bool want = false;
                for (const std::string& sel : selected) if (sel == c.name) want = true;
                if (!want) continue;
            }
            DumpCaseGraph(c, c.rows);
        }
        return 0;
    }

    // Preserve the historical no-argument four-GPU gate. Explicit ids remain
    // the supported way to request a smaller active topology.
    if (gi == 0) {
        for (int id = 0; id < (int)MAX_DEVICES; id++) gpu_ids[gi++] = id;
    }

    std::printf("=== sop_gate_test — registered-SOP acceptance "
                "(%d active device%s) ===\n", gi, gi == 1 ? "" : "s");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < gi) {
        std::printf("  [SKIP] needs %d CUDA device(s) (found %d).\n", gi, ndev);
        return 0;
    }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)gi, /*synthetic_experts=*/true)) {
        std::printf("  [FAIL] HostScheduler::Initialize (+ InitRegistries per device)\n");
        std::printf("         A duplicate SOP id or an invalid descriptor fails here — the\n");
        std::printf("         registrar prints which one above.\n");
        return 1;
    }
    scheduler.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

#ifdef TAPID_TEST_CORE_PROFILE
    if (!profile_bin_path.empty()) {
        scheduler.ResetAgentCoreProfile(gpu_ids[0], CoreProfileMode::SampledEvents);
    }
#endif

    uint64_t req_id = 0x5090'0000ull;
    for (const SopCase& c : AllCases()) {
        if (!selected.empty()) {
            bool want = false;
            for (const std::string& s : selected) if (s == c.name) want = true;
            if (!want) continue;
        }
        report(c.name, c.blurb, RunCase(scheduler, c, gpu_ids[0], req_id++));
    }

#ifdef TAPID_TEST_CORE_PROFILE
    if (!profile_bin_path.empty()) {
        CoreProfile snapshot{};
        scheduler.ReadAgentCoreProfile(gpu_ids[0], snapshot);
        std::ofstream out(profile_bin_path, std::ios::binary | std::ios::trunc);
        if (out) {
            out.write(reinterpret_cast<const char*>(&snapshot), sizeof(snapshot));
            std::printf("  [profile] wrote %zu bytes to %s (schema v%u)\n",
                        sizeof(snapshot), profile_bin_path.c_str(),
                        (unsigned)snapshot.schema_version);
        } else {
            std::printf("  [profile] FAILED to open %s for write\n",
                        profile_bin_path.c_str());
        }
    }
#endif

    scheduler.Shutdown();

    if (g_pass + g_fail == 0) {
        std::printf("\nNO CASES SELECTED — run --list to see the wired names.\n");
        return 2;
    }
    std::printf("\n%s  %d passed, %d failed\n",
                g_fail == 0 ? "ALL PASS" : "FAILED", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
