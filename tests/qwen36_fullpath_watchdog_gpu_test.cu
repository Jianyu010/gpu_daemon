// Full-path GPU watchdog for the Qwen3.6 RMSNorm vertical slice.
//
// Unlike qwen36_rmsnorm_gpu_test (a WorkerBody micro test), this binary drives:
//   Initialize -> LaunchAll -> load_model(DenseWeight + set_program)
//   -> feed -> RowStripe1D/RMSNorm twice -> gather -> CPU oracle
// and then verifies the scheduler-lifetime cold-load guard from two facades.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"
#include "host_scheduler.cuh"
#include "tapid/layer_shape.cuh"
#include "tapid/runtime_api.cuh"
#include "tapid/weights.cuh"

#include "qwen36_ids.cuh"
#include "qwen36_profile.cuh"

namespace {

struct QwenSliceParams {
    uint16_t node_kind;
};

uint8_t QwenSliceBody(const void* params, const tapid::Placement& /*placement*/,
                      Step* out_steps, uint8_t cap)
{
    const QwenSliceParams* p = static_cast<const QwenSliceParams*>(params);
    if (p == nullptr || cap < 1u) return 0u;
    Step st{};
    st.node_kind = static_cast<BlockClass>(p->node_kind);
    st.layer_idx = 0u;
    st.next_pc = 0u;  // load_model patches the repeated body.
    st.flags = 0u;
    out_steps[0] = st;
    return 1u;
}

tapid::BoundaryBudget QwenSliceBudget(const void* /*params*/,
                                      const tapid::Placement& /*placement*/)
{
    tapid::BoundaryBudget b{};
    b.dispatch_recv_ring_depth = 1u;
    b.combine_recv_ring_depth = 1u;
    b.carve_out_slabs = 0u;
    b.declared_reserve_peak_hint = 2u;
    return b;
}

int g_pass = 0;
int g_fail = 0;

void Report(const char* name, bool ok)
{
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) ++g_pass;
    else ++g_fail;
}

void ApplyRmsNormOracle(std::vector<double>& values,
                        const std::vector<float>& scale)
{
    double square_sum = 0.0;
    for (double value : values) square_sum += value * value;
    const double inv_rms = 1.0 / std::sqrt(
        square_sum / static_cast<double>(values.size()) +
        static_cast<double>(qwen36::kRmsNormEpsilon));
    for (size_t i = 0u; i < values.size(); ++i) {
        values[i] = values[i] * inv_rms * static_cast<double>(scale[i]);
    }
}

}  // namespace

REGISTER_LAYER_SHAPE(qwen36_slice_input_norm, qwen36::RmsNormSliceShape,
                     QwenSliceBody, QwenSliceBudget);

int main(int argc, char** argv)
{
    std::printf("qwen36_fullpath_watchdog_gpu_test:\n");

    int visible_devices = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&visible_devices);
    if (count_status != cudaSuccess || visible_devices < static_cast<int>(N_DEVICES)) {
        std::printf("qwen36_fullpath_watchdog_gpu_test: SKIP "
                    "(needs %zu distinct CUDA devices, visible=%d, status=%s)\n",
                    N_DEVICES, visible_devices, cudaGetErrorString(count_status));
        return 0;
    }

    int gpu_ids[N_DEVICES];
    for (int i = 0; i < static_cast<int>(N_DEVICES); ++i) gpu_ids[i] = i;
    const int supplied = std::min(argc - 1, static_cast<int>(N_DEVICES));
    for (int i = 0; i < supplied; ++i) gpu_ids[i] = std::atoi(argv[i + 1]);
    bool ids_valid = true;
    for (int i = 0; i < static_cast<int>(N_DEVICES); ++i) {
        ids_valid = ids_valid && gpu_ids[i] >= 0 && gpu_ids[i] < visible_devices;
        for (int j = 0; j < i; ++j) ids_valid = ids_valid && gpu_ids[i] != gpu_ids[j];
    }
    if (!ids_valid) {
        std::fprintf(stderr, "qwen36_fullpath_watchdog_gpu_test: GPU ids must be "
                             "valid and distinct\n");
        return 1;
    }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids)) {
        Report("W0 HostScheduler::Initialize", false);
        return 1;
    }
    scheduler.LaunchAll();
    Report("W0 HostScheduler::Initialize + LaunchAll", true);

    tapid::TapidRuntime runtime(scheduler);

    constexpr uint32_t kWidth = qwen36::kHiddenSize;
    static_assert(N_DEVICES >= 1u && N_DEVICES <= 64u,
                  "DenseWeight device_mask supports 1..64 logical devices");
    const uint64_t all_device_mask =
        std::numeric_limits<uint64_t>::max() >> (64u - N_DEVICES);

    std::vector<float> input_scale(kWidth);
    std::vector<float> final_scale(kWidth);
    for (uint32_t c = 0u; c < kWidth; ++c) {
        input_scale[c] = 0.80f + 0.30f * static_cast<float>(c) / kWidth;
        final_scale[c] = 0.90f + 0.20f * static_cast<float>((c * 17u) % kWidth) / kWidth;
    }

    tapid::DenseWeightHostTensor tensors[2]{};
    tensors[0].ref.layer_idx = 0u;
    tensors[0].ref.role = WeightRole::InputNorm;
    tensors[0].ref.expert_id = WEIGHT_EXPERT_NONE;
    tensors[0].data = input_scale.data();
    tensors[0].nbytes = static_cast<uint64_t>(kWidth) * sizeof(float);
    tensors[0].dtype = DType::F32;
    tensors[0].shape.rank = 1u;
    tensors[0].shape.dim[0] = kWidth;
    tensors[0].device_mask = all_device_mask;

    tensors[1].ref.layer_idx = WEIGHT_LAYER_GLOBAL;
    tensors[1].ref.role = WeightRole::FinalNorm;
    tensors[1].ref.expert_id = WEIGHT_EXPERT_NONE;
    tensors[1].data = final_scale.data();
    tensors[1].nbytes = static_cast<uint64_t>(kWidth) * sizeof(float);
    tensors[1].dtype = DType::F32;
    tensors[1].shape.rank = 1u;
    tensors[1].shape.dim[0] = kWidth;
    tensors[1].device_mask = all_device_mask;

    QwenSliceParams params{static_cast<uint16_t>(qwen36::InputNormNode)};
    tapid::LayerShapeRef layer_ref{
        qwen36::RmsNormSliceShape, 1u, static_cast<const void*>(&params)};
    tapid::Placement placement{
        static_cast<uint32_t>(N_DEVICES),
        static_cast<uint32_t>(N_LOCAL_EXPERT_PER_DEVICE)};
    tapid::DenseWeightSet dense_weights{tensors, 2u};
    tapid::ModelManifest manifest{
        "/dev/null", "qwen36_rmsnorm_slice", &layer_ref, 1u, placement,
        qwen36::FinalNormNode, dense_weights};

    const tapid::ModelHandle model = runtime.load_model(
        manifest, std::chrono::milliseconds(30000));
    Report("W1 load_model installs two DenseWeights + program", model.valid);
    Report("W2 scheduler state is Installed", scheduler.IsDenseLoadInstalled());
    if (!model.valid) {
        scheduler.Shutdown();
        std::printf("  %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }

    std::vector<float> input(kWidth);
    std::vector<double> expected(kWidth);
    for (uint32_t c = 0u; c < kWidth; ++c) {
        input[c] = std::sin(0.0019f * static_cast<float>(c + 1u)) +
                   std::cos(0.0007f * static_cast<float>(c + 3u));
        expected[c] = static_cast<double>(input[c]);
    }
    ApplyRmsNormOracle(expected, input_scale);
    ApplyRmsNormOracle(expected, final_scale);

    tapid::InputBatch batch{input.data(), input.size(), 0u, 1u};
    const tapid::RequestHandle request = runtime.feed(batch);
    Report("W3 feed returns a valid handle", request.valid);
    const tapid::OutputBatch output = runtime.gather(
        request, std::chrono::milliseconds(30000));
    Report("W3 gather completes", output.ok);

    double max_abs = 0.0;
    double max_rel = 0.0;
    bool numeric_ok = output.ok && output.payload.size() >= kWidth;
    for (uint32_t c = 0u; numeric_ok && c < kWidth; ++c) {
        const double got = static_cast<double>(output.payload[c]);
        const double abs_err = std::abs(got - expected[c]);
        const double rel_err = abs_err / std::max(1.0e-8, std::abs(expected[c]));
        max_abs = std::max(max_abs, abs_err);
        max_rel = std::max(max_rel, rel_err);
    }
    numeric_ok = numeric_ok && max_abs <= 5.0e-4 && max_rel <= 5.0e-4;
    std::printf("    two-RMSNorm oracle max_abs=%.8g max_rel=%.8g\n",
                max_abs, max_rel);
    Report("W4 full-path payload matches float64 two-RMSNorm oracle", numeric_ok);

    const bool token_ok = output.ok && output.token_ids.size() == 1u &&
        output.token_ids[0].seq_id == request.request_id &&
        output.token_ids[0].pos == 0u && output.token_ids[0].seq_rows == 1u;
    Report("W4 TokenId sidecar preserves request identity", token_ok);

    tapid::DenseWeightSet empty_dense{nullptr, 0u};
    tapid::ModelManifest followup{
        "/dev/null", "qwen36_program_only_followup", &layer_ref, 1u, placement,
        qwen36::FinalNormNode, empty_dense};
    const tapid::ModelHandle same_facade = runtime.load_model(
        followup, std::chrono::milliseconds(30000));
    Report("W5 same-facade program-only follow-up is rejected", !same_facade.valid);

    tapid::TapidRuntime fresh_facade(scheduler);
    const tapid::ModelHandle new_facade = fresh_facade.load_model(
        followup, std::chrono::milliseconds(30000));
    Report("W5 fresh facade cannot bypass Installed state", !new_facade.valid);
    Report("W6 contract rejects leave Installed, not Poisoned",
           scheduler.IsDenseLoadInstalled() && !scheduler.IsDenseLoadPoisoned());

    scheduler.Shutdown();
    Report("W7 HostScheduler::Shutdown", true);

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
