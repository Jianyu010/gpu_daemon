// DenseWeight binding gate: borrowed device ownership, descriptor resolution,
// malformed-reference rejection, and the post-LaunchAll publication hazard.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

#include "core/shared/data_substrate.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "tapid/runtime_api.cuh"
#include "tapid/weights.cuh"
#include "tapid/weights_host.cuh"

namespace {

struct DeviceProbe {
    TensorDesc matrix_desc{};
    TensorDesc up_desc{};
    TensorDesc scale_desc{};
    TensorDesc missing_desc{};
    float values[6]{};
};

__global__ void ProbeDenseWeights(WeightRef matrix_ref, WeightRef up_ref,
                                  WeightRef scale_ref, WeightRef missing_ref,
                                  DeviceProbe* out)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    out->matrix_desc = ResolveWeight(matrix_ref);
    out->up_desc = ResolveWeight(up_ref);
    out->scale_desc = ResolveWeight(scale_ref);
    out->missing_desc = ResolveWeight(missing_ref);
    const WeightPool pool = *d_config.weight_pool;
    const char* base = static_cast<const char*>(pool.base);
    const float* matrix = reinterpret_cast<const float*>(base + out->matrix_desc.offset_bytes);
    const float* up = reinterpret_cast<const float*>(base + out->up_desc.offset_bytes);
    const float* scale = reinterpret_cast<const float*>(base + out->scale_desc.offset_bytes);
    out->values[0] = matrix[0]; out->values[1] = matrix[5];
    out->values[2] = up[0];     out->values[3] = up[5];
    out->values[4] = scale[0];  out->values[5] = scale[2];
}

int g_pass = 0;
int g_fail = 0;

void Report(const char* name, bool ok)
{
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    ok ? ++g_pass : ++g_fail;
}

WeightRef MakeRef(uint16_t layer, WeightRole role)
{
    WeightRef ref{};
    ref.layer_idx = layer;
    ref.role = role;
    ref.expert_id = WEIGHT_EXPERT_NONE;
    ref.shard_id = 0u;
    return ref;
}

tapid::HostWeightBinding MakeHostTensor(
    WeightRef ref, const float* data, uint32_t rows, uint32_t cols)
{
    tapid::HostWeightBinding out{};
    out.data = data;
    out.binding.ref = ref;
    TensorDesc& tensor = out.binding.desc;
    tensor.dtype = DType::F32;
    tensor.shape.rank = rows == 1u ? 1u : 2u;
    tensor.shape.dim[0] = rows == 1u ? cols : rows;
    if (rows != 1u) tensor.shape.dim[1] = cols;
    tensor.stride.dim[0] = rows == 1u ? 1u : cols;
    if (rows != 1u) tensor.stride.dim[1] = 1u;
    tensor.nbytes = (uint64_t)rows * cols * sizeof(float);
    return out;
}

}  // namespace

int main()
{
    std::printf("denseweight_gpu_test:\n");
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count < 1) {
        std::printf("denseweight_gpu_test: SKIP (visible=%d, status=%s)\n",
                    device_count, cudaGetErrorString(status));
        return 0;
    }

    const WeightRef matrix_ref = MakeRef(3u, qwen27b::role::MlpGate);
    const WeightRef up_ref = MakeRef(3u, qwen27b::role::MlpUp);
    const WeightRef scale_ref = MakeRef(3u, qwen27b::role::NormScale);
    const WeightRef missing_ref = MakeRef(3u, qwen27b::role::MlpDown);
    const float matrix[6] = {1.25f, -2.0f, 3.5f, 4.25f, 5.0f, -6.75f};
    const float up[6] = {-0.75f, 2.25f, 1.0f, -3.5f, 6.0f, 7.25f};
    const float scale[3] = {0.5f, 1.5f, 2.5f};
    tapid::HostWeightBinding host_tensors[3] = {
        MakeHostTensor(matrix_ref, matrix, 2u, 3u),
        MakeHostTensor(up_ref, up, 2u, 3u),
        MakeHostTensor(scale_ref, scale, 1u, 3u),
    };
    const tapid::HostWeightPoolDesc host_desc{host_tensors, 3u, 1ull};

    tapid::WeightPoolPlan plan;
    std::string error;
    const bool plan_ok = tapid::BuildHostWeightPlan(host_desc, 0u, plan, &error);
    Report("P1 host plan accepts three valid tensors", plan_ok);
    Report("P2 plan uses aligned, non-overlapping offsets",
           plan_ok && plan.tensors.size() == 3u &&
               plan.tensors[0].binding.desc.offset_bytes == 0u &&
               plan.tensors[1].binding.desc.offset_bytes == DENSE_WEIGHT_ALIGNMENT &&
               plan.tensors[2].binding.desc.offset_bytes == 2u * DENSE_WEIGHT_ALIGNMENT &&
               plan.used_bytes == 3u * DENSE_WEIGHT_ALIGNMENT);
    Report("P3 contiguous row-major strides are preserved",
           plan_ok && plan.tensors[0].binding.desc.stride.dim[0] == 3u &&
               plan.tensors[0].binding.desc.stride.dim[1] == 1u &&
               plan.tensors[2].binding.desc.stride.dim[0] == 1u);

    StageDirective packed_stage{};
    packed_stage.params.weights.weight_roles = tapid::PackDenseWeightRoles(
        qwen27b::role::MlpGate, qwen27b::role::MlpUp);
    Report("P4 named role word preserves descriptor order",
           tapid::DenseWeightStageRoleSlot(packed_stage, 0u) ==
                   (uint32_t)qwen27b::role::MlpGate &&
               tapid::DenseWeightStageRoleSlot(packed_stage, 1u) ==
                   (uint32_t)qwen27b::role::MlpUp);

    tapid::HostWeightBinding duplicate[2] = {host_tensors[0], host_tensors[0]};
    Report("P5 duplicate logical WeightRef is rejected",
           !tapid::BuildHostWeightPlan({duplicate, 2u, 1ull}, 0u, plan, &error));
    tapid::HostWeightBinding malformed = host_tensors[0];
    malformed.binding.ref.layer_idx = (uint16_t)MAX_LAYERS;
    Report("P6 out-of-range layer is rejected",
           !tapid::BuildHostWeightPlan({&malformed, 1u, 1ull}, 0u, plan, &error));
    malformed = host_tensors[0];
    malformed.binding.ref.expert_id = 0u;
    Report("P7 expert-tagged dense reference is rejected",
           !tapid::BuildHostWeightPlan({&malformed, 1u, 1ull}, 0u, plan, &error));
    Report("P8 device_mask exclusion is rejected",
           !tapid::BuildHostWeightPlan({host_tensors, 3u, 2ull}, 0u, plan, &error));

    uint16_t bf16_bits[6]{};
    tapid::HostWeightBinding bf16_tensor = host_tensors[0];
    bf16_tensor.data = bf16_bits;
    bf16_tensor.binding.desc.dtype = DType::BF16;
    bf16_tensor.binding.desc.nbytes = sizeof(bf16_bits);
    Report("P9 BF16 tensor bytes are validated from dtype and shape",
           tapid::BuildHostWeightPlan({&bf16_tensor, 1u, 1ull}, 0u, plan, &error) &&
               plan.tensors[0].binding.desc.dtype == DType::BF16);
    bf16_tensor.binding.desc.nbytes = sizeof(matrix);
    Report("P10 BF16 tensor with F32-sized storage is rejected",
           !tapid::BuildHostWeightPlan({&bf16_tensor, 1u, 1ull}, 0u, plan, &error));
    bf16_tensor.binding.desc.dtype = DType::F16;
    bf16_tensor.binding.desc.nbytes = sizeof(bf16_bits);
    Report("P11 unsupported DenseWeight dtype is rejected",
           !tapid::BuildHostWeightPlan({&bf16_tensor, 1u, 1ull}, 0u, plan, &error));

    const int gpu_id = 0;
    HostScheduler scheduler;
    if (!scheduler.Initialize(&gpu_id, 1u, false)) {
        Report("G0 single-GPU scheduler initializes", false);
        return 1;
    }
    Report("G0 single-GPU scheduler initializes", true);
    tapid::TapidRuntime runtime(scheduler);

    void* arena = nullptr;
    const uint64_t arena_bytes = 3u * DENSE_WEIGHT_ALIGNMENT;
    status = cudaMalloc(&arena, (size_t)arena_bytes);
    if (status == cudaSuccess) status = cudaMemset(arena, 0xA5, (size_t)arena_bytes);
    if (status == cudaSuccess) status = cudaMemcpy(static_cast<char*>(arena), matrix,
                                                    sizeof(matrix), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(static_cast<char*>(arena) + DENSE_WEIGHT_ALIGNMENT,
                                                    up, sizeof(up), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(static_cast<char*>(arena) + 2u * DENSE_WEIGHT_ALIGNMENT,
                                                    scale, sizeof(scale), cudaMemcpyHostToDevice);
    tapid::WeightBinding device_bindings[3]{};
    for (uint32_t i = 0u; i < 3u; i++) device_bindings[i] = host_tensors[i].binding;
    device_bindings[0].desc.offset_bytes = 0u;
    device_bindings[1].desc.offset_bytes = DENSE_WEIGHT_ALIGNMENT;
    device_bindings[2].desc.offset_bytes = 2u * DENSE_WEIGHT_ALIGNMENT;
    const tapid::WeightPoolDesc device_desc{
        arena, arena_bytes, device_bindings, 3u, 1ull};
    error.clear();
    const bool bound = status == cudaSuccess && runtime.bind_weights(0, device_desc);
    Report("G1 public borrowed-device bind_weights door works before launch",
           bound && runtime.weights_bound() && scheduler.IsDenseWeightBound(0));

    DeviceProbe* device_probe = nullptr;
    DeviceProbe host_probe{};
    if (bound) status = cudaMalloc(&device_probe, sizeof(DeviceProbe));
    if (status == cudaSuccess) {
        ProbeDenseWeights<<<1, 1>>>(matrix_ref, up_ref, scale_ref, missing_ref, device_probe);
        status = cudaDeviceSynchronize();
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(&host_probe, device_probe, sizeof(DeviceProbe), cudaMemcpyDeviceToHost);
    }
    Report("G2 ResolveWeight probe synchronizes cleanly", status == cudaSuccess);
    Report("G3 descriptors preserve shape/stride/owner/epoch",
           status == cudaSuccess && host_probe.matrix_desc.nbytes == sizeof(matrix) &&
               host_probe.matrix_desc.shape.dim[0] == 2u &&
               host_probe.matrix_desc.shape.dim[1] == 3u &&
               host_probe.matrix_desc.stride.dim[0] == 3u &&
               host_probe.matrix_desc.owner_device == 0u &&
               host_probe.matrix_desc.desc_epoch != 0u);
    Report("G4 poisoned gaps do not affect uploaded values",
           status == cudaSuccess && host_probe.values[0] == matrix[0] &&
               host_probe.values[1] == matrix[5] && host_probe.values[2] == up[0] &&
               host_probe.values[3] == up[5] && host_probe.values[4] == scale[0] &&
               host_probe.values[5] == scale[2]);
    Report("G5 missing logical role resolves empty",
           status == cudaSuccess && host_probe.missing_desc.nbytes == 0u);
    if (device_probe != nullptr) cudaFree(device_probe);

    scheduler.LaunchAll();
    error.clear();
    const bool rebound = runtime.bind_weights(0, device_desc);
    Report("G6 Initialize -> LaunchAll -> bind completes without persistent-kernel deadlock",
           rebound);
    scheduler.Shutdown();
    status = cudaDeviceSynchronize();
    Report("G7 scheduler shutdown and final device sync are clean", status == cudaSuccess);
    if (arena != nullptr) cudaFree(arena);  // borrowed: client, not TAPID, frees it

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
