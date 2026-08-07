// CPU-only registration/layout gate for the Qwen3.6 RMSNorm client.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "tapid/registry.cuh"
#include "tapid/sop.cuh"
#include "tapid/weights.cuh"

#include "qwen36_ids.cuh"
#include "qwen36_profile.cuh"

static int g_pass = 0;
static int g_fail = 0;

static void report(const char* name, bool ok)
{
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    ok ? g_pass++ : g_fail++;
}

static const tapid::Registration* FindRegistration(tapid::Plane plane, uint16_t id)
{
    const tapid::RegistrationList& list = tapid::RegistryList();
    for (uint32_t i = 0u; i < list.n; i++) {
        if (list.items[i].plane == plane && list.items[i].id == id) return &list.items[i];
    }
    return nullptr;
}

static tapid::DenseWeightHostTensor MakeScale(
    const float* data, WeightRole role, uint16_t layer_idx, uint64_t mask = ~0ull)
{
    tapid::DenseWeightHostTensor tensor{};
    tensor.ref.layer_idx = layer_idx;
    tensor.ref.role = role;
    tensor.ref.expert_id = WEIGHT_EXPERT_NONE;
    tensor.ref.shard_id = 0u;
    tensor.data = data;
    tensor.nbytes = qwen36::kHiddenSize * sizeof(float);
    tensor.dtype = DType::F32;
    tensor.shape.rank = 1u;
    tensor.shape.dim[0] = qwen36::kHiddenSize;
    tensor.device_mask = mask;
    return tensor;
}

int main()
{
    std::printf("qwen36_client_test:\n");

    const tapid::Registration* worker = FindRegistration(
        tapid::Plane::WorkerOp, (uint16_t)qwen36::RmsNorm);
    const tapid::KernelDescriptor* desc = worker == nullptr
        ? nullptr
        : static_cast<const tapid::KernelDescriptor*>(worker->payload);
    report("Q1 RMSNorm WorkerOP registered at frozen id 64",
           worker != nullptr && worker->name != nullptr &&
           std::strcmp(worker->name, "qwen36_rmsnorm") == 0);
    report("Q2 descriptor is {1 input,1 weight,RowStripe,NormLike}",
           desc != nullptr && desc->n_inputs == 1u && desc->n_weights == 1u &&
           desc->produces_dep == StageDependency::RowStripe &&
           desc->dim_rule == tapid::KernelDimRule::NormLike);

    const BlockClass nodes[3] = {
        qwen36::InputNormNode, qwen36::PostAttentionNormNode, qwen36::FinalNormNode};
    const WeightRole roles[3] = {
        WeightRole::InputNorm, WeightRole::PostAttentionNorm, WeightRole::FinalNorm};
    bool sops_ok = true;
    for (uint32_t i = 0u; i < 3u; i++) {
        const tapid::Registration* reg = FindRegistration(tapid::Plane::Sop, (uint16_t)nodes[i]);
        const SOP* sop = reg == nullptr ? nullptr : static_cast<const SOP*>(reg->payload);
        sops_ok = sops_ok && sop != nullptr && sop->n_stages == 1u &&
            sop->weight_src == WeightSource::DenseWeight &&
            sop->stage[0].func == qwen36::RmsNorm &&
            sop->stage[0].directive == DirectiveType::RowStripe1D &&
            sop->stage[0].dep == StageDependency::RowStripe &&
            sop->stage[0].params.norm.reserved0 == (uint32_t)roles[i] &&
            sop->stage[0].params.norm.vector_width == qwen36::kHiddenSize &&
            sop->stage[0].params.norm.epsilon == qwen36::kRmsNormEpsilon;
    }
    report("Q3 input/post/final RMSNorm SOPs carry full-width DenseWeight roles", sops_ok);
    report("Q4 q/k node ids are reserved but not falsely registered as width-5120 SOPs",
           FindRegistration(tapid::Plane::Sop, (uint16_t)qwen36::QueryNormNode) == nullptr &&
           FindRegistration(tapid::Plane::Sop, (uint16_t)qwen36::KeyNormNode) == nullptr);

    std::vector<float> scale(qwen36::kHiddenSize, 1.0f);
    tapid::DenseWeightHostTensor tensors[2] = {
        MakeScale(scale.data(), WeightRole::InputNorm, 7u),
        MakeScale(scale.data(), WeightRole::FinalNorm, WEIGHT_LAYER_GLOBAL, 1ull << 0),
    };
    tapid::DenseWeightSet set{tensors, 2u};
    tapid::DenseWeightPlan plan;
    std::string error;
    bool plan_ok = tapid::BuildDenseWeightPlan(set, 0u, plan, &error);
    report("Q5 DenseWeight plan packs two aligned logical roles",
           plan_ok && plan.tensors.size() == 2u &&
           plan.tensors[0].offset_bytes % DENSE_WEIGHT_ALIGNMENT == 0u &&
           plan.tensors[1].offset_bytes % DENSE_WEIGHT_ALIGNMENT == 0u &&
           plan.tensors[0].slot != plan.tensors[1].slot &&
           plan.total_bytes >= 2u * qwen36::kHiddenSize * sizeof(float));

    tapid::DenseWeightPlan device1_plan;
    report("Q6 device_mask filters model-global scale from device 1",
           tapid::BuildDenseWeightPlan(set, 1u, device1_plan, &error) &&
           device1_plan.tensors.size() == 1u);

    tapid::DenseWeightHostTensor duplicate[2] = {tensors[0], tensors[0]};
    tapid::DenseWeightSet bad_set{duplicate, 2u};
    report("Q7 duplicate WeightRef is rejected before any device mutation",
           !tapid::BuildDenseWeightPlan(bad_set, 0u, plan, &error));

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
