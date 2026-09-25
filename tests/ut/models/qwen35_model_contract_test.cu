// Host-side Qwen3.5-122B model contract checks (issue #188 E8).
#include <array>
#include <cstdio>

#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"

int main()
{
    using namespace qwen35_122b;
    constexpr uint32_t kGdnQkv =
        2u * kGdnNumKHeads * kGdnHeadDim + kGdnNumVHeads * kGdnHeadDim;
    constexpr uint32_t kGdnValue = kGdnNumVHeads * kGdnHeadDim;
    constexpr uint32_t kGdnProjected = kGdnQkvzWidth + 2u * kGdnNumVHeads + 4u;
    constexpr uint32_t kFaPacked =
        2u * kFaNumQHeads * kFaHeadDim + 2u * kFaNumKvHeads * kFaHeadDim;
    static_assert(kGdnQkv == 12288u);
    static_assert(kGdnValue == 8192u);
    static_assert(kGdnProjected == kGdnScratchWidth);
    static_assert(kFaPacked == 17408u);
    static_assert(kGdnProjected <= TOKEN_COL_CAP);
    static_assert(kFaPacked <= TOKEN_COL_CAP);
    static_assert(kCarrierWidth <= TOKEN_COL_CAP);

    const std::array<BlockClass, 8> kinds{
        node::MoeRouter, node::MoeExpert, node::CoreEpDispatch,
        node::CoreEpReturn, node::CoreEpCombine, node::GdnMixer,
        node::FullMixer, node::FinalNorm};
    bool unique = true;
    for (size_t i = 0; i < kinds.size(); ++i) {
        if ((uint16_t)kinds[i] >= MAX_BLOCK_CLASS) unique = false;
        for (size_t j = i + 1; j < kinds.size(); ++j)
            if (kinds[i] == kinds[j]) unique = false;
    }
    const std::array<WeightRole, 12> roles{
        role::NormScale, role::GdnNormScale, role::GdnInputQkvz,
        role::GdnInputBa, role::GdnConv, role::GdnALog, role::GdnDtBias,
        role::GdnGateNorm, role::GdnOut, role::RouterPostNormScale,
        role::RouterWeight, role::SharedGateWeight};
    for (WeightRole role_id : roles)
        if ((uint16_t)role_id >= MAX_DENSE_WEIGHT_ROLES) unique = false;

    std::printf("qwen35_model_contract_test: %s\n", unique ? "PASS" : "FAIL");
    return unique ? 0 : 1;
}
