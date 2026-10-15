// Host-only contract for the Qwen3.5-122B model SOP registrations.
// Build with registry storage plus models/sop/qwen3_5_122b_moe/*.cu; no GPU launch.
#include <cstdio>

#include "tapid/registry.cuh"
#include "tapid/weights.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_5_122b_moe/gdn_prefill_e2e.cuh"
#include "models/workerop/qwen3_5_122b_moe/fa_prefill_e2e.cuh"

namespace {

bool Require(bool ok, const char* message)
{
    if (!ok) std::fprintf(stderr, "[FAIL] %s\n", message);
    return ok;
}

bool HasRoles(const SOP& sop, uint32_t stage, WeightRole r0,
              WeightRole r1 = WeightRole::Invalid,
              WeightRole r2 = WeightRole::Invalid)
{
    const StageDirective& d = sop.stage[stage];
    return tapid::DenseWeightStageRoleSlot(d, 0u) == (uint8_t)r0 &&
           tapid::DenseWeightStageRoleSlot(d, 1u) == (uint8_t)r1 &&
           tapid::DenseWeightStageRoleSlot(d, 2u) == (uint8_t)r2;
}

}  // namespace

int main()
{
    using namespace qwen35_122b;
    bool ok = true;
    const SOP* gdn = tapid::HostSopFor((uint16_t)node::GdnMixer);
    const SOP* fa = tapid::HostSopFor((uint16_t)node::FullMixer);
    const SOP* router = tapid::HostSopFor((uint16_t)node::MoeRouter);
    const SOP* final_norm = tapid::HostSopFor((uint16_t)node::FinalNorm);

    ok &= Require(gdn != nullptr, "GDN mixer node 85 is registered");
    ok &= Require(fa != nullptr, "full-attention mixer node 86 is registered");
    ok &= Require(router != nullptr, "router top-k node 80 is registered");
    ok &= Require(final_norm != nullptr, "final RMSNorm node 87 is registered");
    if (!ok) return 1;

    constexpr qwen35_122b::mixer::gdn_e2e::Dims gdn_dims{16u, 128u, 64u, 128u};
    constexpr qwen35_122b::mixer::fa_e2e::Dims fa_dims{32u, 2u, 256u};
    constexpr uint32_t gdn_qkvz =
        2u * gdn_dims.nk * gdn_dims.dk + gdn_dims.nv * gdn_dims.dv +
        gdn_dims.nv * gdn_dims.dv;
    constexpr uint32_t gdn_projected = gdn_qkvz + 2u * gdn_dims.nv + 4u;
    constexpr uint32_t fa_q = fa_dims.nq * fa_dims.hd;
    constexpr uint32_t fa_kv = fa_dims.nkv * fa_dims.hd;
    constexpr uint32_t fa_packed = 2u * fa_q + 2u * fa_kv;
    ok &= Require(gdn_projected == 20612u && kGdnScratchWidth == 20612u,
                  "GDN projected scratch width is 20612");
    ok &= Require(fa_packed == 17408u, "FA packed QKV width is 17408");

    ok &= Require(gdn->n_stages == 7u &&
                      (uint16_t)gdn->stage[0].func == (uint16_t)qwen35_122b::op::RmsNorm &&
                      (uint16_t)gdn->stage[1].func == (uint16_t)qwen35_122b::op::GdnInputProj &&
                      (uint16_t)gdn->stage[2].func == (uint16_t)qwen35_122b::op::GdnConvSiLU &&
                      (uint16_t)gdn->stage[3].func == (uint16_t)qwen35_122b::op::GdnScanPrep &&
                      (uint16_t)gdn->stage[4].func == (uint16_t)qwen35_122b::op::GdnScan &&
                      (uint16_t)gdn->stage[5].func == (uint16_t)qwen35_122b::op::GdnGateNorm &&
                      (uint16_t)gdn->stage[6].func == (uint16_t)qwen35_122b::op::OutProjAccum,
                  "GDN registers the seven model-private Qwen3.5 WorkerOP stages in order");
    ok &= Require(gdn->stage[0].params.gemm.tile_m ==
                      qwen35_122b::mixer::gdn_e2e::EncodeParams(gdn_dims) &&
                      gdn->stage[1].params.gemm.tile_n == gdn_projected &&
                      gdn->stage[2].params.gemm.tile_n == gdn_projected &&
                      gdn->stage[3].params.gemm.tile_n == gdn_projected &&
                      gdn->stage[4].params.gemm.tile_k == gdn_projected &&
                      gdn->stage[4].params.gemm.tile_n == 2u * gdn_dims.nv * gdn_dims.dv &&
                      gdn->stage[6].params.gemm.tile_n == kHidden,
                  "GDN descriptor carries NV64 metadata and model-sized widths");
    ok &= Require(HasRoles(*gdn, 0u, role::GdnNormScale) &&
                      HasRoles(*gdn, 1u, role::GdnInputQkvz, role::GdnInputBa) &&
                      HasRoles(*gdn, 2u, role::GdnConv) &&
                      HasRoles(*gdn, 3u, role::GdnALog, role::GdnDtBias) &&
                      HasRoles(*gdn, 5u, role::GdnGateNorm) &&
                      HasRoles(*gdn, 6u, role::GdnOut),
                  "GDN stages use the Qwen3.5 DenseWeight role ABI");
    ok &= Require(tapid::HostSopTilingFor((uint16_t)node::GdnMixer) != nullptr,
                  "GDN mixer has a registered tiling policy");

    ok &= Require(fa->n_stages == 5u &&
                      (uint16_t)fa->stage[0].func == (uint16_t)qwen35_122b::op::RmsNorm &&
                      (uint16_t)fa->stage[1].func == (uint16_t)qwen35_122b::op::QkvProj &&
                      (uint16_t)fa->stage[2].func == (uint16_t)qwen35_122b::op::QkNormRope &&
                      (uint16_t)fa->stage[3].func == (uint16_t)qwen35_122b::op::FullAttnPrefill &&
                      (uint16_t)fa->stage[4].func == (uint16_t)qwen35_122b::op::FaOutProjAccum,
                  "FA registers the five model-private Qwen3.5 WorkerOP stages in order");
    ok &= Require(fa->stage[0].params.gemm.tile_m ==
                      qwen35_122b::mixer::fa_e2e::EncodeParams(fa_dims) &&
                      fa->stage[1].params.gemm.tile_n == fa_packed &&
                      fa->stage[2].params.gemm.tile_k == fa_packed &&
                      fa->stage[2].params.gemm.tile_n == fa_packed &&
                      fa->stage[3].params.gemm.tile_n == fa_q &&
                      fa->stage[3].dep ==
                          qwen35_122b::mixer::fa_e2e::kFullAttnOutputDependency &&
                      fa->stage[4].params.gemm.tile_k == fa_q &&
                      fa->stage[4].params.gemm.tile_n == kHidden,
                  "FA descriptor carries 32/2/256 metadata and model-sized widths");
    ok &= Require(HasRoles(*fa, 0u, role::NormScale) &&
                      HasRoles(*fa, 1u, role::AttnQ, role::AttnK, role::AttnV) &&
                      HasRoles(*fa, 2u, role::AttnQNorm, role::AttnKNorm) &&
                      HasRoles(*fa, 4u, role::AttnO),
                  "FA stages use the Qwen3.5 DenseWeight role ABI");
    ok &= Require(tapid::HostSopTilingFor((uint16_t)node::FullMixer) != nullptr,
                  "FA mixer has a registered tiling policy");

    ok &= Require(router->n_stages == 1u &&
                      (uint16_t)router->stage[0].func == (uint16_t)op::RouterTopk &&
                      router->stage[0].shape == StageShape::RowReduce &&
                      router->stage[0].params.gemm.tile_n == kCarrierWidth &&
                      router->stage[0].params.gemm.tile_k == kHidden &&
                      HasRoles(*router, 0u, role::RouterPostNormScale,
                               role::RouterWeight, role::SharedGateWeight),
                  "router SOP runs one whole-row stage with its three model roles");
    ok &= Require(tapid::HostSopTilingFor((uint16_t)node::MoeRouter) != nullptr,
                  "router SOP has a registered tiling policy");

    ok &= Require(final_norm->n_stages == 1u &&
                      (uint16_t)final_norm->stage[0].func ==
                          (uint16_t)qwen35_122b::op::RmsNorm &&
                      final_norm->stage[0].params.gemm.tile_n == kHidden &&
                      final_norm->stage[0].params.gemm.tile_k == kHidden &&
                      HasRoles(*final_norm, 0u, role::GdnNormScale),
                  "final RMSNorm uses the single-stage dense mixer scale alias");
    ok &= Require(tapid::HostSopTilingFor((uint16_t)node::FinalNorm) != nullptr,
                  "final RMSNorm has a registered tiling policy");

    if (!ok) return 1;
    std::puts("Qwen3.5 SOP registration contract: PASS");
    return 0;
}
