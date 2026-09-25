// tests/ut/models/op_body_catalog_test.cu
//
// Host-side contract test for the benchmark-only operation catalog
// (scripts/benchmark/op_body_catalog.cuh). Guarantees --list-ops and the strict
// shape validator describe the same six GEMM stages and seven production
// non-GEMM bodies the benchmark links, with correct arities, nonzero extents,
// row/head alignment constraints, row limits, and rejection messages.
//
// Build: make op-body-catalog-test ARCH=sm_89

#include <cstdint>
#include <cstdio>

#include "scripts/benchmark/op_body_catalog.cuh"

namespace {

int failures = 0;

void Check(const char* name, bool ok)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
    failures += ok ? 0 : 1;
}

}  // namespace

int main()
{
    constexpr const char* kExpectedGemm[] = {
        "gate_up", "down_accum", "gdn_input_proj",
        "out_proj_accum", "qkv_proj", "fa_out_proj_accum",
    };
    constexpr const char* kExpectedNonGemm[] = {
        "rmsnorm", "gdn_conv_silu", "gdn_scan_prep", "gdn_scan",
        "gdn_gate_norm", "qk_norm_rope", "full_attn_prefill",
    };

    Check("catalog holds exactly 6 GEMM + 7 non-GEMM ops",
          obb::kOpCount == 13u);

    for (const char* name : kExpectedGemm) Check(name, obb::LookupOp(name) != nullptr);
    for (const char* name : kExpectedNonGemm) Check(name, obb::LookupOp(name) != nullptr);

    bool unique = true;
    for (uint32_t i = 0u; i < obb::kOpCount && unique; i++) {
        for (uint32_t j = i + 1u; j < obb::kOpCount; j++) {
            if (obb::NameEquals(obb::kOpCatalog[i].name, obb::kOpCatalog[j].name)) {
                unique = false;
                break;
            }
        }
    }
    Check("catalog names are unique", unique);

    bool nonzero_extents = true;
    bool legal_arity = true;
    for (uint32_t i = 0u; i < obb::kOpCount; i++) {
        const obb::OpEntry& e = obb::kOpCatalog[i];
        if (e.K == 0u || e.N == 0u) nonzero_extents = false;
        if (e.n_in == 0u || e.n_in > 2u || e.n_wt > 3u) legal_arity = false;
    }
    Check("every op has nonzero input and output extents", nonzero_extents);
    Check("every op declares legal input/weight arity", legal_arity);

    const obb::OpEntry* gate_up     = obb::LookupOp("gate_up");
    const obb::OpEntry* qkv_proj    = obb::LookupOp("qkv_proj");
    const obb::OpEntry* full_attn   = obb::LookupOp("full_attn_prefill");
    const obb::OpEntry* gdn_scan    = obb::LookupOp("gdn_scan");
    const obb::OpEntry* rmsnorm     = obb::LookupOp("rmsnorm");
    const obb::OpEntry* qk_norm     = obb::LookupOp("qk_norm_rope");
    const obb::OpEntry* gate_norm   = obb::LookupOp("gdn_gate_norm");
    const obb::OpEntry* scan_prep   = obb::LookupOp("gdn_scan_prep");
    const obb::OpEntry* conv        = obb::LookupOp("gdn_conv_silu");

    Check("gate_up arity is 1 input / 2 weights",
          gate_up && gate_up->n_in == 1u && gate_up->n_wt == 2u);
    Check("qkv_proj arity is 1 input / 3 weights",
          qkv_proj && qkv_proj->n_in == 1u && qkv_proj->n_wt == 3u);
    Check("full_attn_prefill arity is 2 inputs / 0 weights",
          full_attn && full_attn->n_in == 2u && full_attn->n_wt == 0u);
    Check("gdn_scan arity is 1 input / 0 weights",
          gdn_scan && gdn_scan->n_in == 1u && gdn_scan->n_wt == 0u);

    Check("rmsnorm requires a full-width tile",
          rmsnorm && rmsnorm->full_width);
    Check("gdn_scan requires row_beg == 0",
          gdn_scan && gdn_scan->row_beg_zero);

    Check("attention ops are 256-dim head-aligned",
          qk_norm && full_attn &&
              qk_norm->col_align == qwen27b::kHeadDim &&
              full_attn->col_align == qwen27b::kHeadDim);
    Check("GDN head ops are 128-dim value-head-aligned",
          gate_norm && gdn_scan &&
              gate_norm->col_align == qwen27b::kLinValueHeadDim &&
              gdn_scan->col_align == qwen27b::kLinValueHeadDim);

    Check("pointwise/GEMM ops have unrestricted column alignment",
          gate_up && qkv_proj && gate_up->col_align == 1u &&
              qkv_proj->col_align == 1u);

    Check("row limits match the 128-row body contract",
          rmsnorm && qk_norm && full_attn && scan_prep &&
              rmsnorm->max_rows == 128u && qk_norm->max_rows == 128u &&
              full_attn->max_rows == 128u && scan_prep->max_rows == 128u);
    Check("gdn_scan row limit is the token cap",
          gdn_scan && gdn_scan->max_rows == tapid::capacity::kMaxTokens);

    Check("GDN ops carry an encoded-dims parameter word",
          conv && scan_prep && gdn_scan && gate_norm &&
              conv->param_metadata != 0u &&
              scan_prep->param_metadata != 0u &&
              gdn_scan->param_metadata != 0u &&
              gate_norm->param_metadata != 0u);
    Check("FA ops use the unencoded production fallback",
          qk_norm && full_attn &&
              qk_norm->param_metadata == 0u && full_attn->param_metadata == 0u);

    const auto FaDimsRoundTrip = [](qwen27b::fa_e2e::Dims expected) {
        const uint32_t encoded = qwen27b::fa_e2e::EncodeParams(expected);
        qwen27b::fa_e2e::Dims decoded{};
        return encoded != 0u &&
               qwen27b::fa_e2e::DecodeParams(encoded, &decoded) &&
               decoded.nq == expected.nq && decoded.nkv == expected.nkv &&
               decoded.hd == expected.hd;
    };
    Check("FA metadata round-trips production and TP2 head_dim=256",
          FaDimsRoundTrip({24u, 4u, 256u}) &&
              FaDimsRoundTrip({12u, 2u, 256u}));

    const auto GdnDimsRoundTrip = [](qwen27b::gdn_e2e::Dims expected) {
        const uint32_t encoded = qwen27b::gdn_e2e::EncodeParams(expected);
        qwen27b::gdn_e2e::Dims decoded{};
        return encoded != 0u &&
               qwen27b::gdn_e2e::DecodeParams(encoded, &decoded) &&
               decoded.nk == expected.nk && decoded.dk == expected.dk &&
               decoded.nv == expected.nv && decoded.dv == expected.dv;
    };
    const qwen27b::gdn_e2e::Dims gdn_nv64{16u, 128u, 64u, 128u};
    const uint32_t gdn_nv64_word = qwen27b::gdn_e2e::EncodeParams(gdn_nv64);
    Check("GDN metadata round-trips NV=64 via the reserved zero code",
          GdnDimsRoundTrip(gdn_nv64) &&
              ((gdn_nv64_word >> 14u) & 0x3fu) == 0u);
    Check("GDN metadata preserves every legacy NV encoding 1..63",
          [&]() {
              for (uint32_t nv = 1u; nv <= 63u; nv++) {
                  const qwen27b::gdn_e2e::Dims dims{1u, 16u, nv, 16u};
                  const uint32_t legacy_word =
                      qwen27b::gdn_e2e::kEncodedDimsFlag | dims.nk |
                      (dims.dk << 6u) | (dims.nv << 14u) | (dims.dv << 20u);
                  if (qwen27b::gdn_e2e::EncodeParams(dims) != legacy_word ||
                      !GdnDimsRoundTrip(dims))
                      return false;
              }
              return true;
          }());
    Check("GDN production dims retain their legacy metadata word",
          GdnDimsRoundTrip(obb::kGdnDims) &&
              qwen27b::gdn_e2e::EncodeParams(obb::kGdnDims) ==
                  (qwen27b::gdn_e2e::kEncodedDimsFlag | obb::kGdnDims.nk |
                   (obb::kGdnDims.dk << 6u) | (obb::kGdnDims.nv << 14u) |
                   (obb::kGdnDims.dv << 20u)));
    Check("GDN dims reject NV zero, NV above 64, and invalid head ratios",
          qwen27b::gdn_e2e::EncodeParams({1u, 16u, 0u, 16u}) == 0u &&
              qwen27b::gdn_e2e::EncodeParams({1u, 16u, 65u, 16u}) == 0u &&
              qwen27b::gdn_e2e::EncodeParams({2u, 16u, 3u, 16u}) == 0u);

    Check("every op uses F32 activations for in/out",
          [&]() {
              for (uint32_t i = 0u; i < obb::kOpCount; i++)
                  if (obb::kOpCatalog[i].in_dtype != DType::F32) return false;
              return true;
          }());
    Check("every present weight is BF16",
          [&]() {
              for (uint32_t i = 0u; i < obb::kOpCount; i++) {
                  const obb::OpEntry& e = obb::kOpCatalog[i];
                  for (uint32_t w = 0u; w < e.n_wt; w++)
                      if (e.wt_dtype[w] != DType::BF16) return false;
              }
              return true;
          }());
    Check("rmsnorm scale weight is [5120]",
          rmsnorm && rmsnorm->wt_rows[0] == qwen27b::kHidden &&
              rmsnorm->wt_cols[0] == 1u);
    Check("gdn_conv_silu depthwise kernel is [10240 x 4]",
          conv && conv->wt_rows[0] == qwen27b::kLinQkvDim &&
              conv->wt_cols[0] == qwen27b::kLinConvWidth);
    Check("gdn_scan_prep carries A_log/dt_bias [48] each",
          scan_prep && scan_prep->wt_rows[0] == qwen27b::kLinValueHeads &&
              scan_prep->wt_rows[1] == qwen27b::kLinValueHeads &&
              scan_prep->wt_cols[0] == 1u && scan_prep->wt_cols[1] == 1u);
    Check("gdn_gate_norm scale weight is [128]",
          gate_norm && gate_norm->wt_rows[0] == qwen27b::kLinValueHeadDim &&
              gate_norm->wt_cols[0] == 1u);
    Check("qk_norm_rope carries q/k norm scales [256] each",
          qk_norm && qk_norm->wt_rows[0] == qwen27b::kHeadDim &&
              qk_norm->wt_rows[1] == qwen27b::kHeadDim &&
              qk_norm->wt_cols[0] == 1u && qk_norm->wt_cols[1] == 1u);
    Check("gdn_scan and full_attn_prefill carry no weights",
          gdn_scan && full_attn && gdn_scan->n_wt == 0u && full_attn->n_wt == 0u &&
              gdn_scan->wt_rows[0] == 0u && full_attn->wt_rows[0] == 0u);
    Check("GDN scan tail dims match production heads",
          obb::kGdnDims.nk == qwen27b::kLinKeyHeads &&
              obb::kGdnDims.dk == qwen27b::kLinKeyHeadDim &&
              obb::kGdnDims.nv == qwen27b::kLinValueHeads &&
              obb::kGdnDims.dv == qwen27b::kLinValueHeadDim);
    Check("gdn_scan packs a 4-dim tail at the input end",
          gdn_scan && gdn_scan->K == obb::kQkvz + obb::kBa + 4u);

    Check("reject zero rows with a specific reason",
          rmsnorm && obb::NameEquals(
              obb::ValidateShape(*rmsnorm, 0u, 5120u), "rows must be nonzero"));
    Check("reject zero columns with a specific reason",
          rmsnorm && obb::NameEquals(
              obb::ValidateShape(*rmsnorm, 4u, 0u), "columns must be nonzero"));
    Check("reject columns beyond logical output width",
          gate_up && obb::NameEquals(
              obb::ValidateShape(*gate_up, 128u, 17409u),
              "columns exceed logical output width"));
    Check("reject a partial row reduction",
          rmsnorm && obb::NameEquals(
              obb::ValidateShape(*rmsnorm, 4u, 256u),
              "partial row reduction is not supported"));
    Check("reject a non-head-aligned attention tile",
          qk_norm && obb::NameEquals(
              obb::ValidateShape(*qk_norm, 128u, 384u),
              "columns are not head-aligned"));
    Check("reject rows beyond the body contract",
          qk_norm && obb::NameEquals(
              obb::ValidateShape(*qk_norm, 129u, 256u),
              "rows exceed the operation body contract"));
    Check("accept a legal rmsnorm whole-row request",
          rmsnorm && obb::ValidateShape(*rmsnorm, 4u, 5120u) == nullptr);
    Check("accept a legal rectangular GEMM request",
          gate_up && obb::ValidateShape(*gate_up, 32u, 128u) == nullptr);

    Check("strict shape parser rejects malformed text",
          [&]() {
              uint32_t r, c;
              return !obb::ParseShape("4x", &r, &c) &&
                     !obb::ParseShape("x256", &r, &c) &&
                     !obb::ParseShape("4x256x2", &r, &c) &&
                     !obb::ParseShape("4.0x256", &r, &c) &&
                     !obb::ParseShape(" 4x256", &r, &c) &&
                     !obb::ParseShape("", &r, &c);
          }());
    Check("strict shape parser accepts a valid shape",
          [&]() {
              uint32_t r = 0u, c = 0u;
              return obb::ParseShape("32x128", &r, &c) &&
                     r == 32u && c == 128u;
          }());

    std::printf("op_body_catalog_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
