// scripts/benchmark/op_body_catalog.cuh
//
// Host/device-neutral catalog of every WorkerOP the body benchmark can time:
// the six GEMM-shaped Qwen stages plus the seven production non-GEMM bodies.
//
// This header is BENCHMARK-ONLY. It owns no production type: nothing here may
// leak into StageDirective, KernelDescriptor, or the registry/wire ABI. It exists
// so --list-ops, strict shape validation, and the fixture allocator (Task 3)
// share one source of truth whose dims, arities, weight shapes/dtypes, parameter
// encoding, row limits, and column alignments match what the CUDA bodies read
// through their production TileCtx.

#ifndef OBB_OP_BODY_CATALOG_CUH
#define OBB_OP_BODY_CATALOG_CUH

#include <cstdint>

#include "core/shared/buffer_types.cuh"
#include "core/shared/capacity.cuh"
#include "models/workerop/common/op_ids.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh"
#include "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh"

namespace obb {

// How the fixture allocator must initialize the op's operands and how the
// benchmark may legally tile it. Benchmark-only categories, not registry data.
enum class FixtureKind : uint8_t {
    Gemm = 0,         // rectangular GEMM; weights [K x cols], no tail
    RmsNorm = 1,      // whole-row L2 reduction; tile must span the full row
    GdnConv = 2,      // depthwise conv over the qkv prefix; pass-through tail
    GdnScanPrep = 3,  // per-head L2 norm + gate/beta + tail-dim output
    GdnScan = 4,      // sequential recurrence; row_beg == 0; DV-aligned
    GdnGateNorm = 5,  // per-DV-head RMSNorm gate; DV-aligned
    QkNormRope = 6,   // per-HD-head RMSNorm + partial RoPE; HD-aligned
    FullAttn = 7,     // flash-style GQA; whole-HD per job
};

struct OpEntry {
    const char* name;
    FuncType op;
    FixtureKind kind;
    uint8_t n_in;
    uint8_t n_wt;
    uint32_t K;             // logical input width (inner dimension)
    uint32_t N;             // logical output columns
    uint32_t weight_stride; // row stride of a GemmLike weight (0 = body-owned)
    uint32_t wt_rows[3];    // weight shapes; wt_rows[i] == 0 => slot unused
    uint32_t wt_cols[3];
    DType wt_dtype[3];      // production weight storage dtype
    DType in_dtype;         // activation dtype (always F32 in this port)
    uint32_t param_metadata;// stamped into ctx.params.extended.metadata
    uint32_t max_rows;      // rows-per-job upper bound (0 = unbounded)
    uint32_t col_align;     // column tiling granularity (1 = unrestricted)
    bool full_width;        // tile must span the whole logical row
    bool row_beg_zero;      // row_beg must be 0 (sequential bodies)
};

// --- production dims (frozen in model_spec.cuh) ---
constexpr uint32_t kH = qwen27b::kHidden;                          // 5120
constexpr uint32_t kI = qwen27b::kIntermediate;                    // 17408
constexpr uint32_t kQkvz = qwen27b::kLinQkvDim + qwen27b::kLinVDim; // 16384
constexpr uint32_t kBa = qwen27b::kLinValueHeads * 2u;              // 96
constexpr uint32_t kQG = 2u * qwen27b::kQDim;                       // 12288
constexpr uint32_t kPackedQkv =
    2u * qwen27b::kQDim + 2u * qwen27b::kKVDim;                    // 14336
constexpr uint32_t kGdnTail = 4u;                                   // NK|DK|NV|DV

// GDN bodies accept an encoded-dims parameter word; production dims fit the
// 6/8/6/8-bit encoding. FA production HD = 256 exceeds the 8-bit head-dim field,
// so the FA bodies use the unencoded (metadata == 0) production fallback.
constexpr qwen27b::gdn_e2e::Dims kGdnDims{
    qwen27b::kLinKeyHeads, qwen27b::kLinKeyHeadDim,
    qwen27b::kLinValueHeads, qwen27b::kLinValueHeadDim};
constexpr uint32_t kGdnParamMetadata = qwen27b::gdn_e2e::EncodeParams(kGdnDims);

constexpr uint32_t kUnboundedRows = tapid::capacity::kMaxTokens;   // 10240

// Six GEMM-shaped stages (already measured by the original tool) followed by
// the seven production non-GEMM bodies.
constexpr OpEntry kOpCatalog[] = {
    // name, op, kind, n_in, n_wt, K, N, weight_stride,
    //   {wt_rows}, {wt_cols}, {wt_dtype}, in_dtype, param, max_rows, col_align,
    //   full_width, row_beg_zero
    {"gate_up", common_op::GateUpSwiGLU, FixtureKind::Gemm, 1u, 2u, kH, kI, kI,
     {kH, kH, 0u}, {kI, kI, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, 1u, false,
     false},
    {"down_accum", qwen27b::op::DownAccum, FixtureKind::Gemm, 2u, 1u, kI, kH,
     kH, {kI, 0u, 0u}, {kH, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, 1u, false,
     false},
    {"gdn_input_proj", qwen27b::op::GdnInputProj, FixtureKind::Gemm, 1u, 2u, kH,
     kQkvz + kBa, 0u, {kH, kH, 0u}, {kQkvz, kBa, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, 1u, false,
     false},
    {"out_proj_accum", qwen27b::op::OutProjAccum, FixtureKind::Gemm, 2u, 1u,
     qwen27b::kLinVDim, kH, kH, {qwen27b::kLinVDim, 0u, 0u}, {kH, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, 1u, false,
     false},
    {"qkv_proj", qwen27b::op::QkvProj, FixtureKind::Gemm, 1u, 3u, kH,
     kQG + 2u * qwen27b::kKVDim, 0u, {kH, kH, kH},
     {kQG, qwen27b::kKVDim, qwen27b::kKVDim},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, 1u, false,
     false},
    {"fa_out_proj_accum", qwen27b::op::FaOutProjAccum, FixtureKind::Gemm, 2u, 1u,
     qwen27b::kQDim, kH, kH, {qwen27b::kQDim, 0u, 0u}, {kH, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, 1u, false,
     false},

    {"rmsnorm", qwen27b::op::RmsNorm, FixtureKind::RmsNorm, 1u, 1u, kH, kH, 0u,
     {kH, 0u, 0u}, {1u, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u, kH, true,
     false},
    {"gdn_conv_silu", qwen27b::op::GdnConvSiLU, FixtureKind::GdnConv, 1u, 1u,
     kQkvz + kBa, kQkvz + kBa, 0u, {qwen27b::kLinQkvDim, 0u, 0u},
     {qwen27b::kLinConvWidth, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, kGdnParamMetadata,
     128u, 1u, false, false},
    {"gdn_scan_prep", qwen27b::op::GdnScanPrep, FixtureKind::GdnScanPrep, 1u, 2u,
     kQkvz + kBa, kQkvz + kBa + kGdnTail, 0u,
     {qwen27b::kLinValueHeads, qwen27b::kLinValueHeads, 0u},
     {1u, 1u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, kGdnParamMetadata,
     128u, 1u, false, false},
    {"gdn_scan", qwen27b::op::GdnScan, FixtureKind::GdnScan, 1u, 0u,
     kQkvz + kBa + kGdnTail, 2u * qwen27b::kLinVDim, 0u,
     {0u, 0u, 0u}, {0u, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, kGdnParamMetadata,
     kUnboundedRows, qwen27b::kLinValueHeadDim, false, true},
    {"gdn_gate_norm", qwen27b::op::GdnGateNorm, FixtureKind::GdnGateNorm, 1u, 1u,
     2u * qwen27b::kLinVDim, qwen27b::kLinVDim, 0u,
     {qwen27b::kLinValueHeadDim, 0u, 0u}, {1u, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, kGdnParamMetadata,
     128u, qwen27b::kLinValueHeadDim, false, false},
    {"qk_norm_rope", qwen27b::op::QkNormRope, FixtureKind::QkNormRope, 1u, 2u,
     kPackedQkv, kPackedQkv, 0u, {qwen27b::kHeadDim, qwen27b::kHeadDim, 0u},
     {1u, 1u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u,
     qwen27b::kHeadDim, false, false},
    {"full_attn_prefill", qwen27b::op::FullAttnPrefill, FixtureKind::FullAttn,
     2u, 0u, kPackedQkv, qwen27b::kQDim, 0u, {0u, 0u, 0u}, {0u, 0u, 0u},
     {DType::BF16, DType::BF16, DType::BF16}, DType::F32, 0u, 128u,
     qwen27b::kHeadDim, false, false},
};

constexpr uint32_t kOpCount = sizeof(kOpCatalog) / sizeof(kOpCatalog[0]);

// Ensure the encoded-dims word used by the GDN fixtures is actually encodable
// (nonzero result) and that the FA head dim indeed exceeds the 8-bit field.
static_assert(kGdnParamMetadata != 0u, "production GDN dims must encode");
static_assert(qwen27b::kHeadDim > 0xFFu, "FA HD must use the unencoded fallback");

constexpr bool NameEquals(const char* a, const char* b)
{
    while (*a != '\0' && *b != '\0') {
        if (*a != *b) return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

inline const OpEntry* LookupOp(const char* name)
{
    if (name == nullptr) return nullptr;
    for (uint32_t i = 0u; i < kOpCount; i++) {
        if (NameEquals(kOpCatalog[i].name, name)) return &kOpCatalog[i];
    }
    return nullptr;
}

// Strict ROWSxCOLS parser: digits 'x' digits, no sign, no whitespace, no junk.
inline bool ParseShape(const char* text, uint32_t* rows, uint32_t* cols)
{
    if (text == nullptr || rows == nullptr || cols == nullptr) return false;
    const char* p = text;
    if (*p < '0' || *p > '9') return false;
    uint64_t r = 0u;
    while (*p >= '0' && *p <= '9') {
        r = r * 10u + (uint64_t)(*p - '0');
        if (r > 0xFFFFFFFFull) return false;
        ++p;
    }
    if (*p != 'x') return false;
    ++p;
    if (*p < '0' || *p > '9') return false;
    uint64_t c = 0u;
    while (*p >= '0' && *p <= '9') {
        c = c * 10u + (uint64_t)(*p - '0');
        if (c > 0xFFFFFFFFull) return false;
        ++p;
    }
    if (*p != '\0') return false;
    *rows = (uint32_t)r;
    *cols = (uint32_t)c;
    return true;
}

// Validate a rows x cols job request against the op's catalog contract. Returns
// nullptr when legal, otherwise a stable, human-readable rejection reason.
inline const char* ValidateShape(const OpEntry& e, uint32_t rows, uint32_t cols)
{
    if (rows == 0u) return "rows must be nonzero";
    if (cols == 0u) return "columns must be nonzero";
    if (cols > e.N) return "columns exceed logical output width";
    if (e.full_width && cols != e.N)
        return "partial row reduction is not supported";
    if (e.col_align > 1u && cols % e.col_align != 0u)
        return "columns are not head-aligned";
    if (e.max_rows != 0u && rows > e.max_rows)
        return "rows exceed the operation body contract";
    return nullptr;
}

inline const char* KindName(FixtureKind k)
{
    switch (k) {
        case FixtureKind::Gemm: return "gemm";
        case FixtureKind::RmsNorm: return "rmsnorm";
        case FixtureKind::GdnConv: return "gdn_conv";
        case FixtureKind::GdnScanPrep: return "gdn_scan_prep";
        case FixtureKind::GdnScan: return "gdn_scan";
        case FixtureKind::GdnGateNorm: return "gdn_gate_norm";
        case FixtureKind::QkNormRope: return "qk_norm_rope";
        case FixtureKind::FullAttn: return "full_attn";
    }
    return "unknown";
}

}  // namespace obb

#endif  // OBB_OP_BODY_CATALOG_CUH