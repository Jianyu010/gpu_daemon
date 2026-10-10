#ifndef MODELS_MODEL_SPEC_CUH
#define MODELS_MODEL_SPEC_CUH

// ====================================================================
// model_spec.cuh — Day-0 frozen contract for the Qwen3.6-27B port (formerly qwen27b_contract.cuh).
//
// This is CLIENT code, not TAPID core. It includes only public SDK headers
// and must keep passing tests/ut/source_contracts/sdk_boundary_lint.sh.
//
// It exists so the two implementation tracks can proceed independently:
//
//   Track A (loader + weight-coupled kernels) fills the weight side.
//   Track B (attention kernels)               writes bodies against these
//                                             descriptors.
//
// Both include this file; neither may edit it without the other's agreement.
// Changing an id or a descriptor after work starts invalidates the other
// track's assumptions silently, so treat edits as a contract renegotiation.
//
// Model: Qwen/Qwen3.6-27B, DENSE (model_type "qwen3_5", NOT "qwen3_5_moe").
// Config inspected 2026-08-05 from the HF repo; see python/tapid/phase5b/
// qwen27b.py QWEN27B_TEXT_DEFAULTS for the same numbers on the host side.
// ====================================================================

#include "tapid/sop.cuh"
#include "tapid/worker_op.cuh"

namespace qwen27b {

// ---------------------------------------------------------------------
// 0. Dense-weight role allocation
//
// WeightRole is a storage/wire type owned by core. Concrete role names are
// model vocabulary and live here. Values are explicit because changing them
// would silently reinterpret already-serialized DenseWeight bindings.
// ---------------------------------------------------------------------

namespace role {
inline constexpr WeightRole AttnQ = static_cast<WeightRole>(0);
inline constexpr WeightRole AttnK = static_cast<WeightRole>(1);
inline constexpr WeightRole AttnV = static_cast<WeightRole>(2);
inline constexpr WeightRole AttnO = static_cast<WeightRole>(3);
inline constexpr WeightRole MlpGate = static_cast<WeightRole>(4);
inline constexpr WeightRole MlpUp = static_cast<WeightRole>(5);
inline constexpr WeightRole MlpDown = static_cast<WeightRole>(6);
inline constexpr WeightRole NormScale = static_cast<WeightRole>(10);
inline constexpr WeightRole MlpNormScale = static_cast<WeightRole>(11);
inline constexpr WeightRole GdnNormScale = static_cast<WeightRole>(12);
inline constexpr WeightRole GdnInputQkvz = static_cast<WeightRole>(13);
inline constexpr WeightRole GdnInputBa = static_cast<WeightRole>(14);
inline constexpr WeightRole GdnConv = static_cast<WeightRole>(15);
inline constexpr WeightRole GdnALog = static_cast<WeightRole>(16);
inline constexpr WeightRole GdnDtBias = static_cast<WeightRole>(17);
inline constexpr WeightRole GdnGateNorm = static_cast<WeightRole>(18);
inline constexpr WeightRole GdnOut = static_cast<WeightRole>(19);
inline constexpr WeightRole AttnQNorm = static_cast<WeightRole>(20);
inline constexpr WeightRole AttnKNorm = static_cast<WeightRole>(21);
inline constexpr WeightRole LmHead = static_cast<WeightRole>(22);
// Issue #190 §3.2: the model vocabulary embedding table, bound like any dense
// weight. Review 1.3 moved the gather into the model's entry SOP (node::Embed /
// op::EmbedLookup) — the decode feed supplies token ids only, and this binding
// is what the Embed WorkerOP resolves.
inline constexpr WeightRole EmbedTable = static_cast<WeightRole>(26);

static_assert(static_cast<uint16_t>(EmbedTable) < MAX_DENSE_WEIGHT_ROLES,
              "Qwen dense-weight roles must fit in the packed role table");
}  // namespace role

// ---------------------------------------------------------------------
// 1. Model dimensions (frozen, from config.json text_config)
// ---------------------------------------------------------------------

inline constexpr uint32_t kHidden          = 5120;
inline constexpr uint32_t kIntermediate    = 17408;   // dense MLP, no experts
inline constexpr uint32_t kNumLayers       = 64;
inline constexpr uint32_t kVocab           = 248320;
// LM head partials: logits [rows, 248320] never fit a stage carrier
// (TOKEN_COL_CAP=17408), so LmHead fuses weight sub-block s's (max, argmax)
// into output columns 2s/2s+1 and Argmax reduces the 2S columns.
inline constexpr uint32_t kLmHeadSubBlock    = 128;
inline constexpr uint32_t kLmHeadSubBlocks   = kVocab / kLmHeadSubBlock;
inline constexpr uint32_t kLmHeadPartialCols = 2 * kLmHeadSubBlocks;
static_assert((uint64_t)kLmHeadSubBlocks * kLmHeadSubBlock == kVocab,
              "the vocab must split into exact kLmHeadSubBlock columns");

// Full attention (16 of 64 layers)
inline constexpr uint32_t kNumQHeads       = 24;
inline constexpr uint32_t kNumKVHeads      = 4;
inline constexpr uint32_t kHeadDim         = 256;
inline constexpr uint32_t kQDim            = kNumQHeads  * kHeadDim;   // 6144
inline constexpr uint32_t kKVDim           = kNumKVHeads * kHeadDim;   // 1024
// partial_rotary_factor 0.25 -> RoPE touches only the first 64 of 256 dims.
inline constexpr uint32_t kRotaryDim       = kHeadDim / 4;             // 64
// attn_output_gate=true: q_proj emits q AND its gate, so its output is 2*kQDim.
inline constexpr bool     kAttnOutputGate  = true;

// Linear attention / Gated DeltaNet (48 of 64 layers)
inline constexpr uint32_t kLinKeyHeads     = 16;
inline constexpr uint32_t kLinValueHeads   = 48;
inline constexpr uint32_t kLinKeyHeadDim   = 128;
inline constexpr uint32_t kLinValueHeadDim = 128;
inline constexpr uint32_t kLinQKDim        = kLinKeyHeads   * kLinKeyHeadDim;    // 2048
inline constexpr uint32_t kLinVDim         = kLinValueHeads * kLinValueHeadDim;  // 6144
inline constexpr uint32_t kLinConvWidth    = 4;
// in_proj_qkv is fused: [q | k | v] = 2048 + 2048 + 6144.
inline constexpr uint32_t kLinQkvDim       = kLinQKDim * 2 + kLinVDim;           // 10240
// mamba_ssm_dtype = float32: the scan MUST accumulate in fp32.

inline constexpr uint32_t kFullAttnInterval = 4;   // 3 linear then 1 full
__host__ __device__ inline bool IsFullAttentionLayer(uint32_t layer_idx) {
    return ((layer_idx + 1u) % kFullAttnInterval) == 0u;
}

// --- kv_cache_mgr region sizing (issue #190 §3.1) ---
// FA layers: ONE region per (slot, layer), BF16, stride = K|V packed per
// token — K block at columns [0, kKVDim), V at [kKVDim, 2*kKVDim).
inline constexpr uint32_t kFaKvStrideElems = 2u * kKVDim;   // 2048 elems/token
// GDN layers: ONE region per (slot, layer), F32 — the recurrent SSM state
// (NV*DV*DK, head-major as GdnScan keeps it) followed by the conv window
// (the (kLinConvWidth-1) previous tokens' qkv prefix, GdnConvSiLU's shape).
inline constexpr uint64_t kGdnSsmElems =
    (uint64_t)kLinValueHeads * kLinValueHeadDim * kLinKeyHeadDim;   // 786432
inline constexpr uint64_t kGdnConvElems =
    (uint64_t)(kLinConvWidth - 1u) * kLinQkvDim;                    // 30720
inline constexpr uint64_t kGdnRegionElems = kGdnSsmElems + kGdnConvElems;
static_assert(kGdnRegionElems == 817152ull,
              "GDN state region: SSM (48*128*128) + conv window (3*10240)");

// Graph-orchestration capacity envelope is now core-owned: it lives in
// capacity.cuh (tapid::capacity::*) so the per-ScoreBoard dynamic graph
// instance can size its arrays without a cycle back through buffer_types.cuh,
// AND without core including this (or any) model header. Every consumer
// spells it tapid::capacity::kListGroupCap directly; nothing is re-exported
// into the qwen27b namespace any more.

// ---------------------------------------------------------------------
// 2. Carrier sizing preconditions
//
// These are STATIC ASSERTS, not documentation. The stock 5a config cannot
// carry this model: TOKEN_COL_CAP=8192 < kIntermediate=17408, so the MLP
// intermediate activation does not fit a DataBlock. Raising TOKEN_COL_CAP
// while N_ROWS_BUFFER stays 8192 makes every block 544 MiB, so N_ROWS_BUFFER
// must come down in the same change. Owner: whoever holds config.cuh (NOT
// the interns — whole-system blast radius).
// ---------------------------------------------------------------------

static_assert(TOKEN_COL_CAP >= qwen27b::kIntermediate,
              "TOKEN_COL_CAP must be >= 17408: the dense MLP intermediate "
              "activation [rows, 17408] must fit one DataBlock row stride. "
              "Raise TOKEN_COL_CAP in config.cuh and lower N_ROWS_BUFFER in "
              "the same change or every block becomes 544 MiB.");

static_assert((uint64_t)tapid::capacity::kMaxTokens *
                  (uint64_t)TOKEN_COL_CAP * sizeof(float) <=
                  tapid::capacity::kMaxDataBlockBytes,
              "The selected model carrier exceeds its DataBlock capacity envelope.");

// Moved from the former qwen27b_capacity.cuh (Phase 1 project-layout): the
// per-ScoreBoard graph instance partitions N_ROWS_BUFFER into row groups of
// ROW_DIM_PER_BLOCK, so the carrier must divide evenly.
static_assert(N_ROWS_BUFFER % ROW_DIM_PER_BLOCK == 0u,
              "Qwen graph row groups require an integral carrier partition");

// ---------------------------------------------------------------------
// 3. Op-id allocation
//
// TWO SEPARATE ID SPACES. Do not confuse them.
//
//   BlockClass — SOP key, a POSITION KIND in the pipeline program.
//                REGISTER_SOP(tag, node_kind, desc). Capped by
//                MAX_BLOCK_CLASS (= 64). Test code holds 20..32.
//   FuncType   — WorkerOP key, WHICH COMPUTE BODY runs.
//                REGISTER_WORKER_OP(tag, op_id, body, desc). uint8_t.
//                common_op owns 0..6, 8, 9; StageTag=7 and ResidualAdd=24
//                belong to SOP fixtures; model contract ids start at 64.
//                Isolated graph-test binaries may use local ids such as 124/125.
//
// One SOP holds up to MAX_PIPELINE_STAGES stages, each naming a FuncType.
// Ids are allocated by plain cast, which is why a new kernel needs no core
// edit.
// ---------------------------------------------------------------------

// --- FuncType: compute bodies. Client range starts at 64. ---
namespace op {

// Shared / weight-coupled (Track A)
inline constexpr FuncType RmsNorm         = (FuncType)64;
inline constexpr FuncType DenseGemm       = (FuncType)65;  // descriptor-driven; the workhorse
inline constexpr FuncType EmbedLookup     = (FuncType)66;
inline constexpr FuncType LmHead          = (FuncType)67;
// Residual is FOLDED into these two: the branch's last op ADDS the SOP source,
// read via ctx.in(1). There is deliberately no separate residual op — see §5.
// (These keep the *Accum names for id stability; they ADD in(1), they do NOT
// accumulate into out(). Blocked on issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68).)
inline constexpr FuncType DownAccum       = (FuncType)68;  // MLP down  + residual
inline constexpr FuncType OutProjAccum    = (FuncType)69;  // attn/GDN out + residual

// Full attention (Track B)
inline constexpr FuncType QkvProj         = (FuncType)78;  // fused QKV projection (q+gate|k|v), 3 weights
inline constexpr FuncType QkNormRope      = (FuncType)70;  // QK RMSNorm + PARTIAL RoPE
inline constexpr FuncType FullAttnPrefill = (FuncType)71;  // causal, 24:4 GQA + swish gate
inline constexpr FuncType AttnOutGate     = (FuncType)72;  // swish output gate (kdev only)
inline constexpr FuncType FaOutProjAccum  = (FuncType)79;  // attn o_proj + residual (fa_e2e packed layout)

// Gated DeltaNet (Track B)
inline constexpr FuncType GdnConvSiLU     = (FuncType)73;  // causal depthwise conv1d w=4 + SiLU
inline constexpr FuncType GdnScan         = (FuncType)74;  // chunked recurrent scan, fp32
inline constexpr FuncType GdnGateNorm     = (FuncType)75;  // RMSNorm-gated output
inline constexpr FuncType GdnInputProj    = (FuncType)76;  // fused qkvz+ba projection
inline constexpr FuncType GdnScanPrep     = (FuncType)77;  // L2 norm + g/beta prep (runs before scan)

// Output head (80 = kRouteToDev1Op in route_sop.cu)
inline constexpr FuncType Argmax          = (FuncType)81;  // argmax over LmHead chunk partials

// Harness template only — not part of the model. Keep it registered so
// `kdev.sh example_scale` proves the toolchain on a fresh checkout.
inline constexpr FuncType ExampleScale     = (FuncType)127;

// GateUpSwiGLU (common_op::GateUpSwiGLU) and Down (common_op::Down) are ALREADY
// registered by the in-tree expert-FFN body TU and are reused verbatim for the dense
// MLP: gate [17408,5120], up [17408,5120], down [5120,17408] each hold exactly
// 17408*5120 = 89,128,960 elements, so the existing uniform weight stride
// addresses all three and MAX_JOB_WEIGHTS=3 fits exactly.

}  // namespace op

// --- BlockClass: pipeline position kinds. Client range 33..63. ---
namespace node {

inline constexpr BlockClass Embed          = (BlockClass)33;
inline constexpr BlockClass InputNorm      = (BlockClass)34;
inline constexpr BlockClass LinearMixer    = (BlockClass)35;  // GDN, 48 layers
inline constexpr BlockClass FullMixer      = (BlockClass)36;  // attention, 16 layers
inline constexpr BlockClass PostAttnNorm   = (BlockClass)37;
inline constexpr BlockClass Mlp            = (BlockClass)38;
inline constexpr BlockClass FinalNorm      = (BlockClass)39;
inline constexpr BlockClass Head           = (BlockClass)40;

}  // namespace node

// Guard the allocation against the caps and against the test id ranges.
static_assert((uint16_t)node::Head < MAX_BLOCK_CLASS,
              "Qwen node kinds must stay under MAX_BLOCK_CLASS");
static_assert((uint16_t)node::Embed > 32u,
              "BlockClass 20..32 belong to the Step 4.5 test vocabulary");

// ---------------------------------------------------------------------
// 4. KernelDescriptors
//
// KernelDescriptor{ n_inputs, n_weights, produces_dep, dim_rule,
//                   weight_layout, weight_extent, ..., reduction_width }.
//
// produces_dep — the synchronization the NEXT stage must observe before it may
//   start. It is a LOAD-TIME input now: the graph builder turns it into the
//   edges between one stage's lists and the next's. Pick the WEAKEST legal value:
//     TileLocal   next stage's tile waits only for MY same tile   (elementwise)
//     RowStripe   next stage waits for ALL COLUMNS of its row     (row reductions, GEMM)
//     FullBarrier next stage waits for ALL of my jobs
//   Too strong serializes; too weak races silently.
//
// dim_rule — how params.gemm.{tile_m,tile_n,tile_k} become ctx.K / ctx.N and
//   the in/out/weight strides, AND how consecutive j.wt[] entries are spaced
//   (WorkerWeightStrideElements = inner_K * cols).
//     Identity  rows=tile_m, cols=inner_K=tile_k   (same in/out width)
//     GemmLike  rows=tile_m, cols=tile_n, K=tile_k (distinct in/out width)
// ---------------------------------------------------------------------

namespace desc {

// RMSNorm: output row r reads ALL of row r (sum of squares) -> RowStripe.
// One weight: the [5120] scale vector.
inline constexpr tapid::KernelDescriptor RmsNorm{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::RowReduce, 0u, 128u, 0u, 0u};

// Generic projection. Every QKV / o_proj / in_proj_* / out_proj instance uses
// this one descriptor with different tile_k/tile_n.
inline constexpr tapid::KernelDescriptor DenseGemm{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};

// Embedding (review 1.3): input is [T, 1] F32 token ids, output is [T, kHidden]
// — the degenerate GEMM view of a vocabulary gather. GemmLike with tile_k = 1
// (the id column: inner_K <= input_cols keeps the row-preserving ABI happy)
// and tile_n = kHidden (the table row width). The body does the gather itself;
// the dim rule only fixes the extent algebra. Output tile depends only on its
// own rows -> TileLocal.
inline constexpr tapid::KernelDescriptor EmbedLookup{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};

// LM head: [rows, 5120] x [5120, 248320]. Logits are never a stage carrier
// (248320 > TOKEN_COL_CAP), so a job's output columns [2s, 2s+2j) are the
// slots of its j weight sub-blocks (kLmHeadSubBlock columns each) and the
// body fuses each sub-block's (max, argmax) into its 2 columns. The weight
// column range is the body's own mapping, not the DimRule output width —
// hence OpDefined.
inline constexpr tapid::KernelDescriptor LmHead{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};

// Argmax reduce over the chunk partials: [rows, kLmHeadPartialCols] ->
// [rows, 2] (max logit, token id). GemmLike: K = tile_k reads the 2C-wide
// partial row, N = tile_n writes 2 columns.
inline constexpr tapid::KernelDescriptor Argmax{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};

// Residual-accumulating projections (option C). Same arity/rules as DenseGemm;
// the difference is entirely in the body epilogue (+= instead of =).
// n_inputs = 2 is the OPT-IN for the residual carrier: a body declaring 2 inputs
// at stage > 0 receives the SOP source as in(1). See section 5.
inline constexpr tapid::KernelDescriptor DownAccum{
    2u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};
inline constexpr tapid::KernelDescriptor OutProjAccum{
    2u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};

// QK RMSNorm + partial RoPE. Per-head row reduction over head_dim -> RowStripe.
// Two weights: q_norm [256], k_norm [256].
inline constexpr tapid::KernelDescriptor QkNormRope{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::RowReduce, tapid::capacity::kWorkerSmemBytes,
    128u, 0u, 0u, 0u, 256u};

// Fused QKV projection: hidden_states → [q+gate | k | v] = [rows, 14336].
// Three weights: Wq [5120,12288], Wk [5120,1024], Wv [5120,1024].
// QkvProj is the ONLY stage a FullMixer SOP adds; QkNormRope / FullAttnPrefill /
// OutProjAccum are already allocated and reuse the same packed carrier.
inline constexpr tapid::KernelDescriptor QkvProj{
    1u, 3u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};

// Causal full attention. Softmax is a row reduction -> RowStripe.
//
// Q/K/V arrive as ONE packed carrier, not three. The preceding stage is a single
// QkvProj body holding three weights (Wq, Wk, Wv) -- MAX_JOB_WEIGHTS is 3, which
// fits exactly -- and writing [q_and_gate | k | v] = 12288 + 1024 + 1024 = 14336
// columns, under TOKEN_COL_CAP. This body slices that buffer by known offsets.
// (GDN is simpler still: in_proj_qkv is already ONE fused [10240, 5120] weight.)
// in(1) is the residual carrier (section 5), not a second activation.
inline constexpr tapid::KernelDescriptor FullAttnPrefill{
    2u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 0u};

// Swish output gate: elementwise over (attn_out, gate) -> TileLocal.
inline constexpr tapid::KernelDescriptor AttnOutGate{
    2u, 0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};

// FA attention output projection + residual. Same math as OutProjAccum, but the
// FA e2e packed weight layout differs from GDN's, so it has its own body.
inline constexpr tapid::KernelDescriptor FaOutProjAccum{
    2u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};

// GDN causal depthwise conv1d (width 4) + SiLU.
//
// produces_dep = FullBarrier, and this is NOT conservatism. The scan that
// follows is sequential over sequence positions, and StageDependency has no
// "all previous rows" value — RowStripe only gates on all COLUMNS of the
// consumer's own row. FullBarrier is the only value that makes the scan see a
// fully materialized input. This is a correctness constraint and a throughput
// ceiling on 48 of 64 layers; it is the price of the simple scan and should be
// revisited only with a chunked formulation that declares its own carry.
inline constexpr tapid::KernelDescriptor GdnConvSiLU{
    1u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};

// Fused qkvz+ba projection (RMSNorm output → qkv+z+ba, one stage).
// 1 input (RMSNorm output), 2 weights:
//   weight(0): w_qkvz_kmajor [hidden, QKVZ_DIM]  (real: [5120,16384])
//   weight(1): w_ba_kmajor   [hidden, BA_DIM]    (real: [5120,96])
// Output: [qkv(QKV_DIM=10240) | z(V_DIM=6144) | ba(2*NV=96)] = 16480 cols.
// QKVZ_DIM = kLinQkvDim + kLinVDim = 10240+6144 = 16384.
inline constexpr tapid::KernelDescriptor GdnInputProj{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};

// Scan preparation: L2-norm q/k (k_heads-wide) + compute g,beta from ba + A_log + dt_bias.
// Input:  [conv_qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  (16480 cols)
// Weights: wt(0)=A_log[NV], wt(1)=dt_bias[NV]
// Output: [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]
//         real: 10240 + 6144 + 48 + 48 + 4 = 16484 < TOKEN_COL_CAP=17408
// Tail dims let GdnScan read head dimensions at runtime (any tier).
// FullBarrier: the scan that follows is sequential over all rows.
inline constexpr tapid::KernelDescriptor GdnScanPrep{
    1u, 2u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 0u};

// Gated DeltaNet recurrence.  fp32 mandatory.  No weights.
// Input:  [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]
//         dims from tail K-4..K-1.  SIMT: 128 threads/DV, one head per tile.
//         Matches upstream delta-rule: S*=exp(g), delta=(v-S@k)*beta, S+=k⊗delta.
// Output: [scan_out(NV*DV) | z(NV*DV)]
inline constexpr tapid::KernelDescriptor GdnScan{
    1u, 0u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Sequence, tapid::capacity::kWorkerSmemBytes,
    0u, 256u, 0u};

// RMSNorm-gated output. Single input [scan_out(V_DIM) | z(V_DIM)]; weight [V_DIM].
// Per-head RMS over DV=128 elements matching vLLM RMSNormGated(normalized_shape=128).
inline constexpr tapid::KernelDescriptor GdnGateNorm{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::RowReduce, 0u, 128u, 0u, 0u, 0u, 128u};

}  // namespace desc

// ---------------------------------------------------------------------
// 5. Residual convention — reads the SOP source via ctx.in(1)
//
// Qwen layer dataflow:
//     h = x + Mixer(RMSNorm(x))
//     y = h + MLP(RMSNorm(h))
//
// `x` must be readable when the branch's last op runs. TAPID expresses this by
// keeping the ENTIRE fork-join inside ONE multi-stage SOP: the SOP's source
// block is held B_INUSE for the SOP's whole duration, so the last stage can add
// it back.
//
// GDN branch = one SOP (7 stages, well under MAX_PIPELINE_STAGES=16):
//
//   stage 0  RMSNorm        in: SOP source (x)    → [rows, 5120]
//   stage 1  GdnInputProj   qkvz+ba projections    → [rows, 16480]  qkv|z|ba
//   stage 2  GdnConvSiLU    conv on qkv prefix     → [rows, 16480]  conv_qkv|z|ba
//   stage 3  GdnScanPrep    L2 norm + g/beta       → [rows, 16484]  qkv_normed|z|g|beta|tail
//   stage 4  GdnScan        recurrence only        → [rows, 12288]  scan_out|z
//   stage 5  GdnGateNorm    RMSNorm-gated output   → [rows, 6144]
//   stage 6  OutProjAccum   out_proj + residual    → SOP sink [rows, 5120]
//
// Column layout (real): qkv=10240, z=6144, g=48, beta=48, tail(NK|DK|NV|DV)=4.
// Total: 10240+6144+48+48+4 = 16484 < TOKEN_COL_CAP=17408.
// GdnScanPrep L2-norms q/k, computes g/beta, appends tail dims so GdnScan
// can read NK,DK,NV,DV at runtime. GdnScan expands q/k to v_heads during recurrence.
//
// A body reaches x by declaring n_inputs = 2 and reading ctx.in(1):
//
//     out[i] = computed + ctx.in(1)[i];      // ctx.in(1) == x, every stage > 0
//
// >>> BLOCKED until issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68) lands. <<<
// Today stages > 0 receive ONLY the previous scratch as in[0]; in[1] is nullptr
// (multi-input operands are stamped only at stage 0). The fix is ~3 lines in
// src/core/device_side/daemon/scheduler_daemons.cu. Do not write OutProjAccum / DownAccum against a
// workaround — wait for the core change.
//
// What this convention is NOT:
//   * NOT accumulate-into-a-preseeded-sink. An earlier draft of this header said
//     the sink arrives holding x and bodies should do `+=`. That was wrong:
//     ClaimReservedSink picks the first eligible block, so a later step's sink
//     cannot be pinned to the block holding x. Bodies ADD ctx.in(1); they do not
//     accumulate into ctx.out().
//   * NOT SOP.n_pinned. That holds a block ACROSS SOPs and is a different
//     (already-landed) mechanism. The Qwen residual does not need it.
//   * NOT a combine window. A retained sink silently degrades Mode L to Mode T
//     on every layer.
//
// Other constraints that still hold:
//   * The whole fork-join must be ONE SOP. Split it across two program steps and
//     x is unreachable again.
//   * MAX_PIPELINE_STAGES is 16; the GDN branch needs 5.
// ---------------------------------------------------------------------

}  // namespace qwen27b

#endif  // MODELS_MODEL_SPEC_CUH
