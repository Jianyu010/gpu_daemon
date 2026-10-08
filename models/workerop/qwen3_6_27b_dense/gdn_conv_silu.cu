// models/workerop/qwen3_6_27b_dense/gdn_conv_silu.cu
//
// Stage 2 of the GDN LinearMixer SOP.
// Pipeline input:  [qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  = [rows, K]
//                  real: [10240 | 6144 | 96] = 16480
// Weight:          conv kernel [QKV_DIM, 4] — depthwise, one 4-tap filter per channel
// Output:          [conv_qkv(QKV_DIM) | z(V_DIM) | ba(2*NV)]  = [rows, K]
//
// Operation:
//   cols [0, QKV_DIM): causal depthwise conv1d(width=4) + SiLU
//   cols [QKV_DIM, K): pass through unchanged
//
// NOTE: dim_rule=Identity sets ctx.weight_stride=K, but the conv weight has only
// 4 columns. This body hardcodes CONV_WIDTH=4 for weight indexing.

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "gdn_prefill_e2e.cuh"
#include "core/kv_cache/kv_cache_mgr.cuh"

namespace {

constexpr uint32_t CONV_WIDTH = qwen27b::kLinConvWidth;  // 4

// Issue #190 §3.1: the persistent conv window. The slot's GDN region carries
// the conv-stage INPUT values of the sequence's recent rows so an M==1 decode
// block can form taps that reach before its single row. The window area
// (region offset kGdnSsmElems, kGdnConvElems = 3*QKV_DIM f32) is three
// PARITY BUFFERS: buf[p % 3][c] holds input row (absolute position) p,
// channel c.
//
//   read  — a tap at block-relative src_row < 0 needs absolute position
//           q = P0 + src_row (P0 = block start pos, from the TokenId sidecar):
//           q < 0 → no history, contributes 0 (fresh sequence, matches the
//           pre-decode zero behavior); else acc += buf[q % 3][c] * w[c][tap].
//   write — the CTA computing output (row r, col c) commits the raw input
//           value: buf[(P0 + r) % 3][c] = input[r][c], for the trailing rows
//           r >= N-3 (N = src_row_n). Exactly one CTA owns each (row, col)
//           output element, so each buffer cell has a single writer.
//
//   RACE-FREEDOM: within one launch, readers touch buf[q % 3] with q < P0;
//   writers touch buf[(P0 + r) % 3] with r >= N-3. Two shapes occur in the
//   decode flow, and both are safe:
//     * decode (N == 1): the tap at src_row == -3 reads buf[P0 % 3][c] — the
//       SAME buffer the commit overwrites (P0-3 ≡ P0 mod 3). Safe because
//       per channel c the only reader and the only writer are the same
//       thread: the element (0, c) owner reads its taps in the loop and
//       commits after, in program order. No other element touches
//       window channel c.
//     * first prefill (P0 == 0): every tap has q < 0 → no reads at all;
//       the three committed rows map to three distinct buffers, one writer
//       cell each.
//   A multi-row block with P0 > 0 (chunked prefill) WOULD overlap cross-CTA
//   and is NOT supported — the runner contract keeps prefill single-block.
__device__ bool GdnConvSiLUBody(tapid::TileCtx& ctx)
{
    const bool encoded =
        qwen27b::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen27b::gdn_e2e::Dims dims{};
    if (ctx.in_[0] == nullptr || ctx.wt_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 1u)) {
        return false;
    }
    if (encoded && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &dims)) return false;

    const uint32_t n_rows  = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols  = ctx.col_end - ctx.col_beg;
    const uint32_t QKV_DIM = encoded
        ? 2u * dims.nk * dims.dk + dims.nv * dims.dv
        : qwen27b::kLinQkvDim;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeInput conv_weight(ctx.wt_[0], ctx.weight_dtype(0));
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    // §3.1: decode window state. Region exists only when KvConfigure armed
    // the slot; the explicit kind check separates fixed-state regions (this
    // operator's parity window) from paged-append regions (issue #190 review
    // 1.2: dtype is storage width, not region identity).
    const TokenId* side = ctx.token_in_[0];
    const tapid::KvRegionDesc* reg = nullptr;
    uint32_t pos0 = 0u;                       // block start absolute position
    uint32_t seq_rows = (ctx.src_row_n != 0u) ? ctx.src_row_n : n_rows;
    if (side != nullptr) {
        const tapid::KvRegionDesc* r =
            tapid::KvLookup((uint32_t)side[0].seq_id, ctx.layer_idx);
        if (r != nullptr &&
            r->kind == (uint32_t)tapid::KvRegionKind::FixedState) {
            reg  = r;
            pos0 = (uint32_t)side[0].pos;
        }
    }
    float* win = (reg != nullptr)
        ? (float*)reg->base + (uint64_t)qwen27b::kGdnSsmElems : nullptr;
    // Commit only in the shapes the runner produces (see race-freedom note).
    const bool win_commit = (win != nullptr) && (seq_rows == 1u || pos0 == 0u);

    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;

        if (c < QKV_DIM) {
            // Causal depthwise conv: output[r] sees input[r-3..r].
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < CONV_WIDTH; tap++) {
                const int src_row = (int)r - (int)(CONV_WIDTH - 1 - tap);
                if (src_row >= 0) {
                    acc += input[(uint64_t)src_row * ctx.in_stride + c]
                         * conv_weight[(uint64_t)c * CONV_WIDTH + tap];
                } else if (win != nullptr) {
                    // §3.1: tap reaches before the block — parity buffer of
                    // the absolute position it names.
                    const int q = (int)pos0 + src_row;
                    if (q >= 0) {
                        acc += win[(uint64_t)(q % 3) * QKV_DIM + c]
                             * conv_weight[(uint64_t)c * CONV_WIDTH + tap];
                    }
                }
            }
            // SiLU: x * sigmoid(x)
            output[(uint64_t)r * ctx.out_stride + c] =
                acc * (1.0f / (1.0f + expf(-acc)));
            // §3.1: commit the raw input value of the trailing rows (single
            // writer per cell; write buffer is disjoint from this launch's
            // read buffers — see the race-freedom note above).
            if (win_commit && (int)r >= (int)seq_rows - (int)(CONV_WIDTH - 1u)) {
                win[(uint64_t)((pos0 + r) % 3u) * QKV_DIM + c] =
                    input[(uint64_t)r * ctx.in_stride + c];
            }
        } else {
            // Pass through: z, ba
            output[(uint64_t)r * ctx.out_stride + c] =
                input[(uint64_t)r * ctx.in_stride + c];
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor GDN_CONV_SILU_DESC{
    1u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity};

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_conv_silu,
                   qwen27b::op::GdnConvSiLU,
                   GdnConvSiLUBody,
                   GDN_CONV_SILU_DESC);
