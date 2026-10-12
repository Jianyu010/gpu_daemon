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
#include "tapid/kv_state.cuh"

namespace {

constexpr uint32_t CONV_WIDTH = qwen27b::kLinConvWidth;  // 4

// Issue #190 §3.1: the persistent conv window. The slot's GDN region carries
// the conv-stage INPUT values of the sequence's recent rows so an M==1 decode
// block can form taps that reach before its single row. The window area
// (region offset kGdnSsmElems, kGdnConvElems = 3*QKV_DIM f32) is three
// PARITY BUFFERS: buf[p % 3][c] holds input row (absolute position) p,
// channel c.
//
//   read  — a tap reaching before the row's own sequence history needs
//           absolute position q. Review 1.6: the tap's source is IN-BLOCK
//           iff block row rr = r-(3-tap) carries the SAME seq_id as r
//           (rows of one sequence are contiguous); otherwise it is history
//           of r's sequence at q = side[r].pos - (r - rr). Identical to the
//           old P0 + src_row arithmetic for single-sequence blocks, where
//           side[r].pos == P0 + r. q < 0 → no history, contributes 0
//           (fresh sequence, matches the pre-decode zero behavior).
//   write — the CTA computing output (row r, col c) commits the raw input
//           value: buf[side[r].pos % 3][c] = input[r][c]. The LAST THREE
//           rows of each sequence commit (a decode row's taps reach back
//           three positions, so its window needs exactly those three
//           inputs); exactly one CTA owns each (row, col) output element,
//           and the three committed rows map to three distinct parity
//           buffers, so each buffer cell has a single writer.
//
//   RACE-FREEDOM (per sequence; different sequences own different windows):
//     * single-row segment (a decode row, review 1.6): the tap 3 back reads
//       buf[P % 3][c] — the SAME buffer the commit overwrites (P-3 ≡ P
//       mod 3). Safe because per channel c the only reader and the only
//       writer are the same thread: the element (r, c) owner reads its taps
//       in the loop and commits after, in program order.
//     * multi-row first-prefill segment (P0 == 0): every history tap has
//       q < 0 → no window reads at all; the three committed rows map to
//       three distinct buffers, one writer cell each.
//     * a multi-row segment with P0 > 0 (chunked prefill) WOULD overlap
//       cross-CTA and is NOT supported — the runner contract keeps prefill
//       single-block. Detected per row below as "multi-row segment AND this
//       row's taps read the window" → no commit (honest truncation, not a
//       silent race).
// Review 1.6 per-row segment tests. Rows of one sequence are contiguous in
// a block, so sequence adjacency is a sidecar seq_id compare against the
// BLOCK's real rows (ctx.src_row_n) — a tile may be narrower than the
// segment it slices, but taps and commits are segment-scoped, never
// tile-scoped.
// How many block rows strictly after r (within the sidecar's real rows)
// belong to r's sequence — capped at CONV_WIDTH-1 because that is all the
// commit gate needs. r commits iff fewer than CONV_WIDTH-1 same-seq rows
// follow it, i.e. r is one of the segment's trailing 3 rows: those are the
// only inputs the next decode row's window reads, and committing more would
// put two writers on one parity cell (rows p and p+3 share buf[p % 3]).
__device__ __forceinline__ uint32_t SeqRowsAhead(
    const TokenId* side, uint32_t r, uint32_t side_rows)
{
    if (side == nullptr) return 0u;
    for (uint32_t i = 1u; i < CONV_WIDTH; i++) {
        const uint32_t rr = r + i;
        if (rr >= side_rows) break;
        if (side[rr].seq_id != side[r].seq_id) return i - 1u;
    }
    return CONV_WIDTH - 1u;
}
// True when block row r-1 belongs to r's sequence — i.e. r's segment has
// more than one row in this block.
__device__ __forceinline__ bool SeqRowBehind(const TokenId* side, uint32_t r)
{
    return side != nullptr && r > 0u &&
           side[r - 1u].seq_id == side[r].seq_id;
}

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

    // §3.1: decode window state, per row (review 1.6). The region exists
    // only when KvConfigure armed the slot; the explicit kind check
    // separates fixed-state regions (this operator's parity window) from
    // paged-append regions (issue #190 review 1.2: dtype is storage width,
    // not region identity).
    const TokenId* side = ctx.token_in_[0];
    const uint32_t side_rows =
        (ctx.src_row_n != 0u) ? ctx.src_row_n : n_rows;

    // Per-thread ROW-SCOPED cache (review 1.6 perf): k walks r monotonically,
    // so every row-scoped lookup — state view, sidecar fields, segment
    // gates, the behind-walk — is recomputed only when the row changes.
    // A single-row block (decode) pays them once per thread; the old
    // pre-review code paid them once per LAUNCH, which this restores.
    uint32_t cur_row   = 0xFFFFFFFFu;
    uint64_t cur_seq   = 0u;
    uint32_t cur_pos   = 0u;
    uint32_t back_same = 0u;      // consecutive same-seq rows behind r (≤3)
    float*   win       = nullptr;
    bool     trailing  = false;
    bool     solo_row  = false;

    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;

        if (c < QKV_DIM) {
            if (r != cur_row) {
                cur_row = r;
                // Explicit kind guard (review 1.2): only a fixed-state
                // region carries the conv parity window.
                const tapid::KvStateView& reg = ctx.state_for_row(r);
                win = ((side != nullptr) && reg.is_fixed_state())
                    ? (float*)reg.state_block() + (uint64_t)qwen27b::kGdnSsmElems
                    : nullptr;
                if (side != nullptr) {
                    cur_seq = side[r].seq_id;
                    cur_pos = (uint32_t)side[r].pos;
                    back_same = 0u;
                    for (uint32_t i = 1u; i < CONV_WIDTH; i++) {
                        if (r < i || side[r - i].seq_id != cur_seq) break;
                        back_same = i;
                    }
                    trailing = SeqRowsAhead(side, r, side_rows) <
                               CONV_WIDTH - 1u;
                    solo_row = !SeqRowBehind(side, r);
                } else {
                    // No sidecar (golden/probe): the whole block is one
                    // sequence — the pre-review in-block behavior (capped
                    // by the block start, r itself, so taps never go
                    // negative).
                    cur_seq = 0u; cur_pos = 0u;
                    back_same = (r < CONV_WIDTH - 1u) ? r : (CONV_WIDTH - 1u);
                    trailing = false; solo_row = false;
                }
            }

            // Causal depthwise conv: output[r] sees input[r-3..r]. A tap is
            // in-block iff it reaches one of r's own back_same rows; else
            // it is history of r's sequence at q = pos - back.
            float acc = 0.0f;
            bool reads_window = false;   // any history tap with q >= 0
            for (uint32_t tap = 0; tap < CONV_WIDTH; tap++) {
                const uint32_t back = CONV_WIDTH - 1u - tap;
                if (back_same >= back) {
                    const uint32_t src_row = r - back;
                    acc += input[(uint64_t)src_row * ctx.in_stride + c]
                         * conv_weight[(uint64_t)c * CONV_WIDTH + tap];
                } else if (win != nullptr) {
                    // §3.1: tap reaches before r's in-block history —
                    // parity buffer of the absolute position it names.
                    const int q = (int)cur_pos - (int)back;
                    if (q >= 0) {
                        reads_window = true;
                        acc += win[(uint64_t)(q % 3) * QKV_DIM + c]
                             * conv_weight[(uint64_t)c * CONV_WIDTH + tap];
                    }
                }
            }
            // SiLU: x * sigmoid(x)
            output[(uint64_t)r * ctx.out_stride + c] =
                acc * (1.0f / (1.0f + expf(-acc)));

            // §3.1: commit the raw input value of each sequence's trailing
            // three rows (the next decode row's window reads exactly those;
            // single writer per cell; write buffer disjoint from this
            // launch's read buffers — see the race-freedom note above).
            // Race gate: a single-row segment is always safe (same thread);
            // a multi-row segment may commit only when its rows read no
            // window cells (first prefill, q < 0 everywhere). The skip arm
            // is the chunked-prefill shape — unreachable through today's
            // host paths (submit stamps pos = r, the decode feed is one
            // row per sequence) but it must never pass silently if a
            // future path creates it (#190 review §2).
            if (win != nullptr && trailing) {
                if (solo_row || !reads_window) {
                    win[(uint64_t)(cur_pos % 3u) * QKV_DIM + c] =
                        input[(uint64_t)r * ctx.in_stride + c];
                } else if (c == ctx.col_beg) {
                    printf(
                        "tapid gdn_conv_silu: multi-row segment reading its "
                        "parity window (chunked prefill shape, seq pos=%u) — "
                        "window commit skipped; prefill must stay "
                        "single-block\n",
                        cur_pos);
                }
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
