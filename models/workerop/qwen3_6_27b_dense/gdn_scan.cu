// models/workerop/qwen3_6_27b_dense/gdn_scan.cu
//
// Stage 4: gated delta recurrence.  128 threads per v_head, SIMT cooperative over
// DV dimension.  Matches upstream HuggingFace torch_chunk_gated_delta_rule:
//   S *= exp(g)
//   kv_mem = S @ k
//   delta  = (v - kv_mem) * beta
//   S += k ⊗ delta
//   o = (S @ q) / sqrt(DK)
//
// Input:  [qkv_normed(QKV_DIM) | z(V_DIM) | g(NV) | beta(NV) | NK | DK | NV | DV]
// Output: [scan_out(NV*DV) | z(NV*DV)]

#include "tapid/worker_op.cuh"
#include "tapid/runtime_tensor.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "gdn_prefill_e2e.cuh"
#include "tapid/kv_state.cuh"

namespace {

__device__ bool GdnScanBody(tapid::TileCtx& ctx)
{
    if (ctx.in_[0] == nullptr || ctx.out_ == nullptr ||
        !tapid::RuntimeTileStorageSupported(ctx, 0u)) return false;
    const tapid::RuntimeInput input(ctx.in_[0], ctx.in_dtype);
    const tapid::RuntimeOutput output(ctx.out_, ctx.out_dtype);

    const bool encoded =
        qwen27b::gdn_e2e::HasEncodedDims(ctx.params.extended.metadata);
    qwen27b::gdn_e2e::Dims encoded_dims{};
    if (encoded && !qwen27b::gdn_e2e::DecodeParams(
                       ctx.params.extended.metadata, &encoded_dims)) return false;

    const uint32_t M       = ctx.row_end - ctx.row_beg;
    const uint32_t row_beg = ctx.row_beg;
    const uint32_t K       = ctx.K;
    const uint32_t col_beg = ctx.col_beg;
    const uint32_t col_end = ctx.col_end;
    const uint32_t tid     = ctx.tl.linear_id;
    const uint32_t n_thr   = ctx.tl.stride;

    // Dims from tail: [NK | DK | NV | DV] at K-4..K-1
    const uint32_t NK = (uint32_t)input[K - 4u];
    const uint32_t DK = (uint32_t)input[K - 3u];
    const uint32_t NV = (uint32_t)input[K - 2u];
    const uint32_t DV = (uint32_t)input[K - 1u];
    if (ctx.row_beg != 0u || DK > 128u || DV > ctx.tl.stride ||
        NK == 0u || NV % NK != 0u ||
        (encoded && (NK != encoded_dims.nk || DK != encoded_dims.dk ||
                     NV != encoded_dims.nv || DV != encoded_dims.dv))) return false;
    const uint32_t GQA = NV / NK;
    const uint32_t QKV_DIM = NK*DK + NK*DK + NV*DV;

    const uint32_t hv_beg = col_beg / DV;
    const uint32_t hv_end = min((col_end + DV - 1u) / DV, NV);

    // q scale: upstream applies 1/sqrt(DK) to query
    const float q_scale = rsqrtf((float)DK);

    // Shared memory for k[DK] and kv_mem[DV] per head iteration
    extern __shared__ float smem[];
    float* k_smem    = smem;
    float* q_smem    = k_smem + DK;
    float* kv_smem   = q_smem + DK;

    // ---- recurrence: one v_head per tile, SIMT over DV ----
    // Issue #190 §3.1: the slot's GDN region carries the recurrence state S
    // across steps: SSM at region offset 0, layout hv*(DV*DK) + dv*DK + dk
    // (F32). The state is reloaded before the t-loop and committed after it —
    // exactly one CTA runs per (slot, layer, hv) (the row_beg==0 guard above),
    // so the load/store is single-writer. An invalid view (!reg.valid(), no
    // KvConfigure / golden run) keeps the zero-initialized pre-decode
    // behavior.
    //
    // Review 1.6: rows of a multi-sequence block are walked as PER-SEQUENCE
    // segments (rows of one sequence are contiguous — the feeders never
    // interleave). Each segment reloads its own sequence's state, runs the
    // recurrence over the segment's rows, and commits back, so a batched
    // decode block interleaves nothing. A single-segment block (one prefill;
    // one decode row) executes exactly the old reload/run/commit sequence,
    // and a sidecar-less block (golden run) is one segment with no state —
    // the recurrence then evolves in registers only, as before.
    const TokenId* side = ctx.token_in_[0];
    for (uint32_t hv = hv_beg; hv < hv_end; hv++) {
        const uint32_t kh = hv / GQA;

        const uint32_t V_DIM = NV * DV;
        const uint32_t GB_OFF = QKV_DIM + V_DIM;

        const uint32_t q_off = kh * DK;
        const uint32_t k_off = NK * DK + kh * DK;
        const uint32_t v_off = 2u * NK * DK + hv * DV;

        uint32_t t = 0u;
        while (t < M) {
            // Segment extent: rows while the sidecar seq_id holds. Without a
            // sidecar there is exactly one segment (no per-row identity).
            uint32_t seg_rows = 1u;
            if (side != nullptr) {
                while (t + seg_rows < M &&
                       side[row_beg + t + seg_rows].seq_id ==
                           side[row_beg + t].seq_id) {
                    seg_rows++;
                }
            } else {
                seg_rows = M;
            }
            // Explicit kind guard (review 1.2: dtype is storage width, not
            // region identity): only a fixed-state region is the recurrence
            // block.
            const tapid::KvStateView& reg =
                ctx.state_for_row(row_beg + t);
            const bool reg_ok = (side != nullptr) && reg.is_fixed_state();

            // Thread tid owns state row: state[idx] for idx ∈ [0, DK)
            // Only threads 0..DV-1 are active (DV=128 ≤ n_thr=256)
            float state[128];  // DK=128 fixed
            if (reg_ok && tid < DV) {
                // §3.1: reload this head's persistent state from the region.
                const float* s_base = (const float*)reg.state_block();
                const uint64_t s_idx =
                    (uint64_t)hv * (DV * DK) + (uint64_t)tid * DK;
                for (uint32_t j = 0; j < DK; j++) state[j] = s_base[s_idx + j];
            } else {
                for (uint32_t j = 0; j < DK; j++) state[j] = 0.0f;
            }

            for (uint32_t tt = 0; tt < seg_rows; tt++) {
                const auto in_row =
                    input + (uint64_t)(row_beg + t + tt) * ctx.in_stride;
                const float g_raw = in_row[GB_OFF + hv];
                const float beta  = in_row[GB_OFF + NV + hv];

                // Threads 0..DK-1 load k, q into smem
                if (tid < DK) {
                    k_smem[tid] = in_row[k_off + tid];
                    q_smem[tid] = in_row[q_off + tid] * q_scale;
                }

                // Step 1: decay S (all active threads, 0..DV-1)
                if (tid < DV) {
                    const float g_decay = expf(g_raw);
                    for (uint32_t j = 0; j < DK; j++)
                        state[j] *= g_decay;
                }
                __syncthreads();

                // Step 2: kv_mem = S @ k
                if (tid < DV) {
                    float kv = 0.0f;
                    for (uint32_t j = 0; j < DK; j++)
                        kv += state[j] * k_smem[j];
                    kv_smem[tid] = kv;
                }
                __syncthreads();

                // Step 3: delta = (v - kv_mem) * beta
                // Step 4: S += k ⊗ delta
                if (tid < DV) {
                    const float vi  = in_row[v_off + tid];
                    const float kv  = kv_smem[tid];
                    const float dlt = (vi - kv) * beta;
                    for (uint32_t j = 0; j < DK; j++)
                        state[j] += k_smem[j] * dlt;
                }
                __syncthreads();

                // Step 5: output o = S @ q
                if (tid < DV) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < DK; j++)
                        acc += state[j] * q_smem[j];
                    const uint32_t out_col = hv * DV + tid;
                    output[(uint64_t)(row_beg + t + tt) * ctx.out_stride +
                           out_col] = acc;
                }
                __syncthreads();
            }

            // §3.1: commit the evolved state back to the region (the next
            // decode step's scan reloads it; prefill's commit is the decode
            // step-1 load).
            if (reg_ok && tid < DV) {
                float* s_base = (float*)reg.state_block();
                const uint64_t s_idx =
                    (uint64_t)hv * (DV * DK) + (uint64_t)tid * DK;
                for (uint32_t j = 0; j < DK; j++) s_base[s_idx + j] = state[j];
            }
            t += seg_rows;
        }
    }

    // ---- pass through z ----
    const uint32_t V_DIM = NV * DV;
    const uint32_t z_beg = (col_beg > V_DIM) ? col_beg : V_DIM;
    const uint32_t z_end = min(col_end, V_DIM + V_DIM);
    for (uint32_t i = tid; i < M * (z_end - z_beg); i += n_thr) {
        if (z_end <= z_beg) break;
        const uint32_t t = i / (z_end - z_beg);
        const uint32_t c = z_beg + i % (z_end - z_beg);
        output[(uint64_t)(row_beg + t) * ctx.out_stride + c] =
            input[(uint64_t)(row_beg + t) * ctx.in_stride +
                      QKV_DIM + (c - V_DIM)];
    }

    return true;
}

constexpr tapid::KernelDescriptor GDN_SCAN_DESC = qwen27b::desc::GdnScan;

}  // namespace

REGISTER_WORKER_OP(qwen27b_gdn_scan,
                   qwen27b::op::GdnScan,
                   GdnScanBody,
                   GDN_SCAN_DESC);
