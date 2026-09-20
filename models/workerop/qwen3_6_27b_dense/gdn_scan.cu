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

namespace {

// The logical scan output is narrower than the physical DataBlock row. The
// unused tail is a batch-local sidecar arena: one release/acquire generation
// word per value head followed by the final [NV,DV,DK] recurrence state. This
// avoids changing Job's compact queue ABI or adding a host allocation path.
__device__ inline uint8_t* GdnSidecarWord(
    const tapid::TileCtx& ctx, uint64_t word_index)
{
    const uint32_t elem_bytes = DTypeBytes(ctx.out_dtype);
    if (ctx.out_ == nullptr || elem_bytes == 0u ||
        ctx.out_stride <= ctx.N) return nullptr;
    const uint64_t tail_row_bytes =
        (uint64_t)(ctx.out_stride - ctx.N) * elem_bytes;
    const uint64_t tail_base_bytes = (uint64_t)ctx.N * elem_bytes;
    if ((tail_row_bytes & 3u) != 0u || (tail_base_bytes & 3u) != 0u)
        return nullptr;
    const uint64_t capacity_words =
        (tail_row_bytes * (uint64_t)N_ROWS_BUFFER) / sizeof(uint32_t);
    if (word_index >= capacity_words) return nullptr;
    const uint64_t byte_offset = word_index * sizeof(uint32_t);
    const uint64_t tail_row = byte_offset / tail_row_bytes;
    const uint64_t in_row = byte_offset % tail_row_bytes;
    auto* base = reinterpret_cast<uint8_t*>(ctx.out_);
    return base + tail_row * (uint64_t)ctx.out_stride * elem_bytes +
           tail_base_bytes + in_row;
}

__device__ inline uint32_t GdnSidecarLoadEpoch(
    const tapid::TileCtx& ctx, uint32_t hv)
{
    uint32_t* word = reinterpret_cast<uint32_t*>(GdnSidecarWord(ctx, hv));
    if (word == nullptr) return 0u;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> epoch(*word);
    return epoch.load(cuda::memory_order_acquire);
}

__device__ inline void GdnSidecarStoreEpoch(
    const tapid::TileCtx& ctx, uint32_t hv, uint32_t generation)
{
    uint32_t* word = reinterpret_cast<uint32_t*>(GdnSidecarWord(ctx, hv));
    if (word == nullptr) return;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> epoch(*word);
    epoch.store(generation, cuda::memory_order_release);
}

__device__ inline float* GdnSidecarState(
    const tapid::TileCtx& ctx, uint32_t NV, uint32_t DV, uint32_t DK,
    uint32_t hv, uint32_t dv, uint32_t dk)
{
    const uint64_t state_word =
        (uint64_t)NV + (((uint64_t)hv * DV + dv) * DK + dk);
    return reinterpret_cast<float*>(GdnSidecarWord(ctx, state_word));
}

__device__ inline bool GdnSidecarFits(
    const tapid::TileCtx& ctx, uint32_t NV, uint32_t DV, uint32_t DK)
{
    const uint64_t state_words =
        (uint64_t)NV + (uint64_t)NV * DV * DK;
    return state_words != 0u &&
           GdnSidecarWord(ctx, state_words - 1u) != nullptr;
}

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
    if (DK > 128u || DV > ctx.tl.stride ||
        NK == 0u || NV % NK != 0u ||
        (encoded && (NK != encoded_dims.nk || DK != encoded_dims.dk ||
                     NV != encoded_dims.nv || DV != encoded_dims.dv))) return false;
    const uint32_t GQA = NV / NK;
    const uint32_t QKV_DIM = NK*DK + NK*DK + NV*DV;

    const bool sidecar_fits = GdnSidecarFits(ctx, NV, DV, DK);
    const bool sidecar_enabled = sidecar_fits &&
        ctx.execution_generation != 0u;
    // A nonzero row-begin can only be a chunked invocation. Do not silently
    // recompute it from zero if the sidecar contract is unavailable.
    if (ctx.row_beg != 0u && !sidecar_enabled) return false;

    const uint32_t hv_beg = min(col_beg / DV, NV);
    const uint32_t hv_end = min((col_end + DV - 1u) / DV, NV);

    // q scale: upstream applies 1/sqrt(DK) to query
    const float q_scale = rsqrtf((float)DK);

    // Shared memory for k[DK] and kv_mem[DV] per head iteration
    extern __shared__ float smem[];
    float* k_smem    = smem;
    float* q_smem    = k_smem + DK;
    float* kv_smem   = q_smem + DK;

    // ---- recurrence: one v_head per tile, SIMT over DV ----
    for (uint32_t hv = hv_beg; hv < hv_end; hv++) {
        const uint32_t kh = hv / GQA;

        const uint32_t V_DIM = NV * DV;
        const uint32_t GB_OFF = QKV_DIM + V_DIM;

        const uint32_t q_off = kh * DK;
        const uint32_t k_off = NK * DK + kh * DK;
        const uint32_t v_off = 2u * NK * DK + hv * DV;

        // Thread tid owns state row: state[idx] for idx ∈ [0, DK)
        // Only threads 0..DV-1 are active (DV=128 ≤ n_thr=256)
        float state[128] = {};  // DK=128 fixed

        if (sidecar_enabled && ctx.row_beg != 0u) {
            while (GdnSidecarLoadEpoch(ctx, hv) !=
                   ctx.execution_generation) {
                __nanosleep(64u);
            }
            if (tid < DV) {
                for (uint32_t j = 0; j < DK; j++) {
                    float* saved = GdnSidecarState(
                        ctx, NV, DV, DK, hv, tid, j);
                    if (saved == nullptr) return false;
                    state[j] = *saved;
                }
            }
        }

        for (uint32_t t = 0; t < M; t++) {
            const auto in_row = input + (uint64_t)(row_beg + t) * ctx.in_stride;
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
                output[(uint64_t)(row_beg + t) * ctx.out_stride + out_col] = acc;
            }
            __syncthreads();
        }

        if (sidecar_enabled) {
            if (tid < DV) {
                for (uint32_t j = 0; j < DK; j++) {
                    float* saved = GdnSidecarState(
                        ctx, NV, DV, DK, hv, tid, j);
                    if (saved == nullptr) return false;
                    *saved = state[j];
                }
            }
            __syncthreads();
            __threadfence();
            if (tid == 0u) {
                GdnSidecarStoreEpoch(
                    ctx, hv, ctx.execution_generation);
            }
            __syncthreads();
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
