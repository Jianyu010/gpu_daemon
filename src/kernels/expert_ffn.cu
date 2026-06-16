#include "kernels/expert_ffn.cuh"

// K-tile size for shared-memory blocking (matches gemm.cu).
// sA[BK][BM] + sBg[BK][BN] + sBu[BK][BN] = 16*128*4 * 3 = 24 KB per block.
static constexpr uint32_t BK = 16;

// ---------------------------------------------------------------------------
// Stage 0: H = SiLU(X·Wg) ⊙ (X·Wu)
// Two weight matrices accumulated in parallel, then a SwiGLU epilogue.
// ---------------------------------------------------------------------------
__device__ void GateUpSwiGLUTile(
    const float* X, const float* Wg, const float* Wu, float* H,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float accg[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};
    float accu[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    __shared__ float sA[BK][ROW_DIM_PER_BLOCK];
    __shared__ float sBg[BK][COL_DIM_PER_BLOCK];
    __shared__ float sBu[BK][COL_DIM_PER_BLOCK];

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {

        // Load sA: X rows [tile_row, +height), cols [k_base, +BK).
        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
            uint32_t m = i / BK;   // row within tile
            uint32_t k = i % BK;   // k within this BK block
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k][m] = (m < tile_height && global_k < K)
                       ? X[global_row * K + global_k]
                       : 0.f;
        }

        // Load sBg/sBu: Wg/Wu rows [k_base, +BK), cols [tile_col, +width).
        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;   // k within this BK block
            uint32_t n = i % COL_DIM_PER_BLOCK;   // col within tile
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            bool ok = (global_k < K && n < tile_width);
            sBg[k][n] = ok ? Wg[global_k * N + global_col] : 0.f;
            sBu[k][n] = ok ? Wu[global_k * N + global_col] : 0.f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = sA[k][t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    accg[r][c] += a * sBg[k][t.x * COL_DIM_PER_THREAD + c];
                    accu[r][c] += a * sBu[k][t.x * COL_DIM_PER_THREAD + c];
                }
            }
        }

        __syncthreads();
    }

    // SwiGLU epilogue: H = SiLU(g) * u, with SiLU(g) = g / (1 + exp(-g)).
    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= col_end) continue;
            const float g    = accg[r][c];
            const float silu = g / (1.f + expf(-g));
            H[global_row * N + global_col] = silu * accu[r][c];
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Y = H·Wd  (runtime-dim GEMM; same structure as gemm.cu but K,N args).
// ---------------------------------------------------------------------------
__device__ void DownTile(
    const float* Hin, const float* Wd, float* Y,
    uint32_t row_beg, uint32_t row_end,
    uint32_t col_beg, uint32_t col_end,
    uint32_t K, uint32_t N, const ThreadLayout& t)
{
    const uint32_t tile_row    = row_beg;
    const uint32_t tile_col    = col_beg;
    const uint32_t tile_height = row_end - row_beg;
    const uint32_t tile_width  = col_end - col_beg;

    float acc[ROW_DIM_PER_THREAD][COL_DIM_PER_THREAD] = {};

    __shared__ float sA[BK][ROW_DIM_PER_BLOCK];
    __shared__ float sB[BK][COL_DIM_PER_BLOCK];

    for (uint32_t k_base = 0; k_base < K; k_base += BK) {

        for (uint32_t i = t.linear_id; i < ROW_DIM_PER_BLOCK * BK; i += t.stride) {
            uint32_t m = i / BK;
            uint32_t k = i % BK;
            uint32_t global_row = tile_row + m;
            uint32_t global_k   = k_base  + k;
            sA[k][m] = (m < tile_height && global_k < K)
                       ? Hin[global_row * K + global_k]
                       : 0.f;
        }

        for (uint32_t i = t.linear_id; i < BK * COL_DIM_PER_BLOCK; i += t.stride) {
            uint32_t k = i / COL_DIM_PER_BLOCK;
            uint32_t n = i % COL_DIM_PER_BLOCK;
            uint32_t global_k   = k_base   + k;
            uint32_t global_col = tile_col + n;
            sB[k][n] = (global_k < K && n < tile_width)
                       ? Wd[global_k * N + global_col]
                       : 0.f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0; k < BK; k++) {
            #pragma unroll
            for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
                const float a = sA[k][t.y * ROW_DIM_PER_THREAD + r];
                #pragma unroll
                for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
                    acc[r][c] += a * sB[k][t.x * COL_DIM_PER_THREAD + c];
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t global_row = tile_row + t.y * ROW_DIM_PER_THREAD + r;
        if (global_row >= row_end) continue;
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t global_col = tile_col + t.x * COL_DIM_PER_THREAD + c;
            if (global_col >= col_end) continue;
            Y[global_row * N + global_col] = acc[r][c];
        }
    }
}
</content>
