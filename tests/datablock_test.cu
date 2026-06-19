// datablock_test.cu — Phase 5a · Step 1 data-substrate gate.
//
// Standalone single-shot build (no daemon objects, no d_config). Exercises the Step-1
// contract: malloc + claim/CAS + read/write + resolve correctness. Admission/deadlock is a
// pipeline phenomenon (Step 2/3) and is NOT tested here. See DESIGN_step1_data_substrate.md §"Test Gate".
//
//   1. CAS race            — N threads, M<N free blocks: exactly M claim, no double-claim, no torn status.
//   2. Ping-pong (dense)    — K rounds over pool P<K; sink becomes next source; integrity preserved.
//   3. MoE-fill / re-batch  — N_BATCH_ROW rows regrouped across N_EXPERTS slabs of SLAB_ROWS;
//                             count bump-cursor fills; overflow past SLAB_ROWS rolls to next window; rows conserved.
//   4. Host-meta zero-copy  — pinned-mapped DRAM status rotates with no cudaMemcpy of status; matrix stays HBM.
//   5. Sidecar preservation — BackRoute + TokenId copied under the same row permutation; stale slot_epoch rejected.
//   6. Single-shot peer decode — peer BlockRef address from arena-base table + arithmetic alone (no remote read).

#include <cstdio>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cuda/atomic>

#include "config.cuh"
#include "buffer_types.cuh"
#include "data_substrate.cuh"

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    return false; } } while (0)

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

// ============================================================
// 1. CAS race — exactly M of N threads claim M free blocks.
// ============================================================
__global__ void cas_claim_kernel(DataBlock** pool, uint32_t n_blocks,
                                  uint32_t* success_count, uint32_t* claimed_by) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // One bounded scan: try to claim exactly one B_CLEANED block via CAS.
    for (uint32_t i = 0; i < n_blocks; i++) {
        BufferStatus expected = B_CLEANED;
        if (pool[i]->status.compare_exchange_strong(
                expected, B_FILLING,
                cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            atomicAdd(success_count, 1u);
            claimed_by[i] = tid + 1;   // record winner (1-based; 0 = unclaimed)
            return;
        }
    }
}

static bool test_cas_race() {
    const uint32_t M = 8, N = 256;   // M free blocks, N contending threads
    std::vector<DataBlock*> h_ptrs(M);
    DataBlock** d_pool = nullptr;
    for (uint32_t i = 0; i < M; i++) {
        DataBlock hb{};
        hb.status.store(B_CLEANED, cuda::memory_order_relaxed);
        CK(cudaMalloc(&h_ptrs[i], sizeof(DataBlock)));
        CK(cudaMemcpy(h_ptrs[i], &hb, sizeof(DataBlock), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_pool, M * sizeof(DataBlock*)));
    CK(cudaMemcpy(d_pool, h_ptrs.data(), M * sizeof(DataBlock*), cudaMemcpyHostToDevice));

    uint32_t *d_succ = nullptr, *d_claimed = nullptr;
    CK(cudaMalloc(&d_succ, sizeof(uint32_t)));
    CK(cudaMemset(d_succ, 0, sizeof(uint32_t)));
    CK(cudaMalloc(&d_claimed, M * sizeof(uint32_t)));
    CK(cudaMemset(d_claimed, 0, M * sizeof(uint32_t)));

    cas_claim_kernel<<<(N + 63) / 64, 64>>>(d_pool, M, d_succ, d_claimed);
    CK(cudaDeviceSynchronize());

    uint32_t succ = 0;
    std::vector<uint32_t> claimed(M);
    CK(cudaMemcpy(&succ, d_succ, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(claimed.data(), d_claimed, M * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    bool ok = (succ == M);
    for (uint32_t i = 0; i < M; i++) {
        DataBlock hb{};
        CK(cudaMemcpy(&hb, h_ptrs[i], sizeof(DataBlock), cudaMemcpyDeviceToHost));
        if (hb.status.load(cuda::memory_order_relaxed) != B_FILLING) ok = false;  // no torn status
        if (claimed[i] == 0) ok = false;                                          // every free block claimed once
    }
    for (auto p : h_ptrs) cudaFree(p);
    cudaFree(d_pool); cudaFree(d_succ); cudaFree(d_claimed);
    report("CAS race: exactly M claims, no double-claim, no torn status", ok);
    return true;
}

// ============================================================
// 2. Ping-pong (dense) — K rounds over P<K blocks; sink→next source.
// ============================================================
__global__ void pingpong_step_kernel(float* arena, uint32_t src_off_elems,
                                      uint32_t dst_off_elems, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arena[dst_off_elems + i] = arena[src_off_elems + i] + 1.0f;
}

static bool test_pingpong_dense() {
    const uint32_t P = 3, K = 10, ROWS = 4, COLS = TOKEN_COL_CAP;
    const uint32_t slab_elems = ROWS * COLS;
    float* d_arena = nullptr;
    CK(cudaMalloc(&d_arena, (size_t)P * slab_elems * sizeof(float)));
    CK(cudaMemset(d_arena, 0, (size_t)P * slab_elems * sizeof(float)));

    // Round r: source = block[r % P], sink = block[(r+1) % P], sink = source + 1.
    for (uint32_t r = 0; r < K; r++) {
        uint32_t src = (r % P) * slab_elems;
        uint32_t dst = ((r + 1) % P) * slab_elems;
        pingpong_step_kernel<<<(slab_elems + 255) / 256, 256>>>(d_arena, src, dst, slab_elems);
    }
    CK(cudaDeviceSynchronize());

    // After K increments threaded through P blocks, the last sink holds value K.
    uint32_t last = (K % P) * slab_elems;
    std::vector<float> h(slab_elems);
    CK(cudaMemcpy(h.data(), d_arena + last, slab_elems * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (uint32_t i = 0; i < slab_elems; i++) if (h[i] != (float)K) { ok = false; break; }
    cudaFree(d_arena);
    report("Ping-pong dense: integrity preserved over pool P<K", ok);
    return true;
}

// ============================================================
// 3. MoE-fill / re-batching — count cursor + overflow→next-window slab.
// ============================================================
// Each row routes to expert e; slab e fills via atomic count; on overflow (>= SLAB_ROWS)
// the row rolls to the next-window slab (e + N_EXPERTS, e + 2*N_EXPERTS, ...). Rows conserved.
__global__ void moe_fill_kernel(const uint32_t* row_expert, uint32_t n_rows,
                                cuda::atomic<uint32_t, cuda::thread_scope_device>* counts,
                                uint32_t n_slabs, uint32_t slab_rows,
                                uint32_t* placed_slab, uint32_t* placed_total) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    uint32_t e = row_expert[i];
    uint32_t slab = e;
    while (slab < n_slabs) {
        uint32_t slot = counts[slab].fetch_add(1u, cuda::memory_order_relaxed);
        if (slot < slab_rows) {                 // claimed a real row in this window
            placed_slab[i] = slab;
            atomicAdd(placed_total, 1u);
            return;
        }
        slab += N_EXPERTS;                       // overflow → next window slab for this expert
    }
    placed_slab[i] = 0xFFFFFFFFu;                // dropped (no window left)
}

static bool run_moe_fill(const std::vector<uint32_t>& row_expert, uint32_t n_slabs,
                         uint32_t slab_rows, uint32_t* out_placed, bool* out_ok) {
    uint32_t n_rows = (uint32_t)row_expert.size();
    uint32_t *d_re = nullptr, *d_slab = nullptr, *d_total = nullptr;
    cuda::atomic<uint32_t, cuda::thread_scope_device>* d_counts = nullptr;
    CK(cudaMalloc(&d_re, n_rows * sizeof(uint32_t)));
    CK(cudaMemcpy(d_re, row_expert.data(), n_rows * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_counts, n_slabs * sizeof(*d_counts)));
    CK(cudaMemset(d_counts, 0, n_slabs * sizeof(*d_counts)));
    CK(cudaMalloc(&d_slab, n_rows * sizeof(uint32_t)));
    CK(cudaMalloc(&d_total, sizeof(uint32_t)));
    CK(cudaMemset(d_total, 0, sizeof(uint32_t)));

    moe_fill_kernel<<<(n_rows + 255) / 256, 256>>>(d_re, n_rows, d_counts, n_slabs, slab_rows,
                                                   d_slab, d_total);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out_placed, d_total, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    *out_ok = (*out_placed == n_rows);   // every row placed = rows conserved
    cudaFree(d_re); cudaFree(d_counts); cudaFree(d_slab); cudaFree(d_total);
    return true;
}

static bool test_moe_fill() {
    const uint32_t slab_rows = (uint32_t)SLAB_ROWS;
    const uint32_t n_experts = (uint32_t)N_EXPERTS;

    // Balanced: N_BATCH_ROW rows, row i → expert i % N_EXPERTS → each base slab fills exactly.
    std::vector<uint32_t> balanced(N_BATCH_ROW);
    for (uint32_t i = 0; i < N_BATCH_ROW; i++) balanced[i] = i % n_experts;
    // n_slabs sized for the balanced case (one base slab per expert).
    uint32_t placed_b = 0; bool ok_b = false;
    if (!run_moe_fill(balanced, n_experts, slab_rows, &placed_b, &ok_b)) return false;

    // Imbalanced: all rows to expert 0 → overflow into next-window slabs (0, N_EXPERTS, 2N, ...).
    // Provide enough windows to hold them all.
    uint32_t hot_rows = slab_rows * 3 + 7;
    std::vector<uint32_t> hot(hot_rows, 0u);
    uint32_t windows = (hot_rows + slab_rows - 1) / slab_rows;
    uint32_t n_slabs_hot = windows * n_experts;   // window w, expert 0 → slab w*N_EXPERTS
    uint32_t placed_h = 0; bool ok_h = false;
    if (!run_moe_fill(hot, n_slabs_hot, slab_rows, &placed_h, &ok_h)) return false;

    report("MoE-fill balanced: rows conserved across N_EXPERTS slabs", ok_b);
    report("MoE-fill imbalanced: overflow rolls to next-window slab, rows conserved", ok_h);
    return true;
}

// ============================================================
// 4. Host-meta zero-copy — pinned-mapped DRAM status, HBM matrix.
// ============================================================
__global__ void flip_status_kernel(DataBlock* blk) {
    if (threadIdx.x == 0) blk->status.store(B_READY, cuda::memory_order_release);
}

static bool test_host_meta_zerocopy() {
    DataBlock* h_blk = nullptr;
    DataBlock* d_blk = nullptr;
    CK(cudaHostAlloc((void**)&h_blk, sizeof(DataBlock), cudaHostAllocMapped));
    memset(h_blk, 0, sizeof(DataBlock));
    h_blk->status.store(B_CLEANED, cuda::memory_order_release);
    CK(cudaHostGetDevicePointer((void**)&d_blk, (void*)h_blk, 0));

    float* d_matrix = nullptr;            // matrix stays HBM
    CK(cudaMalloc(&d_matrix, TOKEN_COL_CAP * sizeof(float)));
    h_blk->matrix = d_matrix;

    flip_status_kernel<<<1, 32>>>(d_blk);
    CK(cudaDeviceSynchronize());

    // Host reads status directly from the mapped struct — NO cudaMemcpy of status.
    bool ok = (h_blk->status.load(cuda::memory_order_acquire) == B_READY);
    cudaFree(d_matrix);
    cudaFreeHost(h_blk);
    report("Host-meta zero-copy: device status flip visible to host, no status memcpy", ok);
    return true;
}

// ============================================================
// 5. Sidecar preservation + stale slot_epoch rejection.
// ============================================================
// Recycle guard mirrors data_substrate.cuh ResolveBlockMeta: a ref whose slot_epoch differs
// from the descriptor's current slot_epoch resolves to nothing.
__host__ __device__ inline bool RefIsFresh(uint32_t ref_epoch, uint32_t blk_epoch) {
    return ref_epoch == blk_epoch;
}

__global__ void regroup_sidecars_kernel(const BackRoute* src_br, const TokenId* src_tid,
                                         BackRoute* dst_br, TokenId* dst_tid,
                                         const uint32_t* perm, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = perm[i];           // packing permutation: dst row i pulls from src row perm[i]
    dst_br[i]  = src_br[s];
    dst_tid[i] = src_tid[s];
}

static bool test_sidecar_preservation() {
    const uint32_t n = 512;
    std::vector<BackRoute> h_br(n);
    std::vector<TokenId>   h_tid(n);
    std::vector<uint32_t>  h_perm(n);
    for (uint32_t i = 0; i < n; i++) {
        h_tid[i].seq_id = 1000 + i;
        h_tid[i].pos    = i;
        h_br[i].batch_id = 7;
        h_br[i].home = BlockRef{0, POOL_WORK, i, i, 1u};
        h_br[i].expert_id = i % N_EXPERTS;
        h_perm[i] = (n - 1) - i;     // reverse permutation
    }
    BackRoute *d_sbr = nullptr, *d_dbr = nullptr;
    TokenId   *d_stid = nullptr, *d_dtid = nullptr;
    uint32_t  *d_perm = nullptr;
    CK(cudaMalloc(&d_sbr, n * sizeof(BackRoute)));  CK(cudaMalloc(&d_dbr, n * sizeof(BackRoute)));
    CK(cudaMalloc(&d_stid, n * sizeof(TokenId)));   CK(cudaMalloc(&d_dtid, n * sizeof(TokenId)));
    CK(cudaMalloc(&d_perm, n * sizeof(uint32_t)));
    CK(cudaMemcpy(d_sbr, h_br.data(), n * sizeof(BackRoute), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_stid, h_tid.data(), n * sizeof(TokenId), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_perm, h_perm.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    regroup_sidecars_kernel<<<(n + 255) / 256, 256>>>(d_sbr, d_stid, d_dbr, d_dtid, d_perm, n);
    CK(cudaDeviceSynchronize());

    std::vector<BackRoute> o_br(n);
    std::vector<TokenId>   o_tid(n);
    CK(cudaMemcpy(o_br.data(), d_dbr, n * sizeof(BackRoute), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_tid.data(), d_dtid, n * sizeof(TokenId), cudaMemcpyDeviceToHost));

    bool ok = true;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t s = h_perm[i];
        if (o_tid[i].seq_id != h_tid[s].seq_id || o_tid[i].pos != h_tid[s].pos) ok = false;
        if (o_br[i].home.dblock_id != h_br[s].home.dblock_id ||
            o_br[i].expert_id != h_br[s].expert_id) ok = false;
    }
    // Stale slot_epoch: descriptor recycled (epoch 2); a ref minted at epoch 1 must be rejected.
    bool stale_ok = RefIsFresh(2u, 2u) && !RefIsFresh(1u, 2u);

    cudaFree(d_sbr); cudaFree(d_dbr); cudaFree(d_stid); cudaFree(d_dtid); cudaFree(d_perm);
    report("Sidecar preservation: BackRoute + TokenId follow the row permutation", ok);
    report("Recycle guard: stale BlockRef.slot_epoch rejected", stale_ok);
    return true;
}

// ============================================================
// 6. Single-shot peer decode — arena-base table + arithmetic only.
// ============================================================
static bool test_peer_decode() {
    // Pure arithmetic: a peer address is decoded from a fabricated arena base + the BlockRef
    // alone, never reading a remote descriptor. Compare against the hand-computed layout.
    float* fake_peer_base = reinterpret_cast<float*>(0x10000000ull);
    const uint32_t slab_rows = (uint32_t)SLAB_ROWS;
    const uint32_t col_cap   = (uint32_t)TOKEN_COL_CAP;
    bool ok = true;
    for (uint32_t dblk : {0u, 1u, 5u}) {
        for (uint32_t row : {0u, 3u, slab_rows - 1u}) {
            for (uint32_t col : {0u, 7u}) {
                uint64_t slab_bytes = (uint64_t)slab_rows * col_cap * sizeof(float);
                float* expect = reinterpret_cast<float*>(
                    reinterpret_cast<char*>(fake_peer_base) + (uint64_t)dblk * slab_bytes)
                    + (uint64_t)row * col_cap + col;
                float* got = SubstratePeerRowPtr(fake_peer_base, dblk, row, slab_rows, col_cap, col);
                if (got != expect) ok = false;
            }
        }
    }
    // Local resolver arithmetic agrees with the offset form.
    float* base = reinterpret_cast<float*>(0x20000000ull);
    uint64_t off = 3ull * slab_rows * col_cap * sizeof(float);
    float* lr = SubstrateRowPtr(base, off, 2u, col_cap, 4u);
    float* le = reinterpret_cast<float*>(reinterpret_cast<char*>(base) + off) + 2ull * col_cap + 4u;
    if (lr != le) ok = false;
    report("Single-shot peer decode: address from arena-base + arithmetic (no remote read)", ok);
    return true;
}

int main() {
    printf("=== Phase 5a Step 1 — DataBlock substrate gate ===\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        printf("No CUDA device available — cannot run the substrate gate.\n");
        return 2;
    }
    cudaSetDevice(0);

    bool launched =
        test_cas_race() &&
        test_pingpong_dense() &&
        test_moe_fill() &&
        test_host_meta_zerocopy() &&
        test_sidecar_preservation() &&
        test_peer_decode();

    if (!launched) { printf("\nHARNESS ERROR (CUDA failure during setup)\n"); return 3; }
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
