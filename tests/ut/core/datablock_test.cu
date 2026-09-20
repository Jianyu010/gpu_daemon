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
//   5. Sidecar preservation — DestRoute + TokenId copied under the same row permutation; stale slot_epoch rejected.
//   6. Single-shot peer decode — peer BlockRef address from arena-base table + arithmetic alone (no remote read).

#include <cstdio>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cuda/atomic>

#include "core/shared/capacity.cuh"
#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/data_substrate.cuh"

// The substrate header's terminal-status hint seams are d_config-backed in
// daemon builds. This standalone gate intentionally links no daemon object,
// so provide a zero-initialized constant bundle; null hint pointers select the
// authoritative-status fallback exercised by this test.
__constant__ DeviceConfig d_config;

static_assert(N_WORKERS_PER_DEVICE == tapid::capacity::kWorkersPerDevice);
static_assert(N_THREADS_PER_WORKER == tapid::capacity::kThreadsPerWorker);
static_assert(sizeof(float) * (uint64_t)tapid::capacity::kMaxTokens *
                  TOKEN_COL_CAP <= tapid::capacity::kMaxDataBlockBytes);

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
__global__ void claim_mapped_terminal_kernel(DataBlock* blk, uint32_t* claimed) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    blk->status.store(B_READY, cuda::memory_order_release);
    claimed[0] = SubstrateTryClaimStatus(blk, B_READY, B_INUSE) ? 1u : 0u;

    blk->status.store(B_CLEANED, cuda::memory_order_release);
    claimed[1] = SubstrateTryClaimStatus(blk, B_CLEANED, B_FILLING) ? 1u : 0u;
}

static bool test_host_meta_zerocopy() {
    DataBlock* h_blk = nullptr;
    DataBlock* d_blk = nullptr;
    CK(cudaHostAlloc((void**)&h_blk, sizeof(DataBlock), cudaHostAllocMapped));
    memset(h_blk, 0, sizeof(DataBlock));
    h_blk->status.store(B_CLEANED, cuda::memory_order_release);
    CK(cudaHostGetDevicePointer((void**)&d_blk, (void*)h_blk, 0));
    h_blk->pool_id = POOL_TERMINAL;

    float* d_matrix = nullptr;            // matrix stays HBM
    CK(cudaMalloc(&d_matrix, TOKEN_COL_CAP * sizeof(float)));
    h_blk->matrix = d_matrix;

    uint32_t* d_claimed = nullptr;
    CK(cudaMalloc(&d_claimed, 2 * sizeof(uint32_t)));
    CK(cudaMemset(d_claimed, 0, 2 * sizeof(uint32_t)));

    claim_mapped_terminal_kernel<<<1, 1>>>(d_blk, d_claimed);
    CK(cudaDeviceSynchronize());

    uint32_t claimed[2] = {0u, 0u};
    CK(cudaMemcpy(claimed, d_claimed, sizeof(claimed), cudaMemcpyDeviceToHost));
    // Host reads status directly from the mapped struct — NO cudaMemcpy of status.
    bool ok = claimed[0] == 1u && claimed[1] == 1u &&
              h_blk->status.load(cuda::memory_order_acquire) == B_FILLING;
    cudaFree(d_claimed);
    cudaFree(d_matrix);
    cudaFreeHost(h_blk);
    report("Host-meta zero-copy: mapped terminal claims use legal single-writer transitions", ok);
    return true;
}

// ============================================================
// 5. Sidecar preservation + stale slot_epoch rejection.
// ============================================================
__global__ void regroup_sidecars_kernel(const DestRoute* src_br, const TokenId* src_tid,
                                         DestRoute* dst_br, TokenId* dst_tid,
                                         const uint32_t* perm, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = perm[i];           // packing permutation: dst row i pulls from src row perm[i]
    dst_br[i]  = src_br[s];
    dst_tid[i] = src_tid[s];
}

static bool test_sidecar_preservation() {
    const uint32_t n = 512;
    std::vector<DestRoute> h_br(n);
    std::vector<TokenId>   h_tid(n);
    std::vector<uint32_t>  h_perm(n);
    for (uint32_t i = 0; i < n; i++) {
        h_tid[i].seq_id = 1000 + i;
        h_tid[i].pos    = i;
        h_br[i].batch_id = 7;
        h_br[i].dest = BlockRef{0, POOL_WORK, i, i, 1u};
        h_br[i].expert_id = i % N_EXPERTS;
        h_perm[i] = (n - 1) - i;     // reverse permutation
    }
    DestRoute *d_sbr = nullptr, *d_dbr = nullptr;
    TokenId   *d_stid = nullptr, *d_dtid = nullptr;
    uint32_t  *d_perm = nullptr;
    CK(cudaMalloc(&d_sbr, n * sizeof(DestRoute)));  CK(cudaMalloc(&d_dbr, n * sizeof(DestRoute)));
    CK(cudaMalloc(&d_stid, n * sizeof(TokenId)));   CK(cudaMalloc(&d_dtid, n * sizeof(TokenId)));
    CK(cudaMalloc(&d_perm, n * sizeof(uint32_t)));
    CK(cudaMemcpy(d_sbr, h_br.data(), n * sizeof(DestRoute), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_stid, h_tid.data(), n * sizeof(TokenId), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_perm, h_perm.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    regroup_sidecars_kernel<<<(n + 255) / 256, 256>>>(d_sbr, d_stid, d_dbr, d_dtid, d_perm, n);
    CK(cudaDeviceSynchronize());

    std::vector<DestRoute> o_br(n);
    std::vector<TokenId>   o_tid(n);
    CK(cudaMemcpy(o_br.data(), d_dbr, n * sizeof(DestRoute), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_tid.data(), d_dtid, n * sizeof(TokenId), cudaMemcpyDeviceToHost));

    bool ok = true;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t s = h_perm[i];
        if (o_tid[i].seq_id != h_tid[s].seq_id || o_tid[i].pos != h_tid[s].pos) ok = false;
        if (o_br[i].dest.dblock_id != h_br[s].dest.dblock_id ||
            o_br[i].expert_id != h_br[s].expert_id) ok = false;
    }
    cudaFree(d_sbr); cudaFree(d_dbr); cudaFree(d_stid); cudaFree(d_dtid); cudaFree(d_perm);
    report("Sidecar preservation: DestRoute + TokenId follow the row permutation", ok);
    return true;
}

__global__ void release_epoch_kernel(DataBlock* blk, uint32_t* before, uint32_t* after,
                                     uint32_t* stale_rejected, uint32_t* fresh_accepted) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    blk->slot_epoch = 41u;
    blk->status.store(B_INUSE, cuda::memory_order_relaxed);
    BlockRef stale{0, POOL_WORK, 0, 0, blk->slot_epoch};
    *before = blk->slot_epoch;
    SubstrateReleaseToCleaned(blk);
    *after = blk->slot_epoch;
    BlockRef fresh{0, POOL_WORK, 0, 0, blk->slot_epoch};
    *stale_rejected = (stale.slot_epoch != blk->slot_epoch) ? 1u : 0u;
    *fresh_accepted = (fresh.slot_epoch == blk->slot_epoch &&
                       blk->status.load(cuda::memory_order_acquire) == B_CLEANED) ? 1u : 0u;
}

static bool test_release_epoch_bump() {
    DataBlock h_blk{};
    DataBlock* d_blk = nullptr;
    uint32_t *d_before = nullptr, *d_after = nullptr, *d_stale = nullptr, *d_fresh = nullptr;
    CK(cudaMalloc(&d_blk, sizeof(DataBlock)));
    CK(cudaMemcpy(d_blk, &h_blk, sizeof(DataBlock), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_before, sizeof(uint32_t)));
    CK(cudaMalloc(&d_after, sizeof(uint32_t)));
    CK(cudaMalloc(&d_stale, sizeof(uint32_t)));
    CK(cudaMalloc(&d_fresh, sizeof(uint32_t)));

    release_epoch_kernel<<<1, 1>>>(d_blk, d_before, d_after, d_stale, d_fresh);
    CK(cudaDeviceSynchronize());

    uint32_t before = 0, after = 0, stale = 0, fresh = 0;
    CK(cudaMemcpy(&before, d_before, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&after, d_after, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&stale, d_stale, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&fresh, d_fresh, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_blk); cudaFree(d_before); cudaFree(d_after); cudaFree(d_stale); cudaFree(d_fresh);

    bool bumped = (before == 41u && after == 42u);
    report("Recycle guard: release bumps slot_epoch exactly once", bumped);
    report("Recycle guard: pre-release BlockRef rejected after real release", stale == 1u && fresh == 1u);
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
                void* got = SubstratePeerRowPtr(fake_peer_base, dblk, slab_bytes, row, col_cap, col);
                if (got != (void*)expect) ok = false;
            }
        }
    }
    // Local resolver arithmetic agrees with the offset form.
    float* base = reinterpret_cast<float*>(0x20000000ull);
    uint64_t off = 3ull * slab_rows * col_cap * sizeof(float);
    void* lr = SubstrateRowPtr(base, off, 2u, col_cap, 4u);
    float* le = reinterpret_cast<float*>(reinterpret_cast<char*>(base) + off) + 2ull * col_cap + 4u;
    if (lr != (void*)le) ok = false;
    report("Single-shot peer decode: address from arena-base + arithmetic (no remote read)", ok);

    // Issue #71: the two sizes must stay SEPARATE. slab_bytes is what the allocator cut
    // (BUFFER_SIZE, always FP32-shaped); elem_bytes scales only the offset INSIDE the slab.
    // If a 2-byte payload also halved the slab stride, a peer write would land inside a
    // different DataBlock — the one dtype error that corrupts a whole pool, silently.
    const uint64_t alloc_slab = (uint64_t)slab_rows * col_cap * sizeof(float);
    bool eb_ok = true;
    for (uint32_t elem_bytes : {1u, 2u, 4u}) {
        for (uint32_t dblk : {0u, 1u, 5u}) {
            for (uint32_t row : {0u, 3u}) {
                for (uint32_t col : {0u, 7u}) {
                    uint64_t disp = (uint64_t)dblk * alloc_slab +      // allocation, dtype-blind
                                    ((uint64_t)row * col_cap + col) * elem_bytes;  // payload
                    char* expect = reinterpret_cast<char*>(fake_peer_base) + disp;
                    void* got = SubstratePeerRowPtr(fake_peer_base, dblk, alloc_slab, row,
                                                    col_cap, col, elem_bytes);
                    if (got != (void*)expect) eb_ok = false;

                    uint64_t loff = 3ull * alloc_slab;
                    char* lexp = reinterpret_cast<char*>(base) + loff +
                                 ((uint64_t)row * col_cap + col) * elem_bytes;
                    void* lgot = SubstrateRowPtr(base, loff, row, col_cap, col, elem_bytes);
                    if (lgot != (void*)lexp) eb_ok = false;
                }
            }
        }
    }
    // Slab base is INVARIANT under the payload dtype: same block id, same address, whatever
    // the elements are. This is the assertion that pins the two sizes apart.
    if (SubstratePeerRowPtr(fake_peer_base, 5u, alloc_slab, 0u, col_cap, 0u, 2u) !=
        SubstratePeerRowPtr(fake_peer_base, 5u, alloc_slab, 0u, col_cap, 0u, 4u)) eb_ok = false;
    // The default argument must stay byte-identical to the explicit FP32 form, or every
    // pre-dtype call site silently shifts.
    if (SubstratePeerRowPtr(fake_peer_base, 2u, alloc_slab, 1u, col_cap, 3u) !=
        SubstratePeerRowPtr(fake_peer_base, 2u, alloc_slab, 1u, col_cap, 3u, 4u)) eb_ok = false;
    if (SubstrateRowPtr(base, 64u, 1u, col_cap, 3u) !=
        SubstrateRowPtr(base, 64u, 1u, col_cap, 3u, 4u)) eb_ok = false;
    report("Peer slab stride is allocation-sized; elem size scales only the in-slab offset (#71)",
           eb_ok);
    return true;
}

// ============================================================
// 7. MoveRow + sidecar registry (R4) — matrix + every TRAVELLING sidecar move under ONE index;
//    `valid` is the permutation driver and must NOT be carried.
// ============================================================
__global__ void moverow_kernel(DataBlock* dst, const DataBlock* src, const uint32_t* perm,
                               uint32_t n, uint32_t dense_n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        SubstrateSetDensePrefix(dst, dense_n);
    }
    if (i >= n) return;
    SubstrateMoveRow(dst, i, src, perm[i]);
}

// Issue #71: MoveRow must take its element size from the SOURCE BLOCK's dtype, not from a
// hardcoded 4. A permutation that moved FP32-sized rows out of a BF16 block was the last
// place in this migration that could silently lie about a width -- it would read at twice
// the stride, so row r would land carrying row 2r's bytes, and nothing would fault.
//
// Payload is compared as raw 16-bit patterns rather than as bf16 values: this asserts the
// MOVE, not the arithmetic, and a bit pattern makes a half-stride read visibly wrong.
__global__ void moverow_dtype_kernel(DataBlock* dst, const DataBlock* src,
                                     const uint32_t* perm, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    SubstrateMoveRow(dst, i, src, perm[i]);   // no elem_bytes: it must come from src->dtype
}

static bool test_moverow_dtype() {
    const uint32_t n = 64, C = 8;              // 8 bf16 elements per row
    std::vector<uint16_t> h_src(n * C), h_dst(n * C, 0xFFFFu);
    std::vector<uint32_t> h_perm(n);
    for (uint32_t r = 0; r < n; r++) {
        for (uint32_t c = 0; c < C; c++) h_src[r * C + c] = (uint16_t)((r << 4) | c);
        h_perm[r] = (n - 1) - r;               // reverse, so a stride bug cannot alias to identity
    }
    uint16_t *d_s = nullptr, *d_d = nullptr;
    uint32_t *d_perm = nullptr;
    CK(cudaMalloc(&d_s, n * C * sizeof(uint16_t)));
    CK(cudaMalloc(&d_d, n * C * sizeof(uint16_t)));
    CK(cudaMalloc(&d_perm, n * sizeof(uint32_t)));
    CK(cudaMemcpy(d_s, h_src.data(), n * C * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_d, h_dst.data(), n * C * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_perm, h_perm.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    DataBlock hs{}, hd{};
    hs.matrix = d_s; hs.token_col_cap = C; hs.token_col_n = C; hs.token_row_n = n;
    hd.matrix = d_d; hd.token_col_cap = C; hd.token_col_n = C; hd.token_row_n = n;
    hs.dtype = DType::BF16;                    // the whole point: 2 bytes per element
    hd.dtype = DType::BF16;
    DataBlock *ds = nullptr, *dd = nullptr;
    CK(cudaMalloc(&ds, sizeof(DataBlock))); CK(cudaMalloc(&dd, sizeof(DataBlock)));
    CK(cudaMemcpy(ds, &hs, sizeof(DataBlock), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, &hd, sizeof(DataBlock), cudaMemcpyHostToDevice));

    moverow_dtype_kernel<<<1, n>>>(dd, ds, d_perm, n);
    bool ok = (cudaDeviceSynchronize() == cudaSuccess);
    CK(cudaMemcpy(h_dst.data(), d_d, n * C * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (uint32_t r = 0; ok && r < n; r++)
        for (uint32_t c = 0; c < C; c++)
            if (h_dst[r * C + c] != h_src[h_perm[r] * C + c]) ok = false;

    // A default-constructed block is F32, so the same call moves 4-byte elements. Checked
    // rather than commented: it is what keeps every pre-dtype caller byte-identical.
    DataBlock probe{};
    if (probe.dtype != DType::F32 || DTypeBytes(probe.dtype) != 4u) ok = false;

    report("MoveRow takes its element size from the source block's dtype (#71)", ok);
    cudaFree(d_s); cudaFree(d_d); cudaFree(d_perm); cudaFree(ds); cudaFree(dd);
    return true;
}

static bool test_moverow_registry() {
    const uint32_t n = 256;
    const uint32_t C = 4;                       // small matrix width for the test
    std::vector<float>        h_mat(n * C);
    std::vector<DestRoute>    h_dr(n);
    std::vector<TokenId>      h_tid(n);
    std::vector<ContribCount> h_cc(n);
    std::vector<uint8_t>      h_val(n);
    std::vector<uint32_t>     h_perm(n);
    for (uint32_t r = 0; r < n; r++) {
        for (uint32_t c = 0; c < C; c++) h_mat[r * C + c] = (float)(r * 10 + c);
        h_dr[r].dest = BlockRef{0, POOL_WORK, r, r, 1u};
        h_tid[r].seq_id = 2000 + r; h_tid[r].pos = r;
        h_cc[r].expected = (uint16_t)r; h_cc[r].arrived = 0;
        h_val[r] = (uint8_t)(r & 1);
        h_perm[r] = (n - 1) - r;                // reverse permutation
    }
    float        *d_smat=nullptr,*d_dmat=nullptr;
    DestRoute    *d_sdr=nullptr,*d_ddr=nullptr;
    TokenId      *d_stid=nullptr,*d_dtid=nullptr;
    ContribCount *d_scc=nullptr,*d_dcc=nullptr;
    uint8_t      *d_sval=nullptr,*d_dval=nullptr;
    uint32_t     *d_perm=nullptr;
    CK(cudaMalloc(&d_smat,n*C*sizeof(float))); CK(cudaMalloc(&d_dmat,n*C*sizeof(float)));
    CK(cudaMalloc(&d_sdr,n*sizeof(DestRoute))); CK(cudaMalloc(&d_ddr,n*sizeof(DestRoute)));
    CK(cudaMalloc(&d_stid,n*sizeof(TokenId)));  CK(cudaMalloc(&d_dtid,n*sizeof(TokenId)));
    CK(cudaMalloc(&d_scc,n*sizeof(ContribCount))); CK(cudaMalloc(&d_dcc,n*sizeof(ContribCount)));
    CK(cudaMalloc(&d_sval,n*sizeof(uint8_t)));  CK(cudaMalloc(&d_dval,n*sizeof(uint8_t)));
    CK(cudaMalloc(&d_perm,n*sizeof(uint32_t)));
    CK(cudaMemcpy(d_smat,h_mat.data(),n*C*sizeof(float),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sdr,h_dr.data(),n*sizeof(DestRoute),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_stid,h_tid.data(),n*sizeof(TokenId),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scc,h_cc.data(),n*sizeof(ContribCount),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sval,h_val.data(),n*sizeof(uint8_t),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_perm,h_perm.data(),n*sizeof(uint32_t),cudaMemcpyHostToDevice));
    CK(cudaMemset(d_dmat,0,n*C*sizeof(float)));
    CK(cudaMemset(d_ddr,0,n*sizeof(DestRoute)));
    CK(cudaMemset(d_dtid,0,n*sizeof(TokenId)));
    CK(cudaMemset(d_dcc,0,n*sizeof(ContribCount)));
    CK(cudaMemset(d_dval,0xAB,n*sizeof(uint8_t)));    // sentinel — MoveRow must NOT overwrite valid

    DataBlock h_src{}, h_dst{};
    h_src.matrix=d_smat; h_src.token_col_cap=C; h_src.token_col_n=C; h_src.n_rows_meta=n;
    h_src.dest_route=d_sdr; h_src.token_id=d_stid; h_src.contrib_count=d_scc; h_src.valid=d_sval;
    h_dst.matrix=d_dmat; h_dst.token_col_cap=C; h_dst.token_col_n=C; h_dst.n_rows_meta=n;
    h_dst.dest_route=d_ddr; h_dst.token_id=d_dtid; h_dst.contrib_count=d_dcc; h_dst.valid=d_dval;
    DataBlock *d_src=nullptr,*d_dst=nullptr;
    CK(cudaMalloc(&d_src,sizeof(DataBlock))); CK(cudaMalloc(&d_dst,sizeof(DataBlock)));
    CK(cudaMemcpy(d_src,&h_src,sizeof(DataBlock),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst,&h_dst,sizeof(DataBlock),cudaMemcpyHostToDevice));

    uint32_t dense_n = 0;
    for (uint32_t i = 0; i < n; i++) {
        dense_n += h_val[i] ? 1u : 0u;
    }

    moverow_kernel<<<(n+255)/256,256>>>(d_dst, d_src, d_perm, n, dense_n);
    CK(cudaDeviceSynchronize());

    std::vector<float>        o_mat(n*C);
    std::vector<DestRoute>    o_dr(n);
    std::vector<TokenId>      o_tid(n);
    std::vector<ContribCount> o_cc(n);
    std::vector<uint8_t>      o_val(n);
    CK(cudaMemcpy(o_mat.data(),d_dmat,n*C*sizeof(float),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_dr.data(),d_ddr,n*sizeof(DestRoute),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_tid.data(),d_dtid,n*sizeof(TokenId),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_cc.data(),d_dcc,n*sizeof(ContribCount),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_val.data(),d_dval,n*sizeof(uint8_t),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_dst,d_dst,sizeof(DataBlock),cudaMemcpyDeviceToHost));

    bool dense_prefix = (h_dst.token_row_n == dense_n &&
                         h_dst.count.load(cuda::memory_order_relaxed) == dense_n);

    bool carried=true, valid_untouched=true;
    for (uint32_t i=0;i<n;i++) {
        uint32_t s=h_perm[i];
        for (uint32_t c=0;c<C;c++) if (o_mat[i*C+c]!=h_mat[s*C+c]) carried=false;
        if (o_dr[i].dest.dblock_id != s) carried=false;
        if (o_tid[i].seq_id != 2000 + s) carried=false;
        if (o_cc[i].expected != (uint16_t)s) carried=false;   // contrib_count travels (R2 sidecar)
        if (o_val[i] != 0xAB) valid_untouched=false;          // valid is the driver, NOT carried
    }
    cudaFree(d_smat);cudaFree(d_dmat);cudaFree(d_sdr);cudaFree(d_ddr);cudaFree(d_stid);cudaFree(d_dtid);
    cudaFree(d_scc);cudaFree(d_dcc);cudaFree(d_sval);cudaFree(d_dval);cudaFree(d_perm);cudaFree(d_src);cudaFree(d_dst);
    report("MoveRow: matrix + DestRoute + TokenId + ContribCount carried under one index", carried);
    report("MoveRow: valid (permutation driver) NOT carried", valid_untouched);
    report("MoveRow: dense-prefix occupancy restored from popcount(valid)", dense_prefix);
    return true;
}

// ============================================================
// 8. ContribCount atomic arrive + threshold read (5a substrate pull-forward 2026-07-07).
//    K producers per row atomically arrive; exactly K arrivals land (no over/under-count);
//    threshold read returns ready iff arrived >= expected. One short row (expected = K+1,
//    only K arrivals) stays not-ready. SubstrateContribReset then scrubs the arena to {0,0}.
// ============================================================
__global__ void contrib_arrive_kernel(DataBlock* blk, uint32_t n_rows, uint16_t k) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = n_rows * (uint32_t)k;
    if (tid >= total) return;
    uint32_t row = tid / (uint32_t)k;       // K producers per row, all rows (incl. short row)
    SubstrateContribArrive(blk, row);
}

__global__ void contrib_ready_check_kernel(DataBlock* blk, uint32_t n_rows,
                                            uint32_t short_row, uint32_t* ok_out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t ok = 1u;
        for (uint32_t r = 0; r < n_rows; r++) {
            const bool want = (r != short_row);
            if (SubstrateContribReady(blk, r) != want) { ok = 0u; break; }
        }
        *ok_out = ok;
    }
}

__global__ void contrib_reset_kernel(DataBlock* blk, uint32_t n_rows) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        SubstrateContribReset(blk, n_rows);
    }
}

static bool test_contrib_count_arrive() {
    const uint32_t N = 64;                  // rows
    const uint16_t K = 7;                   // producers per row (prime, < 256)
    const uint32_t SHORT_ROW = 13;          // one row with expected = K+1 (stays not-ready)

    std::vector<ContribCount> h_cc(N);
    for (uint32_t r = 0; r < N; r++) {
        h_cc[r] = ContribCount{0u, 0u};
        // Synthetic expected population (5a test only; 5b client owns this in production).
        h_cc[r].expected = (r == SHORT_ROW) ? (uint16_t)(K + 1u) : K;
    }
    ContribCount* d_cc = nullptr;
    CK(cudaMalloc(&d_cc, N * sizeof(ContribCount)));
    CK(cudaMemcpy(d_cc, h_cc.data(), N * sizeof(ContribCount), cudaMemcpyHostToDevice));

    DataBlock h_blk{};
    h_blk.contrib_count = d_cc;
    h_blk.n_rows_meta = N;
    DataBlock* d_blk = nullptr;
    CK(cudaMalloc(&d_blk, sizeof(DataBlock)));
    CK(cudaMemcpy(d_blk, &h_blk, sizeof(DataBlock), cudaMemcpyHostToDevice));

    // K producers per row across all N rows; the short row also gets exactly K arrivals
    // (one short of its expected = K+1) → stays not-ready.
    uint32_t total = N * (uint32_t)K;
    contrib_arrive_kernel<<<(total + 255) / 256, 256>>>(d_blk, N, K);
    CK(cudaDeviceSynchronize());

    std::vector<ContribCount> o_cc(N);
    CK(cudaMemcpy(o_cc.data(), d_cc, N * sizeof(ContribCount), cudaMemcpyDeviceToHost));

    bool arrive_ok = true;
    for (uint32_t r = 0; r < N; r++) {
        if (o_cc[r].arrived != K) arrive_ok = false;          // exactly K arrivals (no over/under-count)
    }
    report("ContribCount atomic arrive: exactly K arrivals per row (no over-count)", arrive_ok);

    // Device-side threshold read: ready iff arrived >= expected (short row stays not-ready).
    uint32_t* d_ready = nullptr;
    CK(cudaMalloc(&d_ready, sizeof(uint32_t)));
    CK(cudaMemset(d_ready, 0, sizeof(uint32_t)));
    contrib_ready_check_kernel<<<1, 1>>>(d_blk, N, SHORT_ROW, d_ready);
    CK(cudaDeviceSynchronize());
    uint32_t ready_ok_dev = 0;
    CK(cudaMemcpy(&ready_ok_dev, d_ready, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Host-side threshold read mirrors the device path (plain load on host). Uses the
    // host-copy arena (o_cc) so the host never dereferences a device pointer.
    DataBlock h_blk_host{};
    h_blk_host.contrib_count = o_cc.data();
    h_blk_host.n_rows_meta = N;
    bool ready_ok_host = true;
    for (uint32_t r = 0; r < N; r++) {
        const bool want = (r != SHORT_ROW);
        if (SubstrateContribReady(&h_blk_host, r) != want) ready_ok_host = false;
    }
    report("ContribCount threshold read (device): ready iff arrived >= expected", ready_ok_dev == 1u);
    report("ContribCount threshold read (host):   ready iff arrived >= expected", ready_ok_host);

    // Reset scrubs the arena to {0,0}: a stale counter from a prior slab life is gone.
    contrib_reset_kernel<<<1, 1>>>(d_blk, N);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(o_cc.data(), d_cc, N * sizeof(ContribCount), cudaMemcpyDeviceToHost));
    bool reset_ok = true;
    for (uint32_t r = 0; r < N; r++) {
        if (o_cc[r].expected != 0u || o_cc[r].arrived != 0u) reset_ok = false;
    }
    report("ContribCount zero-init at claim (SubstrateContribReset): arena scrubbed to {0,0}", reset_ok);

    cudaFree(d_cc); cudaFree(d_blk); cudaFree(d_ready);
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
        test_release_epoch_bump() &&
        test_moverow_registry() &&
        test_moverow_dtype() &&
        test_peer_decode() &&
        test_contrib_count_arrive();

    if (!launched) { printf("\nHARNESS ERROR (CUDA failure during setup)\n"); return 3; }
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
