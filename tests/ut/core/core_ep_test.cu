// core_ep_test.cu — G2.0 core EP body contracts.
// Build with: make core-ep-test ARCH=sm_89 && ./build/core_ep_test

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/device_config.cuh"
#include "core/shared/routed_carrier.cuh"
#include "core/shared/core_ep.cuh"
#include "core/shared/sop_registry.cuh"
#include "core/shared/data_substrate.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"

__constant__ DeviceConfig d_config;

namespace {
constexpr uint32_t kRows = 3u;
constexpr uint32_t kSlots = 3u;
constexpr uint32_t kPayloadCols = 2u;
constexpr uint32_t kCarrierWidth = kPayloadCols + kSlots * ROUTED_SLOT_WORDS;
constexpr uint32_t kReturnRows = 4u;
constexpr uint32_t kHidden = 2u;
// Combine scene: kCombineTokens tokens x kCombineSlots slots == kReturnRows arrival rows.
constexpr uint32_t kCombineTokens = 2u;
constexpr uint32_t kCombineSlots  = 2u;   // R (declared expected contribution count)
static_assert(kCombineTokens * kCombineSlots == kReturnRows, "combine row accounting");
constexpr uint32_t kContributionWidth = kHidden + 1u;
constexpr uint32_t kOutCapacity = 16u;
constexpr uint32_t kEpoch = 7u;

int g_pass = 0;
int g_fail = 0;
void Check(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) ++g_pass; else ++g_fail;
}

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    return 1; } } while (0)

float BitsAsFloat(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
void PutSlot(float* row, uint32_t slot, uint32_t expert, float weight, uint8_t payload) {
    const uint32_t col = RoutedSlotCol(kPayloadCols, slot);
    row[col + ROUTED_SLOT_EXPERT] = BitsAsFloat(expert);
    row[col + ROUTED_SLOT_WEIGHT] = weight;
    row[col + ROUTED_SLOT_PAYIDX] = BitsAsFloat(payload);
}

__global__ void RunCoreEpBodies(
    const float* carrier, const TokenId* carrier_token, DataBlock* carrier_block,
    float* stage0, float* stage1, float* out_matrix, DestRoute* out_route, TokenId* out_token,
    ContribCount* out_contrib, float* return_out, DestRoute* return_out_route,
    TokenId* return_out_token, ContribCount* return_out_contrib,
    uint32_t* ep_counts, uint32_t* dest_rows,
    const float* return_matrix, DataBlock* return_block, const DestRoute* return_route,
    const TokenId* return_token, const ContribCount* return_contrib,
    float* combine_out, const DestRoute* emit_route, const TokenId* emit_token,
    const ContribCount* combine_sink_contrib, float* emit_out,
    DestRoute* emit_route_out, TokenId* emit_token_out, uint32_t* result)
{
    ThreadLayout t{threadIdx.x, blockDim.x};
    tapid::TileCtx ctx{};
    ctx.row_beg = 0u; ctx.row_end = kRows;
    ctx.col_beg = 0u; ctx.col_end = kCarrierWidth;
    ctx.K = kCarrierWidth; ctx.N = kCarrierWidth;
    ctx.in_stride = kCarrierWidth; ctx.out_stride = kCarrierWidth;
    ctx.in_[0] = carrier; ctx.input_block_[0] = carrier_block; ctx.out_ = stage0;
    ctx.in_dtype = DType::F32; ctx.out_dtype = DType::F32;
    ctx.token_in_[0] = carrier_token;
    ctx.token_out_ = out_token;
    ctx.contrib_out_ = out_contrib;
    ctx.dest_rows = dest_rows;
    ctx.ep_route_counts = ep_counts;
    __shared__ uint32_t owner_masks[MAX_EXPERTS_PER_LAYER];
    ctx.ep_owner_masks = owner_masks;
    ctx.n_in = 1u; ctx.device_id = 0u; ctx.tl = t;
    ctx.params.comm.dst_device = kPayloadCols;
    ctx.params.comm.src_stage = kSlots;
    ctx.params.comm.n_expected = kSlots;
    ctx.params.comm.flags = 1u;
    ctx.out_refs[0] = BlockRef{0u, POOL_WORK, 0u, 0u, kEpoch};

    auto count = WorkerBodyFor(tapid::ep::kCoreEpDispatchCountOp);
    auto prefix = WorkerBodyFor(tapid::ep::kCoreEpDispatchPrefixOp);
    auto scatter = WorkerBodyFor(tapid::ep::kCoreEpDispatchScatterOp);
    bool ok = count != nullptr && prefix != nullptr && scatter != nullptr;
    if (ok) ok = count(ctx);
    __syncthreads();
    ctx.in_[0] = stage0; ctx.out_ = stage1;
    if (ok) ok = prefix(ctx);
    __syncthreads();
    ctx.in_[0] = stage1; ctx.out_ = out_matrix;
    if (ok) ok = scatter(ctx);
    __syncthreads();
    if (threadIdx.x == 0u) { result[0] = ok ? 1u : 0u; result[3] = dest_rows[0]; }

    ctx.row_beg = 0u; ctx.row_end = kReturnRows;
    ctx.col_beg = 0u; ctx.col_end = kContributionWidth;
    ctx.K = kContributionWidth; ctx.N = kContributionWidth;
    ctx.in_stride = kContributionWidth; ctx.out_stride = kContributionWidth;
    ctx.in_[0] = return_matrix; ctx.out_ = stage0;
    ctx.input_block_[0] = return_block;
    ctx.out_refs[0] = BlockRef{0u, POOL_WORK, 1u, 0u, kEpoch};
    ctx.route_in[0] = return_route;
    ctx.token_in_[0] = return_token; ctx.contrib_in_[0] = return_contrib;
    ctx.route_out = return_out_route; ctx.token_out_ = return_out_token;
    ctx.contrib_out_ = return_out_contrib; ctx.dest_rows = dest_rows;
    ctx.params.comm.flags = 1u;
    auto ret_count = WorkerBodyFor(tapid::ep::kCoreEpReturnCountOp);
    auto ret_prefix = WorkerBodyFor(tapid::ep::kCoreEpReturnPrefixOp);
    auto ret_scatter = WorkerBodyFor(tapid::ep::kCoreEpReturnScatterOp);
    ok = ret_count != nullptr && ret_prefix != nullptr && ret_scatter != nullptr;
    if (ok) ok = ret_count(ctx);
    __syncthreads();
    ctx.in_[0] = stage0; ctx.out_ = stage1;
    if (ok) ok = ret_prefix(ctx);
    __syncthreads();
    ctx.in_[0] = stage1; ctx.out_ = return_out;
    if (ok) ok = ret_scatter(ctx);
    __syncthreads();
    if (threadIdx.x == 0u) result[1] = ok ? 1u : 0u;

    ctx.row_beg = 0u; ctx.row_end = kReturnRows;
    ctx.col_beg = 0u; ctx.col_end = kHidden;
    ctx.K = kContributionWidth; ctx.N = kHidden;
    ctx.in_stride = kContributionWidth; ctx.out_stride = kHidden;
    ctx.in_[0] = return_matrix; ctx.route_in[0] = return_route;
    ctx.out_ = combine_out; ctx.tl = t;
    auto combine = WorkerBodyFor(tapid::ep::kCoreEpCombineOp);
    ok = combine != nullptr && combine(ctx);
    __syncthreads();
    if (threadIdx.x == 0u) result[2] = ok ? 1u : 0u;

    ctx.row_beg = 0u; ctx.row_end = kCombineTokens;
    ctx.col_beg = 0u; ctx.col_end = kHidden;
    ctx.K = kHidden; ctx.N = kHidden;
    ctx.in_stride = kHidden; ctx.out_stride = kHidden;
    ctx.contrib_out_ = nullptr;  // emit output has its own completion sidecar in the runtime.
    ctx.in_[0] = combine_out; ctx.route_in[0] = emit_route;
    ctx.token_in_[0] = emit_token; ctx.contrib_in_[0] = combine_sink_contrib;
    ctx.out_ = emit_out;
    ctx.route_out = emit_route_out; ctx.token_out_ = emit_token_out;
    auto emit = WorkerBodyFor(tapid::ep::kCoreEpEmitOp);
    ok = emit != nullptr && emit(ctx);
    __syncthreads();
    if (threadIdx.x == 0u) result[4] = ok ? 1u : 0u;
}


__global__ void RunPeerEmitProbe(const float* input, const TokenId* token,
                                 uint32_t* result)
{
    tapid::TileCtx ctx{};
    ctx.row_beg = 0u; ctx.row_end = 1u;
    ctx.col_beg = 0u; ctx.col_end = kCarrierWidth;
    ctx.K = kCarrierWidth; ctx.N = kCarrierWidth;
    ctx.in_stride = kCarrierWidth; ctx.out_stride = (uint32_t)TOKEN_COL_CAP;
    ctx.in_[0] = input; ctx.token_in_[0] = token;
    ctx.in_dtype = DType::F32; ctx.out_dtype = DType::F32;
    ctx.device_id = 0u; ctx.tl = ThreadLayout{threadIdx.x, blockDim.x};
    DestRoute route{};
    route.batch_id = 123u;
    route.dest = BlockRef{0u, POOL_WORK, 2u, 0u, kEpoch};
    route.expert_id = 44u;
    const bool ok = ctx.emit_row_to(
        BlockRef{1u, POOL_WORK, 0u, 0u, kEpoch}, 1u, 3u, route, 17u);
    if (threadIdx.x == 0u) result[0] = ok ? 1u : 0u;
}

bool TestPeerEmit(const DeviceConfig& original_config,
                  const float* local_carrier, const TokenId* local_token)
{
#define PEER_CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "peer probe CUDA error %s:%d: %s\\n", __FILE__, __LINE__, \
                 cudaGetErrorString(e)); return false; } } while (0)
    int device_count = 0;
    PEER_CK(cudaGetDeviceCount(&device_count));
    if (device_count < 2) {
        Check("peer row emission skipped (one GPU visible)", true);
        return true;
    }
    int can_access = 0;
    PEER_CK(cudaDeviceCanAccessPeer(&can_access, 0, 1));
    if (!can_access) {
        Check("peer row emission skipped (GPU pair has no P2P access)", true);
        return true;
    }
    PEER_CK(cudaSetDevice(0));
    cudaError_t peer = cudaDeviceEnablePeerAccess(1, 0);
    if (peer != cudaSuccess && peer != cudaErrorPeerAccessAlreadyEnabled) {
        std::fprintf(stderr, "peer enable failed: %s\\n", cudaGetErrorString(peer));
        return false;
    }
    if (peer == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

    float* remote_arena = nullptr;
    DestRoute* remote_routes = nullptr;
    TokenId* remote_tokens = nullptr;
    ContribCount* remote_contrib = nullptr;
    uint8_t* remote_valid = nullptr;
    uint32_t* result = nullptr;
    const size_t matrix_bytes = 4u * TOKEN_COL_CAP * sizeof(float);
    PEER_CK(cudaSetDevice(1));
    PEER_CK(cudaMalloc(&remote_arena, matrix_bytes));
    PEER_CK(cudaMalloc(&remote_routes, N_BATCH_ROW * sizeof(DestRoute)));
    PEER_CK(cudaMalloc(&remote_tokens, N_BATCH_ROW * sizeof(TokenId)));
    PEER_CK(cudaMalloc(&remote_contrib, N_BATCH_ROW * sizeof(ContribCount)));
    PEER_CK(cudaMalloc(&remote_valid, N_BATCH_ROW * sizeof(uint8_t)));
    PEER_CK(cudaMemset(remote_arena, 0, matrix_bytes));
    PEER_CK(cudaMemset(remote_routes, 0, N_BATCH_ROW * sizeof(DestRoute)));
    PEER_CK(cudaMemset(remote_tokens, 0, N_BATCH_ROW * sizeof(TokenId)));
    PEER_CK(cudaMemset(remote_contrib, 0, N_BATCH_ROW * sizeof(ContribCount)));
    PEER_CK(cudaMemset(remote_valid, 0, N_BATCH_ROW * sizeof(uint8_t)));

    PEER_CK(cudaSetDevice(0));
    PEER_CK(cudaMalloc(&result, sizeof(uint32_t)));
    DeviceConfig peer_config = original_config;
    peer_config.self_device_id = 0u;
    peer_config.active_device_count = 2u;
    peer_config.peer_work_arena[1] = remote_arena;
    peer_config.peer_work_dest_route[1] = remote_routes;
    peer_config.peer_work_tokenid[1] = remote_tokens;
    peer_config.peer_work_contrib[1] = remote_contrib;
    peer_config.peer_work_valid[1] = remote_valid;
    PEER_CK(cudaMemcpyToSymbol(d_config, &peer_config, sizeof(peer_config)));
    RunPeerEmitProbe<<<1, 1>>>(local_carrier, local_token, result);
    PEER_CK(cudaGetLastError());
    PEER_CK(cudaDeviceSynchronize());
    uint32_t emitted = 0u;
    PEER_CK(cudaMemcpy(&emitted, result, sizeof(emitted), cudaMemcpyDeviceToHost));

    std::vector<float> remote_row(TOKEN_COL_CAP);
    DestRoute got_route{};
    TokenId got_token{};
    ContribCount got_contrib{};
    uint8_t got_valid = 0u;
    PEER_CK(cudaSetDevice(1));
    PEER_CK(cudaMemcpy(remote_row.data(), remote_arena + 3u * TOKEN_COL_CAP,
                       kCarrierWidth * sizeof(float), cudaMemcpyDeviceToHost));
    PEER_CK(cudaMemcpy(&got_route, remote_routes + 3u, sizeof(got_route), cudaMemcpyDeviceToHost));
    PEER_CK(cudaMemcpy(&got_token, remote_tokens + 3u, sizeof(got_token), cudaMemcpyDeviceToHost));
    PEER_CK(cudaMemcpy(&got_contrib, remote_contrib + 3u, sizeof(got_contrib), cudaMemcpyDeviceToHost));
    PEER_CK(cudaMemcpy(&got_valid, remote_valid + 3u, sizeof(got_valid), cudaMemcpyDeviceToHost));
    std::vector<float> source_row(kCarrierWidth);
    PEER_CK(cudaSetDevice(0));
    PEER_CK(cudaMemcpy(source_row.data(), local_carrier + kCarrierWidth,
                       kCarrierWidth * sizeof(float), cudaMemcpyDeviceToHost));
    const bool payload_ok = std::memcmp(remote_row.data(), source_row.data(),
                                        kCarrierWidth * sizeof(float)) == 0;
    Check("peer row emission copies payload and sidecars", emitted == 1u && payload_ok &&
          got_route.batch_id == 123u && got_route.dest.device_id == 0u &&
          got_route.expert_id == 44u && got_token.seq_id == 101u &&
          got_contrib.expected == 17u && got_contrib.arrived == 0u && got_valid == 1u);

    PEER_CK(cudaMemcpyToSymbol(d_config, &original_config, sizeof(original_config)));
    PEER_CK(cudaFree(result));
    PEER_CK(cudaSetDevice(1));
    PEER_CK(cudaFree(remote_arena));
    PEER_CK(cudaFree(remote_routes));
    PEER_CK(cudaFree(remote_tokens));
    PEER_CK(cudaFree(remote_contrib));
    PEER_CK(cudaFree(remote_valid));
    PEER_CK(cudaSetDevice(0));
#undef PEER_CK
    return true;
}

}  // namespace

int main() {
    int n_devices = 0;
    cudaGetDeviceCount(&n_devices);
    if (n_devices == 0) { std::printf("core_ep_test: NO GPU\n"); return 0; }
    cudaSetDevice(0);
    if (!tapid::InitRegistries()) {
        std::printf("core_ep_test: InitRegistries failed\n");
        return 1;
    }

    std::vector<float> h_carrier(kRows * kCarrierWidth, 0.0f);
    const uint32_t experts[kRows][kSlots] = {
        {4u, 1u, SHARED_EXPERT_ID},
        {1u, 4u, EXPERT_SELF},
        {2u, 1u, 4u},
    };
    for (uint32_t row = 0; row < kRows; ++row) {
        for (uint32_t col = 0; col < kPayloadCols; ++col)
            h_carrier[row * kCarrierWidth + col] = 10.0f * row + col;
        for (uint32_t slot = 0; slot < kSlots; ++slot)
            PutSlot(h_carrier.data() + row * kCarrierWidth, slot,
                    experts[row][slot], 0.1f * (slot + 1u), (uint8_t)(slot % 2u));
    }
    std::vector<TokenId> h_carrier_token(kRows);
    for (uint32_t row = 0; row < kRows; ++row)
        h_carrier_token[row] = TokenId{100u + row, row, kRows};

    std::vector<float> h_return(kReturnRows * kContributionWidth);
    std::vector<DestRoute> h_return_route(kReturnRows);
    std::vector<TokenId> h_return_token(kReturnRows);
    std::vector<ContribCount> h_return_contrib(kReturnRows);
    std::vector<DestRoute> h_emit_route(kReturnRows);
    std::vector<TokenId> h_emit_token(kReturnRows);
    std::vector<ContribCount> h_combine_sink_contrib(kCombineTokens);
    for (uint32_t row = 0; row < kCombineTokens; ++row) {
        // Per-token sink sidecars for the emit body: whole cohort, batch_id = output
        // row, kv_loc = 1 marks the cohort; expected = R (slot count).
        h_emit_route[row] = DestRoute{row, BlockRef{}, 0u, 1u};
        h_emit_token[row] = TokenId{900u + row, row, kCombineTokens};
        h_combine_sink_contrib[row] = ContribCount{(uint16_t)kCombineSlots, 0u};
    }
    for (uint32_t row = 0; row < kReturnRows; ++row) {
        const float values[kReturnRows][kContributionWidth] = {
            {1.0f, 2.0f, 0.50f}, {2.0f, 1.0f, 0.25f},
            {3.0f, 2.0f, 0.25f}, {1.0f, 4.0f, 0.50f},
        };
        for (uint32_t col = 0; col < kContributionWidth; ++col)
            h_return[row * kContributionWidth + col] = values[row][col];
        // batch_id = slot-major sink row (token*R + slot), kv_loc = slot ordinal.
        h_return_route[row] = DestRoute{row,
            BlockRef{0u, POOL_WORK, row, 0u, kEpoch}, row, row % kCombineSlots};
        h_return_token[row] = TokenId{300u + row, row, kReturnRows};
        h_return_contrib[row] = ContribCount{(uint16_t)(10u + row), 0u};
    }
    // Interleave destinations in the input. The return scatter must compact by
    // destination while preserving every payload/sidecar association.
    h_return_route[1].dest.device_id = 0u;
    h_return_route[2].dest.device_id = 0u;
    h_return_route[3].dest.device_id = 0u;

    float *d_carrier = nullptr, *d_stage0 = nullptr, *d_stage1 = nullptr;
    float *d_out = nullptr, *d_return_out = nullptr, *d_return = nullptr, *d_combine = nullptr;
    TokenId *d_carrier_token = nullptr, *d_out_token = nullptr, *d_return_token = nullptr, *d_return_out_token = nullptr, *d_emit_token = nullptr, *d_emit_token_out = nullptr;
    DestRoute *d_out_route = nullptr, *d_return_route = nullptr, *d_return_out_route = nullptr, *d_emit_route = nullptr, *d_emit_route_out = nullptr;
    ContribCount *d_out_contrib = nullptr, *d_return_contrib = nullptr, *d_return_out_contrib = nullptr;
    ContribCount *d_combine_sink_contrib = nullptr;
    uint32_t *d_counts = nullptr, *d_dest_rows = nullptr, *d_result = nullptr;
    DataBlock *d_blocks = nullptr, *d_carrier_block = nullptr, *d_return_block = nullptr;
    DataBlock **d_pool = nullptr;
    ExpertRouterMap *d_router_map = nullptr;
    CK(cudaMalloc(&d_carrier, h_carrier.size() * sizeof(float)));
    CK(cudaMalloc(&d_stage0, kOutCapacity * kCarrierWidth * sizeof(float)));
    CK(cudaMalloc(&d_stage1, kOutCapacity * kCarrierWidth * sizeof(float)));
    CK(cudaMalloc(&d_out, kOutCapacity * kCarrierWidth * sizeof(float)));
    CK(cudaMalloc(&d_return_out, kOutCapacity * kContributionWidth * sizeof(float)));
    CK(cudaMalloc(&d_return, h_return.size() * sizeof(float)));
    CK(cudaMalloc(&d_combine, kReturnRows * kHidden * sizeof(float)));
    float* d_emit_out = nullptr;
    CK(cudaMalloc(&d_emit_out, 2u * kHidden * sizeof(float)));
    CK(cudaMalloc(&d_emit_route, kReturnRows * sizeof(DestRoute)));
    CK(cudaMalloc(&d_emit_route_out, 2u * sizeof(DestRoute)));
    CK(cudaMalloc(&d_emit_token, kReturnRows * sizeof(TokenId)));
    CK(cudaMalloc(&d_emit_token_out, 2u * sizeof(TokenId)));
    CK(cudaMalloc(&d_combine_sink_contrib, kCombineTokens * sizeof(ContribCount)));
    CK(cudaMemcpy(d_emit_route, h_emit_route.data(), h_emit_route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_emit_token, h_emit_token.data(), h_emit_token.size() * sizeof(TokenId), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_combine_sink_contrib, h_combine_sink_contrib.data(),
                  h_combine_sink_contrib.size() * sizeof(ContribCount), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_carrier_token, h_carrier_token.size() * sizeof(TokenId)));
    CK(cudaMalloc(&d_out_token, kOutCapacity * sizeof(TokenId)));
    CK(cudaMalloc(&d_return_token, h_return_token.size() * sizeof(TokenId)));
    CK(cudaMalloc(&d_return_out_token, kOutCapacity * sizeof(TokenId)));
    CK(cudaMalloc(&d_out_route, kOutCapacity * sizeof(DestRoute)));
    CK(cudaMalloc(&d_return_route, kReturnRows * sizeof(DestRoute)));
    CK(cudaMalloc(&d_return_out_route, kOutCapacity * sizeof(DestRoute)));
    CK(cudaMalloc(&d_out_contrib, kOutCapacity * sizeof(ContribCount)));
    CK(cudaMalloc(&d_return_contrib, kReturnRows * sizeof(ContribCount)));
    CK(cudaMalloc(&d_return_out_contrib, kOutCapacity * sizeof(ContribCount)));
    CK(cudaMalloc(&d_counts, MAX_DEVICES * tapid::ep::kExpertBucketCount * sizeof(uint32_t)));
    CK(cudaMalloc(&d_dest_rows, MAX_DEVICES * sizeof(uint32_t)));
    CK(cudaMalloc(&d_result, 5u * sizeof(uint32_t)));
    CK(cudaMalloc(&d_blocks, 2u * sizeof(DataBlock)));
    CK(cudaMalloc(&d_carrier_block, sizeof(DataBlock)));
    CK(cudaMalloc(&d_return_block, sizeof(DataBlock)));
    CK(cudaMalloc(&d_pool, 2u * sizeof(DataBlock*)));
    CK(cudaMalloc(&d_router_map, sizeof(ExpertRouterMap)));

    DataBlock blocks[2]{};
    blocks[0].matrix = d_out; blocks[0].slot_epoch = kEpoch;
    blocks[0].dest_route = d_out_route; blocks[0].token_id = d_out_token;
    blocks[0].contrib_count = d_out_contrib; blocks[0].n_rows_meta = kOutCapacity;
    blocks[1].matrix = d_return_out; blocks[1].slot_epoch = kEpoch;
    blocks[1].dest_route = d_return_out_route; blocks[1].token_id = d_return_out_token;
    blocks[1].contrib_count = d_return_out_contrib; blocks[1].n_rows_meta = kOutCapacity;
    CK(cudaMemcpy(d_blocks, blocks, sizeof(blocks), cudaMemcpyHostToDevice));
    DataBlock carrier_block{};
    carrier_block.matrix = d_carrier;
    carrier_block.routed_payload_cols = kPayloadCols;
    carrier_block.routed_slot_count = kSlots;
    carrier_block.token_col_n = kCarrierWidth;
    CK(cudaMemcpy(d_carrier_block, &carrier_block, sizeof(carrier_block), cudaMemcpyHostToDevice));
    DataBlock return_block{};
    return_block.matrix = d_return; return_block.dest_route = d_return_route;
    return_block.token_id = d_return_token; return_block.contrib_count = d_return_contrib;
    return_block.n_rows_meta = kReturnRows; return_block.token_col_cap = kContributionWidth;
    CK(cudaMemcpy(d_return_block, &return_block, sizeof(return_block), cudaMemcpyHostToDevice));
    DataBlock* pool_ptrs[2] = {d_blocks, d_blocks + 1};
    CK(cudaMemcpy(d_pool, pool_ptrs, sizeof(pool_ptrs), cudaMemcpyHostToDevice));
    ExpertRouterMap router_map{};
    for (uint32_t expert = 0; expert < MAX_EXPERT_ID; ++expert)
        router_map.expert_to_devices[expert][0] = 1u;
    CK(cudaMemcpy(d_router_map, &router_map, sizeof(router_map), cudaMemcpyHostToDevice));
    DeviceConfig config{};
    config.self_device_id = 0u; config.active_device_count = 1u;
    config.work_pool = d_pool; config.work_pool_size = 2u;
    config.router_map = d_router_map;
    CK(cudaMemcpyToSymbol(d_config, &config, sizeof(config)));

    CK(cudaMemcpy(d_carrier, h_carrier.data(), h_carrier.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_carrier_token, h_carrier_token.data(), h_carrier_token.size() * sizeof(TokenId), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_return, h_return.data(), h_return.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_return_route, h_return_route.data(), h_return_route.size() * sizeof(DestRoute), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_return_token, h_return_token.data(), h_return_token.size() * sizeof(TokenId), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_return_contrib, h_return_contrib.data(), h_return_contrib.size() * sizeof(ContribCount), cudaMemcpyHostToDevice));

    CK(cudaMemset(d_out, 0, kOutCapacity * kCarrierWidth * sizeof(float)));
    CK(cudaMemset(d_stage0, 0, kOutCapacity * kCarrierWidth * sizeof(float)));
    CK(cudaMemset(d_stage1, 0, kOutCapacity * kCarrierWidth * sizeof(float)));
    CK(cudaMemset(d_return_out, 0, kOutCapacity * kContributionWidth * sizeof(float)));
    CK(cudaMemset(d_combine, 0, kReturnRows * kHidden * sizeof(float)));
    CK(cudaMemset(d_out_route, 0, kOutCapacity * sizeof(DestRoute)));
    CK(cudaMemset(d_out_token, 0, kOutCapacity * sizeof(TokenId)));
    CK(cudaMemset(d_return_out_token, 0, kOutCapacity * sizeof(TokenId)));
    CK(cudaMemset(d_out_contrib, 0, kOutCapacity * sizeof(ContribCount)));
    CK(cudaMemset(d_counts, 0, MAX_DEVICES * tapid::ep::kExpertBucketCount * sizeof(uint32_t)));
    CK(cudaMemset(d_dest_rows, 0, MAX_DEVICES * sizeof(uint32_t)));
    CK(cudaMemset(d_result, 0, 5u * sizeof(uint32_t)));

    RunCoreEpBodies<<<1, 256>>>(d_carrier, d_carrier_token, d_carrier_block,
        d_stage0, d_stage1, d_out, d_out_route,
        d_out_token, d_out_contrib, d_return_out, d_return_out_route,
        d_return_out_token, d_return_out_contrib, d_counts, d_dest_rows,
        d_return, d_return_block, d_return_route, d_return_token, d_return_contrib, d_combine,
        d_emit_route, d_emit_token, d_combine_sink_contrib, d_emit_out,
        d_emit_route_out, d_emit_token_out, d_result);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    uint32_t result[5]{};
    CK(cudaMemcpy(result, d_result, sizeof(result), cudaMemcpyDeviceToHost));
    Check("dispatch count/prefix/scatter bodies registered", result[0] == 1u);
    Check("return count/prefix/scatter bodies registered", result[1] == 1u);
    Check("weighted combine body registered", result[2] == 1u);
    Check("sequence emit body registered", result[4] == 1u);

    std::vector<float> got_out(kOutCapacity * kCarrierWidth);
    std::vector<DestRoute> got_route(kOutCapacity);
    std::vector<TokenId> got_token(kOutCapacity);
    std::vector<ContribCount> got_contrib(kOutCapacity);
    CK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_route.data(), d_out_route, got_route.size() * sizeof(DestRoute), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_token.data(), d_out_token, got_token.size() * sizeof(TokenId), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_contrib.data(), d_out_contrib, got_contrib.size() * sizeof(ContribCount), cudaMemcpyDeviceToHost));
    const uint32_t expected_experts[] = {1u, 1u, 1u, 2u, 4u, 4u, 4u, SHARED_EXPERT_ID, EXPERT_SELF};
    bool dispatch_sorted = true, dispatch_copied = true, dispatch_sidecars = true;
    bool dispatch_slots = true;
    for (uint32_t row = 0; row < 9u; ++row) {
        dispatch_sorted &= got_route[row].expert_id == expected_experts[row];
        const uint32_t source = (uint32_t)got_route[row].batch_id;
        dispatch_copied &= source < kRows;
        for (uint32_t col = 0; source < kRows && col < kCarrierWidth; ++col)
            dispatch_copied &= got_out[row * kCarrierWidth + col] == h_carrier[source * kCarrierWidth + col];
        dispatch_sidecars &= got_route[row].dest.device_id == 0u &&
            got_token[row].seq_id == 100u + source &&
            got_contrib[row].expected == kSlots && got_contrib[row].arrived == 0u;
        // The router slot ordinal travels in kv_loc and must match the expert's slot.
        const uint32_t slot = got_route[row].kv_loc;
        dispatch_slots &= slot < kSlots && source < kRows &&
            experts[source][slot] == got_route[row].expert_id;
    }
    uint32_t got_counts[MAX_DEVICES]{};
    CK(cudaMemcpy(got_counts, d_dest_rows, sizeof(got_counts), cudaMemcpyDeviceToHost));
    Check("dispatch groups rows into ascending expert segments", dispatch_sorted);
    Check("dispatch copies full carrier rows", dispatch_copied);
    Check("dispatch preserves token and stamps return/count sidecars", dispatch_sidecars);
    Check("dispatch preserves the router slot ordinal in kv_loc", dispatch_slots);
    Check("dispatch publishes exact destination rows", result[3] == 9u);

    std::vector<float> got_return(kOutCapacity * kContributionWidth);
    std::vector<DestRoute> got_return_route(kOutCapacity);
    std::vector<TokenId> got_return_token(kOutCapacity);
    std::vector<ContribCount> got_return_cc(kOutCapacity);
    CK(cudaMemcpy(got_return.data(), d_return_out, got_return.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_return_route.data(), d_return_out_route, got_return_route.size() * sizeof(DestRoute), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_return_token.data(), d_return_out_token, got_return_token.size() * sizeof(TokenId), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_return_cc.data(), d_return_out_contrib, got_return_cc.size() * sizeof(ContribCount), cudaMemcpyDeviceToHost));
    bool return_payload = true, return_sidecars = true;
    for (uint32_t row = 0; row < kReturnRows; ++row) {

        return_payload &= std::memcmp(got_return.data() + row * kContributionWidth,
                                      h_return.data() + row * kContributionWidth,
                                      kContributionWidth * sizeof(float)) == 0;
        return_sidecars &= got_return_route[row].dest.device_id == 0u &&
            got_return_route[row].kv_loc == h_return_route[row].kv_loc &&
            got_return_token[row].seq_id == h_return_token[row].seq_id &&
            got_return_cc[row].expected == h_return_contrib[row].expected &&
            got_return_cc[row].arrived == 0u;
    }
    CK(cudaMemcpy(got_counts, d_dest_rows, sizeof(got_counts), cudaMemcpyDeviceToHost));
    Check("return compacts rows by origin", got_counts[0] == kReturnRows && return_payload);
    Check("return forwards expected count and identity", return_sidecars);

    float got_combine[kReturnRows * kHidden]{};
    CK(cudaMemcpy(got_combine, d_combine, sizeof(got_combine), cudaMemcpyDeviceToHost));
    // Consume writes each weighted contribution into its own slot row (no atomicAdd):
    // token0 = rows [0,1], token1 = rows [2,3], slot order ascending.
    const float expected_combine[kReturnRows * kHidden] =
        {0.5f, 1.0f, 0.5f, 0.25f, 0.75f, 0.5f, 0.5f, 2.0f};
    bool combine_ok = true;
    for (uint32_t i = 0; i < kReturnRows * kHidden; ++i)
        combine_ok &= std::fabs(got_combine[i] - expected_combine[i]) < 1e-6f;
    Check("combine scatters weighted contributions into per-slot rows", combine_ok);
    float got_emit[2u * kHidden]{}; TokenId got_emit_token[2u]{};
    CK(cudaMemcpy(got_emit, d_emit_out, sizeof(got_emit), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_emit_token, d_emit_token_out, sizeof(got_emit_token), cudaMemcpyDeviceToHost));
    const float expected_emit[2u * kHidden] = {1.0f, 1.25f, 1.25f, 2.5f};
    Check("sequence emit reduces slots in fixed ascending order",
          std::memcmp(got_emit, expected_emit, sizeof(got_emit)) == 0 &&
          got_emit_token[0].seq_id == 900u && got_emit_token[1].seq_id == 901u);
    if (!TestPeerEmit(config, d_carrier, d_carrier_token)) {
        std::printf("core_ep_test: peer probe setup failed\n");
        return 1;
    }

    cudaFree(d_carrier); cudaFree(d_stage0); cudaFree(d_stage1);
    cudaFree(d_out); cudaFree(d_return_out); cudaFree(d_return); cudaFree(d_combine); cudaFree(d_emit_out);
    cudaFree(d_carrier_token); cudaFree(d_out_token); cudaFree(d_return_token); cudaFree(d_return_out_token); cudaFree(d_emit_token); cudaFree(d_emit_token_out);
    cudaFree(d_out_route); cudaFree(d_return_route); cudaFree(d_return_out_route); cudaFree(d_emit_route); cudaFree(d_emit_route_out); cudaFree(d_out_contrib); cudaFree(d_return_contrib); cudaFree(d_return_out_contrib); cudaFree(d_combine_sink_contrib);
    cudaFree(d_counts); cudaFree(d_dest_rows); cudaFree(d_result); cudaFree(d_blocks); cudaFree(d_carrier_block);
    cudaFree(d_pool); cudaFree(d_router_map); cudaFree(d_return_block);
    std::printf("core_ep_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
