// core_ep_sops.cu - core-owned EP communication bodies (issue #188).
#include "core/shared/core_ep.cuh"
#include "core/shared/device_config.cuh"
#include "core/shared/parallel_strategies.cuh"
#include "core/shared/routed_carrier.cuh"
#include "core/shared/ep_replica.cuh"
#include "tapid/sop.cuh"
#include "tapid/stage_tiling.cuh"
#include "tapid/worker_op.cuh"

extern __constant__ DeviceConfig d_config;

namespace {
using tapid::ep::kCoreEpCombineKind;
using tapid::ep::kCoreEpCombineOp;
using tapid::ep::kCoreEpDispatchCountOp;
using tapid::ep::kCoreEpDispatchKind;
using tapid::ep::kCoreEpDispatchPrefixOp;
using tapid::ep::kCoreEpDispatchScatterOp;
using tapid::ep::kCoreEpEmitOp;
using tapid::ep::kCoreEpReturnCountOp;
using tapid::ep::kCoreEpReturnKind;
using tapid::ep::kCoreEpReturnPrefixOp;
using tapid::ep::kCoreEpReturnScatterOp;
using tapid::ps::kFanoutMaskFromPlan;
using tapid::ps::ParallelPlan;

__device__ uint32_t EpDestinationMask(const tapid::TileCtx& ctx, bool dispatch)
{
    const uint32_t encoded = ctx.params.comm.flags;
    if (encoded != kFanoutMaskFromPlan) return encoded;
    const ParallelPlan plan = tapid::ps::LoadPlan(&tapid::ps::g_plan_installed);
    uint32_t mask = dispatch
        ? (uint32_t)(plan.ep_group | plan.mixer_group)
        : (uint32_t)plan.mixer_group;
    if (mask == 0u && plan.residual_owner < (uint8_t)MAX_DEVICES)
        mask = 1u << plan.residual_owner;
    const uint32_t active = d_config.active_device_count;
    const uint32_t live = active >= 32u ? 0xFFFFFFFFu : ((1u << active) - 1u);
    return mask & live;
}

__device__ bool ResolveExpertOwner(uint32_t expert, uint32_t origin,
                                  uint32_t allowed_mask, uint32_t row, uint32_t slot,
                                  const uint32_t* owner_masks, uint32_t* owner)
{
    if (owner == nullptr || origin >= d_config.active_device_count) return false;
    if (expert == SHARED_EXPERT_ID || expert == EXPERT_SELF) {
        if ((allowed_mask & (1u << origin)) == 0u) return false;
        *owner = origin;
        return true;
    }
    if (expert >= (uint32_t)MAX_EXPERTS_PER_LAYER || owner_masks == nullptr)
        return false;
    return tapid::ep::SelectReplica(owner_masks[expert] & allowed_mask,
                                   row, slot, expert, origin, owner);
}

__device__ const void* EpPayloadSource(const tapid::TileCtx& ctx)
{
    // Multi-stage SOP scratch carries only stage-produced data. EP count/prefix
    // stages are metadata-only, so dispatch/return scatter read the retained SOP
    // source block directly instead of copying large carriers through each slab.
    return ctx.input_block_[0] != nullptr && ctx.input_block_[0]->matrix != nullptr
        ? ctx.input_block_[0]->matrix : ctx.in_[0];
}

__device__ bool ReadCarrierShape(const tapid::TileCtx& ctx, uint32_t* payload_cols,
                                 uint32_t* slot_count)
{
    if (!ctx.routed_carrier_shape(0u, payload_cols, slot_count) ||
        *slot_count > tapid::ep::kExpertBucketCount ||
        ctx.in_dtype != DType::F32 || ctx.out_dtype != DType::F32 ||
        EpPayloadSource(ctx) == nullptr || ctx.ep_route_counts == nullptr ||
        ctx.ep_owner_masks == nullptr ||
        *payload_cols > ctx.in_stride ||
        *payload_cols + *slot_count * ROUTED_SLOT_WORDS > ctx.in_stride) {
        return false;
    }
    return true;
}

__device__ bool CoreEpDispatchCountBody(tapid::TileCtx& ctx)
{
    uint32_t payload_cols = 0u, slot_count = 0u;
    if (!ReadCarrierShape(ctx, &payload_cols, &slot_count)) return false;
    const uint32_t allowed = EpDestinationMask(ctx, true);
    const uint32_t rows = ctx.row_end - ctx.row_beg;
    const uint32_t total = rows * slot_count;
    __shared__ uint32_t bad;
    if (ctx.tl.linear_id == 0u) bad = 0u;
    if (d_config.router_map == nullptr) return false;
    const uint32_t layer = ctx.input_block_[0] != nullptr
        ? (uint32_t)ctx.input_block_[0]->layer_idx : 0u;
    if (layer >= (uint32_t)MAX_LAYERS) return false;
    // router_map is immutable until every request using this carrier drains.
    // Bind/publish at a fetched-request boundary, never between count tiles.
    for (uint32_t e = ctx.tl.linear_id; e < (uint32_t)MAX_EXPERTS_PER_LAYER;
         e += ctx.tl.stride) {
        uint32_t mask = 0u;
        for (uint32_t d = 0u; d < d_config.active_device_count; ++d) {
            const bool real_table = d_config.router_map->layer_table_bound[d] != 0u;
            const uint32_t resident = real_table
                ? d_config.router_map->layer_expert_to_devices[layer][e][d]
                : d_config.router_map->expert_to_devices[e][d];
            if (resident != 0u) mask |= 1u << d;
        }
        ctx.ep_owner_masks[e] = mask & allowed;
    }
    for (uint32_t i = ctx.tl.linear_id;
         i < (uint32_t)MAX_DEVICES * tapid::ep::kExpertBucketCount;
         i += ctx.tl.stride) ctx.ep_route_counts[i] = 0u;
    __syncthreads();

    const float* carrier = static_cast<const float*>(EpPayloadSource(ctx));
    for (uint32_t i = ctx.tl.linear_id; i < total; i += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + i / slot_count;
        const uint32_t slot = i % slot_count;
        const float* carrier_row = carrier + (uint64_t)row * ctx.in_stride;
        const uint32_t expert = ReadRouteSlotExpert(
            carrier_row, RoutedSlotCol(payload_cols, slot));
        uint32_t dest = 0u;
        if (!ResolveExpertOwner(expert, ctx.device_id, allowed, row, slot,
                                ctx.ep_owner_masks, &dest) ||
            ctx.out_ref_for_device(dest).pool_id != POOL_WORK) {
            atomicExch(&bad, 1u);
            continue;
        }
        atomicAdd(&ctx.ep_route_counts[dest * tapid::ep::kExpertBucketCount + expert], 1u);
#ifdef TAPID_TEST_CORE_PROFILE
        if (expert <= (uint32_t)MAX_EXPERTS_PER_LAYER &&
            CoreProfileCaptureActive(d_config.core_profile)) {
            atomicAdd(reinterpret_cast<unsigned long long*>(
                &d_config.core_profile->routed_tokens[layer][expert]), 1ull);
        }
#endif
    }
    __syncthreads();
#ifdef TAPID_EP_ROUTE_DEBUG
    if (ctx.tl.linear_id == 0u) {
        const ParallelPlan plan = tapid::ps::LoadPlan(&tapid::ps::g_plan_installed);
        uint32_t replica = (uint32_t)MAX_EXPERTS_PER_LAYER;
        for (uint32_t e = 0u; e < (uint32_t)MAX_EXPERTS_PER_LAYER; ++e)
            if (__popc(ctx.ep_owner_masks[e]) > 1) { replica = e; break; }
        printf("[route-debug] rank=%u layer=%u allowed=%x ep=%x mixer=%x replica=%u owners=%x bad=%u\n",
               ctx.device_id, layer, allowed, (unsigned)plan.ep_group,
               (unsigned)plan.mixer_group, replica,
               replica < (uint32_t)MAX_EXPERTS_PER_LAYER ? ctx.ep_owner_masks[replica] : 0u, bad);
        for (uint32_t d = 0u; d < d_config.active_device_count; ++d) {
            uint32_t count = 0u;
            for (uint32_t e = 0u; e < tapid::ep::kExpertBucketCount; ++e)
                count += ctx.ep_route_counts[d * tapid::ep::kExpertBucketCount + e];
            printf("[route-debug] destination=%u rows=%u table_bound=%u\n", d,count,
                   d_config.router_map->layer_table_bound[d]);
        }
    }
#endif
    return bad == 0u;
}

__device__ bool CoreEpPrefixBody(tapid::TileCtx& ctx, bool dispatch)
{
    __shared__ uint32_t good;
    if (ctx.tl.linear_id == 0u) {
        good = (ctx.ep_route_counts != nullptr && ctx.dest_rows != nullptr) ? 1u : 0u;
        const uint32_t allowed = EpDestinationMask(ctx, dispatch);
        for (uint32_t d = 0u; good != 0u && d < (uint32_t)MAX_DEVICES; ++d) {
            uint32_t offset = 0u;
            const uint32_t base = d * tapid::ep::kExpertBucketCount;
            const uint32_t buckets = dispatch ? tapid::ep::kExpertBucketCount : 1u;
            for (uint32_t e = 0u; e < buckets; ++e) {
                const uint32_t count = ctx.ep_route_counts[base + e];
                ctx.ep_route_counts[base + e] = offset;
                offset += count;
            }
            if (offset > (uint32_t)N_ROWS_BUFFER ||
                ((allowed & (1u << d)) != 0u &&
                 ctx.out_ref_for_device(d).pool_id != POOL_WORK)) {
                good = 0u;
                break;
            }
            ctx.set_dest_rows(d, offset);
        }
    }
    __syncthreads();
    return good != 0u;
}

__device__ bool CoreEpDispatchPrefixBody(tapid::TileCtx& ctx)
{
    return CoreEpPrefixBody(ctx, true);
}

__device__ bool CoreEpDispatchScatterBody(tapid::TileCtx& ctx)
{
    uint32_t payload_cols = 0u, slot_count = 0u;
    if (!ReadCarrierShape(ctx, &payload_cols, &slot_count)) return false;
    const uint32_t allowed = EpDestinationMask(ctx, true);
    const uint32_t rows = ctx.row_end - ctx.row_beg;
    const uint32_t total = rows * slot_count;
    const float* carrier = static_cast<const float*>(EpPayloadSource(ctx));
    ctx.in_[0] = carrier;
    __shared__ uint32_t bad;
    if (ctx.tl.linear_id == 0u) bad = 0u;
    __syncthreads();
    for (uint32_t i = ctx.tl.linear_id; i < total; i += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + i / slot_count;
        const uint32_t slot = i % slot_count;
        const float* carrier_row = carrier + (uint64_t)row * ctx.in_stride;
        const uint32_t expert = ReadRouteSlotExpert(
            carrier_row, RoutedSlotCol(payload_cols, slot));
        uint32_t dest = 0u;
        if (!ResolveExpertOwner(expert, ctx.device_id, allowed, row, slot,
                                ctx.ep_owner_masks, &dest)) {
            atomicExch(&bad, 1u);
            continue;
        }
        uint32_t* cursor = &ctx.ep_route_counts[
            dest * tapid::ep::kExpertBucketCount + expert];
        const uint32_t dst_row = atomicAdd(cursor, 1u);
        DestRoute route{};
        route.batch_id = row;
        route.dest = BlockRef{ctx.device_id, POOL_WORK, 0u, 0u, 0u};
        route.expert_id = expert;
        // Carry the original router slot ordinal through dispatch/return so the
        // combine can reduce contributions in a fixed slot order (determinism).
        route.kv_loc = slot;
        if (!ctx.emit_row_to(ctx.out_ref_for_device(dest), row, dst_row, route,
                             (uint16_t)slot_count)) atomicExch(&bad, 1u);
    }
    __syncthreads();
    return bad == 0u;
}

__device__ bool CoreEpReturnCountBody(tapid::TileCtx& ctx)
{
    if (ctx.ep_route_counts == nullptr || ctx.route_in[0] == nullptr || ctx.n_in == 0u)
        return false;
    __shared__ uint32_t bad;
    if (ctx.tl.linear_id == 0u) bad = 0u;
    for (uint32_t i = ctx.tl.linear_id;
         i < (uint32_t)MAX_DEVICES * tapid::ep::kExpertBucketCount;
         i += ctx.tl.stride) ctx.ep_route_counts[i] = 0u;
    __syncthreads();
    const uint32_t allowed = EpDestinationMask(ctx, false);
    const uint32_t rows = ctx.row_end - ctx.row_beg;
    for (uint32_t k = ctx.tl.linear_id; k < rows; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        const uint32_t dest = ctx.route(0u, row).dest.device_id;
        if (dest >= d_config.active_device_count ||
            (allowed & (1u << dest)) == 0u ||
            ctx.out_ref_for_device(dest).pool_id != POOL_WORK) {
            atomicExch(&bad, 1u);
            continue;
        }
        atomicAdd(&ctx.ep_route_counts[dest * tapid::ep::kExpertBucketCount], 1u);
    }
    __syncthreads();
    return bad == 0u;
}

__device__ bool CoreEpReturnPrefixBody(tapid::TileCtx& ctx)
{
    return CoreEpPrefixBody(ctx, false);
}

__device__ bool CoreEpReturnScatterBody(tapid::TileCtx& ctx)
{
    if (ctx.ep_route_counts == nullptr || ctx.route_in[0] == nullptr || ctx.n_in == 0u ||
        EpPayloadSource(ctx) == nullptr) return false;
    ctx.in_[0] = EpPayloadSource(ctx);
    const uint32_t allowed = EpDestinationMask(ctx, false);
    const uint32_t rows = ctx.row_end - ctx.row_beg;
    __shared__ uint32_t bad;
    if (ctx.tl.linear_id == 0u) bad = 0u;
    __syncthreads();
    for (uint32_t k = ctx.tl.linear_id; k < rows; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        const DestRoute route = ctx.route(0u, row);
        const uint32_t dest = route.dest.device_id;
        if (dest >= d_config.active_device_count || (allowed & (1u << dest)) == 0u) {
            atomicExch(&bad, 1u);
            continue;
        }
        uint32_t* cursor = &ctx.ep_route_counts[
            dest * tapid::ep::kExpertBucketCount];
        const uint32_t dst_row = atomicAdd(cursor, 1u);
        if (!ctx.emit_row_to(ctx.out_ref_for_device(dest), row, dst_row, route,
                             ctx.contrib_expected(0u, row))) atomicExch(&bad, 1u);
    }
    __syncthreads();
    return bad == 0u;
}

__device__ bool CoreEpWeightedAccumulateBody(tapid::TileCtx& ctx)
{
    if (ctx.in_dtype != DType::F32 || ctx.out_dtype != DType::F32 ||
        ctx.in_[0] == nullptr || ctx.out_ == nullptr || ctx.route_in[0] == nullptr ||
        ctx.K != ctx.N + 1u || ctx.in_stride < ctx.K || ctx.out_stride < ctx.N)
        return false;
    const float* input = static_cast<const float*>(ctx.in_[0]);
    float* output = static_cast<float*>(ctx.out_);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    if (nc == 0u) return true;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k / nc;
        const uint32_t col = ctx.col_beg + k % nc;
        const DestRoute route = ctx.route(0u, row);
        // batch_id already encodes the stable per-token per-slot sink row
        // (PlaceArrivalRows computes dest * slot_count + slot_ordinal). Write
        // each weighted contribution to its own slot row — no FP32 atomicAdd
        // reduction, so arrival order cannot change the result.
        if (ctx.N == 0u || route.batch_id >=
            ((uint64_t)N_ROWS_BUFFER * ctx.out_stride) / ctx.N) return false;
        const float contribution = input[(uint64_t)row * ctx.in_stride + col] *
                                  input[(uint64_t)row * ctx.in_stride + ctx.N];
        output[route.batch_id * ctx.N + col] = contribution;
    }
    return true;
}

__device__ bool CoreEpEmitBody(tapid::TileCtx& ctx)
{
    if (ctx.in_dtype != DType::F32 || ctx.out_dtype != DType::F32 ||
        ctx.in_[0] == nullptr || ctx.out_ == nullptr || ctx.route_in[0] == nullptr ||
        ctx.token_in_[0] == nullptr || ctx.token_out_ == nullptr ||
        ctx.in_stride < ctx.N || ctx.out_stride < ctx.N) return false;
    const float* input = static_cast<const float*>(ctx.in_[0]);
    float* output = static_cast<float*>(ctx.out_);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    if (nc == 0u) return true;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k / nc;
        const uint32_t col = ctx.col_beg + k % nc;
        const DestRoute route = ctx.route(0u, row);
        if (route.kv_loc != 1u) continue;
        if (route.batch_id >= (uint64_t)N_ROWS_BUFFER) return false;
        const uint32_t dest = (uint32_t)route.batch_id;
        // Reduce the token's slot rows in ascending slot order: the declared
        // expected count (the travelling ContribCount.expected) is the slot
        // count, so the summation order is fixed and repeatable.
        const uint32_t R = ctx.contrib_expected(0u, row);
        if (R == 0u || R > tapid::ep::kExpertBucketCount) return false;
        if (((uint64_t)row + 1u) * R * ctx.N >
            (uint64_t)N_ROWS_BUFFER * ctx.in_stride) return false;
        float acc = 0.0f;
        uint32_t prefix=0u;
#if defined(TAPID_EP_SUM_PREFIX) && TAPID_EP_SUM_PREFIX > 0
        // Generic optional strided-prefix reduction, then a serial tail.
        // The model build selects the prefix length; the core has no expert
        // IDs or model-specific slot meanings. Zero retains legacy serial sum.
        if(R>=(uint32_t)TAPID_EP_SUM_PREFIX) {
            prefix=(uint32_t)TAPID_EP_SUM_PREFIX;
            float partial[4]={};
            for(uint32_t s=0u;s<prefix;s++)
                partial[s%4u]=__fadd_rn(partial[s%4u],input[((uint64_t)row*R+s)*ctx.N+col]);
            acc=__fadd_rn(__fadd_rn(__fadd_rn(partial[0],partial[1]),partial[2]),partial[3]);
        }
#endif
        for (uint32_t s = prefix; s < R; ++s) {
            acc += input[((uint64_t)row * R + s) * ctx.N + col];
        }
        output[(uint64_t)dest * ctx.out_stride + col] = acc;
        if (col == 0u) {
            ctx.token_out_[dest] = ctx.token_in_[0][row];
            ctx.set_route(dest, DestRoute{});
            ctx.set_contrib_expected(dest, 0u);
        }
    }
    return true;
}

constexpr tapid::KernelDescriptor EP_COUNT_DESC{
    1u, 0u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::RowReduce, 0u, (uint32_t)N_ROWS_BUFFER,
    (uint32_t)TOKEN_COL_CAP, (uint32_t)(N_ROWS_BUFFER * TOKEN_COL_CAP), 0u};
constexpr tapid::KernelDescriptor EP_SCATTER_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, 0u, (uint32_t)N_ROWS_BUFFER,
    (uint32_t)TOKEN_COL_CAP, (uint32_t)(N_ROWS_BUFFER * TOKEN_COL_CAP), 0u};
constexpr tapid::KernelDescriptor EP_COMBINE_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::RoutedContribution,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, 0u, (uint32_t)N_ROWS_BUFFER,
    (uint32_t)TOKEN_COL_CAP, (uint32_t)(N_ROWS_BUFFER * TOKEN_COL_CAP), 0u};
constexpr tapid::KernelDescriptor EP_EMIT_DESC{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, 0u, (uint32_t)N_ROWS_BUFFER,
    (uint32_t)TOKEN_COL_CAP, (uint32_t)(N_ROWS_BUFFER * TOKEN_COL_CAP), 0u};

__host__ __device__ bool EpWholeBlockTiling(const tapid::TileQuery& q,
                                           tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u) return false;
    *out = tapid::TileChoice{q.rows == 0u ? 1u : q.rows, q.cols};
    return true;
}

__host__ __device__ bool EpScatterTiling(const tapid::TileQuery& q,
                                         tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u) return false;
    const uint32_t rows = q.rows == 0u ? 1u
        : tapid::CeilDivU32(q.rows, (uint32_t)tapid::capacity::kListGroupCap);
    *out = tapid::TileChoice{rows, q.cols};
    return true;
}

__host__ __device__ bool EpCombineTiling(const tapid::TileQuery& q,
                                         tapid::TileChoice* out)
{
    if (out == nullptr || q.cols == 0u) return false;
    const uint32_t rows = q.rows == 0u ? 1u
        : tapid::CeilDivU32(q.rows, (uint32_t)tapid::capacity::kListGroupCap);
    const uint32_t cols = q.cols < 256u ? q.cols : 256u;
    *out = tapid::TileChoice{rows, cols};
    return true;
}

KernelParams EpPlanParams()
{
    KernelParams p{};
    p.comm.flags = kFanoutMaskFromPlan;
    return p;
}

SOP MakeEpPackSop(BlockClass kind, FuncType count, FuncType prefix,
                  FuncType scatter, bool returning)
{
    SOP s{};
    s.n_stages = 3u;
    s.n_pingpong = 2u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::Single;
    s.fanout = FanoutRule::BulkByDevice;
    s.weight_src = WeightSource::None;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 0u;
    s.combine_rule.expected_static = 1u;
    const KernelParams params = EpPlanParams();
    s.stage[0] = StageDirective{count, StageShape::RowReduce,
        StageDependency::FullBarrier, (uint8_t)DType::F32, params};
    s.stage[1] = StageDirective{prefix, StageShape::RowReduce,
        StageDependency::FullBarrier, (uint8_t)DType::F32, params};
    s.stage[2] = StageDirective{scatter, StageShape::Uniform,
        StageDependency::RowStripe, (uint8_t)DType::F32, params};
    (void)kind; (void)returning;
    return s;
}

SOP MakeEpCombineSop()
{
    SOP s{};
    s.n_stages = 1u;
    s.n_pingpong = 0u;
    s.n_pinned = 0u;
    s.fetch = FetchRule::GatherByKeyWindow;
    s.fanout = FanoutRule::SingleSink;
    s.weight_src = WeightSource::None;
    s.handler = JobHandlerMode::WORKER;
    s.out_pc = OutputPcPolicy::DefaultNext;
    s.has_combine = 1u;
    s.combine_rule.key_rule = CombineKeyRule::SeqKey;
    s.combine_rule.op = CombineOp::WeightedSum;
    s.combine_rule.emit = EmitRule::EmitPerSequence;
    s.combine_rule.expected_static = 0u;
    s.stage[0] = StageDirective{kCoreEpCombineOp, StageShape::Uniform,
        StageDependency::RowStripe, (uint8_t)DType::F32, KernelParams{GemmParams{0u, 0u, 0u, 0u}}};
    s.stage[1] = StageDirective{kCoreEpEmitOp, StageShape::Uniform,
        StageDependency::RowStripe, (uint8_t)DType::F32, KernelParams{GemmParams{0u, 0u, 0u, 0u}}};
    return s;
}

const SOP CORE_EP_DISPATCH_SOP = MakeEpPackSop(
    kCoreEpDispatchKind, kCoreEpDispatchCountOp,
    kCoreEpDispatchPrefixOp, kCoreEpDispatchScatterOp, false);
const SOP CORE_EP_RETURN_SOP = MakeEpPackSop(
    kCoreEpReturnKind, kCoreEpReturnCountOp,
    kCoreEpReturnPrefixOp, kCoreEpReturnScatterOp, true);
const SOP CORE_EP_COMBINE_SOP = MakeEpCombineSop();
}  // namespace

REGISTER_WORKER_OP(core_ep_dispatch_count, kCoreEpDispatchCountOp,
                   CoreEpDispatchCountBody, EP_COUNT_DESC);
REGISTER_WORKER_OP(core_ep_dispatch_prefix, kCoreEpDispatchPrefixOp,
                   CoreEpDispatchPrefixBody, EP_COUNT_DESC);
REGISTER_WORKER_OP(core_ep_dispatch_scatter, kCoreEpDispatchScatterOp,
                   CoreEpDispatchScatterBody, EP_SCATTER_DESC);
REGISTER_WORKER_OP(core_ep_return_count, kCoreEpReturnCountOp,
                   CoreEpReturnCountBody, EP_COUNT_DESC);
REGISTER_WORKER_OP(core_ep_return_prefix, kCoreEpReturnPrefixOp,
                   CoreEpReturnPrefixBody, EP_COUNT_DESC);
REGISTER_WORKER_OP(core_ep_return_scatter, kCoreEpReturnScatterOp,
                   CoreEpReturnScatterBody, EP_SCATTER_DESC);
REGISTER_WORKER_OP(core_ep_weighted_accumulate, kCoreEpCombineOp,
                   CoreEpWeightedAccumulateBody, EP_COMBINE_DESC);
REGISTER_WORKER_OP(core_ep_emit_cohort, kCoreEpEmitOp,
                   CoreEpEmitBody, EP_EMIT_DESC);

REGISTER_SOP(core_ep_dispatch, kCoreEpDispatchKind, CORE_EP_DISPATCH_SOP);
REGISTER_SOP(core_ep_return, kCoreEpReturnKind, CORE_EP_RETURN_SOP);
REGISTER_SOP(core_ep_combine, kCoreEpCombineKind, CORE_EP_COMBINE_SOP);
REGISTER_SOP_TILING(core_ep_dispatch_tiling, kCoreEpDispatchKind,
                    EpWholeBlockTiling, EpWholeBlockTiling, EpScatterTiling);
REGISTER_SOP_TILING(core_ep_return_tiling, kCoreEpReturnKind,
                    EpWholeBlockTiling, EpWholeBlockTiling, EpScatterTiling);
REGISTER_SOP_TILING(core_ep_combine_tiling, kCoreEpCombineKind,
                    EpCombineTiling);
