#ifndef TAPID_WORKER_OP_CUH
#define TAPID_WORKER_OP_CUH

// ====================================================================
// tapid/worker_op.cuh — public Computation SDK surface (Step 6 §2.3;
// Step-4 ABI skeleton pulled forward by Step 3).
//
// A WorkerOP is a pure body `bool Body(TileCtx&)` plus a passive
// KernelDescriptor. The body consumes pre-stamped operands and NEVER
// decodes an address, resolves a weight, picks a transport, or flips a
// block status — that is the core-owned wrapper half (BuildTileCtx
// pre-body + completion accounting post-body; DESIGN_step4 §3
// "Wrapper = resolve + publish, never payload movement").
//
// Step-4 items still outside this focused Computation-SDK slice: real remote
// transport materialization for WriteRemote / LocalScatter and full non-FFN
// kernel migration. The descriptor shape, runtime K/N, FFN first client, and
// in-body emission helper front doors live here.
// ====================================================================

#include <cstdio>          // printf in emit_row's routing-error branch (issue #70)
#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"      // ThreadLayout (block-parallel loop coordinates)
#include "core/shared/data_substrate.cuh"
#include "core/shared/parallel_plan.cuh"   // issue #187: installed TP plan (rank, residual owner)
#include "tapid/registry.cuh"
#include "tapid/stage_tiling.cuh"
#include "tapid/tiling.cuh"

namespace tapid {

// TileCtx — the WorkerOP body's entire view of the world. Built by the
// core wrapper from the Job's pre-stamped fields; the body cannot tell a
// local sink from a peer-mapped remote one (pointer is pointer under P2P).
struct TileCtx {
    uint32_t row_beg;
    uint32_t row_end;
    uint32_t col_beg;
    uint32_t col_end;
    uint32_t K;            // runtime inner dimension
    uint32_t N;            // runtime output columns
    uint32_t out_stride;   // physical cols-per-row of the output
    uint32_t in_stride;    // physical cols-per-row of the inputs
    uint32_t weight_stride;// physical cols-per-row of each weight matrix
    // Operand addresses are UNTYPED (issue #71). The body decides how to read them via the
    // typed accessors below; the wrapper only knows where the bytes are and what tag they
    // carry. Strides above stay in ELEMENTS — element/byte conversion lives in the substrate.
    const void* in_[MAX_GATHER_INPUTS];
    const void* wt_[MAX_JOB_WEIGHTS];
    void*    out_;
    // Zero-initialised TileCtx (`TileCtx ctx{}`, as the ABI probes build it) lands on F32 == 0,
    // which is why these are tags rather than cached byte counts: a cached size would zero-init
    // to 0 and silently collapse every address computation to the base pointer.
    DType in_dtype;
    DType wt_dtype[MAX_JOB_WEIGHTS];
    DType out_dtype;
    BlockRef out_refs[MAX_DEVICES];
    DestRoute* route_out;
    const DestRoute* route_in[MAX_GATHER_INPUTS];
    // Recombine expectation follows a routed contribution to the expert output. Arrivals
    // are local to a sink, so model bodies restamp expected and reset arrived to zero.
    const ContribCount* contrib_in_[MAX_GATHER_INPUTS];
    ContribCount* contrib_out_;
    // Step 4.5 (#38): travelling TokenId sidecars — sources in, primary sink out.
    // emit_row copies token_in_[0][row] with the payload so identity travels the hop.
    const TokenId* token_in_[MAX_GATHER_INPUTS];
    // Issue #187: logical device each input originated from. BuildTileCtx resolves
    // local slabs to the executing device id and recv-ring slabs to their sender id.
    // A multi-input reduction orders operands by this, not arrival order, so every
    // TP rank computes a bit-identical sum.
    uint32_t in_src_dev_[MAX_GATHER_INPUTS];
    // Issue #187: this device's place in the installed TP plan. A tensor-parallel
    // body computes on its own weight shard; only the residual owner adds the
    // residual into its partial, so the ordered sum of N partials carries it once.
    uint32_t tp_degree_;       // 1 outside TP
    uint32_t tp_rank_;         // rank within the TP group (0 outside TP)
    bool     adds_residual_;   // true outside TP, and on the residual owner under TP
    TokenId* token_out_;
    uint8_t* valid;
    // C-EP2: per-destination BulkByDevice row-count sink (sb->dest_rows). A dispatch
    // body writes its emitted counts per destination here; CleanupTail reads them.
    uint32_t* dest_rows;
    // C-EP4: per-scoreboard histogram/prefix cursor table for EP dispatch/return.
    uint32_t* ep_route_counts;
    uint32_t* ep_owner_masks;
    DataBlock* input_block_[MAX_GATHER_INPUTS];
    DataBlock* output_block_;
    uint8_t  n_in;
    uint8_t  n_wt;
    uint8_t  transpose_b;
    uint8_t  stage_idx;
    // Step 4.5: the executing device's logical id (public — a DeviceTag-style body may
    // stamp a device-distinct path tag so misroutes are never silently correct).
    uint32_t device_id;
    // Issue #33: the stage's raw KernelParams, so registered bodies can read
    // op-specific parameter words (e.g. SlowIdentity's DelayConfig via params.comm)
    // without any scheduler-only side channel.
    KernelParams params;
    ThreadLayout tl;       // block-parallel iteration coordinates for the body

    // Typed front door: the body names the storage type it wants to load, the accumulator type
    // is the body's own business (BF16 storage / FP32 accumulate is the normal pairing).
    template <typename T> __device__ const T* in_as(uint32_t i) const
    {
        return static_cast<const T*>(in_[i]);
    }
    template <typename T> __device__ const T* wt_as(uint32_t i) const
    {
        return static_cast<const T*>(wt_[i]);
    }
    template <typename T> __device__ T* out_as() const { return static_cast<T*>(out_); }

    __device__ uint32_t in_elem_bytes() const { return DTypeBytes(in_dtype); }
    __device__ DType weight_dtype(uint32_t i) const
    {
        return (i < (uint32_t)MAX_JOB_WEIGHTS) ? wt_dtype[i] : DType::I32;
    }
    __device__ uint32_t wt_elem_bytes(uint32_t i) const
    {
        return DTypeBytes(weight_dtype(i));
    }
    __device__ uint32_t out_elem_bytes() const { return DTypeBytes(out_dtype); }

    // FP32 accessors, kept for every body not yet migrated — but GUARDED. Handing back a
    // float* for a non-F32 operand would let all of those bodies compile, run, and read
    // garbage with no signal at all (issue #71 T7). nullptr instead of a device assert:
    // bodies already null-check their operands, so the failure surfaces through the path
    // they have, at no cost on the hot path.
    __device__ uint32_t tp_degree() const { return tp_degree_; }
    __device__ uint32_t tp_rank() const { return tp_rank_; }
    __device__ bool adds_residual() const { return adds_residual_; }
    __device__ uint32_t input_src_device(uint32_t i) const
    {
        return (i < (uint32_t)MAX_GATHER_INPUTS) ? in_src_dev_[i] : 0xFFFFFFFFu;
    }
    __device__ const float* in(uint32_t i) const
    {
        return (in_dtype == DType::F32) ? static_cast<const float*>(in_[i]) : nullptr;
    }
    __device__ const float* weight(uint32_t i) const
    {
        return (i < (uint32_t)MAX_JOB_WEIGHTS && wt_dtype[i] == DType::F32)
                   ? static_cast<const float*>(wt_[i]) : nullptr;
    }
    __device__ float* out() const
    {
        return (out_dtype == DType::F32) ? static_cast<float*>(out_) : nullptr;
    }
    // C-EP2: record how many rows this body emitted to destination `dev`.
    __device__ void set_dest_rows(uint32_t dev, uint32_t n) const
    {
        if (dest_rows != nullptr && dev < (uint32_t)MAX_DEVICES) dest_rows[dev] = n;
    }
    __device__ BlockRef out_ref_for_device(uint32_t dev) const
    {
        // Capacity bound (not active count): the table is capacity-sized with null
        // refs beyond n_recv, and inactive destinations are rejected at claim time
        // (issue #63). Keeps this accessor usable in raw-kernel ABI probes that run
        // without an uploaded DeviceConfig.
        return (dev < (uint32_t)MAX_DEVICES) ? out_refs[dev] : BlockRef{};
    }
    __device__ void set_route(uint32_t row, DestRoute r) const
    {
        if (route_out != nullptr) route_out[row] = r;
    }
    __device__ DestRoute route(uint32_t in_idx, uint32_t row) const
    {
        return (in_idx < (uint32_t)MAX_GATHER_INPUTS && route_in[in_idx] != nullptr)
                   ? route_in[in_idx][row]
                   : DestRoute{};
    }
    __device__ uint16_t contrib_expected(uint32_t in_idx, uint32_t row) const
    {
        return (in_idx < (uint32_t)MAX_GATHER_INPUTS && contrib_in_[in_idx] != nullptr)
                   ? contrib_in_[in_idx][row].expected
                   : 0u;
    }
    __device__ void set_contrib_expected(uint32_t row, uint16_t expected) const
    {
        if (contrib_out_ != nullptr) contrib_out_[row] = ContribCount{expected, 0u};
    }
    __device__ void set_routed_carrier_shape(uint32_t payload_cols, uint32_t slot_count) const
    {
        if (output_block_ != nullptr) {
            output_block_->routed_payload_cols = payload_cols;
            output_block_->routed_slot_count = slot_count;
        }
    }
    __device__ bool routed_carrier_shape(uint32_t input, uint32_t* payload_cols,
                                         uint32_t* slot_count) const
    {
        if (input >= (uint32_t)MAX_GATHER_INPUTS || payload_cols == nullptr ||
            slot_count == nullptr || input_block_[input] == nullptr) return false;
        *payload_cols = input_block_[input]->routed_payload_cols;
        *slot_count = input_block_[input]->routed_slot_count;
        return *payload_cols != 0u && *slot_count != 0u;
    }
    // C-EP4 scatter primitive. `src_row` and `dst_row` are independent so a
    // route pack can compact each device/expert segment without losing its
    // travelling sidecars. Local and peer paths copy the same byte span.
    __device__ bool emit_row_to(BlockRef dst_ref, uint32_t src_row,
                                uint32_t dst_row, DestRoute r,
                                uint16_t expected = 0u) const
    {
        if (in_dtype != out_dtype) {
            printf("[gpu%u] emit_row_to: dtype mismatch in=%u out=%u\n",
                   d_config.self_device_id, (unsigned)in_dtype, (unsigned)out_dtype);
            return false;
        }
        const uint32_t elem_bytes = DTypeBytes(out_dtype);
        const uint32_t span = (col_end > col_beg) ? (col_end - col_beg) : 0u;
        bool emitted = false;
        if (dst_ref.pool_id == POOL_WORK &&
            dst_ref.device_id == d_config.self_device_id) {
            DataBlock* dst = ResolveBlockMeta(dst_ref);
            if (dst != nullptr && dst->matrix != nullptr && in_[0] != nullptr &&
                dst_row < dst->n_rows_meta) {
                SubstrateCopyElems(
                    reinterpret_cast<char*>(dst->matrix) +
                        ((uint64_t)dst_row * out_stride + col_beg) * elem_bytes,
                    reinterpret_cast<const char*>(in_[0]) +
                        ((uint64_t)src_row * in_stride + col_beg) * elem_bytes,
                    span, elem_bytes);
                if (dst->dest_route != nullptr) dst->dest_route[dst_row] = r;
                if (dst->token_id != nullptr && token_in_[0] != nullptr)
                    dst->token_id[dst_row] = token_in_[0][src_row];
                if (expected != 0u && dst->contrib_count != nullptr)
                    dst->contrib_count[dst_row] = ContribCount{expected, 0u};
                if (dst->valid != nullptr) dst->valid[dst_row] = 1u;
                emitted = true;
            }
        } else if (dst_ref.pool_id == POOL_WORK &&
                   dst_ref.device_id < d_config.active_device_count) {
            BlockRef row_ref = dst_ref;
            row_ref.row_id = dst_row;
            BlockRef base_ref = dst_ref;
            base_ref.row_id = 0u;
            char* dst_base = static_cast<char*>(ResolvePeerWorkRowPtr(base_ref, 0, elem_bytes));
            if (dst_base != nullptr && in_[0] != nullptr) {
                SubstrateCopyElems(
                    dst_base + ((uint64_t)dst_row * out_stride + col_beg) * elem_bytes,
                    reinterpret_cast<const char*>(in_[0]) +
                        ((uint64_t)src_row * in_stride + col_beg) * elem_bytes,
                    span, elem_bytes);
                DestRoute* pr = ResolvePeerWorkDestRoute(row_ref);
                if (pr != nullptr) *pr = r;
                TokenId* pt = ResolvePeerWorkTokenId(row_ref);
                if (pt != nullptr && token_in_[0] != nullptr)
                    *pt = token_in_[0][src_row];
                if (expected != 0u) {
                    ContribCount* pcc = ResolvePeerWorkContrib(row_ref);
                    if (pcc != nullptr) *pcc = ContribCount{expected, 0u};
                }
                uint8_t* pv = ResolvePeerWorkValid(row_ref);
                if (pv != nullptr) *pv = 1u;
                emitted = true;
            }
        } else if (dst_ref.pool_id == POOL_WORK) {
            printf("[gpu%u] emit_row_to: dst device %u outside active pool (%u)\n",
                   d_config.self_device_id, (unsigned)dst_ref.device_id,
                   d_config.active_device_count);
            return false;
        }
        if (!emitted) {
            set_route(src_row, r);
            if (valid != nullptr) valid[src_row] = 1u;
        }
        return emitted;
    }

    // expected (#34): fan-out contribution count stamped onto the destination row's
    // ContribCount ({expected, arrived=0}); 0 = leave the sidecar untouched (pre-#34 SOPs).
    __device__ void emit_row(BlockRef dst_ref, uint32_t row, DestRoute r,
                             uint16_t expected = 0u) const
    {
        emit_row_to(dst_ref, row, row, r, expected);
    }

};

using WorkerBodyFn = bool (*)(TileCtx&);

enum class KernelDimRule : uint8_t {
    Identity = 0,
    GemmLike = 1,
    // Routed MoE contribution: [payload columns | one route-weight scalar].
    RoutedContribution = 2,
};

enum class WeightLayoutRule : uint8_t {
    StagePacked = 0,
    ExpertMatrix = 1,
};

// DenseWeight safety policy. ByDimRule lets JobIssuer prove the exact matrix
// lower bound for ordinary GemmLike bodies. Fused/specialized bodies whose
// weights do not share the activation extent must opt out explicitly and own
// their per-role indexing contract.
enum class WeightExtentRule : uint8_t {
    ByDimRule = 0,
    OpDefined = 1,
};

struct KernelExtent {
    uint32_t rows;
    uint32_t cols;
    uint32_t inner_K;
};

// KernelDescriptor — the op's passive arity/dep metadata (Step 4 §2).
// JobDecoder reads it to know how many pointers to stamp and how to derive
// runtime K/N from StageDirective::params. `dim_rule` is a rule id rather than
// a raw function pointer: descriptor bytes are uploaded host->device, and host
// function addresses are not valid device call targets.
struct KernelDescriptor {
    uint8_t n_inputs;
    uint8_t n_weights;
    StageDependency produces_dep;
    KernelDimRule dim_rule;
    WeightLayoutRule weight_layout;
    WeightExtentRule weight_extent;
    StageShape shape;
    uint32_t smem_bytes;
    uint32_t max_job_rows;
    uint32_t max_job_cols;
    uint32_t max_job_elems;
    // For weights stamped from a routed expert (WeightSource::RoutedExpert,
    // uniformly-strided packed matrices [gate | up | down | ...]), weight `wi`
    // binds packed matrix `expert_matrix_base + wi`. 0 for every other op (and
    // 0 is also the correct value for a routed-expert op that starts at the
    // first packed matrix, e.g. GateUpSwiGLU). Nothing in the ABI is "last":
    // existing positional aggregate initializers rely on the trailing fields
    // they OMIT being zero-initialized, so new fields must be APPENDED after
    // the current last field — never inserted into the middle, or every
    // positional initializer silently shifts.
    uint8_t expert_matrix_base;
    // RowReduce may be split only on an integer number of these units. Zero
    // preserves the legacy full-width reduction contract. uint16_t (the legal
    // unit is a column width <= TOKEN_COL_CAP == 17408 < 65536) so it packs
    // into the pad bytes after expert_matrix_base and leaves
    // sizeof(KernelDescriptor) at the pre-PR180 28 (see the static_assert).
    uint16_t reduction_width;
};

// ABI freeze (issue #172 review H1): pre-PR180 this struct was 28 bytes.
// reduction_width lives in the former tail padding, so a drop-in WorkerOP
// compiled against the pre-PR180 header still reports payload_bytes ==
// sizeof(KernelDescriptor) and registers (its reduction_width reads back 0
// from what used to be padding — the legacy full-width contract).
static_assert(sizeof(KernelDescriptor) == 28u,
              "KernelDescriptor ABI: do not grow this struct without a migration plan");

__host__ __device__ constexpr bool WorkerDescriptorFitsModel(
    const KernelDescriptor& desc)
{
    return desc.n_inputs <= MAX_JOB_INPUTS &&
           desc.n_weights <= MAX_JOB_WEIGHTS &&
           (uint8_t)desc.shape <= (uint8_t)StageShape::Sequence &&
           desc.smem_bytes <= capacity::kWorkerSmemBytes &&
           desc.reduction_width <= (uint32_t)TOKEN_COL_CAP &&
           (desc.reduction_width == 0u ||
            desc.shape == StageShape::RowReduce);
}

__host__ __device__ inline bool TileChoiceFitsWorker(
    const KernelDescriptor& desc, TileChoice choice,
    uint32_t rows, uint32_t cols)
{
    if (rows == 0u) return true;
    if (choice.tile_rows == 0u || choice.tile_cols == 0u ||
        rows == 0u || cols == 0u) return false;
    if (desc.max_job_rows != 0u && choice.tile_rows > desc.max_job_rows)
        return false;
    if (desc.max_job_cols != 0u && choice.tile_cols > desc.max_job_cols)
        return false;
    if (desc.shape == StageShape::RowReduce &&
        !ReductionWidthFits(desc.reduction_width, cols, choice.tile_cols)) {
        return false;
    }
    const uint64_t elems =
        (uint64_t)choice.tile_rows * (uint64_t)choice.tile_cols;
    if (desc.max_job_elems != 0u && elems > desc.max_job_elems)
        return false;
    return true;
}

__host__ __device__ inline bool UsesStandardGemmWeightExtent(
    const KernelDescriptor& desc)
{
    return desc.dim_rule == KernelDimRule::GemmLike &&
           desc.weight_extent == WeightExtentRule::ByDimRule;
}

__host__ __device__ inline KernelExtent ApplyDimRule(
    const KernelDescriptor& desc, const KernelParams& p, uint32_t M, uint32_t K_in)
{
    KernelExtent e{};
    // A high-bit first word is op metadata, not a row override. GDN uses this
    // to coexist with DenseWeight roles inside the fixed KernelParams ABI.
    const uint32_t param_rows =
        (p.gemm.tile_m != 0u &&
         (p.gemm.tile_m & KERNEL_PARAM_METADATA_FLAG) == 0u)
            ? p.gemm.tile_m : M;
    const uint32_t param_k = (p.gemm.tile_k != 0u) ? p.gemm.tile_k : K_in;
    const uint32_t param_n = (p.gemm.tile_n != 0u) ? p.gemm.tile_n : K_in;

    switch (desc.dim_rule) {
        case KernelDimRule::Identity:
            e.rows = param_rows;
            e.cols = param_k;
            e.inner_K = param_k;
            break;
        case KernelDimRule::GemmLike:
            e.rows = param_rows;
            e.cols = param_n;
            e.inner_K = param_k;
            break;
        case KernelDimRule::RoutedContribution:
            e.rows = param_rows;
            e.cols = (param_k > 0u) ? param_k - 1u : 0u;
            e.inner_K = param_k;
            break;
        default:
            e.rows = param_rows;
            e.cols = param_k;
            e.inner_K = param_k;
            break;
    }
    return e;
}

// Active extents are runtime values, but they must fit the compile-time storage
// envelope and describe an operation that can read the preceding stage safely.
// The current WorkerOP ABI is row preserving; a future row-expanding operation
// needs an explicit dimension rule instead of silently reading beyond its input.
__host__ __device__ inline bool StageExtentFits(
    const KernelDescriptor& desc, const KernelExtent& e,
    uint32_t input_rows, uint32_t input_cols,
    uint32_t output_row_cap, uint32_t output_col_cap)
{
    if (e.rows == 0u || e.cols == 0u || e.inner_K == 0u) return false;
    if (e.rows != input_rows || e.inner_K > input_cols) return false;
    if (e.rows > output_row_cap || e.cols > output_col_cap) return false;
    if (e.cols > 0xFFFFu) return false;  // Job::active_cols ABI
    if (desc.weight_layout == WeightLayoutRule::ExpertMatrix &&
        (e.inner_K > (uint32_t)EXPERT_DIM_0 ||
         e.cols > (uint32_t)EXPERT_DIM_1)) {
        return false;
    }
    return true;
}

}  // namespace tapid

// Core-owned wrapper half, pre-body: materialize the body's view from the
// pre-stamped Job. Runs in the worker, same threads, immediately before the
// body call — the wrapper is resolution + publication, not a separate
// payload-movement phase. Runtime layout is copied verbatim from Job; descriptor
// rules were already applied once by JobIssuer while stamping the job.
__device__ inline tapid::TileCtx BuildTileCtx(
    const Job& j, const ThreadLayout& t, const tapid::KernelDescriptor* desc = nullptr)
{
    (void)desc;
    tapid::TileCtx ctx;
    ctx.row_beg    = j.output_row_beg;
    ctx.row_end    = j.output_row_end;
    ctx.col_beg    = j.output_col_beg;
    ctx.col_end    = j.output_col_end;

    KernelParams params{};
    if (j.sb != nullptr && j.stage_idx < j.sb->n_stages) {
        params = j.sb->stage_directive[j.stage_idx].params;
    }
    ctx.K = j.inner_dim;
    ctx.N = j.active_cols;
    ctx.out_stride = j.output_stride;
    ctx.in_stride  = j.input_stride;
    ctx.weight_stride = j.weight_stride;
    for (uint32_t i = 0; i < MAX_GATHER_INPUTS; i++) {
        DataBlock* in_blk = (j.sb != nullptr && i < j.sb->n_input_blocks)
                                ? j.sb->input_blocks[i] : nullptr;
        ctx.input_block_[i] = in_blk;
        ctx.in_[i] = (i < (uint32_t)MAX_JOB_INPUTS) ? j.in[i] : nullptr;
        // TP4's extra operands stay in the scoreboard so Job remains within its
        // frozen two-pointer ABI. The first two slots already mirror this table.
        if (j.n_in > (uint8_t)MAX_JOB_INPUTS && in_blk != nullptr)
            ctx.in_[i] = in_blk->matrix;
    }
    for (uint32_t i = 0; i < MAX_JOB_WEIGHTS; i++) ctx.wt_[i] = j.wt[i];
    // Issue #71 step 4: the tags now come from the Job, which JobDecoder stamped from the
    // stage (activations) and the weight pool (weights). A zero-initialised Job -- what the
    // raw-ABI probes build -- still reads F32 on all three, so those keep working unchanged.
    ctx.in_dtype  = j.in_dtype;
    for (uint32_t i = 0; i < MAX_JOB_WEIGHTS; i++) ctx.wt_dtype[i] = j.wt_dtype[i];
    ctx.out_dtype = j.out_dtype;
    for (uint32_t i = 0; i < MAX_DEVICES; i++) {
        // Step 4.5 (#30/#31): destination refs come from the issue-time recv_refs table
        // (JobIssuer resolved local slots AND remote ring slots there) — the worker never
        // dereferences a remote descriptor. Local Tier-1 entries carry device_id == self.
        ctx.out_refs[i] = (j.sb != nullptr && i < j.sb->n_recv)
                              ? j.sb->recv_refs[i] : BlockRef{};
    }
    for (uint32_t i = 0; i < MAX_GATHER_INPUTS; i++) {
        DataBlock* in_blk = (j.sb != nullptr && i < j.sb->n_input_blocks)
                                ? j.sb->input_blocks[i] : nullptr;
        ctx.route_in[i] = (in_blk != nullptr) ? in_blk->dest_route : nullptr;
        ctx.contrib_in_[i] = (in_blk != nullptr) ? in_blk->contrib_count : nullptr;
        ctx.token_in_[i] = (in_blk != nullptr) ? in_blk->token_id : nullptr;   // #38
        ctx.in_src_dev_[i] = (in_blk == nullptr)
                                 ? 0xFFFFFFFFu
                                 : (in_blk->recv_src_device == 0xFFFFFFFFu
                                        ? d_config.self_device_id
                                        : in_blk->recv_src_device);
    }
    ctx.out_        = j.output;
    ctx.output_block_ = (j.sb != nullptr) ? j.sb->output : nullptr;
    ctx.route_out   = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->dest_route : nullptr;
    ctx.contrib_out_ = (j.sb != nullptr && j.sb->output != nullptr)
                           ? j.sb->output->contrib_count : nullptr;
    ctx.token_out_  = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->token_id : nullptr;
    ctx.valid       = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->valid : nullptr;
    ctx.dest_rows   = (j.sb != nullptr) ? j.sb->dest_rows : nullptr;
    ctx.ep_route_counts = (j.sb != nullptr) ? &j.sb->ep_route_counts[0][0] : nullptr;
    ctx.ep_owner_masks = (j.sb != nullptr) ? j.sb->ep_owner_masks : nullptr;
    ctx.n_in        = j.n_in;
    ctx.n_wt        = j.n_wt;
    ctx.transpose_b = j.transpose_b;
    ctx.stage_idx   = j.stage_idx;
    ctx.device_id   = d_config.self_device_id;
    {
        const tapid::ps::ParallelPlan plan = tapid::ps::LoadPlan(&tapid::ps::g_plan_installed);
        const bool tp = tapid::ps::IsTp(plan);
        const uint32_t self = d_config.self_device_id;
        ctx.tp_degree_ = tp ? (uint32_t)plan.tp_degree : 1u;
        ctx.tp_rank_ = tp ? tapid::ps::PopcountDevices(
                                (uint8_t)(plan.tp_group & ((1u << self) - 1u))) : 0u;
        ctx.adds_residual_ = !tp || self == (uint32_t)plan.residual_owner;
    }
    ctx.params      = params;   // issue #33: body-visible stage parameter words
    ctx.tl          = t;
    return ctx;
}

// Dynamic group graphs derive a rectangle at acquisition time. This wrapper
// keeps the WorkerOP ABI unchanged while making the rectangle authoritative:
// no body sees a core tile width or a legacy strategy identifier.
__device__ inline tapid::TileCtx BuildTileCtxForRect(
    const tapid::StageJobRect& rect, const Job& prototype,
    const ThreadLayout& t, const tapid::KernelDescriptor* desc = nullptr)
{
    Job stamped = prototype;
    stamped.output_row_beg = rect.row_beg;
    stamped.output_row_end = rect.row_end;
    stamped.output_col_beg = rect.col_beg;
    stamped.output_col_end = rect.col_end;
    return BuildTileCtx(stamped, t, desc);
}

// REGISTER_WORKER_OP(tag, op_id, body, desc)
//   tag    — unique C identifier for this registration
//   op_id  — the FuncType id this body serves (stage op id, D1 keyspace)
//   body   — __device__ bool(*)(tapid::TileCtx&)
//   desc   — a static tapid::KernelDescriptor
//
// Creates the device-visible body fn-pointer symbol plus a host registrar
// (Step 6 §2.1 shared mechanism). tapid::InitRegistries() resolves the
// symbol with cudaMemcpyFromSymbol and fills the device descriptor table +
// the body fn table. WorkerDispatch runs every op id (builtins included)
// through that table, so adding an op never edits a core file.
#define REGISTER_WORKER_OP(tag, op_id, body, desc)                                \
    __device__ ::tapid::WorkerBodyFn _tapid_wfn_##tag = (body);                   \
    static bool _tapid_wfetch_##tag(void* out, size_t bytes) {                    \
        return cudaMemcpyFromSymbol(out, _tapid_wfn_##tag, bytes) ==              \
               cudaSuccess;                                                       \
    }                                                                             \
    static ::tapid::Registrar _tapid_wop_reg_##tag{                              \
        ::tapid::Plane::WorkerOp, (uint16_t)(op_id), &(desc),                     \
        sizeof(::tapid::KernelDescriptor), &_tapid_wfetch_##tag, #tag}

#endif  // TAPID_WORKER_OP_CUH
