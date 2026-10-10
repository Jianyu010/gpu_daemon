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
#include "core/kv_cache/kv_cache_mgr.cuh"  // 1.1 state binding: resolved here, handed to the body as a value
#include "tapid/kv_state.cuh"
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
    uint8_t  n_in;
    uint8_t  n_wt;
    uint8_t  transpose_b;
    uint8_t  stage_idx;
    // Step 4.5: the executing device's logical id (public — a DeviceTag-style body may
    // stamp a device-distinct path tag so misroutes are never silently correct).
    uint32_t device_id;
    // Issue #190 review 1.1: the stage's persistent-state binding, resolved
    // HERE (weight-channel analog) from the source block's sequence and
    // program layer — the body never looks a region up or reads d_config.
    // Invalid (base == nullptr) when unconfigured / no sidecar: golden and
    // probe runs keep their pre-decode behavior. Zero-init keeps raw-ABI
    // probe behavior unchanged.
    KvStateView state_;
    // Issue #190 §3.3: cache of the source block's token_row_n — the number of
    // REAL rows the producing stage submitted. The conv-window store
    // uses it to elect the single CTA that refreshes the persistent window
    // (the CTA owning the last real row), and the M==1 attention path uses
    // rows==1 && src_row_n==1 to recognise a decode row. Zero-init keeps
    // raw-ABI probe behavior unchanged.
    uint32_t src_row_n;
    // Issue #33: the stage's raw KernelParams, so registered bodies can read
    // op-specific parameter words (e.g. SlowIdentity's DelayConfig via params.comm)
    // without any scheduler-only side channel.
    KernelParams params;
    // Issue #190 review 1.6: per-row state bindings for multi-sequence
    // blocks (batched decode). A block's rows may belong to different
    // sequences; BuildTileCtx binds one KvStateView per DISTINCT sidecar
    // seq_id among the tile's rows. state_ keeps the FIRST bound row's
    // view, so single-sequence shapes (one prefill block; one decode row)
    // behave exactly as review 1.1 specified. The trailing sentinel slot
    // answers a lookup miss with an INVALID view instead of some other
    // sequence's region — a block cannot carry more distinct sequences
    // than there are decode slots (the feeders never interleave), so a
    // miss is a structural bug, not a case to paper over.
    //
    // Storage: the tables are BLOCK-UNIFORM — every thread of the tile
    // derives the same bindings from the same job — so they live in one
    // CTA-shared copy owned by BuildTileCtx instead of in every thread's
    // TileCtx frame. An in-struct copy grew the per-thread local frame by
    // ~570B (row_seq_[8] + row_state_[9]) and taxed every kernel that
    // builds a TileCtx, prefill included. The pointers are valid only for
    // a BuildTileCtx-built context; a zero-initialised TileCtx (raw-ABI
    // probes) has null pointers and n_row_seqs_ == 0, which
    // state_for_row answers from state_ without touching them.
    static constexpr uint32_t MAX_ROW_SEQS = MAX_DECODE_SLOTS;
    uint32_t    n_row_seqs_;    // 0 = no sidecar (golden/probe runs)
    const uint64_t*    row_seq_;     // CTA-shared, owned by BuildTileCtx
    const KvStateView* row_state_;   // CTA-shared; entry [n_row_seqs_] is
                                     // the invalid miss sentinel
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
    __device__ const KvStateView& state() const { return state_; }
    // Review 1.6: the state binding of ONE row. Single-sequence blocks
    // (n_row_seqs_ == 1) resolve every row to the same view as state();
    // a miss (row's sequence not bound — table overflow, structurally
    // impossible) returns the invalid sentinel rather than a wrong
    // region, so the body's existing !valid() guard fails safe.
    __device__ const KvStateView& state_for_row(uint32_t row) const
    {
        if (n_row_seqs_ == 0u || token_in_[0] == nullptr ||
            row_seq_ == nullptr) return state_;
        const uint64_t seq = token_in_[0][row].seq_id;
        for (uint32_t i = 0u; i < n_row_seqs_; i++)
            if (row_seq_[i] == seq) return row_state_[i];
        return row_state_[n_row_seqs_];
    }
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
    // expected (#34): fan-out contribution count stamped onto the destination row's
    // ContribCount ({expected, arrived=0}); 0 = leave the sidecar untouched (pre-#34 SOPs).
    __device__ void emit_row(BlockRef dst_ref, uint32_t row, DestRoute r,
                             uint16_t expected = 0u) const
    {
        // emit_row is TRANSPORT, not conversion (issue #71 T5). A converting hop would need
        // two element sizes for one row and would have to agree bit-for-bit between the local
        // and the peer branch; the place that owns dtype conversion is the body's epilogue,
        // where the accumulator already lives. Refuse instead of guessing: the row stays
        // invalid, so the consumer stalls visibly rather than reading half-converted payload.
        if (in_dtype != out_dtype) {
            printf("[gpu%u] emit_row: dtype mismatch in=%u out=%u (transport cannot convert)\n",
                   d_config.self_device_id, (unsigned)in_dtype, (unsigned)out_dtype);
            return;
        }
        const uint32_t elem_bytes = DTypeBytes(out_dtype);
        const uint32_t span = (col_end > col_beg) ? (col_end - col_beg) : 0u;
        bool emitted = false;
        if (dst_ref.pool_id == POOL_WORK &&
            dst_ref.device_id == d_config.self_device_id) {
            // WriteLocal branch (Tier 1): destination descriptor is local.
            DataBlock* dst = ResolveBlockMeta(dst_ref);
            if (dst != nullptr && dst->matrix != nullptr && in_[0] != nullptr) {
                // Both branches move payload through the SAME helper (#71 step 2). They must
                // agree byte-for-byte: a row that takes the local path on one device and the
                // peer path on another has to land identically, or a combine reads two
                // encodings of the same token.
                SubstrateCopyElems(
                    reinterpret_cast<char*>(dst->matrix) +
                        ((uint64_t)row * out_stride + col_beg) * elem_bytes,
                    reinterpret_cast<const char*>(in_[0]) +
                        ((uint64_t)row * in_stride + col_beg) * elem_bytes,
                    span, elem_bytes);
                if (dst->dest_route != nullptr && row < dst->n_rows_meta) dst->dest_route[row] = r;
                if (dst->token_id != nullptr && token_in_[0] != nullptr && row < dst->n_rows_meta)
                    dst->token_id[row] = token_in_[0][row];   // #38: identity travels the hop
                if (expected != 0u && dst->contrib_count != nullptr && row < dst->n_rows_meta)
                    dst->contrib_count[row] = ContribCount{expected, 0u};   // #34
                if (dst->valid != nullptr && row < dst->n_rows_meta) dst->valid[row] = 1u;
                emitted = true;
            }
        } else if (dst_ref.pool_id == POOL_WORK &&
                   dst_ref.device_id < d_config.active_device_count) {   // #63: active prefix only
            // WriteRemote inline-P2P branch (issue #30, DESIGN_step4p5 §2.7): a peer
            // address is just an address — pure arena arithmetic, no remote descriptor
            // read. Publication ordering is owned by the sender SBW (system fence +
            // remote B_READY flip after finished == expected); rows here are plain stores.
            BlockRef row_ref = dst_ref;
            row_ref.row_id = row;
            // Slab base (row 0) + the SAME packed out_stride the local branch uses via
            // dst->matrix — payload rows are stored packed at the stage's logical width,
            // not at token_col_cap, on every hop (local/remote must agree).
            BlockRef base_ref = dst_ref;
            base_ref.row_id = 0u;
            // Untyped slab base: the resolver scales the slab stride by the ALLOCATION size and
            // leaves the payload element size to us (#71). Same elem_bytes the local branch uses.
            char* dst_base = static_cast<char*>(ResolvePeerWorkRowPtr(base_ref, 0, elem_bytes));
            if (dst_base != nullptr && in_[0] != nullptr) {
                SubstrateCopyElems(
                    dst_base + ((uint64_t)row * out_stride + col_beg) * elem_bytes,
                    reinterpret_cast<const char*>(in_[0]) +
                        ((uint64_t)row * in_stride + col_beg) * elem_bytes,
                    span, elem_bytes);
                DestRoute* pr = ResolvePeerWorkDestRoute(row_ref);
                if (pr != nullptr) *pr = r;
                TokenId* pt = ResolvePeerWorkTokenId(row_ref);
                if (pt != nullptr && token_in_[0] != nullptr) *pt = token_in_[0][row];
                if (expected != 0u) {
                    ContribCount* pcc = ResolvePeerWorkContrib(row_ref);
                    if (pcc != nullptr) *pcc = ContribCount{expected, 0u};   // #34
                }
                uint8_t* pv = ResolvePeerWorkValid(row_ref);
                if (pv != nullptr) *pv = 1u;
                emitted = true;
            }
        } else if (dst_ref.pool_id == POOL_WORK) {
            // Issue #63: a WORK-pool destination outside the active device pool is
            // a routing error — fail explicitly instead of degrading to the
            // sidecar-mark fallback (which exists for legacy null/terminal refs).
            printf("[gpu%u] emit_row: dst device %u outside active pool (%u)\n",
                   d_config.self_device_id, (unsigned)dst_ref.device_id,
                   d_config.active_device_count);
            return;
        }
        if (!emitted) {
            set_route(row, r);
            if (valid != nullptr) valid[row] = 1u;
        }
    }
};

using WorkerBodyFn = bool (*)(TileCtx&);

enum class KernelDimRule : uint8_t {
    Identity = 0,
    GemmLike = 1,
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
    // Backing store for TileCtx's per-row binding tables (review 1.6).
    // The tables are block-uniform — every thread of the tile derives the
    // same rows→sequences mapping from the same job — so ONE CTA-shared
    // copy serves them all. Every thread still runs the scan below and
    // stores the same values (benign duplicate stores; each thread reads
    // back at least its own writes, and no barrier is needed before the
    // body's state_for_row lookups). Storing the tables inside TileCtx
    // instead grew every thread's local frame by ~570B on every job of
    // every kernel, prefill included.
    __shared__ uint64_t           s_row_seq[tapid::TileCtx::MAX_ROW_SEQS];
    __shared__ tapid::KvStateView s_row_state[tapid::TileCtx::MAX_ROW_SEQS + 1u];
    ctx.row_seq_   = s_row_seq;
    ctx.row_state_ = s_row_state;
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
        ctx.token_in_[i] = (in_blk != nullptr) ? in_blk->token_id : nullptr;   // #38
        ctx.in_src_dev_[i] = (in_blk == nullptr)
                                 ? 0xFFFFFFFFu
                                 : (in_blk->recv_src_device == 0xFFFFFFFFu
                                        ? d_config.self_device_id
                                        : in_blk->recv_src_device);
    }
    ctx.out_        = j.output;
    ctx.route_out   = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->dest_route : nullptr;
    ctx.token_out_  = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->token_id : nullptr;
    ctx.valid       = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->valid : nullptr;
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
    ctx.src_row_n   = (j.sb != nullptr && j.sb->n_input_blocks > 0u &&
                       j.sb->input_blocks[0] != nullptr)
                          ? j.sb->input_blocks[0]->token_row_n
                          : 0u;         // issue #190 §3.3: real source rows
    {
        // Issue #190 review 1.1, generalized per-row in review 1.6: resolve
        // the state binding(s) for this tile — the weight channel's analog.
        // A block's rows may belong to different sequences (the batched
        // decode block); bind one view per DISTINCT sidecar seq_id among the
        // tile's rows. A single-sequence tile binds exactly one entry and
        // state_ keeps its review-1.1 meaning. The layer key is the block's
        // program layer, stamped by StampOutputPc for every stage>0
        // consumer. Note: BuildTileCtx lives outside namespace tapid (the
        // SDK wrapper half is global-namespace by design), so core kv types
        // are named through tapid:: qualification. Review 1.4: bindings
        // resolve by the row's 64-bit sequence identity (seq → (slot, gen)
        // map) — never by casting the id into a slot index.
        ctx.state_ = tapid::KvStateView{};
        ctx.n_row_seqs_ = 0u;
        // Write side of the CTA-shared tables (TileCtx exposes them
        // read-only; the body has no business mutating a binding).
        // Note: BuildTileCtx lives in the global namespace, so core kv
        // types need the tapid:: qualification here.
        uint64_t*            seq_tbl   = s_row_seq;
        tapid::KvStateView*  state_tbl = s_row_state;
        const DataBlock* blk = (j.sb != nullptr && j.sb->n_input_blocks > 0u)
                                   ? j.sb->input_blocks[0] : nullptr;
        if (blk != nullptr && blk->token_id != nullptr) {
            const uint32_t side_rows = blk->token_row_n;
            const uint32_t r_end = (ctx.row_end < side_rows)
                                       ? ctx.row_end : side_rows;
            const tapid::KvCacheState* kst = d_config.kv_cache;
            for (uint32_t r = ctx.row_beg; r < r_end; r++) {
                const uint64_t seq = blk->token_id[r].seq_id;
                bool bound = false;
                for (uint32_t i = 0u; i < ctx.n_row_seqs_; i++)
                    bound = bound || (ctx.row_seq_[i] == seq);
                if (bound) continue;
                if (ctx.n_row_seqs_ >= tapid::TileCtx::MAX_ROW_SEQS) {
                    // Structurally impossible (a block carries at most one
                    // row per decode slot); stay loud rather than silently
                    // binding a subset.
                    printf("[gpu%u] BuildTileCtx: tile rows span more than %u "
                           "sequences; state bindings incomplete\n",
                           d_config.self_device_id,
                           (unsigned)tapid::TileCtx::MAX_ROW_SEQS);
                    break;
                }
                const tapid::KvRegionDesc* reg =
                    tapid::KvLookupSeq(seq, blk->layer_idx);
                if (reg == nullptr) continue;   // not a stateful layer here
                tapid::KvStateView v;
                v.base         = reg->base;
                v.kind         = reg->kind;
                v.cap          = reg->cap;
                v.stride_elems = reg->stride_elems;
                v.dtype        = reg->dtype;
                const int slot = tapid::KvResolveSlot(seq);
                if (slot >= 0) {
                    v.slot = (uint32_t)slot;
                    v.gen  = kst->slot_id[slot].gen;
                }
                if (reg->kind == (uint32_t)tapid::KvRegionKind::PagedAppend &&
                    kst != nullptr && reg->base != nullptr && slot >= 0) {
                    v.pages          = kst->slot_pages[slot];
                    v.page_size      = kst->page_size;
                    v.page_row       = reg->page_row;
                    v.n_paged_layers = kst->n_paged_layers;
                }
                seq_tbl[ctx.n_row_seqs_]   = seq;
                state_tbl[ctx.n_row_seqs_] = v;
                ctx.n_row_seqs_++;
            }
            if (ctx.n_row_seqs_ > 0u) ctx.state_ = ctx.row_state_[0];
        }
        // The miss sentinel MUST be an invalid view: the shared table is
        // not zero-initialised between jobs, so an unbound slot would
        // otherwise answer lookups with the previous job's bindings that
        // may masquerade as a valid region (state_for_row's miss path
        // reads exactly this entry).
        state_tbl[ctx.n_row_seqs_] = tapid::KvStateView{};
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
