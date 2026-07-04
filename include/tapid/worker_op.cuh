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

#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"
#include "auxiliary.cuh"      // ThreadLayout (block-parallel loop coordinates)
#include "tapid/registry.cuh"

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
    const float* in_[MAX_JOB_INPUTS];
    const float* wt_[MAX_JOB_WEIGHTS];
    float*   out_;
    BlockRef out_refs[N_DEVICES];
    DestRoute* route_out;
    const DestRoute* route_in[MAX_JOB_INPUTS];
    uint8_t* valid;
    uint8_t  n_in;
    uint8_t  n_wt;
    uint8_t  transpose_b;
    uint8_t  stage_idx;
    // Issue #33: the stage's raw KernelParams, so registered bodies can read
    // op-specific parameter words (e.g. SlowIdentity's DelayConfig via params.comm)
    // without any scheduler-only side channel.
    KernelParams params;
    ThreadLayout tl;       // block-parallel iteration coordinates for the body

    __device__ const float* in(uint32_t i) const { return in_[i]; }
    __device__ const float* weight(uint32_t i) const { return wt_[i]; }
    __device__ float* out() const { return out_; }
    __device__ BlockRef out_ref_for_device(uint32_t dev) const
    {
        return (dev < (uint32_t)N_DEVICES) ? out_refs[dev] : BlockRef{};
    }
    __device__ void set_route(uint32_t row, DestRoute r) const
    {
        if (route_out != nullptr) route_out[row] = r;
    }
    __device__ DestRoute route(uint32_t in_idx, uint32_t row) const
    {
        return (in_idx < (uint32_t)MAX_JOB_INPUTS && route_in[in_idx] != nullptr)
                   ? route_in[in_idx][row]
                   : DestRoute{};
    }
    __device__ void emit_row(BlockRef /*dst_ref*/, uint32_t row, DestRoute r) const
    {
        set_route(row, r);
        if (valid != nullptr) valid[row] = 1u;
    }
};

using WorkerBodyFn = bool (*)(TileCtx&);

enum class KernelDimRule : uint8_t {
    LegacySquare = 0,
    Identity = 1,
    GemmLike = 2,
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
};

__host__ __device__ inline KernelExtent ApplyDimRule(
    const KernelDescriptor& desc, const KernelParams& p, uint32_t M, uint32_t K_in)
{
    KernelExtent e{};
    const uint32_t param_rows = (p.gemm.tile_m != 0u) ? p.gemm.tile_m : M;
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
        case KernelDimRule::LegacySquare:
        default:
            e.rows = (M != 0u) ? M : (uint32_t)N_ROWS_BUFFER;
            e.cols = (uint32_t)EXPERT_DIM_1;
            e.inner_K = (K_in != 0u) ? K_in : (uint32_t)EXPERT_DIM_0;
            break;
    }
    return e;
}

}  // namespace tapid

// Core-owned wrapper half, pre-body: materialize the body's view from the
// pre-stamped Job. Runs in the worker, same threads, immediately before the
// body call — the wrapper is resolution + publication, not a separate
// payload-movement phase. Descriptor rules derive runtime K/N and physical
// strides; bodies see only TileCtx.
__device__ inline tapid::TileCtx BuildTileCtx(
    const Job& j, const ThreadLayout& t, const tapid::KernelDescriptor* desc = nullptr)
{
    tapid::TileCtx ctx;
    ctx.row_beg    = j.output_row_beg;
    ctx.row_end    = j.output_row_end;
    ctx.col_beg    = j.output_col_beg;
    ctx.col_end    = j.output_col_end;

    KernelParams params{};
    if (j.sb != nullptr && j.stage_idx < j.sb->n_stages) {
        params = j.sb->stage_snapshot[j.stage_idx].params;
    }
    const tapid::KernelDescriptor fallback_desc{
        1u, j.n_wt, StageDependency::TileLocal, tapid::KernelDimRule::LegacySquare};
    const tapid::KernelDescriptor& d = (desc != nullptr) ? *desc : fallback_desc;
    const uint32_t rows = (j.sb != nullptr && j.sb->output != nullptr)
                              ? j.sb->output->token_row_n
                              : j.output_row_end;
    const uint32_t k_in = (params.gemm.tile_k != 0u) ? params.gemm.tile_k : (uint32_t)EXPERT_DIM_0;
    const tapid::KernelExtent ext = tapid::ApplyDimRule(d, params, rows, k_in);

    ctx.K = ext.inner_K;
    ctx.N = ext.cols;
    ctx.out_stride = ext.cols;
    ctx.in_stride  = ext.inner_K;
    ctx.weight_stride = ext.cols;
    for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++)  ctx.in_[i] = j.in[i];
    for (uint32_t i = 0; i < MAX_JOB_WEIGHTS; i++) ctx.wt_[i] = j.wt[i];
    for (uint32_t i = 0; i < N_DEVICES; i++) ctx.out_refs[i] = BlockRef{};
    for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++) ctx.route_in[i] = nullptr;
    if (ctx.in_[0] == nullptr) ctx.in_[0] = j.input;   // legacy single-input alias
    ctx.out_        = j.output;
    ctx.route_out   = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->dest_route : nullptr;
    ctx.valid       = (j.sb != nullptr && j.sb->output != nullptr) ? j.sb->output->valid : nullptr;
    ctx.n_in        = (j.n_in > 0u) ? j.n_in : 1u;
    ctx.n_wt        = (j.n_wt > 0u) ? j.n_wt : d.n_weights;
    ctx.transpose_b = j.transpose_b;
    ctx.stage_idx   = j.stage_idx;
    ctx.params      = params;   // issue #33: body-visible stage parameter words
    ctx.tl          = t;
    return ctx;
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
// the Tier-2 fallback fn table. Ops already in the Tier-1 WorkerDispatch
// switch keep the switch (D4.1); new op ids run through the fallback table
// without editing any core file.
#define REGISTER_WORKER_OP(tag, op_id, body, desc)                                \
    __device__ ::tapid::WorkerBodyFn _tapid_wfn_##tag = (body);                   \
    static bool _tapid_wfetch_##tag(void** out) {                                 \
        return cudaMemcpyFromSymbol(out, _tapid_wfn_##tag, sizeof(void*)) ==      \
               cudaSuccess;                                                       \
    }                                                                             \
    static ::tapid::Registrar _tapid_wop_reg_##tag{                              \
        ::tapid::Plane::WorkerOp, (uint16_t)(op_id), &(desc),                     \
        sizeof(::tapid::KernelDescriptor), &_tapid_wfetch_##tag, #tag}

#endif  // TAPID_WORKER_OP_CUH
