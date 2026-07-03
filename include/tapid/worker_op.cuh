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
// Step-4-full items intentionally NOT in this skeleton: dim_rule-driven
// InitScoreboard extents, the emission helper family for row-scatter
// fanouts (emit_row / out_ref_for_device / set_route), migration of the
// existing FuncType kernels onto TileCtx, and worker-side weight-resolve
// removal.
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
    uint32_t out_stride;   // physical cols-per-row of the output
    uint32_t in_stride;    // physical cols-per-row of the inputs
    const float* in_[MAX_JOB_INPUTS];
    const float* wt_[MAX_JOB_WEIGHTS];
    float*   out_;
    uint8_t  n_in;
    uint8_t  n_wt;
    uint8_t  transpose_b;
    uint8_t  stage_idx;
    ThreadLayout tl;       // block-parallel iteration coordinates for the body

    __device__ const float* in(uint32_t i) const { return in_[i]; }
    __device__ const float* weight(uint32_t i) const { return wt_[i]; }
    __device__ float* out() const { return out_; }
};

using WorkerBodyFn = bool (*)(TileCtx&);

// KernelDescriptor — the op's passive arity/dep metadata (Step 4 §2).
// JobDecoder reads it to know how many pointers to stamp; PersistentCore
// reads n_weights to decide whether the legacy expert-map resolve applies.
// dim_rule (runtime K/N derivation) is Step-4-full; absent here.
struct KernelDescriptor {
    uint8_t n_inputs;
    uint8_t n_weights;
    StageDependency produces_dep;
    uint8_t _pad;
};

}  // namespace tapid

// Core-owned wrapper half, pre-body: materialize the body's view from the
// pre-stamped Job. Runs in the worker, same threads, immediately before the
// body call — the wrapper is resolution + publication, not a separate
// payload-movement phase. Slice note: strides are the fixed legacy
// EXPERT_DIM_1 until DataBlock stride plumbing lands with Step-4 full.
__device__ inline tapid::TileCtx BuildTileCtx(const Job& j, const ThreadLayout& t)
{
    tapid::TileCtx ctx;
    ctx.row_beg    = j.output_row_beg;
    ctx.row_end    = j.output_row_end;
    ctx.col_beg    = j.output_col_beg;
    ctx.col_end    = j.output_col_end;
    ctx.out_stride = (uint32_t)EXPERT_DIM_1;
    ctx.in_stride  = (uint32_t)EXPERT_DIM_1;
    for (uint32_t i = 0; i < MAX_JOB_INPUTS; i++)  ctx.in_[i] = j.in[i];
    for (uint32_t i = 0; i < MAX_JOB_WEIGHTS; i++) ctx.wt_[i] = j.wt[i];
    if (ctx.in_[0] == nullptr) ctx.in_[0] = j.input;   // legacy single-input alias
    ctx.out_        = j.output;
    ctx.n_in        = (j.n_in > 0u) ? j.n_in : 1u;
    ctx.n_wt        = j.n_wt;
    ctx.transpose_b = j.transpose_b;
    ctx.stage_idx   = j.stage_idx;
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
