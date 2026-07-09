// step6p5_workerops.cu — Phase 5a · Step 6.5 SDK-only WorkerOP TU
// (DESIGN_step6p5 §2.1 / IMPLEMENT_step6p5 §2 D2).
//
// A developer TU includes ONLY tapid/worker_op.cuh (plus the sibling public
// helper step6p5_vocabulary.cuh). It registers the compute bodies the Step-6.5
// pipeline runs. Each body is a pure TileCtx transform: it consumes pre-stamped
// operands and never decodes an address, resolves a weight, picks a transport,
// or flips a block status (the core-owned wrapper does that). All transforms are
// weight-free with distinct per-OP constants so the CPU oracle is exact and a
// skipped / duplicated / reordered / misrouted stage produces a wrong output.
//
// Bring-up scoping (see README / PROGRESS): WeightedProject (real matvec over
// WeightPool-bound weights) is deferred to Phase 5.2; the landed OPs use scalar
// transforms that prove the same multi-stage chaining without the weight loader.

#include "tapid/worker_op.cuh"

#include "step6p5_vocabulary.cuh"

// ---------------- WorkerOP bodies ----------------

// AffineExact: out = 3*in + (stage_idx+1). Non-commutative + stage-distinct tag:
// a skipped stage drops a +tag, a duplicated stage adds one, a reordered run
// compounds 3x in the wrong order (DESIGN_step6p5 §2 D2 "AffineExact"). Used by
// both SOP_STRAIGHT_AFFINE (1 stage, stage_idx=0 -> +1) and SOP_MULTI_AFFINE
// (stage 0 -> +1, stage 1 -> +2).
__device__ bool AffineExactBody(tapid::TileCtx& ctx) {
    const float add = float(ctx.stage_idx + 1u);                  // stage0->1, stage1->2
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] * 3.0f + add;
    }
    return true;
}

// RouteBySeq: emit each row to every masked destination device. Mirrors the
// Step-4.5 RouteByMaskBody (issues #30/#31): the destination mask rides
// stage[0].params.gemm.split_k (bit d => logical device d). emit_row owns the
// WriteLocal/WriteRemote transport port; this body never names a peer address.
// For the local flavor mask = 1u<<0 so every row lands on dev0 (WriteLocal).
__device__ bool RouteBySeqBody(tapid::TileCtx& ctx) {
    const uint32_t mask = ctx.params.gemm.split_k;
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    uint16_t k_branches = 0u;
    for (uint32_t d = 0; d < (uint32_t)N_DEVICES; d++) k_branches += (mask >> d) & 1u;
    for (uint32_t k = ctx.tl.linear_id; k < nr; k += ctx.tl.stride) {
        const uint32_t row = ctx.row_beg + k;
        for (uint32_t d = 0; d < (uint32_t)N_DEVICES; d++) {
            if (!((mask >> d) & 1u)) continue;
            DestRoute route{};
            route.batch_id       = row;          // receiver regroup key (row-preserving)
            route.expert_id      = d;            // contribution tag
            route.dest.device_id = d;
            ctx.emit_row(ctx.out_ref_for_device(d), row, route, k_branches);
        }
    }
    return true;
}

// DeviceTag: out = in + 1000*(device_id+1). A misrouted row lands on the wrong
// device and acquires the wrong tag, so the combine oracle never agrees by
// accident (DESIGN_step6p5 §2 D2 "DeviceWeightedTag").
__device__ bool DeviceTagBody(tapid::TileCtx& ctx) {
    const float tag = 1000.0f * float(ctx.device_id + 1u);
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] + tag;
    }
    return true;
}

// CombineBySeq: out = in0 + in1. Binary sum of two arriving contributions over
// the GatherByKeyWindow source set (DESIGN_step6p5 §2 D2 "CombineBySeq"). The
// local flavor has k=1 contributor; the core's window-consume path stores the
// single arrival (kv_loc==0) and this body adds the second (kv_loc==1) — for k=1
// the second never arrives, so this body's branch reduces to a store. The
// runtime guarantees in0/in1 are valid for the SOP's declared expected_static.
__device__ bool CombineBySeqBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        const float a = ctx.in(0)[r * ctx.in_stride + c];
        const float b = (ctx.n_in >= 2u && ctx.in(1) != nullptr)
                            ? ctx.in(1)[r * ctx.in_stride + c] : 0.0f;
        ctx.out()[r * ctx.out_stride + c] = a + b;
    }
    return true;
}

// TerminalPass: out = in + 1. The terminal step (STEP_FLAG_TERMINAL |
// STEP_FLAG_TERMINAL_META) writes the final payload into the terminal
// (host-visible) pool so TapidRuntime::gather can fetch it. The +1 tag makes the
// terminal stage oracable (a missing terminal drops the +1).
__device__ bool TerminalPassBody(tapid::TileCtx& ctx) {
    const uint32_t nr = ctx.row_end - ctx.row_beg;
    const uint32_t nc = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < nr * nc; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / nc;
        const uint32_t c = ctx.col_beg + k % nc;
        ctx.out()[r * ctx.out_stride + c] = ctx.in(0)[r * ctx.in_stride + c] + 1.0f;
    }
    return true;
}

// ---------------- descriptors ----------------
//
// KernelDescriptor + KernelParams builders live in step6p5_vocabulary.cuh
// (shared with the SOPs TU). The REGISTER_WORKER_OP calls below reference the
// descriptors from the step6p5_params namespace.

REGISTER_WORKER_OP(step6p5_affine_exact, step6p5_ids::FnAffineExact,
                   AffineExactBody, step6p5_params::UNARY_ROW);
REGISTER_WORKER_OP(step6p5_route_by_seq, step6p5_ids::FnRouteBySeq,
                   RouteBySeqBody, step6p5_params::UNARY_ROW);
REGISTER_WORKER_OP(step6p5_device_tag, step6p5_ids::FnDeviceTag,
                   DeviceTagBody, step6p5_params::UNARY_ROW);
REGISTER_WORKER_OP(step6p5_combine_by_seq, step6p5_ids::FnCombineBySeq,
                   CombineBySeqBody, step6p5_params::BINARY_ROW);
REGISTER_WORKER_OP(step6p5_terminal_pass, step6p5_ids::FnTerminalPass,
                   TerminalPassBody, step6p5_params::UNARY_TILELOCAL);
