// workerop_test.cu - Phase 5a Step 4 WorkerOP ABI gate.
//
// This gate proves the Computation SDK slice that Step 4 pulls forward from
// Step 6: FFN bodies are registered through REGISTER_WORKER_OP, run through
// TileCtx/WorkerBodyFor, derive non-square runtime shape from KernelDescriptor,
// and keep operand/output access behind the public WorkerOP ABI.

#include "models/workerop/common/op_ids.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/device_config.cuh"
#include "models/workerop/common/expert_ffn.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "core/shared/sop_registry.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"

// emit_row reads d_config on its transport branches (self device id, active device
// count). This gate links neither device_agent.cu nor host_scheduler, so it owns a
// zero-initialised definition. Previously the reference was constant-folded away
// because every emit_row call here took a branch the compiler could prove dead; the
// dtype-refusal path below is live, so the symbol has to exist. Zero-init is right:
// no work pool and no peer arenas here, and the refusal only reads the id to print it.
__constant__ DeviceConfig d_config;

static_assert((uint8_t)StageShape::Uniform == 0u);
static_assert((uint8_t)StageShape::RowReduce == 1u);
static_assert((uint8_t)StageShape::Sequence == 2u);
static_assert(qwen27b::desc::RmsNorm.shape == StageShape::RowReduce);
static_assert(qwen27b::desc::RmsNorm.smem_bytes == 0u);
static_assert(qwen27b::desc::DenseGemm.shape == StageShape::Uniform);
static_assert(qwen27b::desc::DenseGemm.smem_bytes <=
              tapid::capacity::kWorkerSmemBytes);
static_assert(qwen27b::desc::GdnScan.shape == StageShape::Sequence);
static_assert(qwen27b::desc::GdnScan.smem_bytes <=
              tapid::capacity::kWorkerSmemBytes);
static_assert(tapid::WorkerDescriptorFitsModel(qwen27b::desc::DenseGemm));

constexpr tapid::KernelDescriptor kOversizedSmemDescriptor{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes + 1u};
static_assert(!tapid::WorkerDescriptorFitsModel(kOversizedSmemDescriptor));

static int g_pass = 0;
static int g_fail = 0;

static void report(const char* name, bool ok)
{
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

__device__ static inline ThreadLayout MakeLayout()
{
    ThreadLayout t;
    t.linear_id = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x +
                  threadIdx.x;
    t.stride = blockDim.x * blockDim.y * blockDim.z;
    return t;
}

__global__ void DescriptorProbe(uint32_t* out)
{
    WorkerDescLookup gate = WorkerDescFor(common_op::GateUpSwiGLU);
    WorkerDescLookup down = WorkerDescFor(common_op::Down);
    out[0] = gate.available ? 1u : 0u;
    out[1] = down.available ? 1u : 0u;
    out[2] = (gate.available && gate.desc->n_inputs == 1u && gate.desc->n_weights == 2u &&
              gate.desc->produces_dep == StageDependency::RowStripe) ? 1u : 0u;
    out[3] = (down.available && down.desc->n_inputs == 1u && down.desc->n_weights == 1u &&
              down.desc->produces_dep == StageDependency::RowStripe) ? 1u : 0u;
    out[4] = (WorkerBodyFor(common_op::GateUpSwiGLU) != nullptr &&
              WorkerBodyFor(common_op::Down) != nullptr) ? 1u : 0u;
    out[5] = (WorkerBodyFor((FuncType)15) == nullptr) ? 1u : 0u;

    KernelParams gp{};
    gp.gemm.tile_m = 130u;
    gp.gemm.tile_k = 80u;
    gp.gemm.tile_n = 140u;
    tapid::KernelExtent ge = tapid::ApplyDimRule(*gate.desc, gp, 130u, 80u);
    out[6] = (ge.rows == 130u && ge.cols == 140u && ge.inner_K == 80u) ? 1u : 0u;

    KernelParams dp{};
    dp.gemm.tile_m = 130u;
    dp.gemm.tile_k = 140u;
    dp.gemm.tile_n = 80u;
    tapid::KernelExtent de = tapid::ApplyDimRule(*down.desc, dp, 130u, 140u);
    out[7] = (de.rows == 130u && de.cols == 80u && de.inner_K == 140u) ? 1u : 0u;

    // Routed-expert packed-matrix base (Phase 1c.6): Down starts at packed
    // matrix 2 ([gate | up | down]); GateUpSwiGLU starts at 0.
    out[8] = (gate.available && down.available &&
              gate.desc->expert_matrix_base == 0u &&
              down.desc->expert_matrix_base == 2u) ? 1u : 0u;
}

// Wrapper-half probe (DESIGN_step4 §3 "Wrapper = resolve + publish"): BuildTileCtx
// must derive runtime K/N/strides from the stage snapshot through the descriptor's
// dim rule, alias the legacy single input, fall back to descriptor weight arity,
// and wire the sidecar (route/valid) pointers from the bound output block.
__global__ void WrapperBuildProbe(ScoreBoard* sb, DataBlock* blk, DestRoute* routes,
                                  uint8_t* valid, float* fbuf, uint32_t* out)
{
    const ThreadLayout t = MakeLayout();

    StageDirective sd{};
    sd.func = common_op::GateUpSwiGLU;
    sd.params.gemm.tile_m = 0u;      // rows come from the block's token_row_n
    sd.params.gemm.tile_k = 96u;
    sd.params.gemm.tile_n = 176u;
    sb->n_stages = 1u;
    sb->stage_directive[0] = sd;
    blk->token_row_n = 61u;
    blk->dest_route = routes;
    blk->valid = valid;
    sb->output = blk;

    Job j{};
    j.sb = sb;
    j.stage_idx = 0u;
    j.in[0] = fbuf;
    j.output = fbuf + 7;
    j.n_in = 1u;
    j.n_wt = 2u;
    j.inner_dim = 96u;
    j.input_stride = 193u;
    j.output_stride = 211u;
    j.weight_stride = 176u;
    j.active_cols = 176u;

    WorkerDescLookup gate = WorkerDescFor(common_op::GateUpSwiGLU);
    tapid::TileCtx ctx = BuildTileCtx(j, t, gate.available ? gate.desc : nullptr);
    out[0] = (ctx.K == 96u && ctx.N == 176u) ? 1u : 0u;
    out[1] = (ctx.in_stride == 193u && ctx.out_stride == 211u &&
              ctx.weight_stride == 176u) ? 1u : 0u;
    out[2] = (ctx.in(0) == fbuf && ctx.out() == fbuf + 7) ? 1u : 0u;
    out[3] = (ctx.n_in == 1u && ctx.n_wt == 2u) ? 1u : 0u;
    out[4] = (ctx.route_out == routes && ctx.valid == valid) ? 1u : 0u;

    // Descriptor choice cannot change issuer-stamped execution layout.
    tapid::TileCtx lc = BuildTileCtx(j, t, nullptr);
    out[5] = (lc.N == 176u && lc.K == 96u && lc.in_stride == 193u &&
              lc.out_stride == 211u) ? 1u : 0u;

    // ---- Issue #71 step 1: dtype tags + guarded FP32 accessors ----
    // The wrapper stamps a tag on every operand class; Job is still FP32, so F32 is it.
    out[6] = (ctx.in_dtype == DType::F32 &&
              ctx.wt_dtype[0] == DType::F32 && ctx.wt_dtype[1] == DType::F32 &&
              ctx.out_dtype == DType::F32 && ctx.in_elem_bytes() == 4u) ? 1u : 0u;

    tapid::TileCtx g = ctx;
    g.wt_[0] = fbuf;                       // give weight() something non-null to hand back
    bool f32_visible = (g.in(0) == fbuf && g.weight(0) == fbuf && g.out() == fbuf + 7);

    // Flip the tags: the FP32 accessors must REFUSE rather than reinterpret. Without this,
    // an unmigrated body reads a BF16 buffer as float and returns garbage silently (T7).
    g.in_dtype = DType::BF16;
    g.wt_dtype[0] = DType::BF16;
    g.out_dtype = DType::BF16;
    bool bf16_refused = (g.in(0) == nullptr && g.weight(0) == nullptr && g.out() == nullptr);
    out[7] = (f32_visible && bf16_refused) ? 1u : 0u;

    // Typed accessors are tag-independent: they hand back the address the body asked for.
    // The tag drives element SIZE, which is what the address math downstream consumes.
    out[8] = (g.in_as<float>(0) == (const float*)fbuf &&
              g.wt_as<float>(0) == (const float*)fbuf &&
              g.out_as<float>() == fbuf + 7) ? 1u : 0u;
    out[9] = (g.in_elem_bytes() == 2u && g.wt_elem_bytes(0) == 2u &&
              g.out_elem_bytes() == 2u && ctx.out_elem_bytes() == 4u) ? 1u : 0u;

    // ---- Issue #71 step 4: the tags travel Job -> TileCtx ----
    // Before step 4 BuildTileCtx stamped a hardcoded F32, so this probe could not tell a
    // wired dtype from a defaulted one. Stamping a Job with a non-F32 mix and reading it back
    // is what distinguishes "the wrapper propagates" from "the wrapper always says F32".
    Job jd = j;
    jd.in_dtype  = DType::BF16;
    jd.out_dtype = DType::BF16;
    jd.wt_dtype[0] = DType::F32;
    jd.wt_dtype[1] = DType::BF16;   // independently typed weights must survive
    tapid::TileCtx dc = BuildTileCtx(jd, t, gate.available ? gate.desc : nullptr);
    out[10] = (dc.in_dtype == DType::BF16 && dc.out_dtype == DType::BF16 &&
               dc.wt_dtype[0] == DType::F32 && dc.wt_dtype[1] == DType::BF16) ? 1u : 0u;
    out[11] = (dc.in_elem_bytes() == 2u && dc.out_elem_bytes() == 2u &&
               dc.wt_elem_bytes(0) == 4u && dc.wt_elem_bytes(1) == 2u) ? 1u : 0u;
    // A zero-initialised Job must still read F32 everywhere -- the raw-ABI probes build one.
    Job jz{};
    jz.sb = j.sb;
    tapid::TileCtx zc = BuildTileCtx(jz, t, nullptr);
    out[12] = (zc.in_dtype == DType::F32 && zc.wt_dtype[0] == DType::F32 &&
               zc.out_dtype == DType::F32) ? 1u : 0u;
}

// Emission/sidecar ABI probe (DESIGN_step4 §3 named TileCtx emission ABI —
// the one compute→movement contract a kernel author touches).
__global__ void EmitHelperProbe(DestRoute* routes, uint8_t* valid, uint32_t* out)
{
    tapid::TileCtx e{};
    e.route_out = routes;
    e.valid = valid;
    e.route_in[0] = routes;
    for (uint32_t i = 1; i < MAX_JOB_INPUTS; i++) e.route_in[i] = nullptr;

    DestRoute r{};
    r.batch_id = 77u;
    r.expert_id = 5u;
    r.dest.device_id = 3u;
    e.set_route(2u, r);                    // sidecar write, no valid flip
    e.emit_row(BlockRef{}, 4u, r);         // sidecar write + valid[4] = 1

    out[0] = (routes[2].batch_id == 77u && routes[2].expert_id == 5u &&
              routes[2].dest.device_id == 3u) ? 1u : 0u;
    out[1] = (valid[2] == 0u && valid[4] == 1u && routes[4].batch_id == 77u) ? 1u : 0u;

    DestRoute rb = e.route(0u, 2u);        // consumer round-trip through route_in
    out[2] = (rb.batch_id == 77u && rb.expert_id == 5u) ? 1u : 0u;
    DestRoute oob = e.route((uint32_t)MAX_JOB_INPUTS + 3u, 0u);
    out[3] = (oob.batch_id == 0u && oob.expert_id == 0u) ? 1u : 0u;

    e.out_refs[1].device_id = 2u;
    e.out_refs[1].dblock_id = 42u;
    BlockRef br = e.out_ref_for_device(1u);
    BlockRef bo = e.out_ref_for_device((uint32_t)MAX_DEVICES);
    out[4] = (br.device_id == 2u && br.dblock_id == 42u &&
              bo.device_id == 0u && bo.dblock_id == 0u) ? 1u : 0u;

    // Null-guard: a ctx with no sidecars must ignore emissions, not fault.
    tapid::TileCtx z{};
    z.set_route(0u, r);
    z.emit_row(BlockRef{}, 0u, r);
    out[5] = 1u;
}

// ---------------------------------------------------------------------------
// Negative paths (issue #71). Every dtype refusal in this migration is a REFUSAL --
// the code declines to move or compute rather than reinterpreting bytes. A test that
// only exercises the accepted combinations proves none of that: the failure mode being
// guarded against is precisely the one where the wrong width still "works" and returns
// plausible numbers. So these assert what does NOT happen.
// ---------------------------------------------------------------------------
__global__ void DTypeRefusalProbe(DataBlock* dst_blk, float* payload, DestRoute* routes,
                                  uint8_t* valid, const float* Wg, const float* Wu,
                                  float* H, uint32_t* out)
{
    // --- emit_row must refuse a converting hop (in_dtype != out_dtype) ---
    // It is TRANSPORT, not conversion: a converting hop needs two element sizes for one
    // row and would have to agree bit-for-bit between the local and the peer branch.
    tapid::TileCtx e{};
    e.route_out = routes;
    e.valid     = valid;
    e.in_[0]    = payload;
    e.out_      = payload;
    e.col_beg = 0u; e.col_end = 4u;
    e.in_stride = 4u; e.out_stride = 4u;
    e.in_dtype = DType::F32;
    e.out_dtype = DType::BF16;          // the mismatch
    e.wt_dtype[0] = DType::F32;

    if (MakeLayout().linear_id == 0u) {
        BlockRef dst{};                  // pool 0 / id 0; sidecar-mark fallback path
        e.emit_row(dst, 1u, DestRoute{});
        // A refused hop must not mark the row valid -- a consumer that sees valid=1 over
        // half-converted payload is exactly the silent corruption this guard exists for.
        out[0] = (valid[1] == 0u) ? 1u : 0u;

        // The same ctx with matching dtypes DOES emit, so bit 0 above is a refusal and not
        // an unrelated null-guard swallowing the call.
        e.out_dtype = DType::F32;
        e.emit_row(dst, 2u, DestRoute{});
        out[1] = (valid[2] == 1u) ? 1u : 0u;
    }

    // --- the FFN body supports every F32/BF16 activation/weight combination ---
    tapid::TileCtx c{};
    // The tile core iterates `for (i = tl.linear_id; i < N; i += tl.stride)`. A
    // zero-initialised TileCtx has stride 0, so that loop never advances -- the positive
    // control below hangs the kernel instead of failing it, and the gate times out with no
    // line at all. The refusal bits never reach the loop, which is exactly why a negative
    // test needs its positive control to actually execute.
    c.tl = MakeLayout();
    c.row_beg = 0u; c.row_end = 8u; c.col_beg = 0u; c.col_end = 8u;
    c.K = 8u; c.N = 8u; c.in_stride = 8u; c.out_stride = 8u; c.weight_stride = 8u;
    c.in_[0] = payload; c.wt_[0] = Wg; c.wt_[1] = Wu; c.out_ = H;
    c.n_in = 1u; c.n_wt = 2u;
    c.in_dtype = DType::BF16; c.out_dtype = DType::BF16;
    c.wt_dtype[0] = DType::F32;
    c.wt_dtype[1] = DType::BF16;
    out[2] = (GateUpSwiGLUBody(c) == true) ? 1u : 0u;

    // Activations that disagree with each other are refused too (emit_row could never
    // move the result, so computing it would be pointless as well as wrong).
    c.in_dtype = DType::F32; c.out_dtype = DType::BF16;
    c.wt_dtype[0] = DType::F32; c.wt_dtype[1] = DType::F32;
    out[3] = (GateUpSwiGLUBody(c) == false) ? 1u : 0u;

    // And an unknown width is refused rather than defaulted to something plausible.
    c.in_dtype = DType::I32; c.out_dtype = DType::I32;
    c.wt_dtype[0] = DType::I32; c.wt_dtype[1] = DType::I32;
    out[4] = (GateUpSwiGLUBody(c) == false) ? 1u : 0u;

    // Supported combination still runs -- otherwise the four refusals above would be
    // satisfied by a body that simply always returns false.
    c.in_dtype = DType::F32; c.out_dtype = DType::F32;
    c.wt_dtype[0] = DType::F32; c.wt_dtype[1] = DType::F32;
    out[5] = (GateUpSwiGLUBody(c) == true) ? 1u : 0u;

    (void)dst_blk;
}

__global__ void RunGateUpViaWorkerOp(const float* X, const float* Wg, const float* Wu,
                                     float* H, uint32_t M, uint32_t K, uint32_t N)
{
    const ThreadLayout t = MakeLayout();
    const uint32_t tiles_per_row = (N + COL_DIM_PER_BLOCK - 1u) / COL_DIM_PER_BLOCK;
    const uint32_t rt = blockIdx.x / tiles_per_row;
    const uint32_t ct = blockIdx.x % tiles_per_row;
    const uint32_t row_beg = rt * ROW_DIM_PER_BLOCK;
    const uint32_t col_beg = ct * COL_DIM_PER_BLOCK;
    if (row_beg >= M || col_beg >= N) return;

    tapid::TileCtx ctx{};
    ctx.row_beg = row_beg;
    ctx.row_end = min(row_beg + (uint32_t)ROW_DIM_PER_BLOCK, M);
    ctx.col_beg = col_beg;
    ctx.col_end = min(col_beg + (uint32_t)COL_DIM_PER_BLOCK, N);
    ctx.K = K;
    ctx.N = N;
    ctx.in_stride = K;
    ctx.out_stride = N;
    ctx.weight_stride = N;
    ctx.in_[0] = X;
    ctx.wt_[0] = Wg;
    ctx.wt_[1] = Wu;
    ctx.out_ = H;
    ctx.n_in = 1u;
    ctx.n_wt = 2u;
    ctx.stage_idx = 0u;
    ctx.tl = t;

    tapid::WorkerBodyFn body = WorkerBodyFor(common_op::GateUpSwiGLU);
    if (body != nullptr) (void)body(ctx);
}

__global__ void RunDownViaWorkerOp(const float* H, const float* Wd, float* Y,
                                   uint32_t M, uint32_t K, uint32_t N)
{
    const ThreadLayout t = MakeLayout();
    const uint32_t tiles_per_row = (N + COL_DIM_PER_BLOCK - 1u) / COL_DIM_PER_BLOCK;
    const uint32_t rt = blockIdx.x / tiles_per_row;
    const uint32_t ct = blockIdx.x % tiles_per_row;
    const uint32_t row_beg = rt * ROW_DIM_PER_BLOCK;
    const uint32_t col_beg = ct * COL_DIM_PER_BLOCK;
    if (row_beg >= M || col_beg >= N) return;

    tapid::TileCtx ctx{};
    ctx.row_beg = row_beg;
    ctx.row_end = min(row_beg + (uint32_t)ROW_DIM_PER_BLOCK, M);
    ctx.col_beg = col_beg;
    ctx.col_end = min(col_beg + (uint32_t)COL_DIM_PER_BLOCK, N);
    ctx.K = K;
    ctx.N = N;
    ctx.in_stride = K;
    ctx.out_stride = N;
    ctx.weight_stride = N;
    ctx.in_[0] = H;
    ctx.wt_[0] = Wd;
    ctx.out_ = Y;
    ctx.n_in = 1u;
    ctx.n_wt = 1u;
    ctx.stage_idx = 1u;
    ctx.tl = t;

    tapid::WorkerBodyFn body = WorkerBodyFor(common_op::Down);
    if (body != nullptr) (void)body(ctx);
}

static float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }

static void fill(std::vector<float>& v, uint32_t rows, uint32_t cols, int salt)
{
    v.resize((size_t)rows * cols);
    for (size_t i = 0; i < v.size(); i++) {
        int h = (int)((i * 1103515245u + 12345u + (uint32_t)salt * 2654435761u) % 101);
        v[i] = (h - 50) * 0.0012f;
    }
}

static void gate_up_cpu(const std::vector<float>& X, const std::vector<float>& Wg,
                        const std::vector<float>& Wu, std::vector<float>& H,
                        uint32_t M, uint32_t K, uint32_t N)
{
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            float g = 0.0f;
            float u = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                g += X[m * K + k] * Wg[k * N + n];
                u += X[m * K + k] * Wu[k * N + n];
            }
            H[m * N + n] = silu_cpu(g) * u;
        }
    }
}

static void down_cpu(const std::vector<float>& H, const std::vector<float>& Wd,
                     std::vector<float>& Y, uint32_t M, uint32_t K, uint32_t N)
{
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k++) acc += H[m * K + k] * Wd[k * N + n];
            Y[m * N + n] = acc;
        }
    }
}

template <typename T>
static T* to_device(const std::vector<T>& h)
{
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

static uint32_t ntiles(uint32_t rows, uint32_t cols)
{
    return ((rows + ROW_DIM_PER_BLOCK - 1u) / ROW_DIM_PER_BLOCK) *
           ((cols + COL_DIM_PER_BLOCK - 1u) / COL_DIM_PER_BLOCK);
}

static float max_abs_err(const std::vector<float>& a, const std::vector<float>& b)
{
    float e = 0.0f;
    for (size_t i = 0; i < a.size(); i++) e = std::max(e, std::fabs(a[i] - b[i]));
    return e;
}

static bool run_descriptor_probe()
{
    uint32_t* d = nullptr;
    cudaMalloc(&d, 9u * sizeof(uint32_t));
    cudaMemset(d, 0, 9u * sizeof(uint32_t));
    DescriptorProbe<<<1, 1>>>(d);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("DescriptorProbe CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d);
        return false;
    }
    uint32_t h[9] = {};
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(d);

    bool ok = true;
    for (uint32_t i = 0; i < 9u; i++) ok = ok && (h[i] == 1u);
    if (!ok) {
        printf("DescriptorProbe bits:");
        for (uint32_t i = 0; i < 9u; i++) printf(" %u", h[i]);
        printf("\n");
    }
    return ok;
}

// Host-side rule-table asserts: dimension rules derive active stage extents;
// BuildTileCtx later consumes only the stamped Job layout.
static bool run_dim_rule_table()
{
    using tapid::ApplyDimRule;
    using tapid::KernelDescriptor;
    using tapid::KernelDimRule;
    using tapid::KernelExtent;

    const KernelDescriptor idd{1u, 0u, StageDependency::RowStripe, KernelDimRule::Identity};
    const KernelDescriptor gml{1u, 2u, StageDependency::RowStripe, KernelDimRule::GemmLike};
    const KernelDescriptor routed{
        1u, 0u, StageDependency::RowStripe, KernelDimRule::RoutedContribution};
    const KernelDescriptor fused{
        1u, 2u, StageDependency::RowStripe, KernelDimRule::GemmLike,
        tapid::WeightLayoutRule::StagePacked,
        tapid::WeightExtentRule::OpDefined};

    KernelParams zp{};
    bool ok = true;
    ok = ok && tapid::UsesStandardGemmWeightExtent(gml) &&
         !tapid::UsesStandardGemmWeightExtent(idd) &&
         !tapid::UsesStandardGemmWeightExtent(fused);

    // Identity: cols track the inner dimension (elementwise shape).
    KernelExtent c = ApplyDimRule(idd, zp, 61u, 13u);
    ok = ok && c.rows == 61u && c.cols == 13u && c.inner_K == 13u;
    KernelParams ip{};
    ip.gemm.tile_k = 33u;
    KernelExtent d = ApplyDimRule(idd, ip, 61u, 13u);
    ok = ok && d.rows == 61u && d.cols == 33u && d.inner_K == 33u;

    // GemmLike: zero tile_n falls back to K_in, zero tile_m to M.
    KernelParams gp{};
    gp.gemm.tile_k = 21u;
    KernelExtent e = ApplyDimRule(gml, gp, 61u, 13u);
    ok = ok && e.rows == 61u && e.cols == 13u && e.inner_K == 21u;

    // Routed contribution strips its final scalar weight from output columns.
    KernelExtent r = ApplyDimRule(routed, zp, 42u, 3073u);
    ok = ok && r.rows == 42u && r.cols == 3072u && r.inner_K == 3073u;

    return ok;
}

static bool run_wrapper_probe()
{
    ScoreBoard* d_sb = nullptr;
    DataBlock* d_blk = nullptr;
    DestRoute* d_routes = nullptr;
    uint8_t* d_valid = nullptr;
    float* d_fbuf = nullptr;
    uint32_t* d_out = nullptr;
    cudaMalloc(&d_sb, sizeof(ScoreBoard));
    cudaMalloc(&d_blk, sizeof(DataBlock));
    cudaMalloc(&d_routes, 8u * sizeof(DestRoute));
    cudaMalloc(&d_valid, 8u);
    cudaMalloc(&d_fbuf, 16u * sizeof(float));
    cudaMalloc(&d_out, 13u * sizeof(uint32_t));
    cudaMemset(d_sb, 0, sizeof(ScoreBoard));
    cudaMemset(d_blk, 0, sizeof(DataBlock));
    cudaMemset(d_routes, 0, 8u * sizeof(DestRoute));
    cudaMemset(d_valid, 0, 8u);
    cudaMemset(d_out, 0, 13u * sizeof(uint32_t));

    WrapperBuildProbe<<<1, 1>>>(d_sb, d_blk, d_routes, d_valid, d_fbuf, d_out);
    cudaError_t err = cudaDeviceSynchronize();
    uint32_t h[13] = {};
    cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost);

    bool ok = (err == cudaSuccess);
    for (uint32_t i = 0; ok && i < 13u; i++) ok = (h[i] == 1u);
    if (!ok) {
        printf("WrapperBuildProbe err=%s bits:", cudaGetErrorString(err));
        for (uint32_t i = 0; i < 13u; i++) printf(" %u", h[i]);
        printf("\n");
    }

    cudaFree(d_sb);
    cudaFree(d_blk);
    cudaFree(d_fbuf);

    // Emission helpers reuse the route/valid buffers.
    cudaMemset(d_routes, 0, 8u * sizeof(DestRoute));
    cudaMemset(d_valid, 0, 8u);
    cudaMemset(d_out, 0, 6u * sizeof(uint32_t));
    EmitHelperProbe<<<1, 1>>>(d_routes, d_valid, d_out);
    err = cudaDeviceSynchronize();
    uint32_t h2[6] = {};
    cudaMemcpy(h2, d_out, sizeof(h2), cudaMemcpyDeviceToHost);
    bool ok2 = (err == cudaSuccess);
    for (uint32_t i = 0; ok2 && i < 6u; i++) ok2 = (h2[i] == 1u);
    if (!ok2) {
        printf("EmitHelperProbe err=%s bits:", cudaGetErrorString(err));
        for (uint32_t i = 0; i < 6u; i++) printf(" %u", h2[i]);
        printf("\n");
    }

    cudaFree(d_routes);
    cudaFree(d_valid);
    cudaFree(d_out);
    return ok && ok2;
}

// Negative-path gate (issue #71): every dtype guard REFUSES rather than reinterpreting.
// The last two bits exist so the refusals cannot be satisfied by a body that always says
// no -- a supported combination still has to run.
static bool run_dtype_refusal_probe()
{
    DataBlock* d_blk = nullptr;
    float *d_payload = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_h = nullptr;
    DestRoute* d_routes = nullptr;
    uint8_t* d_valid = nullptr;
    uint32_t* d_out = nullptr;
    cudaMalloc(&d_blk, sizeof(DataBlock));
    cudaMalloc(&d_payload, 64u * sizeof(float));
    cudaMalloc(&d_wg, 64u * sizeof(float));
    cudaMalloc(&d_wu, 64u * sizeof(float));
    cudaMalloc(&d_h, 64u * sizeof(float));
    cudaMalloc(&d_routes, 8u * sizeof(DestRoute));
    cudaMalloc(&d_valid, 8u);
    cudaMalloc(&d_out, 6u * sizeof(uint32_t));
    cudaMemset(d_blk, 0, sizeof(DataBlock));
    cudaMemset(d_payload, 0, 64u * sizeof(float));
    cudaMemset(d_wg, 0, 64u * sizeof(float));
    cudaMemset(d_wu, 0, 64u * sizeof(float));
    cudaMemset(d_h, 0, 64u * sizeof(float));
    cudaMemset(d_routes, 0, 8u * sizeof(DestRoute));
    cudaMemset(d_valid, 0, 8u);
    cudaMemset(d_out, 0, 6u * sizeof(uint32_t));

    // 16x16 and the real staging size: the supported-combination bit runs the FFN body,
    // which indexes by tl.x/tl.y and stages through extern __shared__. A 1-D block or a
    // zero-byte dynamic allocation corrupts or hangs rather than failing.
    // The pipelined gateup staging (56 KB) exceeds the 48 KB default
    // dynamic-smem ceiling — opt in before launching at that size.
    cudaError_t attr_err = cudaFuncSetAttribute(
        DTypeRefusalProbe, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)EXPERT_FFN_GATEUP_SMEM_BYTES);
    if (attr_err != cudaSuccess) {
        printf("DTypeRefusalProbe smem opt-in failed: %s\n",
               cudaGetErrorString(attr_err));
        return false;
    }
    DTypeRefusalProbe<<<1, dim3(N_THREADS_PER_WORKER, 1, 1),
                         EXPERT_FFN_GATEUP_SMEM_BYTES>>>(
        d_blk, d_payload, d_routes, d_valid, d_wg, d_wu, d_h, d_out);
    cudaError_t launch_err = cudaGetLastError();   // launch-config errors surface ONLY here
    cudaError_t err = (launch_err != cudaSuccess) ? launch_err : cudaDeviceSynchronize();
    uint32_t h[6] = {};
    cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost);

    bool ok = (err == cudaSuccess);
    for (uint32_t i = 0; ok && i < 6u; i++) ok = (h[i] == 1u);
    if (!ok) {
        printf("DTypeRefusalProbe err=%s bits:", cudaGetErrorString(err));
        for (uint32_t i = 0; i < 6u; i++) printf(" %u", h[i]);
        printf("\n");
    }

    cudaFree(d_blk); cudaFree(d_payload); cudaFree(d_wg); cudaFree(d_wu);
    cudaFree(d_h); cudaFree(d_routes); cudaFree(d_valid); cudaFree(d_out);
    return ok;
}

static bool run_ffn_workerop()
{
    const uint32_t M = 130u;
    const uint32_t d_model = 80u;
    const uint32_t d_ffn = 140u;

    std::vector<float> X, Wg, Wu, Wd;
    fill(X, M, d_model, 1);
    fill(Wg, d_model, d_ffn, 2);
    fill(Wu, d_model, d_ffn, 3);
    fill(Wd, d_ffn, d_model, 4);

    std::vector<float> H_ref((size_t)M * d_ffn);
    std::vector<float> Y_ref((size_t)M * d_model);
    gate_up_cpu(X, Wg, Wu, H_ref, M, d_model, d_ffn);
    down_cpu(H_ref, Wd, Y_ref, M, d_ffn, d_model);

    float* dX = to_device(X);
    float* dWg = to_device(Wg);
    float* dWu = to_device(Wu);
    float* dWd = to_device(Wd);
    float* dH = nullptr;
    float* dY = nullptr;
    cudaMalloc(&dH, (size_t)M * d_ffn * sizeof(float));
    cudaMalloc(&dY, (size_t)M * d_model * sizeof(float));
    cudaMemset(dH, 0, (size_t)M * d_ffn * sizeof(float));
    cudaMemset(dY, 0, (size_t)M * d_model * sizeof(float));

    const dim3 block(16, 16);
    cudaError_t attr_err = cudaFuncSetAttribute(
        RunGateUpViaWorkerOp, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)EXPERT_FFN_GATEUP_SMEM_BYTES);
    if (attr_err != cudaSuccess) {
        printf("WorkerOP FFN smem opt-in failed: %s\n",
               cudaGetErrorString(attr_err));
        return false;
    }
    RunGateUpViaWorkerOp<<<ntiles(M, d_ffn), block, EXPERT_FFN_GATEUP_SMEM_BYTES>>>(
        dX, dWg, dWu, dH, M, d_model, d_ffn);
    RunDownViaWorkerOp<<<ntiles(M, d_model), block, EXPERT_FFN_DOWN_SMEM_BYTES>>>(
        dH, dWd, dY, M, d_ffn, d_model);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("WorkerOP FFN CUDA error: %s\n", cudaGetErrorString(err));
        return false;
    }

    std::vector<float> H_gpu((size_t)M * d_ffn);
    std::vector<float> Y_gpu((size_t)M * d_model);
    cudaMemcpy(H_gpu.data(), dH, H_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(Y_gpu.data(), dY, Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dX);
    cudaFree(dWg);
    cudaFree(dWu);
    cudaFree(dWd);
    cudaFree(dH);
    cudaFree(dY);

    const float h_err = max_abs_err(H_ref, H_gpu);
    const float y_err = max_abs_err(Y_ref, Y_gpu);
    printf("WorkerOP GateUp max|err| = %.3e\n", h_err);
    printf("WorkerOP Down   max|err| = %.3e\n", y_err);
    return h_err < 1e-3f && y_err < 1e-3f;
}

int main()
{
    if (!tapid::InitRegistries()) {
        printf("tapid::InitRegistries failed\n");
        return 2;
    }

    report("descriptor table + body table + runtime dim rules", run_descriptor_probe());
    report("KernelDimRule table: identity, GEMM, and routed contribution extents",
           run_dim_rule_table());
    report("BuildTileCtx wrapper half + TileCtx emission/sidecar ABI", run_wrapper_probe());
    report("dtype guards + independent F32/BF16 FFN weight dispatch",
           run_dtype_refusal_probe());
    report("FFN GateUp/Down through TileCtx + REGISTER_WORKER_OP", run_ffn_workerop());

    printf("workerop_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
