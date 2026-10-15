// tests/ut/models/qwen27b_kernel_test.cu — golden-driven WorkerOP runner for the
// Qwen3.6-27B port.
//
//   ./build/qwen27b_kernel_test              # every registered kernel
//   ./build/qwen27b_kernel_test rmsnorm      # one kernel
//   ./build/qwen27b_kernel_test --list
//   ./build/qwen27b_kernel_test --golden-dir tests/golden/real rmsnorm
//   ./build/qwen27b_kernel_test --storage bf16       # rounded BF16 storage path
//
// For each kernel: load its `.tapidgold` case, upload the named tensors, launch
// the registered body through a generic TileCtx, download, diff against the
// golden, print. Exit 0 iff every selected kernel passes.
//
// TO ADD YOUR KERNEL: append one row to kKernels[] below. Nothing else.

#include "models/workerop/common/op_ids.cuh"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"
#include "core/device_side/worker/func_registry.cuh"
#include "models/workerop/common/expert_ffn.cuh"   // EXPERT_FFN_MAX_SMEM_BYTES — the production reservation
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "tests/common/golden_loader.cuh"
#include "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh"

using namespace tapid_golden;

// Dynamic shared memory reserved for a body under test.
//
// This MUST be what omni_entry reserves (src/core/host_side/device_agent.cu), not the device
// maximum. Two reasons, and the second one cost an afternoon:
//
//   1. Faithfulness. A body that fits the bench but not the persistent launch
//      passes here and fails in the engine. Reserving the same amount means
//      "passes kdev.sh" implies "has the shared memory it will actually get".
//   2. The cap is not free space. The default per-block limit on sm_80 is 49152
//      bytes and it covers static + dynamic. Requesting `48 * 1024` dynamic — as
//      this file used to — leaves ZERO room for static __shared__, and this
//      binary links kernels that have some (models/workerop/common/gemm.cu holds 16 KB in
//      sA/sB, reachable from the indirect call through g_worker_fn_table under
//      -rdc=true). The launch then fails with cudaErrorInvalidValue, the kernel
//      never runs, and the memset-zero output is compared against the golden:
//      every case reports "got 0, want <golden>" with no other diagnostic.
static constexpr uint32_t kDefaultSmemBytes = (uint32_t)WORKER_OP_MAX_SMEM_BYTES;

// ---------------------------------------------------------------------
// Kernel table — the ONLY thing you edit to add a kernel.
//
//   golden      case name; must match tests/golden/<tier>/<name>.tapidgold
//   op          FuncType id from the contract header
//   in_names    golden tensor names bound to ctx.in(0..n_in-1)
//   wt_names    golden tensor names bound to ctx.weight(0..n_wt-1)
//   out_name    golden tensor holding the expected output
//
// Shapes are derived from the golden tensors, so there is nothing to keep in
// sync by hand: K = in[0].cols, N = expected.cols, M = in[0].rows.
// ---------------------------------------------------------------------

struct KernelSpec {
    const char* golden;
    FuncType    op;
    uint8_t     n_in;
    uint8_t     n_wt;
    const char* in_names[MAX_JOB_INPUTS];
    const char* wt_names[MAX_JOB_WEIGHTS];
    const char* out_name;
    float       atol;
    float       rtol;
    // Dynamic shared memory this body needs. LEAVE IT OFF unless your body needs
    // more than the persistent launch reserves — 0 means kDefaultSmemBytes, which
    // is exactly what omni_entry gives you at runtime. A value above the device
    // limit is refused before the launch instead of silently producing zeros.
    uint32_t    smem_bytes;
    // Encoded dims stamped into ctx.params.extended.metadata. 0 = leave zero (the
    // body falls back to its production constants). The FA packed-carrier kernels
    // encode their reduced dims here so kdev can test them at tiny width.
    uint32_t    metadata;
};

static const KernelSpec kKernels[] = {
    // -------- harness template; proves the toolchain works --------
    {"example_scale", qwen27b::op::ExampleScale, 1, 1,
     {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},

    // -------- Intern B --------
    {"rmsnorm", qwen27b::op::RmsNorm, 1, 1,
     {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    {"dense_gemm", qwen27b::op::DenseGemm, 1, 1,
     {"x", nullptr}, {"w_kmajor", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    // Live: common_op::GateUpSwiGLU is already implemented and registered in tapid
    // (models/workerop/common/expert_ffn.cu), and this golden was generated for exactly it --
    // ref_gate_up_swiglu is SiLU(x @ wg_kmajor) * (x @ wu_kmajor), and wg_kmajor is
    // [K,N] row-major, which is the layout the body indexes. No dev kernel needed.
    {"gateup_swiglu", common_op::GateUpSwiGLU, 1, 2,
     {"x", nullptr}, {"wg_kmajor", "wu_kmajor", nullptr}, "expected", 1e-4f, 1e-4f},
    // Residual carrier: in(1) is the SOP source. Issue #68 is FIXED (348e688 --
    // JobIssuer stamps the SOP source as in[1] for bodies declaring n_inputs=2),
    // and the golden now carries the `residual` tensor this row binds. Still
    // commented only because no DownAccum body is registered yet: uncomment it
    // together with the TU that implements qwen27b::op::DownAccum, or this row
    // reports NOT REGISTERED.
    // {"down_accum", qwen27b::op::DownAccum, 2, 1,
    //  {"h", "residual"}, {"wd_kmajor", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},

    // -------- Intern A --------
    {"gdn_conv_silu", qwen27b::op::GdnConvSiLU, 1, 1,
     {"x", nullptr}, {"conv_weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    {"gdn_gate_norm", qwen27b::op::GdnGateNorm, 1, 1,
     {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    {"gdn_scan", qwen27b::op::GdnScan, 1, 0,
     {"x", nullptr}, {nullptr, nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    {"gdn_input_proj", qwen27b::op::GdnInputProj, 1, 2,
     {"x", nullptr}, {"w_qkvz_kmajor", "w_ba_kmajor", nullptr}, "expected", 1e-4f, 1e-4f},
    {"gdn_scan_prep", qwen27b::op::GdnScanPrep, 1, 2,
     {"x", nullptr}, {"A_log", "dt_bias", nullptr}, "expected", 1e-4f, 1e-4f},
    {"out_proj_accum", qwen27b::op::OutProjAccum, 2, 1,
     {"h", "residual"}, {"wd_kmajor", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    // Sigmoid output gate: in(0)=attn_out, in(1)=gate. Matches the shipped golden
    // (2 separate inputs). The packed-carrier FA kernels (qkv_proj / qk_norm_rope
    // / full_attn_prefill) are verified end-to-end by sdev/pdev `fa` instead —
    // they need the packed carrier, which the shipped per-op goldens do not ship.
    {"attn_out_gate", qwen27b::op::AttnOutGate, 2, 0,
     {"x", "gate"}, {nullptr, nullptr, nullptr}, "expected", 1e-4f, 1e-4f},

    // -------- FullAttention (FA) packed-carrier kernels --------
    // metadata carries the reduced dims (nq/nkv/hd) so the body can parse the
    // packed carrier at tiny width. Weights are individual k-major tensors
    // (non-packed path). See python/tapid/phase5b/cases_dev/fa_single_ops.py.
    {"fa_qkv_proj", qwen27b::op::QkvProj, 1, 3,
     {"x", nullptr}, {"wq_kmajor", "wk_kmajor", "wv_kmajor"}, "expected", 1e-4f, 1e-4f,
     0u, qwen27b::fa_e2e::EncodeParams(qwen27b::fa_e2e::kDims)},
    {"fa_qk_norm_rope", qwen27b::op::QkNormRope, 1, 2,
     {"x", nullptr}, {"q_norm", "k_norm", nullptr}, "expected", 1e-4f, 1e-4f,
     0u, qwen27b::fa_e2e::EncodeParams(qwen27b::fa_e2e::kDims)},
    {"fa_full_attn", qwen27b::op::FullAttnPrefill, 1, 0,
     {"x", nullptr}, {nullptr, nullptr, nullptr}, "expected", 1e-4f, 1e-4f,
     0u, qwen27b::fa_e2e::EncodeParams(qwen27b::fa_e2e::kDims)},
    // FaOutProjAccum reads K/N from ctx, no dimension metadata needed.
    {"fa_out_proj_accum", qwen27b::op::FaOutProjAccum, 2, 1,
     {"x", "residual"}, {"wo_kmajor", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
};

static constexpr int kNumKernels = (int)(sizeof(kKernels) / sizeof(kKernels[0]));

// ---------------------------------------------------------------------
// Generic launcher. Builds a TileCtx by hand (the same shape BuildTileCtx
// produces) and calls the registered body. Deliberately NOT the scheduler: a
// kernel test must fail for kernel reasons only.
// ---------------------------------------------------------------------

// `witness` is a 2-slot device array: [0] = body-ok flag (seeded to 1 on the
// host), [1] = blocks that actually reached the body. Slot 1 exists because slot
// 0 alone cannot tell "every body returned true" from "no thread ever ran" — the
// host seeds it to 1, so a kernel that never launches leaves it looking healthy.
enum : int { WITNESS_OK = 0, WITNESS_BLOCKS_RAN = 1, WITNESS_SLOTS = 2 };

__global__ void RunBodyKernel(FuncType op,
                              const void* in0, const void* in1,
                              const void* wt0, const void* wt1, const void* wt2,
                              void* out, DType storage_dtype,
                              uint32_t M, uint32_t K, uint32_t N,
                              uint8_t n_in, uint8_t n_wt,
                              uint32_t metadata,
                              uint32_t* witness)
{
    const ThreadLayout t = LinearThreadLayout();

    qwen27b::fa_e2e::Dims fa_dims{};
    const bool is_full_attn = op == qwen27b::op::FullAttnPrefill &&
        qwen27b::fa_e2e::DecodeParams(metadata, &fa_dims);
    const uint32_t tile_rows = is_full_attn
        ? qwen27b::fa_e2e::kQueryRowsPerBlock
        : (uint32_t)ROW_DIM_PER_BLOCK;
    const uint32_t tile_cols = is_full_attn
        ? fa_dims.hd
        : 256u;
    const uint32_t tiles_per_row = (N + tile_cols - 1u) / tile_cols;
    const uint32_t rt = blockIdx.x / tiles_per_row;
    const uint32_t ct = blockIdx.x % tiles_per_row;
    const uint32_t row_beg = rt * tile_rows;
    const uint32_t col_beg = ct * tile_cols;
    if (row_beg >= M || col_beg >= N) return;
    if (t.linear_id == 0u) atomicAdd(&witness[WITNESS_BLOCKS_RAN], 1u);

    tapid::TileCtx ctx{};
    ctx.row_beg = row_beg;
    ctx.row_end = min(row_beg + tile_rows, M);
    ctx.col_beg = col_beg;
    ctx.col_end = min(col_beg + tile_cols, N);
    ctx.K = K;
    ctx.N = N;
    ctx.in_stride     = K;
    ctx.out_stride    = N;
    ctx.weight_stride = N;
    ctx.in_[0] = in0;
    ctx.in_[1] = in1;
    ctx.wt_[0] = wt0;
    ctx.wt_[1] = wt1;
    ctx.wt_[2] = wt2;
    ctx.out_   = out;
    ctx.n_in   = n_in;
    ctx.n_wt   = n_wt;
    // This direct launcher is outside TP, matching BuildTileCtx's production
    // defaults. Zero initialization would wrongly suppress the residual.
    ctx.tp_degree_ = 1u;
    ctx.tp_rank_ = 0u;
    ctx.adds_residual_ = true;
    ctx.in_dtype = storage_dtype;
    ctx.out_dtype = storage_dtype;
    for (uint32_t i = 0u; i < MAX_JOB_WEIGHTS; i++) {
        ctx.wt_dtype[i] = storage_dtype;
    }
    ctx.stage_idx = 0u;
    ctx.params.extended.metadata = metadata;
    ctx.tl = t;

    tapid::WorkerBodyFn body = WorkerBodyFor(op);
    if (body == nullptr) {
        if (t.linear_id == 0u && blockIdx.x == 0u) witness[WITNESS_OK] = 0u;
        return;
    }
    if (!body(ctx) && t.linear_id == 0u) witness[WITNESS_OK] = 0u;
}

// ---------------------------------------------------------------------

static void* UploadStorage(const GoldenTensor& t, DType dtype) {
    void* d = nullptr;
    if (dtype == DType::F32) {
        if (cudaMalloc(&d, t.numel() * sizeof(float)) != cudaSuccess) return nullptr;
        cudaMemcpy(d, t.f32(), t.numel() * sizeof(float), cudaMemcpyHostToDevice);
        return d;
    }
    std::vector<__nv_bfloat16> rounded(t.numel());
    for (size_t i = 0u; i < rounded.size(); i++) rounded[i] = __float2bfloat16(t.f32()[i]);
    if (cudaMalloc(&d, rounded.size() * sizeof(__nv_bfloat16)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, rounded.data(), rounded.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    return d;
}

static bool RunOne(const KernelSpec& spec, const std::string& golden_dir,
                   DType storage_dtype) {
    const std::string path = golden_dir + "/" + spec.golden + ".tapidgold";
    GoldenCase c = LoadGoldenCase(path);
    if (c.tensors.empty()) {
        std::printf("  [SKIP] %-18s no golden at %s\n"
                    "         generate it:  python scripts/gen_golden.py --out tests/golden\n",
                    spec.golden, path.c_str());
        return false;
    }

    const GoldenTensor& expected = c.at(spec.out_name);
    const GoldenTensor& in0t     = c.at(spec.in_names[0]);
    const uint32_t M = (uint32_t)in0t.rows();
    const uint32_t K = (uint32_t)in0t.cols();
    const uint32_t N = (uint32_t)expected.cols();

    const void* d_in[MAX_JOB_INPUTS]  = {nullptr, nullptr};
    const void* d_wt[MAX_JOB_WEIGHTS] = {nullptr, nullptr, nullptr};
    std::vector<void*> to_free;
    for (uint8_t i = 0; i < spec.n_in; i++) {
        void* p = UploadStorage(c.at(spec.in_names[i]), storage_dtype);
        d_in[i] = p; to_free.push_back(p);
    }
    for (uint8_t i = 0; i < spec.n_wt; i++) {
        void* p = UploadStorage(c.at(spec.wt_names[i]), storage_dtype);
        d_wt[i] = p; to_free.push_back(p);
    }

    void* d_out = nullptr;
    const size_t elem_bytes = DTypeBytes(storage_dtype);
    cudaMalloc(&d_out, expected.numel() * elem_bytes);
    // Seed the output with the golden's `sink_initial` when the case has one:
    // residual-fusion kernels (DownAccum / OutProjAccum) ACCUMULATE into a sink
    // that already holds x. Zeroing here would hide an overwrite bug.
    if (c.has("sink_initial")) {
        const GoldenTensor& s = c.at("sink_initial");
        void* seeded = UploadStorage(s, storage_dtype);
        cudaMemcpy(d_out, seeded, s.numel() * elem_bytes, cudaMemcpyDeviceToDevice);
        cudaFree(seeded);
    } else {
        cudaMemset(d_out, 0, expected.numel() * elem_bytes);
    }

    uint32_t* d_witness = nullptr;
    cudaMalloc(&d_witness, WITNESS_SLOTS * sizeof(uint32_t));
    const uint32_t witness_seed[WITNESS_SLOTS] = {1u, 0u};   // ok=1 (bodies clear it), blocks_ran=0
    cudaMemcpy(d_witness, witness_seed, sizeof(witness_seed), cudaMemcpyHostToDevice);

    qwen27b::fa_e2e::Dims fa_dims{};
    const bool is_full_attn = spec.op == qwen27b::op::FullAttnPrefill &&
        qwen27b::fa_e2e::DecodeParams(spec.metadata, &fa_dims);
    const uint32_t tile_rows = is_full_attn
        ? qwen27b::fa_e2e::kQueryRowsPerBlock
        : (uint32_t)ROW_DIM_PER_BLOCK;
    const uint32_t tile_cols = is_full_attn
        ? fa_dims.hd
        : 256u;
    const uint32_t tiles_per_row = (N + tile_cols - 1u) / tile_cols;
    const uint32_t tiles_per_col = (M + tile_rows - 1u) / tile_rows;
    const dim3 grid(tiles_per_row * tiles_per_col);
    const dim3 block(ROW_DIM_PER_BLOCK / ROW_DIM_PER_THREAD,
                     COL_DIM_PER_BLOCK / COL_DIM_PER_THREAD);
    const uint32_t smem = (spec.smem_bytes != 0u) ? spec.smem_bytes : kDefaultSmemBytes;

    // Preflight the reservation against the device. The per-block limit covers
    // static + dynamic, so this is a lower bound on what will be accepted, not an
    // exact predicate — but it catches the "asked for the whole cap" mistake with
    // a message instead of a wrong answer.
    int smem_limit = 0;
    cudaDeviceGetAttribute(&smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    if (smem_limit > 0 && (int)smem > smem_limit) {
        std::printf("  [FAIL] %-18s needs %u B dynamic shared memory; device opt-in "
                    "limit is %d B per block.\n"
                    "         The persistent launch reserves %u B — a body that needs more\n"
                    "         than that cannot run in the engine either.\n",
                    spec.golden, smem, smem_limit, kDefaultSmemBytes);
        for (void* p : to_free) cudaFree(p);
        cudaFree(d_out);
        cudaFree(d_witness);
        return false;
    }

    cudaError_t attr_err = cudaFuncSetAttribute(
        RunBodyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (attr_err != cudaSuccess) {
        std::printf("  [FAIL] %-18s cannot reserve %u B dynamic shared memory: %s\n",
                    spec.golden, smem, cudaGetErrorString(attr_err));
        for (void* p : to_free) cudaFree(p);
        cudaFree(d_out);
        cudaFree(d_witness);
        return false;
    }

    RunBodyKernel<<<grid, block, smem>>>(
        spec.op, d_in[0], d_in[1], d_wt[0], d_wt[1], d_wt[2], d_out,
        storage_dtype, M, K, N, spec.n_in, spec.n_wt, spec.metadata, d_witness);

    // MUST come before the sync. A launch-CONFIGURATION error (shared memory over
    // the limit, bad block dim, no kernel image for this arch) is returned by the
    // launch itself and is NOT reported by cudaDeviceSynchronize — that call only
    // surfaces errors from kernels that actually started. Without this check the
    // kernel silently never runs and the memset-zero output goes straight to the
    // golden diff as "got 0, want <golden>".
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::printf("  [FAIL] %-18s LAUNCH FAILED: %s\n"
                    "         grid=%u block=%ux%u smem=%u B — the kernel never ran, so any\n"
                    "         value comparison below would just be reading the zeroed output.\n",
                    spec.golden, cudaGetErrorString(launch_err),
                    grid.x, block.x, block.y, smem);
        for (void* p : to_free) cudaFree(p);
        cudaFree(d_out);
        cudaFree(d_witness);
        return false;
    }

    cudaError_t err = cudaDeviceSynchronize();
    bool pass = true;
    uint32_t witness[WITNESS_SLOTS] = {0u, 0u};
    if (err == cudaSuccess) {
        cudaMemcpy(witness, d_witness, sizeof(witness), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        std::printf("  [FAIL] %-18s CUDA error: %s\n", spec.golden, cudaGetErrorString(err));
        pass = false;
    } else if (witness[WITNESS_BLOCKS_RAN] != grid.x) {
        // Launched, returned clean, but not every tile reached the body. Naming this
        // separately keeps a coverage hole from arriving as a value mismatch.
        std::printf("  [FAIL] %-18s only %u of %u blocks reached the body "
                    "(tile guard rejected the rest; M=%u N=%u)\n",
                    spec.golden, witness[WITNESS_BLOCKS_RAN], grid.x, M, N);
        pass = false;
    } else {
        if (witness[WITNESS_OK] == 0u) {
            std::printf("  [FAIL] %-18s body returned false or is NOT REGISTERED "
                        "(check REGISTER_WORKER_OP and the op id)\n", spec.golden);
            pass = false;
        } else {
            std::vector<float> got(expected.numel());
            if (storage_dtype == DType::F32) {
                cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            } else {
                std::vector<__nv_bfloat16> rounded(got.size());
                cudaMemcpy(rounded.data(), d_out, rounded.size() * sizeof(__nv_bfloat16),
                           cudaMemcpyDeviceToHost);
                for (size_t i = 0u; i < got.size(); i++) got[i] = __bfloat162float(rounded[i]);
            }
            GoldenDiff d = CompareToGolden(got.data(), expected);
            // Compare against the original F32 oracle, so this bound includes input,
            // weight, intermediate and output BF16 rounding. Keep relative error at 1%
            // while allowing one larger absolute ulp for the ~4.5-valued scale case.
            const float atol = storage_dtype == DType::BF16 ? 5.0e-2f : spec.atol;
            const float rtol = storage_dtype == DType::BF16 ? 1.0e-2f : spec.rtol;
            pass = d.Passes(atol, rtol);
            std::printf("  [%s] %-18s %s\n", pass ? "PASS" : "FAIL", spec.golden,
                        d.Describe().c_str());
            // A residual-fusion kernel that overwrites lands exactly on the
            // golden's `expected_if_overwrite_bug`. Name that failure directly.
            if (!pass && c.has("expected_if_overwrite_bug")) {
                GoldenDiff bug = CompareToGolden(got.data(), c.at("expected_if_overwrite_bug"));
                if (bug.Passes(atol, rtol)) {
                    std::printf("         >>> DIAGNOSIS: output matches the OVERWRITE BUG. "
                                "This body assigns where it must ACCUMULATE.\n"
                                "         >>> See model_spec.cuh §5 (residual convention).\n");
                }
            }
        }
    }

    for (void* p : to_free) cudaFree(p);
    cudaFree(d_out);
    cudaFree(d_witness);
    return pass;
}

int main(int argc, char** argv) {
    std::string golden_dir = "tests/golden/tiny";
    DType storage_dtype = DType::F32;
    bool require_moe_isolation = false;
    std::vector<std::string> selected;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--list") {
            for (int k = 0; k < kNumKernels; k++) std::printf("%s\n", kKernels[k].golden);
            return 0;
        }
        if (a == "--golden-dir" && i + 1 < argc) { golden_dir = argv[++i]; continue; }
        if (a == "--require-moe-isolation") { require_moe_isolation = true; continue; }
        if (a == "--storage" && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value == "f32") storage_dtype = DType::F32;
            else if (value == "bf16") storage_dtype = DType::BF16;
            else { std::printf("--storage expects f32 or bf16\n"); return 2; }
            continue;
        }
        selected.push_back(a);
    }

    if (!tapid::InitRegistries()) {
        std::printf("FATAL: tapid::InitRegistries() failed (no GPU?)\n");
        return 2;
    }

    if (require_moe_isolation) {
        // Build this existing numerical runner with both sets of mixer TUs.
        // All HF flags may be enabled: dense IDs must retain dense bodies.
        const uint16_t dense_ids[] = {64, 76, 73, 77, 74, 75, 69, 78, 70, 71, 79};
        const char* suffixes[] = {"rmsnorm", "gdn_input_proj", "gdn_conv_silu",
            "gdn_scan_prep", "gdn_scan", "gdn_gate_norm", "out_proj_accum",
            "qkv_proj", "qk_norm_rope", "full_attn_prefill", "fa_out_proj_accum"};
        const auto& registry = tapid::RegistryList();
        for (uint16_t i = 0; i < 11; ++i) {
            unsigned dense_count = 0, moe_count = 0;
            for (uint32_t j = 0; j < registry.n; ++j) {
                const auto& item = registry.items[j];
                if (item.plane != tapid::Plane::WorkerOp) continue;
                if (item.id == dense_ids[i] &&
                    std::string(item.name) == std::string("qwen27b_") + suffixes[i])
                    ++dense_count;
                if (item.id == 186 + i &&
                    std::string(item.name) == std::string("qwen35_122b_") + suffixes[i])
                    ++moe_count;
            }
            if (dense_count != 1 || moe_count != 1) {
                std::printf("FAIL: isolated registration pair %s\n", suffixes[i]);
                return 2;
            }
        }
        std::puts("PASS: 11 dense/MoE mixer pairs coexist with distinct IDs and tags");
    }

    std::printf("qwen27b_kernel_test  (goldens: %s, storage: %s)\n",
                golden_dir.c_str(), storage_dtype == DType::BF16 ? "bf16" : "f32");
    int pass = 0, fail = 0, skip = 0;
    for (int k = 0; k < kNumKernels; k++) {
        const KernelSpec& spec = kKernels[k];
        if (!selected.empty()) {
            bool want = false;
            for (const auto& s : selected) if (s == spec.golden) want = true;
            if (!want) continue;
        }
        const std::string path = golden_dir + "/" + std::string(spec.golden) + ".tapidgold";
        GoldenCase probe = LoadGoldenCase(path);
        if (probe.tensors.empty()) { RunOne(spec, golden_dir, storage_dtype); skip++; continue; }
        if (RunOne(spec, golden_dir, storage_dtype)) pass++; else fail++;
    }

    std::printf("\n%s  %d passed, %d failed, %d skipped\n",
                fail == 0 ? "ALL PASS" : "FAILED", pass, fail, skip);
    return fail == 0 ? 0 : 1;
}
