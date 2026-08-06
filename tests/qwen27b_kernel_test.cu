// tests/qwen27b_kernel_test.cu — golden-driven WorkerOP runner for the
// Qwen3.6-27B port.
//
//   ./build/qwen27b_kernel_test              # every registered kernel
//   ./build/qwen27b_kernel_test rmsnorm      # one kernel
//   ./build/qwen27b_kernel_test --list
//   ./build/qwen27b_kernel_test --golden-dir golden/real rmsnorm
//
// For each kernel: load its `.tapidgold` case, upload the named tensors, launch
// the registered body through a generic TileCtx, download, diff against the
// golden, print. Exit 0 iff every selected kernel passes.
//
// TO ADD YOUR KERNEL: append one row to kKernels[] below. Nothing else.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "config.cuh"
#include "buffer_types.cuh"
#include "auxiliary.cuh"
#include "func_registry.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"
#include "models/golden_loader.cuh"

using namespace tapid_golden;

// ---------------------------------------------------------------------
// Kernel table — the ONLY thing you edit to add a kernel.
//
//   golden      case name; must match golden/<tier>/<name>.tapidgold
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
};

static const KernelSpec kKernels[] = {
    // -------- harness template; proves the toolchain works --------
    {"example_scale", qwen27b::op::ExampleScale, 1, 1,
     {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},

    // -------- Intern B --------
    // {"rmsnorm", qwen27b::op::RmsNorm, 1, 1,
    //  {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    // {"dense_gemm", qwen27b::op::DenseGemm, 1, 1,
    //  {"x", nullptr}, {"w_kmajor", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    // Live: FuncType::GateUpSwiGLU is already implemented and registered in tapid
    // (src/kernels/expert_ffn.cu), and this golden was generated for exactly it --
    // ref_gate_up_swiglu is SiLU(x @ wg_kmajor) * (x @ wu_kmajor), and wg_kmajor is
    // [K,N] row-major, which is the layout the body indexes. No dev kernel needed.
    {"gateup_swiglu", FuncType::GateUpSwiGLU, 1, 2,
     {"x", nullptr}, {"wg_kmajor", "wu_kmajor", nullptr}, "expected", 1e-4f, 1e-4f},
    // Residual carrier: in(1) is the SOP source. BLOCKED on
    // issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68) -- do not uncomment until that lands.
    // {"down_accum", qwen27b::op::DownAccum, 2, 1,
    //  {"h", "residual"}, {"wd_kmajor", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},

    // -------- Intern A --------
    // {"gdn_conv_silu", qwen27b::op::GdnConvSiLU, 1, 1,
    //  {"x", nullptr}, {"conv_weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
    // {"gdn_gate_norm", qwen27b::op::GdnGateNorm, 2, 1,
    //  {"scan_out", "z"}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
};

static constexpr int kNumKernels = (int)(sizeof(kKernels) / sizeof(kKernels[0]));

// ---------------------------------------------------------------------
// Generic launcher. Builds a TileCtx by hand (the same shape BuildTileCtx
// produces) and calls the registered body. Deliberately NOT the scheduler: a
// kernel test must fail for kernel reasons only.
// ---------------------------------------------------------------------

__global__ void RunBodyKernel(FuncType op,
                              const float* in0, const float* in1,
                              const float* wt0, const float* wt1, const float* wt2,
                              float* out,
                              uint32_t M, uint32_t K, uint32_t N,
                              uint8_t n_in, uint8_t n_wt,
                              uint32_t* ok_flag)
{
    const ThreadLayout t = LinearThreadLayout();

    const uint32_t tiles_per_row = (N + COL_DIM_PER_BLOCK - 1u) / COL_DIM_PER_BLOCK;
    const uint32_t rt = blockIdx.x / tiles_per_row;
    const uint32_t ct = blockIdx.x % tiles_per_row;
    const uint32_t row_beg = rt * (uint32_t)ROW_DIM_PER_BLOCK;
    const uint32_t col_beg = ct * (uint32_t)COL_DIM_PER_BLOCK;
    if (row_beg >= M || col_beg >= N) return;

    tapid::TileCtx ctx{};
    ctx.row_beg = row_beg;
    ctx.row_end = min(row_beg + (uint32_t)ROW_DIM_PER_BLOCK, M);
    ctx.col_beg = col_beg;
    ctx.col_end = min(col_beg + (uint32_t)COL_DIM_PER_BLOCK, N);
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
    ctx.stage_idx = 0u;
    ctx.tl = t;

    tapid::WorkerBodyFn body = WorkerBodyFor(op);
    if (body == nullptr) {
        if (t.linear_id == 0u && blockIdx.x == 0u) *ok_flag = 0u;
        return;
    }
    if (!body(ctx) && t.linear_id == 0u) *ok_flag = 0u;
}

// ---------------------------------------------------------------------

static float* UploadF32(const GoldenTensor& t) {
    float* d = nullptr;
    if (cudaMalloc(&d, t.numel() * sizeof(float)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, t.f32(), t.numel() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

static bool RunOne(const KernelSpec& spec, const std::string& golden_dir) {
    const std::string path = golden_dir + "/" + spec.golden + ".tapidgold";
    GoldenCase c = LoadGoldenCase(path);
    if (c.tensors.empty()) {
        std::printf("  [SKIP] %-18s no golden at %s\n"
                    "         generate it:  python scripts/gen_golden.py --out golden\n",
                    spec.golden, path.c_str());
        return false;
    }

    const GoldenTensor& expected = c.at(spec.out_name);
    const GoldenTensor& in0t     = c.at(spec.in_names[0]);
    const uint32_t M = (uint32_t)in0t.rows();
    const uint32_t K = (uint32_t)in0t.cols();
    const uint32_t N = (uint32_t)expected.cols();

    const float* d_in[MAX_JOB_INPUTS]  = {nullptr, nullptr};
    const float* d_wt[MAX_JOB_WEIGHTS] = {nullptr, nullptr, nullptr};
    std::vector<float*> to_free;
    for (uint8_t i = 0; i < spec.n_in; i++) {
        float* p = UploadF32(c.at(spec.in_names[i]));
        d_in[i] = p; to_free.push_back(p);
    }
    for (uint8_t i = 0; i < spec.n_wt; i++) {
        float* p = UploadF32(c.at(spec.wt_names[i]));
        d_wt[i] = p; to_free.push_back(p);
    }

    float* d_out = nullptr;
    cudaMalloc(&d_out, expected.numel() * sizeof(float));
    // Seed the output with the golden's `sink_initial` when the case has one:
    // residual-fusion kernels (DownAccum / OutProjAccum) ACCUMULATE into a sink
    // that already holds x. Zeroing here would hide an overwrite bug.
    if (c.has("sink_initial")) {
        const GoldenTensor& s = c.at("sink_initial");
        cudaMemcpy(d_out, s.f32(), s.numel() * sizeof(float), cudaMemcpyHostToDevice);
    } else {
        cudaMemset(d_out, 0, expected.numel() * sizeof(float));
    }

    uint32_t* d_ok = nullptr;
    cudaMalloc(&d_ok, sizeof(uint32_t));
    const uint32_t one = 1u;
    cudaMemcpy(d_ok, &one, sizeof(uint32_t), cudaMemcpyHostToDevice);

    const uint32_t tiles_per_row = (N + COL_DIM_PER_BLOCK - 1u) / COL_DIM_PER_BLOCK;
    const uint32_t tiles_per_col = (M + ROW_DIM_PER_BLOCK - 1u) / ROW_DIM_PER_BLOCK;
    const dim3 grid(tiles_per_row * tiles_per_col);
    const dim3 block(ROW_DIM_PER_BLOCK / ROW_DIM_PER_THREAD,
                     COL_DIM_PER_BLOCK / COL_DIM_PER_THREAD);

    RunBodyKernel<<<grid, block, 48 * 1024>>>(
        spec.op, d_in[0], d_in[1], d_wt[0], d_wt[1], d_wt[2], d_out,
        M, K, N, spec.n_in, spec.n_wt, d_ok);

    cudaError_t err = cudaDeviceSynchronize();
    bool pass = true;
    if (err != cudaSuccess) {
        std::printf("  [FAIL] %-18s CUDA error: %s\n", spec.golden, cudaGetErrorString(err));
        pass = false;
    } else {
        uint32_t ok = 0;
        cudaMemcpy(&ok, d_ok, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (ok == 0u) {
            std::printf("  [FAIL] %-18s body returned false or is NOT REGISTERED "
                        "(check REGISTER_WORKER_OP and the op id)\n", spec.golden);
            pass = false;
        } else {
            std::vector<float> got(expected.numel());
            cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            GoldenDiff d = CompareToGolden(got.data(), expected);
            pass = d.Passes(spec.atol, spec.rtol);
            std::printf("  [%s] %-18s %s\n", pass ? "PASS" : "FAIL", spec.golden,
                        d.Describe().c_str());
            // A residual-fusion kernel that overwrites lands exactly on the
            // golden's `expected_if_overwrite_bug`. Name that failure directly.
            if (!pass && c.has("expected_if_overwrite_bug")) {
                GoldenDiff bug = CompareToGolden(got.data(), c.at("expected_if_overwrite_bug"));
                if (bug.Passes(spec.atol, spec.rtol)) {
                    std::printf("         >>> DIAGNOSIS: output matches the OVERWRITE BUG. "
                                "This body assigns where it must ACCUMULATE.\n"
                                "         >>> See qwen27b_contract.cuh §5 (residual convention).\n");
                }
            }
        }
    }

    for (float* p : to_free) cudaFree(p);
    cudaFree(d_out);
    cudaFree(d_ok);
    return pass;
}

int main(int argc, char** argv) {
    std::string golden_dir = "golden/tiny";
    std::vector<std::string> selected;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--list") {
            for (int k = 0; k < kNumKernels; k++) std::printf("%s\n", kKernels[k].golden);
            return 0;
        }
        if (a == "--golden-dir" && i + 1 < argc) { golden_dir = argv[++i]; continue; }
        selected.push_back(a);
    }

    if (!tapid::InitRegistries()) {
        std::printf("FATAL: tapid::InitRegistries() failed (no GPU?)\n");
        return 2;
    }

    std::printf("qwen27b_kernel_test  (goldens: %s)\n", golden_dir.c_str());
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
        if (probe.tensors.empty()) { RunOne(spec, golden_dir); skip++; continue; }
        if (RunOne(spec, golden_dir)) pass++; else fail++;
    }

    std::printf("\n%s  %d passed, %d failed, %d skipped\n",
                fail == 0 ? "ALL PASS" : "FAILED", pass, fail, skip);
    return fail == 0 ? 0 : 1;
}
