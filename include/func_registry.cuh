#ifndef FUNC_REGISTRY_CUH
#define FUNC_REGISTRY_CUH

// Worker-side dispatch table.
// PersistentCore calls WorkerDispatch(job.func_type, ...) instead of a hardcoded kernel.
// Adding a new FuncType requires:
//   1. Add the enumerator to FuncType in buffer_types.cuh
//   2. Implement the kernel in src/kernels/
//   3. Declare it in include/kernels/
//   4. Add a case here
//   5. Recompile

#include "buffer_types.cuh"
#include "auxiliary.cuh"
#include "sop_registry.cuh"      // SOP/WorkerOP descriptor tables + Tier-2 body fallback
#include "tapid/worker_op.cuh"   // TileCtx + BuildTileCtx (core wrapper half)
#include "kernels/matrix_sum.cuh"
#include "kernels/elem_mul.cuh"
#include "kernels/gemm.cuh"
#include "kernels/softmax.cuh"
#include "kernels/activations.cuh"

__device__ __forceinline__ bool WorkerDispatch(
    FuncType ft, Job* job, void* expert_head, const ThreadLayout& t)
{
    // Tier-1 kernels stay FP32-ONLY (#71). They bypass TileCtx entirely — raw Job* plus a
    // weight head — and read job->in[0]/output as float* too, so migrating them buys nothing
    // until a non-FP32 caller exists. New dtypes go through the Tier-2 REGISTER_WORKER_OP
    // path below, which has the tags.
    //
    // Now that Job carries dtypes, refuse rather than reinterpret: a non-F32 operand reaching
    // one of these would be read as float and produce silent garbage. Returning false leaves
    // the job unfinished, which the scoreboard already surfaces.
    bool tier1_weights_f32 = true;
    if (job != nullptr) {
        for (uint32_t i = 0; i < job->n_wt; i++) {
            tier1_weights_f32 = tier1_weights_f32 && job->wt_dtype[i] == DType::F32;
        }
    }
    const bool tier1_f32 = (job == nullptr) ||
                           (job->in_dtype == DType::F32 && tier1_weights_f32 &&
                            job->out_dtype == DType::F32);
    float* wt_f32 = static_cast<float*>(expert_head);
    switch (ft) {
        case FuncType::MatrixSum: return tier1_f32 && MatrixSum(job, wt_f32, t);
        case FuncType::ElemMul:   return tier1_f32 && ElemMul(job, wt_f32, t);
        case FuncType::Gemm:      return tier1_f32 && Gemm(job, wt_f32, t);
        case FuncType::Softmax:   return tier1_f32 && Softmax(job, wt_f32, t);
        case FuncType::ReLU:      return tier1_f32 && ReLU(job, wt_f32, t);
        case FuncType::GELU:      return tier1_f32 && GELU(job, wt_f32, t);
        case FuncType::SiLU:      return tier1_f32 && SiLU(job, wt_f32, t);
        default: {
            // Step-4 ABI path: Tier-2 fallback for REGISTER_WORKER_OP bodies not in
            // the Tier-1 switch above. A drop-in op runs through PersistentCore without
            // editing this file. The wrapper half (BuildTileCtx) materializes the body's
            // view from the pre-stamped Job; the body decodes nothing (DESIGN_step4 §3).
            // Existing ops keep the switch: no indirect call on the legacy hot path (D4.1).
            tapid::WorkerBodyFn body = WorkerBodyFor(ft);
            if (body == nullptr) return false;
            WorkerDescLookup dl = WorkerDescFor(ft);
            tapid::TileCtx ctx = BuildTileCtx(*job, t, dl.available ? dl.desc : nullptr);
            return body(ctx);
        }
    }
}

#endif // FUNC_REGISTRY_CUH
