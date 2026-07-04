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
    FuncType ft, Job* job, float* expert_head, const ThreadLayout& t)
{
    switch (ft) {
        case FuncType::MatrixSum: return MatrixSum(job, expert_head, t);
        case FuncType::ElemMul:   return ElemMul(job, expert_head, t);
        case FuncType::Gemm:      return Gemm(job, expert_head, t);
        case FuncType::Softmax:   return Softmax(job, expert_head, t);
        case FuncType::ReLU:      return ReLU(job, expert_head, t);
        case FuncType::GELU:      return GELU(job, expert_head, t);
        case FuncType::SiLU:      return SiLU(job, expert_head, t);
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
