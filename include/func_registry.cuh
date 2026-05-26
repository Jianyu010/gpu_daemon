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
        default:                  return false;
    }
}

// Compile-time registration placeholder.
// Phase 2 will expand this into a real macro-based table.
#define REGISTER_WORKER(ft, fn) // expands to a case in WorkerDispatch

#endif // FUNC_REGISTRY_CUH
