#ifndef FUNC_REGISTRY_CUH
#define FUNC_REGISTRY_CUH

// Worker-side dispatch.
// PersistentCore calls WorkerDispatch(job.func_type, ...) instead of a hardcoded kernel.
// Every op — the in-tree builtins included — is a REGISTER_WORKER_OP body looked up by
// id in the registered body table. Adding an op never edits this file: write the body,
// register it with REGISTER_WORKER_OP in its own TU, and link that TU.

#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"
#include "core/shared/sop_registry.cuh"      // SOP/WorkerOP descriptor + body tables
#include "tapid/worker_op.cuh"   // TileCtx + BuildTileCtx (core wrapper half)

__device__ __forceinline__ bool WorkerDispatch(
    FuncType ft, Job* job, const ThreadLayout& t)
{
    // Step-4 ABI path. The wrapper half (BuildTileCtx) materializes the body's view from
    // the pre-stamped Job; the body decodes nothing (DESIGN_step4 §3). An unregistered id
    // has no body and fails the job explicitly. Dtype policy lives in each body: the FP32
    // builtins refuse a non-F32 operand through TileCtx's guarded accessors.
    tapid::WorkerBodyFn body = WorkerBodyFor(ft);
    if (body == nullptr) return false;
    WorkerDescLookup dl = WorkerDescFor(ft);
    tapid::TileCtx ctx = BuildTileCtx(*job, t, dl.available ? dl.desc : nullptr);
    return body(ctx);
}

#endif // FUNC_REGISTRY_CUH
