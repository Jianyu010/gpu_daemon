#ifndef STEP6P5_VOCABULARY_CUH
#define STEP6P5_VOCABULARY_CUH
//
// step6p5_vocabulary.cuh — shared id space for the Step-6.5 SDK-only developer
// directory (DESIGN_step6p5 §2.1 / IMPLEMENT_step6p5 §2 D2-D5).
//
// This is a PUBLIC HELPER header local to the developer directory (DESIGN_step6p5
// §2.1: "explicit public helper headers" are permitted). It defines ONLY the
// Step-6.5 id constants (raw casts into the shared BlockClass / FuncType /
// CoordType / ConditionType / SignalId / LayerShapeId keyspaces) so the four
// developer TUs (workerops / sops / coord / layer_shape) agree on the same
// vocabulary without any of them naming a private core header. It includes one
// public tapid header (tapid/layer_shape.cuh) which transitively pulls the
// shared ABI (buffer_types.cuh) + compile-time config (config.cuh) that the id
// casts are bounded by; no scheduler/daemon/registry-storage header is named.
//
// Id ranges are chosen to avoid collisions when the developer TUs are linked
// into the same binary as the in-tree builtins (sops_builtin.cu registers
// BlockClass 0-2 / FuncType 0-9) and the production coordination vocabulary
// (CoordType::ExpertShare=0, ConditionType::ExpertHotspot=0,
// SignalId::ExpertShareDma=0). The Step-6.5 range starts at 0x28 (40) for node
// kinds, 20 for WorkerOPs (bounded by MAX_WORKER_OP=32), and 21 for
// coordination — all below their config caps (MAX_BLOCK_CLASS=64,
// MAX_WORKER_OP=32, MAX_COORD_TYPE=32, MAX_CONDITION_TYPE=32, MAX_HOST_SIGNAL=16).
//
// Bring-up scoping (recorded in PROGRESS_step6p5):
//  - The first landing ships a LOCAL pipeline flavor (route mask = 1<<0; one
//    contributing device). The cross-device flavor (mask = all devices, multi-
//    contributor combine, route-back hop) is a follow-up slice that reuses the
//    same vocabulary; its ids are reserved here so the second slice needs no
//    id renumbering.
//  - WeightedProject (real matvec over WeightPool-bound weights) is deferred:
//    the production checkpoint/tensor loader is a Phase-5.2 item and
//    WeightSource::DenseWeight binding is not yet exercised by any SDK-only TU.
//    The first landing uses weight-free scalar transforms with distinct per-OP
//    constants so the CPU oracle stays exact and reordering/misroute still fail.
//
#include "tapid/layer_shape.cuh"   // LayerShapeId + transitively buffer_types.cuh / config.cuh
#include "tapid/worker_op.cuh"     // KernelDescriptor (shared by workerops + sops TUs)
#include "tapid/sop.cuh"           // SOP/StageDirective (shared by sops TU)

// ---- Shared descriptors + param builders ----
// Host-only constexpr/inline so both the WorkerOP TU (REGISTER_WORKER_OP needs
// a KernelDescriptor) and the SOP TU (SOP descriptors need KernelParams) see the
// same shapes without re-declaring. No device symbol, no ODR clash.
namespace step6p5_params {

// Identity dim rule: rows = tile_m ? tile_m : runtime M; cols = inner_K = tile_k.
// The test vocabulary fixes cols at 64 (a test profile, not a model dim leak:
// the harness matches it). n_weights=0 for every landed OP (weight-free first
// landing; WeightedProject deferred to Phase 5.2).
inline constexpr uint32_t kCols = 64u;

constexpr tapid::KernelDescriptor UNARY_ROW{
    1u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};
constexpr tapid::KernelDescriptor BINARY_ROW{
    2u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::Identity};
constexpr tapid::KernelDescriptor UNARY_TILELOCAL{
    1u, 0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity};

inline KernelParams identity_params() {
    KernelParams p{};
    p.gemm.tile_m = 0u;       // runtime rows from the block (token_row_n)
    p.gemm.tile_n = kCols;
    p.gemm.tile_k = kCols;
    p.gemm.split_k = 0u;
    return p;
}

// Route params: the device bitmask is stamped per-SOP at descriptor build time
// (local flavor = 1u<<0). The body reads it back from ctx.params.gemm.split_k.
inline KernelParams route_params(uint32_t device_mask) {
    KernelParams p = identity_params();
    p.gemm.split_k = device_mask;
    return p;
}

inline KernelParams affine_params()      { return identity_params(); }
inline KernelParams route_params_local() { return route_params(1u << 0); }
inline KernelParams devtag_params()      { return identity_params(); }
inline KernelParams combine_params()     { return identity_params(); }
inline KernelParams terminal_params()    { return identity_params(); }

}  // namespace step6p5_params

namespace step6p5_ids {

// ---- Pipeline node kinds (BlockClass; SOP keyspace) ----
constexpr BlockClass Affine       = (BlockClass)40;  // single-stage exact affine
constexpr BlockClass MultiAffine  = (BlockClass)41;  // two-stage affine (RowStripe + FullBarrier)
constexpr BlockClass Route        = (BlockClass)42;  // BulkByDevice route by mask (local flavor)
constexpr BlockClass DevWeighted  = (BlockClass)43;  // device-distinct weighted tag
constexpr BlockClass Combine      = (BlockClass)44;  // per-sequence sum combine
constexpr BlockClass Terminal     = (BlockClass)45;  // terminal pass-through (load_model appends)

// ---- WorkerOP ids (FuncType) ----
// Bounded by MAX_WORKER_OP = 32 (config.cuh), so the Step-6.5 range stays in
// 20-29: clear of the in-tree builtins (0-9) and the Step-4.5 wheel_e2e
// vocabulary (10-18, not linked into this binary but reserved for safety).
constexpr FuncType FnAffineExact  = (FuncType)20;    // out = 3*in + (stage_idx+1)
constexpr FuncType FnRouteBySeq   = (FuncType)21;    // masked BulkByDevice row emit
constexpr FuncType FnDeviceTag    = (FuncType)22;    // out = in + 1000*(device_id+1)
constexpr FuncType FnCombineBySeq = (FuncType)23;    // out = in0 + in1 (binary sum)
constexpr FuncType FnTerminalPass = (FuncType)24;    // out = in + 1

// ---- Coordination vocabulary ----
constexpr ConditionType CondPersistent = (ConditionType)21;  // persistent DirectWriteIntent protocol
constexpr ConditionType CondOneShot    = (ConditionType)22;  // one-shot self-reclaiming protocol
constexpr CoordType     CoordPersistent = (CoordType)21;
constexpr CoordType     CoordOneShot    = (CoordType)22;
constexpr uint16_t      SignalStep6p5   = 11;        // host-signal id (Immediate, no-op handler)

// ---- Layer-shape template id (project/test range starts at 0x100) ----
constexpr tapid::LayerShapeId ShapeStep6p5Pipeline =
    (tapid::LayerShapeId)0x0101;                     // distinct from TestLinearLayer (0x0100)

// ---- Layer-shape params (passed by const void* through the body/budget fns) ----
struct Step6p5Params {
    uint32_t route_mask;   // device bitmask for the route SOP (local: 1u<<0)
    uint16_t combine_k;    // expected contributors for the combine SOP (local: 1)
};

}  // namespace step6p5_ids

#endif  // STEP6P5_VOCABULARY_CUH
