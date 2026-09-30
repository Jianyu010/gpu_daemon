#ifndef TAPID_SOP_CUH
#define TAPID_SOP_CUH

// ====================================================================
// tapid/sop.cuh — public Job Handling SDK surface (Step 6 §2.2, pulled
// forward by Step 3).
//
// A developer TU includes ONLY tapid/*.cuh, defines a static SOP
// descriptor, and registers it with REGISTER_SOP. It must NOT include
// private scheduler / scoreboard / queue / pool headers; private table
// population is an implementation detail behind the macro.
//
// Bring-up note: the SOP descriptor types currently live in the shared
// ABI header (buffer_types.cuh — the IMPLEMENT_step3 §1 "private-
// compatible location"); Step 6 may carve them into a tapid-owned types
// header without changing this authoring surface.
// ====================================================================

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"   // shared ABI: SOP, StageDirective, BlockClass, strategy enums
#include "tapid/registry.cuh"
#include "tapid/tiling.cuh"

// The legacy per-tile geometry plane that PR #183 renamed rather than removed
// (the static tile-plan struct, its decoded-tile view, the 2-D rectangular
// planner, the topology validator and the compat geometry helpers) is gone.
// Production tiling is TileQuery/TileChoice/SopTiling (tapid/tiling.cuh)
// realized by RuntimeStageShape/StageJobRect (tapid/stage_tiling.cuh); this
// header now carries only the SOP registration surface.

// REGISTER_SOP(tag, node_kind, desc)
//   tag       — unique C identifier for this registration (macro name-mangling only)
//   node_kind — the BlockClass this SOP issues for (SopFor key)
//   desc      — a static/namespace-scope SOP descriptor (pure data, D3.1)
//
// The descriptor is host-mirrored at static-init (load-time budget/validation
// reads it) and uploaded into the device SopFor table by tapid::InitRegistries().
// Registering an SOP never edits JobIssuer: the generic driver reads the
// descriptor, then invokes the independently registered strategy selected by
// each StageDirective.
#define REGISTER_SOP(tag, node_kind, desc)                                        \
    static ::tapid::Registrar _tapid_sop_reg_##tag{                              \
        ::tapid::Plane::Sop, (uint16_t)(node_kind), &(desc), sizeof(SOP),         \
        nullptr, #tag}

// REGISTER_SOP_VARIANT(tag, logical_kind, tp_degree, variant_kind)  (issue #187)
//
// Maps a LOGICAL node kind under a given TP degree to the BlockClass of its
// registered TP-variant SOP. The variant SOP must ALSO be registered with the
// ordinary REGISTER_SOP under `variant_kind`. LowerProgram replaces the logical
// kind with variant_kind when the plan's tp_degree matches. tp_degree==1 is the
// base SOP and is never registered. The mapping is uploaded to the device like
// g_sop_table, so device-side unroll/lowering sees the same table.
#define REGISTER_SOP_VARIANT(tag, logical_kind, tp_degree, variant_kind)           \
    static ::tapid::SopVariantRef _tapid_sop_var_desc_##tag{                      \
        (uint16_t)(logical_kind), (uint8_t)(tp_degree), 0u, (uint16_t)(variant_kind)}; \
    static ::tapid::Registrar _tapid_sop_var_reg_##tag{                           \
        ::tapid::Plane::SopVariant, (uint16_t)(logical_kind),                     \
        &_tapid_sop_var_desc_##tag, sizeof(::tapid::SopVariantRef),               \
        nullptr, #tag}

// REGISTER_SOP_TILING(tag, node_kind, stage_fn...)
//
// One __host__ __device__ policy per SOP stage.  The host descriptor is used
// by load-time validation; the device descriptor is fetched from a CUDA symbol
// so its function pointers are valid in device code.
#define TAPID_SOP_TILING_NARG_IMPL(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,N,...) N
#define TAPID_SOP_TILING_NARG(...)                                                \
    TAPID_SOP_TILING_NARG_IMPL(__VA_ARGS__,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)
#define REGISTER_SOP_TILING(tag, node_kind, ...)                                  \
    __device__ ::tapid::SopTiling _tapid_sop_tiling_dev_##tag{                   \
        TAPID_SOP_TILING_NARG(__VA_ARGS__), 0u, {__VA_ARGS__}};                  \
    static bool _tapid_sop_tiling_fetch_##tag(void* out, size_t bytes) {         \
        return cudaMemcpyFromSymbol(                                              \
                   out, _tapid_sop_tiling_dev_##tag, bytes) == cudaSuccess;       \
    }                                                                             \
    static const ::tapid::SopTiling _tapid_sop_tiling_desc_##tag{                \
        TAPID_SOP_TILING_NARG(__VA_ARGS__), 0u, {__VA_ARGS__}};                  \
    static ::tapid::Registrar _tapid_sop_tiling_reg_##tag{                       \
        ::tapid::Plane::SopTiling, (uint16_t)(node_kind),                        \
        &_tapid_sop_tiling_desc_##tag, sizeof(::tapid::SopTiling),               \
        &_tapid_sop_tiling_fetch_##tag, #tag}

#endif  // TAPID_SOP_CUH
