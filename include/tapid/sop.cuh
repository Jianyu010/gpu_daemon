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

#include "config.cuh"
#include "buffer_types.cuh"   // shared ABI: SOP, StageDirective, BlockClass, strategy enums
#include "tapid/registry.cuh"

// REGISTER_SOP(tag, node_kind, desc)
//   tag       — unique C identifier for this registration (macro name-mangling only)
//   node_kind — the BlockClass this SOP issues for (SopFor key)
//   desc      — a static/namespace-scope SOP descriptor (pure data, D3.1)
//
// The descriptor is host-mirrored at static-init (load-time budget/validation
// reads it) and uploaded into the device SopFor table by tapid::InitRegistries().
// Registering an SOP never edits JobIssuer: the generic driver reads the
// descriptor and its enums select prebuilt strategy hooks (closed 5a library).
#define REGISTER_SOP(tag, node_kind, desc)                                        \
    static ::tapid::Registrar _tapid_sop_reg_##tag{                              \
        ::tapid::Plane::Sop, (uint16_t)(node_kind), &(desc), sizeof(SOP),         \
        nullptr, #tag}

#endif  // TAPID_SOP_CUH
