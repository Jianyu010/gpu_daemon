// step6p5_layer_shape.cu — Phase 5a · Step 6.5 SDK-only layer-shape TU
// (DESIGN_step6p5 §2.1 / IMPLEMENT_step6p5 §2 D5).
//
// A developer TU includes ONLY tapid/layer_shape.cuh (plus the sibling public
// helper step6p5_vocabulary.cuh). It registers ONE topology-class template
// (ShapeStep6p5Pipeline) that emits the Step-6.5 test pipeline fragment:
//
//   affine -> multi_affine -> route -> dev_weighted -> combine
//
// load_model concatenates this body per repeat, patches layer_idx + next_pc to
// absolute indices, and appends the terminal tail (Step6p5Terminal) as a
// separate FlatTail section. The body MUST NOT self-mark any step terminal
// (load_model owns the terminal). The budget callback returns per-fragment
// boundary demand (D6.10 — declarative in 5a; load_model + the suffix-max pass
// own the global reserve_peak).

#include "tapid/layer_shape.cuh"

#include "step6p5_vocabulary.cuh"

namespace {

using step6p5_ids::Affine;
using step6p5_ids::MultiAffine;
using step6p5_ids::Route;
using step6p5_ids::DevWeighted;
using step6p5_ids::Combine;

// Body: emit the 5-step per-layer fragment. The route/dev_weighted/combine
// stages form the local dispatch+work+gather chain (mask = 1<<0, one
// contributor); the cross-device flavor is a follow-up slice that will read
// Step6p5Params.route_mask to switch node_kinds — reserved here so the
// vocabulary need not renumber.
uint8_t Step6p5Body(const void* params, const tapid::Placement& placement,
                    Step* out_steps, uint8_t cap)
{
    const step6p5_ids::Step6p5Params* p =
        static_cast<const step6p5_ids::Step6p5Params*>(params);
    if (p == nullptr || cap < 5u) return 0u;
    (void)placement;
    (void)p;   // local flavor: SOPs carry the mask/expected_static; params validated non-null

    const BlockClass kinds[5] = {Affine, MultiAffine, Route, DevWeighted, Combine};
    for (uint8_t i = 0u; i < 5u; i++) {
        Step st{};
        st.node_kind = kinds[i];
        st.layer_idx = 0u;       // load_model patches this per repeat
        st.next_pc   = 0u;       // load_model patches this to absolute indices
        st.flags     = 0u;       // bodies must NOT self-mark terminal
        out_steps[i] = st;
    }
    return 5u;
}

// Budget: per-fragment boundary demand (D6.10). 5a: declarative — recv-ring
// depth is compile-time (N_RECV_RING_DEPTH); load_model reads these for
// validation but does not resize runtime tables. The global reserve_peak
// suffix-max is computed inside ValidateAndUnrollProgram during the
// load_model-issued set_program call, NOT here.
tapid::BoundaryBudget Step6p5Budget(const void* params, const tapid::Placement& placement)
{
    const step6p5_ids::Step6p5Params* p =
        static_cast<const step6p5_ids::Step6p5Params*>(params);
    tapid::BoundaryBudget b{};
    if (p == nullptr) return b;
    (void)placement;
    b.dispatch_recv_ring_depth   = 1u;   // local flavor: one destination
    b.combine_recv_ring_depth    = 1u;   // local flavor: one contributor
    b.carve_out_slabs            = 0u;
    b.declared_reserve_peak_hint = 2u;   // per-fragment view; load_model owns the global suffix-max
    return b;
}

}  // namespace

REGISTER_LAYER_SHAPE(step6p5_pipeline, step6p5_ids::ShapeStep6p5Pipeline,
                     Step6p5Body, Step6p5Budget);
