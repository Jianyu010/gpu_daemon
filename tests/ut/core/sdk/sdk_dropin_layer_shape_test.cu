// sdk_dropin_layer_shape_test.cu — Phase 5a Step 6 SDK drop-in gate (DESIGN §5).
//
// A BRAND-NEW developer TU includes ONLY tapid/layer_shape.cuh (plus standard
// headers), registers a topology-class template via REGISTER_LAYER_SHAPE, and a
// manifest referencing it by id produces a valid steps[] fragment + per-fragment
// BoundaryBudget without editing load_model. This test proves the public
// layer-shape SDK surface is header-only-clean (the boundary lint gate enforces
// no private core header include) and that registration + lookup + the
// body/budget callbacks work end-to-end on the host.
//
// The global reserve_peak[] suffix-max assertion (D6.10 — load_model computes it
// after concatenation, not inside a fragment callback) lives in
// runtime_api_test.cu, which has a running scheduler; this drop-in test stays
// host-only (no GPU, no HostScheduler) and proves the FRAGMENT contract only.
//
// Build: single-shot nvcc with src/core/host_side/tapid_layer_shape.cu (the
// g_layer_shapes table owner). No daemon objects, no GPU launch.

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "tapid/layer_shape.cuh"   // the ONLY tapid header this TU includes
#include "tests/st/core/sop_test_ids.cuh"          // fixture-only node-kind ids

namespace {

struct TestLinearParams {
    uint32_t n_nodes;          // steps in the per-layer body
    uint16_t node_kind_a;      // first node kind (BlockClass as uint16)
    uint16_t node_kind_b;      // second node kind (alternated)
};

// Body: emit a small alternating two-node linear layer body. The 5a slice uses
// sop_test_node::TestA / TestB (fixture kinds) so the fragment is loadable
// by a binary that registers those SOPs (runtime_api_test does).
uint8_t TestLinearBody(const void* params, const tapid::Placement& placement,
                       Step* out_steps, uint8_t cap)
{
    const TestLinearParams* p = static_cast<const TestLinearParams*>(params);
    if (p == nullptr || p->n_nodes == 0u || p->n_nodes > (uint32_t)cap) return 0u;
    (void)placement;
    for (uint32_t i = 0u; i < p->n_nodes; i++) {
        Step st{};
        st.node_kind = (i % 2u == 0u) ? (BlockClass)p->node_kind_a : (BlockClass)p->node_kind_b;
        st.layer_idx = 0u;       // load_model patches this per repeat
        st.next_pc   = 0u;       // load_model patches this to absolute indices
        st.flags     = 0u;       // bodies must NOT self-mark terminal
        out_steps[i] = st;
    }
    return (uint8_t)p->n_nodes;
}

tapid::BoundaryBudget TestLinearBudget(const void* params, const tapid::Placement& placement)
{
    const TestLinearParams* p = static_cast<const TestLinearParams*>(params);
    tapid::BoundaryBudget b{};
    if (p == nullptr) return b;
    (void)placement;
    // 5a: declarative (recv-ring depth is compile-time N_RECV_RING_DEPTH). The
    // template still owns these fields so 5b can promote them to runtime sizing.
    b.dispatch_recv_ring_depth   = 1u;
    b.combine_recv_ring_depth    = 1u;
    b.carve_out_slabs            = 0u;
    b.declared_reserve_peak_hint = 2u;   // per-fragment view; load_model owns the global suffix-max
    return b;
}

}  // namespace

REGISTER_LAYER_SHAPE(test_linear_layer,
                     tapid::LayerShapeId::TestLinearLayer,
                     TestLinearBody,
                     TestLinearBudget);

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

int main()
{
    std::printf("sdk_dropin_layer_shape_test:\n");

    // L1: lookup succeeds for the registered template; name is set.
    const tapid::LayerShapeEntry* e = tapid::LookupLayerShape(tapid::LayerShapeId::TestLinearLayer);
    report("L1 LookupLayerShape(TestLinearLayer) found", e != nullptr);
    report("L1 entry.name set", e != nullptr && e->name != nullptr &&
           std::strcmp(e->name ? e->name : "", "test_linear_layer") == 0);
    report("L1 entry.body non-null", e != nullptr && e->body != nullptr);
    report("L1 entry.budget non-null", e != nullptr && e->budget != nullptr);

    // L2: missing template (unregistered id) returns nullptr.
    report("L2 LookupLayerShape(Invalid) is null",
           tapid::LookupLayerShape(tapid::LayerShapeId::Invalid) == nullptr);
    report("L2 LookupLayerShape(unregistered) is null",
           tapid::LookupLayerShape((tapid::LayerShapeId)0x0FFF) == nullptr);

    // L3: body emits the declared fragment shape with NO terminal flag (load_model
    // owns the terminal). The body must not self-mark terminal.
    TestLinearParams params{3u, (uint16_t)sop_test_node::TestA, (uint16_t)sop_test_node::TestB};
    tapid::Placement placement{(uint32_t)MAX_DEVICES, (uint32_t)N_LOCAL_EXPERT_PER_DEVICE};
    Step steps[7] = {};
    uint8_t n = 0u;
    if (e != nullptr) n = e->body(&params, placement, steps, 7u);
    report("L3 body returned count=3", n == 3u);
    bool shape_ok = true;
    for (uint8_t i = 0u; i < n; i++) {
        if ((steps[i].flags & STEP_FLAG_TERMINAL) != 0u) shape_ok = false;   // bodies never self-mark
    }
    report("L3 no body step carries STEP_FLAG_TERMINAL", shape_ok);
    bool kinds_ok = (n >= 2u) &&
                    (uint16_t)steps[0].node_kind == (uint16_t)sop_test_node::TestA &&
                    (uint16_t)steps[1].node_kind == (uint16_t)sop_test_node::TestB;
    report("L3 body node_kinds alternate TestA/TestB", kinds_ok);

    // L4: budget callback returns per-fragment demand (D6.10 — per-fragment, not global).
    tapid::BoundaryBudget bb{};
    if (e != nullptr) bb = e->budget(&params, placement);
    report("L4 budget.dispatch_recv_ring_depth set", bb.dispatch_recv_ring_depth == 1u);
    report("L4 budget.declared_reserve_peak_hint set (per-fragment)", bb.declared_reserve_peak_hint == 2u);
    report("L4 budget.carve_out_slabs zero in 5a", bb.carve_out_slabs == 0u);

    // L5: bad params rejected (body returns 0).
    uint8_t nbad = 1u;
    if (e != nullptr) nbad = e->body(nullptr, placement, steps, 7u);
    report("L5 body(nullptr) returns 0", nbad == 0u);

    // L6: cap overflow rejected (body returns 0 when cap < n_nodes).
    TestLinearParams big{9u, (uint16_t)sop_test_node::TestA, (uint16_t)sop_test_node::TestB};
    uint8_t nbig = 1u;
    if (e != nullptr) nbig = e->body(&big, placement, steps, 7u);
    report("L6 body(cap=7, n_nodes=9) returns 0", nbig == 0u);

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
