// expert_placement_test.cu — host-side ExpertRouterMap publication (issue #188).
//
// ComputeExpertPlacement is pure host logic: it derives one device's
// ExpertRouterMap column from a bound ExpertWeightTable. It needs no GPU, no
// daemon, and no kernel launch, so this gate runs on any host that can build it.
//
// The map has no layer dimension, so a routed expert is published only when it
// is resident across EVERY active layer. This gate covers:
//   * consistent placement publishes the resident expert set,
//   * heterogeneous placement publishes nothing (an expert present on some but
//     not all active layers is dropped, not mis-routed),
//   * the shared expert (id == MAX_EXPERTS_PER_LAYER) never maps to a routed
//     slot — it stays on the SHARED_EXPERT_ID self-lane,
//   * a stale column is fully reset before republishing (a failed bind that
//     never calls this function therefore mutates nothing),
//   * other devices' columns are preserved.
//
// Build + run:
//   make expert-placement-test ARCH=sm_89
//   ./build/expert_placement_test

#include <cstdio>
#include <cstdint>

#include "core/shared/capacity.cuh"
#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

static void ClearTable(ExpertWeightTable& t) {
    for (uint32_t l = 0; l < (uint32_t)MAX_LAYERS; ++l)
        for (uint32_t e = 0; e <= (uint32_t)MAX_EXPERTS_PER_LAYER; ++e)
            t.local_slot[l][e] = EXPERT_SLOT_UNBOUND;
    for (uint32_t i = 0; i < (uint32_t)MAX_LOCAL_EXPERT_SLOTS; ++i)
        t.entry[i] = ExpertWeightEntry{};
}

static void Bind(ExpertWeightTable& t, uint32_t layer, uint32_t expert) {
    // Store every (layer, expert) in its own slot; the pointer identity is
    // irrelevant to ComputeExpertPlacement, which only reads slot residency.
    t.local_slot[layer][expert] = (uint16_t)(layer * 257u + expert + 1u);
}

static bool Column(const ExpertRouterMap& m, uint32_t dev, uint32_t expert) {
    return m.expert_to_devices[expert][dev] != 0u;
}

static void TestConsistentPlacement() {
    ExpertWeightTable t{};
    ClearTable(t);
    // Three active layers (0..2), all hosting experts 0 and 255 plus the shared
    // expert (256). Experts 1..254 are absent everywhere.
    for (uint32_t l = 0; l < 3; ++l) {
        Bind(t, l, 0);
        Bind(t, l, 255);
        Bind(t, l, (uint32_t)MAX_EXPERTS_PER_LAYER);
    }
    ExpertRouterMap m{};
    ComputeExpertPlacement(m, 0, t);

    bool ok = Column(m, 0, 0) && Column(m, 0, 255);
    for (uint32_t e = 1; e < 255; ++e) ok = ok && !Column(m, 0, e);
    report("consistent placement publishes exactly the resident routed set", ok);
}

static void TestHeterogeneousPlacementPublishesNothing() {
    ExpertWeightTable t{};
    ClearTable(t);
    // Layer 0 hosts expert 7; layer 1 hosts expert 8; both host the shared expert.
    // Active layers = [0, 1]. Neither routed expert is resident on every layer.
    Bind(t, 0, 7);
    Bind(t, 1, 8);
    Bind(t, 0, (uint32_t)MAX_EXPERTS_PER_LAYER);
    Bind(t, 1, (uint32_t)MAX_EXPERTS_PER_LAYER);
    ExpertRouterMap m{};
    ComputeExpertPlacement(m, 0, t);

    bool ok = true;
    for (uint32_t e = 0; e < (uint32_t)MAX_EXPERTS_PER_LAYER; ++e)
        ok = ok && !Column(m, 0, e);
    report("heterogeneous placement publishes no routed expert", ok);
}

static void TestSharedExpertStaysOffRoutedLanes() {
    ExpertWeightTable t{};
    ClearTable(t);
    // Only the shared expert is resident (layer 0). It must not leak into any
    // routed lane (0..255).
    Bind(t, 0, (uint32_t)MAX_EXPERTS_PER_LAYER);
    ExpertRouterMap m{};
    ComputeExpertPlacement(m, 0, t);

    bool ok = true;
    for (uint32_t e = 0; e < (uint32_t)MAX_EXPERTS_PER_LAYER; ++e)
        ok = ok && !Column(m, 0, e);
    report("shared expert never occupies a routed map slot", ok);
}

static void TestResetClearsStaleColumnButPreservesOtherDevices() {
    ExpertWeightTable t{};
    ClearTable(t);
    Bind(t, 0, 4);
    Bind(t, 0, (uint32_t)MAX_EXPERTS_PER_LAYER);
    ExpertRouterMap m{};
    // Seed stale bits: device 0 claims every expert; device 1 claims expert 9.
    for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; ++e)
        m.expert_to_devices[e][0] = 1u;
    m.expert_to_devices[9][1] = 1u;

    ComputeExpertPlacement(m, 0, t);

    // Device 0 is a full reset then re-publish of {4} only.
    bool ok = Column(m, 0, 4);
    for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; ++e)
        if (e != 4) ok = ok && !Column(m, 0, e);
    // Device 1's column is untouched.
    ok = ok && Column(m, 1, 9);
    report("reset clears stale bits and preserves other device columns", ok);
}

static void TestEmptyTableResetsColumnToZero() {
    ExpertWeightTable t{};
    ClearTable(t);
    ExpertRouterMap m{};
    for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; ++e)
        m.expert_to_devices[e][3] = 1u;

    ComputeExpertPlacement(m, 3, t);

    bool ok = true;
    for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; ++e)
        ok = ok && !Column(m, 3, e);
    report("empty table clears the device column", ok);
}

int main() {
    {
        ExpertWeightTable t{};
        ClearTable(t);
        Bind(t, 0, 7); Bind(t, 1, 11);
        ExpertRouterMap m{};
        ComputeExpertPlacement(m, 0, t);
        report("layer-specific helper cannot claim an unbound layer",
            m.layer_table_bound[0] == 1 && m.layer_expert_to_devices[0][7][0] == 1 &&
            m.layer_expert_to_devices[1][7][0] == 0 && m.layer_expert_to_devices[1][11][0] == 1);
        ClearTable(t);
        ComputeExpertPlacement(m, 0, t);
        report("clear revokes every layer-specific helper",
            m.layer_table_bound[0] == 1 && m.layer_expert_to_devices[0][7][0] == 0 &&
            m.layer_expert_to_devices[1][11][0] == 0);
    }
    TestConsistentPlacement();
    TestHeterogeneousPlacementPublishesNothing();
    TestSharedExpertStaysOffRoutedLanes();
    TestResetClearsStaleColumnButPreservesOtherDevices();
    TestEmptyTableResetsColumnToZero();
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
