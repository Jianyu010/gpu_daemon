// runtime_api_test.cu — Phase 5a Step 6 runtime facade smoke (DESIGN §3 / §5).
//
// Exercises the public TapidRuntime facade end-to-end on a real multi-GPU node:
//   - load_model: resolves a registered layer-shape template, concatenates the
//     fragment into a flat program, installs it via HostScheduler::set_program
//     (the global reserve_peak[] suffix-max is computed inside
//     ValidateAndUnrollProgram during that call — D6.10).
//   - update_config, enable/disable/update_coord_params (coordination control).
//   - dump_config: compile-time caps + registered vocabulary + layer-shape
//     template names + runtime config snapshot.
//   - feed / gather: round-trip one batch through the terminal pools.
// NO public set_program call appears (D6.7 — the boundary lint enforces this).
//
// This is a GPU test (needs initialized + launched daemons). The oracle stays
// intentionally narrow: the test layer-shape emits only repeated TestA nodes,
// so the first submitted row is input + one expert matrix per repeated node +
// one terminal node. Rich SOP chains stay sop_test's scope.
//
// Build: single-shot nvcc with the full lib (excluding the service entrypoint
// src/core/apps/tapid_main.cu; the self-test entrypoint is tests/st/core/tapid_test_main.cu);
// src/core/host_side/tapid_runtime.cu + src/core/host_side/tapid_layer_shape.cu are linked
// explicitly by the runtime-api-test target.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "sop_test_ids.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "tapid/layer_shape.cuh"
#include "tapid/runtime_api.cuh"

namespace {

    // A minimal layer-shape template: one TestA node per layer. count=24 + a
    // TestA terminal => 25 total steps, intentionally beyond the old 21-step
    // flat-section workaround for issue #55. Registered here via the public macro;
    // the g_layer_shapes[] table lives in src/core/host_side/tapid_layer_shape.cu
    // (linked explicitly by the runtime-api-test target).
struct RtTestParams {
    uint16_t node_kind;   // BlockClass as uint16 (TestA)
};

uint8_t RtTestLinearBody(const void* params, const tapid::Placement& /*placement*/,
                         Step* out_steps, uint8_t cap)
{
    const RtTestParams* p = static_cast<const RtTestParams*>(params);
    if (p == nullptr || cap < 1u) return 0u;
    Step st{};
    st.node_kind = (BlockClass)p->node_kind;
    st.layer_idx = 0u;
    st.next_pc   = 0u;   // load_model patches
    st.flags     = 0u;
    out_steps[0] = st;
    return 1u;
}

tapid::BoundaryBudget RtTestLinearBudget(const void* /*params*/,
                                         const tapid::Placement& /*placement*/)
{
    tapid::BoundaryBudget b{};
    b.dispatch_recv_ring_depth   = 1u;
    b.combine_recv_ring_depth    = 1u;
    b.carve_out_slabs            = 0u;
    b.declared_reserve_peak_hint = 2u;
    return b;
}

}  // namespace

REGISTER_LAYER_SHAPE(rt_test_linear, tapid::LayerShapeId::TestLinearLayer,
                     RtTestLinearBody, RtTestLinearBudget);

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

static const tapid::EnabledCoordSnapshotItem*
find_enabled_slot(const tapid::TapidConfigDump& d, uint16_t slot)
{
    for (const auto& item : d.enabled_coords) {
        if (item.slot == slot) return &item;
    }
    return nullptr;
}

int main(int argc, char** argv)
{
    std::printf("runtime_api_test:\n");

    // ---- node setup ----
    int gpu_ids[MAX_DEVICES];
    int gi = 0;
    for (int a = 1; a < argc && gi < (int)MAX_DEVICES; a++) gpu_ids[gi++] = std::atoi(argv[a]);
    // Fill unspecified slots with device ids NOT already chosen. `gpu_ids[gi] = gi` looks
    // equivalent and is, only while the caller passes 0..n-1: `1 2 3` yielded {1,2,3,3}, and
    // a device cannot peer with itself, so cudaDeviceCanAccessPeer(3,3) returned 0 and the
    // P2P probe blocked every case behind it while printing perfectly healthy pairs first.
    for (int next = 0; gi < (int)MAX_DEVICES && next < 4096; next++) {
        bool used = false;
        for (int k = 0; k < gi; k++) used = used || (gpu_ids[k] == next);
        if (!used) gpu_ids[gi++] = next;
    }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
        report("R0 HostScheduler::Initialize", false);
        std::printf("  %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    scheduler.LaunchAll();
    report("R0 HostScheduler::Initialize + LaunchAll", true);

    tapid::TapidRuntime rt(scheduler);

    // ---- load_model ----
    RtTestParams params{(uint16_t)sop_test_node::TestA};
    tapid::Placement placement{(uint32_t)MAX_DEVICES, (uint32_t)N_LOCAL_EXPERT_PER_DEVICE};
    constexpr uint32_t kRepeatedLayers = 24u;
    tapid::LayerShapeRef ref{tapid::LayerShapeId::TestLinearLayer, kRepeatedLayers, (const void*)&params};
    tapid::ModelManifest manifest{
        /*checkpoint=*/"/dev/null",          // 5a: unused (weight loader is Phase 5.2)
        /*tensor_map=*/"rt_test_map",        // 5a: unused (tensor-naming adapter, D6.9)
        /*layer_shapes=*/&ref,
        /*n_layer_shapes=*/1u,
        /*placement=*/placement,
        /*terminal_kind=*/sop_test_node::TestA,
    };
    tapid::ModelHandle model = rt.load_model(manifest, std::chrono::milliseconds(10000));
    report("R1 load_model installs the derived program", model.valid);
    if (!model.valid) {
        scheduler.Shutdown();
        std::printf("  %d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }

    // ---- update_config (live tunable) ----
    HostCommandResult uc = rt.update_config(ConfigField::SchedMode, /*L=*/1u,
                                            std::chrono::milliseconds(5000));
    report("R2 update_config(SchedMode=L) ack Ok", uc == HostCommandResult::Ok);

    // ---- coordination control (ExpertShare is production-registered) ----
    EnableCoordPayload ec{};
    ec.slot          = 0u;
    ec.condition     = ConditionType::ExpertHotspot;
    ec.raises        = CoordType::ExpertShare;
    ec.urgency_layer = (uint8_t)CoordUrgencyLayer::EfficiencyCritical;
    ec.param_slot    = 0u;
    HostCommandResult enc = rt.enable_coord(ec, std::chrono::milliseconds(5000));
    report("R3 enable_coord(ExpertHotspot/ExpertShare) ack Ok", enc == HostCommandResult::Ok);
    tapid::TapidConfigDump d_after_enable = rt.dump_config();
    const tapid::EnabledCoordSnapshotItem* en_slot = find_enabled_slot(d_after_enable, 0u);
    const uint32_t gen_after_enable = en_slot != nullptr ? en_slot->generation : 0u;
    report("R3 dump_config shows enabled coord slot after enable",
           d_after_enable.enabled_snapshot_available &&
           en_slot != nullptr &&
           en_slot->configured &&
           en_slot->enabled &&
           en_slot->condition == ConditionType::ExpertHotspot &&
           en_slot->raises == CoordType::ExpertShare &&
           en_slot->urgency_layer == (uint8_t)CoordUrgencyLayer::EfficiencyCritical &&
           en_slot->param_slot == 0u &&
           gen_after_enable != 0u);

    UpdateCoordParamsPayload ucp{};
    ucp.slot       = 0u;
    ucp.param_slot = 0u;
    ucp.value      = 5u;
    HostCommandResult ucc = rt.update_coord_params(ucp, std::chrono::milliseconds(5000));
    report("R3 update_coord_params ack Ok", ucc == HostCommandResult::Ok);
    tapid::TapidConfigDump d_after_update = rt.dump_config();
    const tapid::EnabledCoordSnapshotItem* up_slot = find_enabled_slot(d_after_update, 0u);
    report("R3 dump_config generation advances after coord param update",
           d_after_update.enabled_snapshot_available &&
           up_slot != nullptr &&
           up_slot->enabled &&
           up_slot->param_slot == 0u &&
           up_slot->generation > gen_after_enable);

    HostCommandResult dic = rt.disable_coord(0u, std::chrono::milliseconds(5000));
    report("R3 disable_coord ack Ok", dic == HostCommandResult::Ok);
    tapid::TapidConfigDump d_after_disable = rt.dump_config();
    const tapid::EnabledCoordSnapshotItem* dis_slot = find_enabled_slot(d_after_disable, 0u);
    report("R3 dump_config keeps configured slot but marks it disabled",
           d_after_disable.enabled_snapshot_available &&
           dis_slot != nullptr &&
           dis_slot->configured &&
           !dis_slot->enabled &&
           dis_slot->generation > (up_slot != nullptr ? up_slot->generation : 0u));

    // ---- dump_config (introspection, D6.13) ----
    tapid::TapidConfigDump d = rt.dump_config();
    report("R4 dump_config compile-time caps set",
           d.max_block_class == MAX_BLOCK_CLASS &&
           d.max_program_steps == MAX_PROGRAM_STEPS &&
           d.max_devices == MAX_DEVICES && d.active_device_count == (uint32_t)MAX_DEVICES);
    report("R4 dump_config registered vocabulary non-empty",
           !d.registered.empty());
    bool has_rt_template = false;
    for (const char* name : d.layer_shape_templates) {
        if (name != nullptr && std::strcmp(name, "rt_test_linear") == 0) {
            has_rt_template = true;
            break;
        }
    }
    report("R4 dump_config layer-shape template 'rt_test_linear' present",
           has_rt_template);
    report("R4 dump_config runtime config read (scheduler launched)",
           d.runtime_read_ok);

    // ---- feed / gather ----
    constexpr size_t kRowElems = EXPERT_DIM_0;
    constexpr uint32_t kExpertHint = 1u;
    std::vector<float> in(kRowElems, TEST_INPUT_VALUE);

    tapid::InputBatch zero_rows{
        in.data(), in.size(), /*rows=*/0u, /*cols=*/(uint32_t)kRowElems, kExpertHint};
    tapid::InputBatch zero_cols{
        in.data(), in.size(), /*rows=*/1u, /*cols=*/0u, kExpertHint};
    tapid::InputBatch mismatched{
        in.data(), in.size() - 1u, /*rows=*/1u, /*cols=*/(uint32_t)kRowElems, kExpertHint};
    report("R5 feed rejects zero rows", !rt.feed(zero_rows).valid);
    report("R5 feed rejects zero cols", !rt.feed(zero_cols).valid);
    report("R5 feed rejects rows*cols != n_elements", !rt.feed(mismatched).valid);

    tapid::InputBatch batch{
        in.data(), in.size(), /*rows=*/1u, /*cols=*/(uint32_t)kRowElems, kExpertHint};
    tapid::RequestHandle h = rt.feed(batch);
    report("R5 feed returns valid handle", h.valid);

    tapid::OutputBatch out = rt.gather(h, std::chrono::milliseconds(30000));
    report("R5 gather ok (no timeout)", out.ok);
    report("R5 gather carries the active output shape",
           out.rows == 1u && out.cols == (uint32_t)kRowElems);
    const float expected = TEST_INPUT_VALUE + (float)(kRepeatedLayers + 1u) * (float)kExpertHint;
    bool exact = out.ok && out.payload.size() == kRowElems;
    for (size_t i = 0; exact && i < kRowElems; i++) {
        if (std::fabs(out.payload[i] - expected) >= FLOAT_CMP_EPSILON) {
            std::printf("    out[%zu]=%f expected %f\n", i, out.payload[i], expected);
            exact = false;
        }
    }
    report("R5 pipeline exact first-row oracle: repeated TestA + terminal TestA", exact);

    // Issue #91 regression: exercise the original 15x8192 active rectangle for
    // more than one terminal-ring revolution. The allocation pitch/caps stay
    // compile-time; every request stamps and returns only its active rectangle.
    constexpr uint32_t kIssueRows = (uint32_t)N_TOKEN_BUFFER;
    constexpr uint32_t kIssueCols = (uint32_t)EXPERT_DIM_0;
    constexpr uint32_t kRingRounds = (uint32_t)N_TOKEN_BUFFER + 2u;
    std::vector<float> issue_input((size_t)kIssueRows * kIssueCols);
    for (uint32_t r = 0; r < kIssueRows; r++) {
        for (uint32_t c = 0; c < kIssueCols; c++) {
            issue_input[(size_t)r * kIssueCols + c] =
                0.25f + (float)r * 0.5f + (float)(c % 29u) * 0.03125f;
        }
    }
    bool ring_ok = true;
    for (uint32_t round = 0; round < kRingRounds && ring_ok; round++) {
        tapid::InputBatch issue_batch{issue_input.data(), issue_input.size(),
                                      kIssueRows, kIssueCols, kExpertHint};
        tapid::RequestHandle issue_h = rt.feed(issue_batch);
        tapid::OutputBatch issue_out =
            rt.gather(issue_h, std::chrono::milliseconds(30000));
        ring_ok = issue_h.valid && issue_out.ok &&
                  issue_out.rows == kIssueRows && issue_out.cols == kIssueCols &&
                  issue_out.payload.size() == issue_input.size();
        for (size_t i = 0; ring_ok && i < issue_input.size(); i++) {
            ring_ok = std::fabs(issue_out.payload[i] -
                                (issue_input[i] +
                                 (float)(kRepeatedLayers + 1u) * (float)kExpertHint)) <
                      FLOAT_CMP_EPSILON;
        }
    }
    report("R5 issue #91: 15x8192 survives a complete terminal-ring wrap", ring_ok);

    // A shape that matches neither a cap nor the default 128x128 tile proves
    // that partial rows, columns, tiles, and worker-loop remainders agree.
    constexpr uint32_t kRaggedRows = 7u;
    constexpr uint32_t kRaggedCols = 133u;
    std::vector<float> ragged_input((size_t)kRaggedRows * kRaggedCols);
    for (size_t i = 0; i < ragged_input.size(); i++) {
        ragged_input[i] = -1.0f + (float)(i % 41u) * 0.0625f;
    }
    tapid::InputBatch ragged_batch{ragged_input.data(), ragged_input.size(),
                                   kRaggedRows, kRaggedCols, kExpertHint};
    tapid::RequestHandle ragged_h = rt.feed(ragged_batch);
    tapid::OutputBatch ragged_out =
        rt.gather(ragged_h, std::chrono::milliseconds(30000));
    bool ragged_ok = ragged_h.valid && ragged_out.ok &&
                     ragged_out.rows == kRaggedRows && ragged_out.cols == kRaggedCols &&
                     ragged_out.payload.size() == ragged_input.size();
    for (size_t i = 0; ragged_ok && i < ragged_input.size(); i++) {
        ragged_ok = std::fabs(ragged_out.payload[i] -
                              (ragged_input[i] +
                               (float)(kRepeatedLayers + 1u) * (float)kExpertHint)) <
                    FLOAT_CMP_EPSILON;
    }
    report("R5 ragged 7x133 shape, tile edge, and SIMT remainder are exact", ragged_ok);

    // ---- shutdown ----
    scheduler.Shutdown();
    report("R6 HostScheduler::Shutdown", true);

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
