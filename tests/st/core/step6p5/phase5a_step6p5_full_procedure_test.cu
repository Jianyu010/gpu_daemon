// phase5a_step6p5_full_procedure_test.cu — Phase 5a · Step 6.5 integrated GPU
// binary (DESIGN_step6p5 §2-§4 / IMPLEMENT_step6p5 §4 T0-T6).
//
// Links the SDK-only developer directory (workerops/sops/coord/layer_shape) into
// a full-lib binary and exercises both Step-6.5 personas:
//   - Scheduler owner (harness-only): HostScheduler Initialize/LaunchAll/
//     InjectTestCoord/TriggerHostSignalProbe/ReadAgentCRQ/ReadAgentRtCfg/trace.
//   - Model operator (facade): TapidRuntime load_model / feed / gather /
//     enable_coord / disable_coord / update_coord_params / update_config /
//     dump_config. No set_program call (D6.7 — the boundary lint enforces this).
//
// The model is a local-flavor 5-stage pipeline (affine -> multi_affine -> route
// -> dev_weighted -> combine) + terminal, loaded through a registered layer-shape
// template. The CPU oracle is exact (27*in + 1015; f32 exact-integer < 2^24).
//
// Build: single-shot nvcc with the full lib + tapid facade TUs + the developer
// directory, with -DTAPID_TEST_PIPELINE_TRACE (harness diagnostics) +
// -DTAPID_TEST_WORK_SLABS=9 (concurrency) + -DTAPID_TEST_COORD (DirectWriteIntent
// cookie/counter witness + test injection path). See Makefile phase5a-step6p5-test.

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
#include "core/host_side/host_scheduler.cuh"
#include "tapid/layer_shape.cuh"
#include "tapid/runtime_api.cuh"

#include "phase5a_step6p5_harness.cuh"

namespace {

using step6p5_ids::Affine;
using step6p5_ids::Terminal;
using step6p5_ids::ShapeStep6p5Pipeline;
using step6p5_ids::CondPersistent;
using step6p5_ids::CondOneShot;
using step6p5_ids::CoordPersistent;
using step6p5_ids::CoordOneShot;
using step6p5_ids::SignalStep6p5;
using step6p5_ids::Step6p5Params;

step6p5::PerfCounters g_perf;
int g_pass = 0, g_fail = 0;
void report(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

bool find_vocab(const tapid::TapidConfigDump& d, const char* plane, uint16_t id,
                const char* name) {
    for (const auto& v : d.registered) {
        const bool plane_ok = (plane == nullptr || std::strcmp(v.plane, plane) == 0);
        const bool id_ok    = (id == 0xFFFFu) || (v.id == id);
        const bool name_ok  = (name == nullptr) || (v.name != nullptr &&
                                std::strcmp(v.name, name) == 0);
        if (plane_ok && id_ok && name_ok) return true;
    }
    return false;
}

bool find_template(const tapid::TapidConfigDump& d, const char* name) {
    for (const char* n : d.layer_shape_templates)
        if (n != nullptr && std::strcmp(n, name) == 0) return true;
    return false;
}

const tapid::EnabledCoordSnapshotItem*
find_enabled_slot(const tapid::TapidConfigDump& d, uint16_t slot) {
    for (const auto& item : d.enabled_coords) if (item.slot == slot) return &item;
    return nullptr;
}

// Sum the DirectWriteIntent counter across all devices (the provider that claims
// the injected request may be any peer device, not the requester).
uint32_t direct_count_sum(HostScheduler& sched) {
    uint32_t s = 0u;
    for (int d = 0; d < (int)MAX_DEVICES; d++) s += sched.ReadAgentRtCfg(d).test_xport_direct_count;
    return s;
}

}  // namespace

int main(int argc, char** argv)
{
    std::printf("phase5a_step6p5_full_procedure_test:\n");

    // ---- node setup (scheduler-owner sub-persona) ----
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
    g_perf.commit   = step6p5::git_commit();
    g_perf.gpu_name = step6p5::gpu_name_of(gpu_ids[0]);
    for (int d = 0; d < (int)MAX_DEVICES; d++) g_perf.gpu_ids.push_back(gpu_ids[d]);
    g_perf.p2p_summary = step6p5::p2p_summary_of(g_perf.gpu_ids);

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
        report("S0 HostScheduler::Initialize", false);
        std::printf("  %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    scheduler.LaunchAll();
    report("S0 HostScheduler::Initialize + LaunchAll", true);

    tapid::TapidRuntime rt(scheduler);   // model-operator facade starts here

    // ---- T1: developer registration visibility ----
    tapid::TapidConfigDump d0 = rt.dump_config();
    report("T1 dump_config compile-time caps set",
           d0.max_block_class == MAX_BLOCK_CLASS && d0.max_program_steps == MAX_PROGRAM_STEPS &&
           d0.max_devices == MAX_DEVICES && d0.active_device_count == (uint32_t)MAX_DEVICES);
    report("T1 registered vocabulary non-empty", !d0.registered.empty());
    report("T1 SOP 'step6p5_straight_affine' registered",
           find_vocab(d0, "Sop", (uint16_t)Affine, "step6p5_straight_affine"));
    report("T1 WorkerOp 'step6p5_affine_exact' registered",
           find_vocab(d0, "WorkerOp", (uint16_t)step6p5_ids::FnAffineExact, "step6p5_affine_exact"));
    report("T1 CoordTrigger 'step6p5_persistent_ctrigger' registered",
           find_vocab(d0, "CoordTrigger", (uint16_t)CondPersistent, "step6p5_persistent_ctrigger"));
    report("T1 GrantOp 'step6p5_persistent_grant' registered",
           find_vocab(d0, "GrantOp", (uint16_t)CoordPersistent, "step6p5_persistent_grant"));
    report("T1 CoordProtocol 'step6p5_persistent_proto' registered",
           find_vocab(d0, "CoordProtocol", (uint16_t)CoordPersistent, "step6p5_persistent_proto"));
    report("T1 HostSignal 'step6p5_hsig' registered",
           find_vocab(d0, "HostSignal", SignalStep6p5, "step6p5_hsig"));
    report("T1 layer-shape template 'step6p5_pipeline' present",
           find_template(d0, "step6p5_pipeline"));
    // dump_config's runtime-read guard is off until load_model/feed sets
    // runtime_ready_ (TapidRuntime cannot know Initialize happened otherwise).
    // T2 asserts the post-load read; T1 only asserts the pre-load guard holds.
    report("T1 dump_config runtime-read guard holds pre-load", !d0.runtime_read_ok);

    // ---- T2: runtime load (layer-shape-derived chain; no set_program call) ----
    Step6p5Params params{1u << 0, 1u};   // local flavor: mask = dev0, 1 contributor
    tapid::Placement placement{(uint32_t)MAX_DEVICES, (uint32_t)N_LOCAL_EXPERT_PER_DEVICE};
    tapid::LayerShapeRef ref{ShapeStep6p5Pipeline, /*count=*/1u, (const void*)&params};
    tapid::ModelManifest manifest{
        /*checkpoint=*/"/dev/null",   // 5a-unused (weight loader is Phase 5.2)
        /*tensor_map=*/"step6p5_local",
        &ref, 1u, placement, Terminal};
    tapid::ModelHandle model = rt.load_model(manifest, std::chrono::milliseconds(10000));
    report("T2 load_model installs the derived program", model.valid);
    if (!model.valid) {
        scheduler.Shutdown();
        std::printf("  %d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    tapid::TapidConfigDump d_after_load = rt.dump_config();
    report("T2 dump_config still reads runtime after load", d_after_load.runtime_read_ok);

    // This procedure exercises its registered coordination vocabulary through
    // explicit injections below. Keep unrelated production ExpertShare hotspot
    // migration from retaining/moving resources while T6 measures concurrency.
    report("T2 disable unrelated production hotspot migration for scoped gates",
           rt.update_config(ConfigField::HotspotSbThreshold, 0xFFFFFFFFu,
                            std::chrono::milliseconds(5000)) == HostCommandResult::Ok);

    // ---- T3: local model inference (CPU oracle + TokenId witness) ----
    {
        const uint32_t tile = (uint32_t)ROW_DIM_PER_BLOCK;   // 128
        const uint64_t seq_base = 100u;
        std::vector<step45::BatchPlan> plans = step45::ragged_corpus(tile, seq_base);
        bool payload_ok = true, token_ok = true;
        for (const auto& p : plans) {
            auto submitted = step6p5::submit_plan_rt(rt, p, /*expert_hint=*/1u);
            for (const auto& s : submitted) {
                auto gc = step6p5::gather_and_check(rt, "T3", s, p.n_cols,
                                                    std::chrono::milliseconds(30000));
                payload_ok = gc.payload_ok && payload_ok;
                token_ok   = gc.token_ids_ok && token_ok;
            }
        }
        report("T3 local inference payload matches CPU oracle (27*in+1015)", payload_ok);
        report("T3 terminal TokenId sidecars match request identity", token_ok);
        // Budget restoration after drain (harness-only diagnostic).
        bool budget_ok = step45::assert_budget_restored(scheduler, 0);
        report("T3 work-pool budget restored after drain", budget_ok);
    }

    // ---- T5: coordination + inference ----
    // Persistent protocol: enable, dump_config generation, inject, witness
    // DirectWriteIntent (direct counter advances), run inference, retune,
    // disable.
    {
        EnableCoordPayload ec{};
        ec.slot          = 0u;
        ec.condition     = CondPersistent;
        ec.raises        = CoordPersistent;
        ec.urgency_layer = (uint8_t)CoordUrgencyLayer::EfficiencyCritical;
        ec.param_slot    = 0u;
        HostCommandResult enc = rt.enable_coord(ec, std::chrono::milliseconds(5000));
        report("T5 enable_coord(persistent) ack Ok", enc == HostCommandResult::Ok);
        tapid::TapidConfigDump d_en = rt.dump_config();
        const tapid::EnabledCoordSnapshotItem* en_slot = find_enabled_slot(d_en, 0u);
        const uint32_t gen_en = en_slot ? en_slot->generation : 0u;
        report("T5 dump_config shows persistent slot enabled",
               d_en.enabled_snapshot_available && en_slot && en_slot->configured && en_slot->enabled &&
               en_slot->condition == CondPersistent && en_slot->raises == CoordPersistent &&
               gen_en != 0u);

        // Inject one persistent request on dev0; the provider (a peer device)
        // claims it and the direct-transport seam runs.
        constexpr uint32_t kDirectCookie = 0x00D12EC7u;
        CoordRequestQueue pre_persistent{};
        scheduler.ReadAgentCRQ(0, pre_persistent);
        const uint32_t persistent_slot =
            pre_persistent.tail.load(cuda::memory_order_relaxed) % CR_QUEUE_CAPACITY;
        const uint32_t dc_before = direct_count_sum(scheduler);
        scheduler.InjectTestCoord(0, CoordPersistent, 0xAAu);
        bool dc_advanced = false;
        for (int i = 0; i < 600 && !dc_advanced; i++) {
            if (direct_count_sum(scheduler) > dc_before) dc_advanced = true;
            else std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        report("T5 persistent DirectWriteIntent counter advanced (FencedPeerStore seam)", dc_advanced);

        // Terminal CRQ status is intentionally not the witness here: the request
        // can be fulfilled, idle-retracted, then cleaned before a host poll sees
        // CR_FULFILLED/CR_CANCELED. The stable requester-side proof is the
        // DirectWriteIntent cookie written into the captured injection slot.
        const bool cookie_ok = step6p5::wait_crq_user_word(
            scheduler, 0, persistent_slot, /*word=*/1u, kDirectCookie,
            std::chrono::milliseconds(5000));
        report("T5 persistent DirectWriteIntent cookie landed in requester CRQ", cookie_ok);

        // Inference still completes beside coordination.
        std::vector<float> in(step6p5_params::kCols, 1.0f);
        tapid::InputBatch batch{
            in.data(), in.size(), 1u, (uint32_t)step6p5_params::kCols, 1u};
        tapid::RequestHandle h = rt.feed(batch);
        tapid::OutputBatch out = rt.gather(h, std::chrono::milliseconds(30000));
        bool inf_ok = out.ok && out.payload.size() >= step6p5_params::kCols;
        const float want = step6p5::expected_local(1.0f);
        if (inf_ok && out.payload[0] != want) inf_ok = false;
        report("T5 inference completes beside enabled coordination", inf_ok);

        // Retune (update_coord_params) -> generation advances.
        UpdateCoordParamsPayload ucp{};
        ucp.slot = 0u; ucp.param_slot = 0u; ucp.value = 7u;
        HostCommandResult ucc = rt.update_coord_params(ucp, std::chrono::milliseconds(5000));
        tapid::TapidConfigDump d_up = rt.dump_config();
        const tapid::EnabledCoordSnapshotItem* up_slot = find_enabled_slot(d_up, 0u);
        report("T5 update_coord_params ack + generation advances",
               ucc == HostCommandResult::Ok && up_slot && up_slot->enabled &&
               up_slot->generation > gen_en);

        HostCommandResult dic = rt.disable_coord(0u, std::chrono::milliseconds(5000));
        tapid::TapidConfigDump d_dis = rt.dump_config();
        const tapid::EnabledCoordSnapshotItem* dis_slot = find_enabled_slot(d_dis, 0u);
        report("T5 disable_coord ack + slot marked disabled",
               dic == HostCommandResult::Ok && dis_slot && dis_slot->configured && !dis_slot->enabled);
    }

    // One-shot protocol: enable, inject, witness direct counter advances (the
    // generic OneShot reclaim self-reclaims the grant after finalize).
    {
        EnableCoordPayload ec{};
        ec.slot          = 1u;
        ec.condition     = CondOneShot;
        ec.raises        = CoordOneShot;
        ec.urgency_layer = (uint8_t)CoordUrgencyLayer::Background;
        ec.param_slot    = 0u;
        HostCommandResult enc = rt.enable_coord(ec, std::chrono::milliseconds(5000));
        report("T5 enable_coord(oneshot) ack Ok", enc == HostCommandResult::Ok);

        const uint32_t dc_before = direct_count_sum(scheduler);
        scheduler.InjectTestCoord(0, CoordOneShot, 0xBBu);
        bool dc_advanced = false;
        for (int i = 0; i < 600 && !dc_advanced; i++) {
            if (direct_count_sum(scheduler) > dc_before) dc_advanced = true;
            else std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        report("T5 oneshot DirectWriteIntent counter advanced (self-reclaim seam)", dc_advanced);
        rt.disable_coord(1u, std::chrono::milliseconds(5000));
    }

    // Host-signal handler (id 11): exercised through the existing public probe
    // (NOT the Grant daemon's host-signal DMA path — see step6p5_coord.cu header).
    {
        scheduler.TriggerHostSignalProbe(0, SignalStep6p5);
        bool probe_done = false;
        for (int i = 0; i < 600 && !probe_done; i++) {
            const RuntimeConfig rtc = scheduler.ReadAgentRtCfg(0);
            if (rtc.test_hs_result_ready == 1u) {
                probe_done = (rtc.test_hs_emit_ok == 1u && rtc.test_hs_done == 1u);
            }
            if (!probe_done) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        report("T5 host-signal handler fired + Immediate completion marked done", probe_done);
    }

    // ---- T6: stream + performance guard ----
    {
        const uint32_t tile = (uint32_t)ROW_DIM_PER_BLOCK;
        const uint64_t seq_base = 500u;
        std::vector<step45::BatchPlan> plans = step45::ragged_corpus(tile, seq_base);

        // At least two requests in flight before the first gather (budget allows).
        auto p0 = plans[0];
        auto submitted0 = step6p5::submit_plan_rt(rt, p0, 1u);
        auto p1 = plans[1];
        auto submitted1 = step6p5::submit_plan_rt(rt, p1, 1u);
        const bool concurrent = submitted0.size() >= 1 && submitted1.size() >= 1;

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<double> latencies;
        bool payload_ok = true, token_ok = true;
        for (const auto& s : submitted0) {
            auto ta = std::chrono::steady_clock::now();
            auto gc = step6p5::gather_and_check(rt, "T6", s, p0.n_cols,
                                                std::chrono::milliseconds(30000));
            auto tb = std::chrono::steady_clock::now();
            latencies.push_back(std::chrono::duration<double, std::milli>(tb - ta).count());
            payload_ok = gc.payload_ok && payload_ok;
            token_ok   = gc.token_ids_ok && token_ok;
        }
        for (const auto& s : submitted1) {
            auto ta = std::chrono::steady_clock::now();
            auto gc = step6p5::gather_and_check(rt, "T6", s, p1.n_cols,
                                                std::chrono::milliseconds(30000));
            auto tb = std::chrono::steady_clock::now();
            latencies.push_back(std::chrono::duration<double, std::milli>(tb - ta).count());
            payload_ok = gc.payload_ok && payload_ok;
            token_ok   = gc.token_ids_ok && token_ok;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        uint32_t total_rows = 0;
        for (const auto& s : submitted0) total_rows += s.spec.n_rows;
        for (const auto& s : submitted1) total_rows += s.spec.n_rows;
        const double rows_per_sec = (wall_ms > 0.0) ? (total_rows * 1000.0 / wall_ms) : 0.0;

        std::sort(latencies.begin(), latencies.end());
        double p50 = latencies.empty() ? 0.0 : latencies[latencies.size() / 2];
        double p95 = latencies.empty() ? 0.0 : latencies[(size_t)(latencies.size() * 0.95)];

        g_perf.n_requests = (uint32_t)(submitted0.size() + submitted1.size());
        g_perf.rows_per_request = total_rows / std::max(1u, g_perf.n_requests);
        g_perf.n_cols = (uint32_t)step6p5_params::kCols;
        g_perf.wall_ms = wall_ms;
        g_perf.p50_ms = p50;
        g_perf.p95_ms = p95;
        g_perf.rows_per_sec = rows_per_sec;
        g_perf.concurrent_in_flight = concurrent;

        report("T6 stream payload + TokenId correct (concurrent in-flight)", payload_ok && token_ok && concurrent);
        report("T6 wall time within generous envelope (<30s)", wall_ms < 30000.0);
        step6p5::dump_perf(g_perf);
    }

    // ---- update_config facade path (runtime-config beside coordination) ----
    {
        HostCommandResult uc = rt.update_config(ConfigField::SchedMode, /*L=*/1u,
                                                std::chrono::milliseconds(5000));
        report("T5 update_config(SchedMode=L) ack Ok", uc == HostCommandResult::Ok);
    }

    // ---- shutdown ----
    scheduler.Shutdown();
    report("S9 HostScheduler::Shutdown", true);

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
