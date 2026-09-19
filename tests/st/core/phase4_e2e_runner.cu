// Phase 4 E2E runner — RuntimeConfig live tests on Node_H200.
// Usage: ./phase4_e2e_runner <gpu0> <gpu1> <gpu2> [--case <name> | --all]
// Cases: defaults, round-trip, zero-reject, hotspot-threshold
//
// Compile: nvcc $(NVCC_FLAGS) -rdc=true -o build/phase4_e2e_runner \
//          $(LIB_OBJS) tests/st/core/phase4_e2e_runner.cu build/phase4_e2e_dlink.o

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "core/host_side/host_scheduler.cuh"
#include "models/workerop/common/op_ids.cuh"   // common_op::MatrixSum — hotspot-threshold's explicit pipeline

namespace {

constexpr const char* kAllCases[] = {
    "defaults",
    "round-trip",
    "zero-reject",
    "hotspot-threshold",
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s <gpu0> ... <gpuN> [--case <name> | --all]\n"
        "Cases: defaults, round-trip, zero-reject, hotspot-threshold\n",
        argv0);
}

// -----------------------------------------------------------------------
// Case: defaults
// Verify HBM RuntimeConfig matches config.cuh compile-time defaults at startup.
// Reads back each field via cudaMemcpy through HostScheduler::ReadAgentRtCfg().
// -----------------------------------------------------------------------
bool RunDefaults(HostScheduler& scheduler) {
    std::cout << "[Phase4 Defaults] Reading HBM RuntimeConfig from each device...\n";
    bool pass = true;
    for (int dev = 0; dev < (int)MAX_DEVICES; dev++) {
        RuntimeConfig h = scheduler.ReadAgentRtCfg(dev);
        auto check = [&](const char* name, uint32_t got, uint32_t expected) {
            bool ok = (got == expected);
            std::cout << "[Phase4 Defaults] dev" << dev << " " << name
                      << " expected=" << expected << " got=" << got
                      << " " << (ok ? "PASS" : "FAIL") << "\n";
            pass = pass && ok;
        };
        check("HotspotSbThreshold",       h.hotspot_sb_threshold,        HOTSPOT_SB_THRESHOLD);
        check("NanosleepPollDelayNs",     h.nanosleep_poll_delay_ns,     NANOSLEEP_POLL_DELAY_NS);
        check("NanosleepSlotWaitNs",      h.nanosleep_slot_wait_ns,      NANOSLEEP_SLOT_WAIT_NS);
        check("ProviderIdleRetractIters", h.provider_idle_retract_iters, PROVIDER_IDLE_RETRACT_ITERS);
        check("OmniRetryLimit",           h.omni_retry_limit,            (uint32_t)OMNI_RETRY_LIMIT);
    }
    return pass;
}

// -----------------------------------------------------------------------
// Case: round-trip
// Verify full update path: host writes UPDATE_CONFIG → daemon applies to HBM →
// ReadAgentRtCfg confirms HBM value changed, then confirm restore.
// -----------------------------------------------------------------------
bool RunRoundTrip(HostScheduler& scheduler) {
    constexpr uint32_t kTestVal = 128u;
    bool pass = true;

    // Step 1: write new value, check Ok
    std::cout << "[Phase4 RoundTrip] Sending NanosleepPollDelayNs=" << kTestVal << "...\n";
    HostCommandResult r = scheduler.update_config(
        ConfigField::NanosleepPollDelayNs, kTestVal,
        std::chrono::milliseconds(2000));
    bool cmd_ok = (r == HostCommandResult::Ok);
    std::cout << "[Phase4 RoundTrip] command result=" << (uint32_t)r
              << " " << (cmd_ok ? "PASS" : "FAIL") << "\n";
    pass = pass && cmd_ok;

    // Step 2: read back HBM on each device, verify field == kTestVal
    for (int dev = 0; dev < (int)MAX_DEVICES; dev++) {
        RuntimeConfig h = scheduler.ReadAgentRtCfg(dev);
        bool ok = (h.nanosleep_poll_delay_ns == kTestVal);
        std::cout << "[Phase4 RoundTrip] dev" << dev
                  << " HBM NanosleepPollDelayNs expected=" << kTestVal
                  << " got=" << h.nanosleep_poll_delay_ns
                  << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    }

    // Step 3: restore default, check Ok
    r = scheduler.update_config(ConfigField::NanosleepPollDelayNs,
                                NANOSLEEP_POLL_DELAY_NS,
                                std::chrono::milliseconds(2000));
    bool restore_ok = (r == HostCommandResult::Ok);
    std::cout << "[Phase4 RoundTrip] restore result=" << (uint32_t)r
              << " " << (restore_ok ? "PASS" : "FAIL") << "\n";
    pass = pass && restore_ok;

    // Step 4: read back again, verify restored
    for (int dev = 0; dev < (int)MAX_DEVICES; dev++) {
        RuntimeConfig h = scheduler.ReadAgentRtCfg(dev);
        bool ok = (h.nanosleep_poll_delay_ns == NANOSLEEP_POLL_DELAY_NS);
        std::cout << "[Phase4 RoundTrip] dev" << dev
                  << " HBM NanosleepPollDelayNs restored expected=" << NANOSLEEP_POLL_DELAY_NS
                  << " got=" << h.nanosleep_poll_delay_ns
                  << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    }
    return pass;
}

// -----------------------------------------------------------------------
// Case: zero-reject
// Send UPDATE_CONFIG with value=0 for each field; expect InvalidPayload.
// -----------------------------------------------------------------------
bool RunZeroReject(HostScheduler& scheduler) {
    ConfigField fields[] = {
        ConfigField::HotspotSbThreshold,
        ConfigField::NanosleepPollDelayNs,
        ConfigField::NanosleepSlotWaitNs,
        ConfigField::ProviderIdleRetractIters,
        ConfigField::OmniRetryLimit,
    };
    const char* names[] = {
        "HotspotSbThreshold",
        "NanosleepPollDelayNs",
        "NanosleepSlotWaitNs",
        "ProviderIdleRetractIters",
        "OmniRetryLimit",
    };
    bool pass = true;
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
        HostCommandResult r = scheduler.update_config(
            fields[i], 0u, std::chrono::milliseconds(2000));
        bool ok = (r == HostCommandResult::InvalidPayload);
        std::cout << "[Phase4 ZeroReject] " << names[i]
                  << " value=0 -> " << (uint32_t)r
                  << " " << (ok ? "PASS (InvalidPayload)" : "FAIL") << "\n";
        pass = pass && ok;
    }
    return pass;
}

// -----------------------------------------------------------------------
// Case: hotspot-threshold
// Lower HotspotSbThreshold to 1, submit a token batch, verify system still
// functions (no hang). The test is a liveness check, not a precise count:
// with threshold=1, help requests may fire immediately; system must not deadlock.
// Core ships no default pipeline (a submit with nothing installed is refused),
// so the case installs the one-stage MatrixSum recipe it was written against.
// -----------------------------------------------------------------------
bool RunHotspotThreshold(HostScheduler& scheduler) {
    if (!scheduler.HasExecutionPlan()) {
        StageDirective matrix_sum{};
        matrix_sum.func = common_op::MatrixSum;
        matrix_sum.shape = StageShape::Uniform;
        matrix_sum.dep = StageDependency::TileLocal;
        matrix_sum.params.gemm = {0u, 0u, 0u, 1u};   // preserve the admitted rectangle
        const HostCommandResult installed =
            scheduler.set_pipeline({matrix_sum}, std::chrono::milliseconds(10000));
        if (installed != HostCommandResult::Ok) {
            std::cout << "[Phase4 HotspotThreshold] FAIL: set_pipeline(MatrixSum) result="
                      << (uint32_t)installed << "\n";
            return false;
        }
    }
    std::cout << "[Phase4 HotspotThreshold] Lowering threshold to 1...\n";
    HostCommandResult r = scheduler.update_config(
        ConfigField::HotspotSbThreshold, 1u,
        std::chrono::milliseconds(2000));
    if (r != HostCommandResult::Ok) {
        std::cout << "[Phase4 HotspotThreshold] FAIL: could not lower threshold (result="
                  << (uint32_t)r << ")\n";
        return false;
    }

    // Send one token batch and wait for result within deadline.
    std::cout << "[Phase4 HotspotThreshold] Submitting token batch (expert 1)...\n";
    std::vector<float> data(N_TOKEN_BUFFER * EXPERT_DIM_0, TEST_INPUT_VALUE);
    constexpr uint64_t req_id = 0xF4F4'0001ULL;
    scheduler.SubmitToken(req_id, data.data(), data.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0, 1u);

    auto result = scheduler.FetchResult(req_id, std::chrono::milliseconds(10000));
    bool ok = !result.empty();
    std::cout << "[Phase4 HotspotThreshold] token result size=" << result.size()
              << " " << (ok ? "PASS" : "FAIL (no result / timeout)") << "\n";

    // Restore default threshold
    scheduler.update_config(ConfigField::HotspotSbThreshold,
                            HOTSPOT_SB_THRESHOLD,
                            std::chrono::milliseconds(2000));
    return ok;
}

bool RunCase(HostScheduler& scheduler, const std::string& name) {
    if (name == "defaults")           return RunDefaults(scheduler);
    if (name == "round-trip")         return RunRoundTrip(scheduler);
    if (name == "zero-reject")        return RunZeroReject(scheduler);
    if (name == "hotspot-threshold")  return RunHotspotThreshold(scheduler);
    std::cerr << "[phase4-e2e] Unknown case: " << name << std::endl;
    return false;
}

void AddLegacyEnvCases(std::vector<std::string>& cases) {
    if (std::getenv("TAPID_PHASE4_DEFAULTS"))            cases.emplace_back("defaults");
    if (std::getenv("TAPID_PHASE4_ROUND_TRIP"))          cases.emplace_back("round-trip");
    if (std::getenv("TAPID_PHASE4_ZERO_REJECT"))         cases.emplace_back("zero-reject");
    if (std::getenv("TAPID_PHASE4_HOTSPOT_THRESHOLD"))   cases.emplace_back("hotspot-threshold");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < (int)(MAX_DEVICES + 2)) {
        PrintUsage(argv[0]);
        return 1;
    }

    int gpu_ids[MAX_DEVICES];
    for (int i = 0; i < (int)MAX_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) {
            std::fprintf(stderr, "[phase4-e2e] gpu%d index must be non-negative\n", i);
            return 1;
        }
    }

    std::vector<std::string> cases;
    for (int i = (int)MAX_DEVICES + 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--all") {
            for (const char* c : kAllCases) cases.emplace_back(c);
        } else if (arg == "--case" && i + 1 < argc) {
            cases.emplace_back(argv[++i]);
        } else {
            PrintUsage(argv[0]);
            return 1;
        }
    }
    if (cases.empty()) AddLegacyEnvCases(cases);
    if (cases.empty()) {
        PrintUsage(argv[0]);
        return 1;
    }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
        std::cerr << "[phase4-e2e] Failed to initialize" << std::endl;
        return 1;
    }
    scheduler.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));  // let kernels start

    bool all_passed = true;
    for (const std::string& c : cases) {
        std::cout << "[phase4-e2e] RUN " << c << std::endl;
        bool passed = RunCase(scheduler, c);
        std::cout << "[phase4-e2e] RESULT " << c << " "
                  << (passed ? "PASS" : "FAIL") << std::endl;
        all_passed = all_passed && passed;
    }

    scheduler.Shutdown();
    return all_passed ? 0 : 1;
}
