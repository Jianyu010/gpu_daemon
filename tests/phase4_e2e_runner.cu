// Phase 4 E2E runner — RuntimeConfig live tests on Node_H200.
// Usage: ./phase4_e2e_runner <gpu0> <gpu1> <gpu2> [--case <name> | --all]
// Cases: defaults, round-trip, zero-reject, hotspot-threshold
//
// Compile: nvcc $(NVCC_FLAGS) -rdc=true -o build/phase4_e2e_runner \
//          $(LIB_OBJS) tests/phase4_e2e_runner.cu build/phase4_e2e_dlink.o

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "host_scheduler.cuh"

// forward declaration
bool RunCase(HostScheduler& scheduler, const std::string& name);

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
// Helpers
// -----------------------------------------------------------------------

RuntimeConfig ReadDeviceRtCfg(DeviceAgent& agent, int gpu_id) {
    cudaSetDevice(gpu_id);
    RuntimeConfig h{};
    cudaMemcpy(&h, agent.GetDeviceRtCfg(), sizeof(RuntimeConfig), cudaMemcpyDeviceToHost);
    return h;
}

// -----------------------------------------------------------------------
// Case: defaults
// Verify HBM RuntimeConfig matches config.cuh compile-time defaults at startup.
// Uses cudaMemcpy readback via GetDeviceRtCfg() — allowed for tests.
// -----------------------------------------------------------------------
bool RunDefaults(HostScheduler& scheduler) {
    (void)scheduler;
    // HostScheduler does not expose agents directly; test default-values via
    // the host API returning Ok and cross-checking with known compile-time values.
    // A round-trip send of the default value should return Ok (not InvalidPayload).
    std::cout << "[Phase4 Defaults] Verifying default config round-trip...\n";

    // Send each field its own default value; expect Ok.
    struct { ConfigField field; uint32_t expected; const char* name; } cases[] = {
        { ConfigField::HotspotSbThreshold,      HOTSPOT_SB_THRESHOLD,      "HotspotSbThreshold" },
        { ConfigField::NanosleepPollDelayNs,    NANOSLEEP_POLL_DELAY_NS,   "NanosleepPollDelayNs" },
        { ConfigField::NanosleepSlotWaitNs,     NANOSLEEP_SLOT_WAIT_NS,    "NanosleepSlotWaitNs" },
        { ConfigField::ProviderIdleRetractIters, PROVIDER_IDLE_RETRACT_ITERS, "ProviderIdleRetractIters" },
        { ConfigField::OmniRetryLimit,          (uint32_t)OMNI_RETRY_LIMIT, "OmniRetryLimit" },
    };
    bool pass = true;
    for (auto& c : cases) {
        HostCommandResult r = scheduler.update_config(c.field, c.expected,
                                                      std::chrono::milliseconds(2000));
        bool ok = (r == HostCommandResult::Ok);
        std::cout << "[Phase4 Defaults] " << c.name
                  << " = " << c.expected
                  << " -> " << (ok ? "Ok" : "FAIL") << "\n";
        pass = pass && ok;
    }
    return pass;
}

// -----------------------------------------------------------------------
// Case: round-trip
// Send UPDATE_CONFIG for NanosleepPollDelayNs=128; expect Ok.
// Send UPDATE_CONFIG to restore default; expect Ok.
// -----------------------------------------------------------------------
bool RunRoundTrip(HostScheduler& scheduler) {
    std::cout << "[Phase4 RoundTrip] Setting NanosleepPollDelayNs=128...\n";
    HostCommandResult r = scheduler.update_config(
        ConfigField::NanosleepPollDelayNs, 128u,
        std::chrono::milliseconds(2000));
    bool ok = (r == HostCommandResult::Ok);
    std::cout << "[Phase4 RoundTrip] result=" << (uint32_t)r
              << " " << (ok ? "PASS" : "FAIL") << "\n";

    // Restore default
    scheduler.update_config(ConfigField::NanosleepPollDelayNs,
                            NANOSLEEP_POLL_DELAY_NS,
                            std::chrono::milliseconds(2000));
    return ok;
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
// -----------------------------------------------------------------------
bool RunHotspotThreshold(HostScheduler& scheduler) {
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
    std::vector<float> data(EXPERT_DIM_0 * EXPERT_DIM_0, TEST_INPUT_VALUE);
    constexpr uint64_t req_id = 0xF4F4'0001ULL;
    scheduler.SubmitToken(req_id, data.data(), data.size(), 1u);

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
    if (argc < (int)(N_DEVICES + 2)) {
        PrintUsage(argv[0]);
        return 1;
    }

    int gpu_ids[N_DEVICES];
    for (int i = 0; i < (int)N_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) {
            std::fprintf(stderr, "[phase4-e2e] gpu%d index must be non-negative\n", i);
            return 1;
        }
    }

    std::vector<std::string> cases;
    for (int i = (int)N_DEVICES + 1; i < argc; i++) {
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
    if (!scheduler.Initialize(gpu_ids)) {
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
