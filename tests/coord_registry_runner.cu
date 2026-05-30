// Phase 4B coord-registry E2E — exercises the CoordType dispatch + state machine with the
// test-only TestEcho dummy. Build with -DTAPID_TEST_COORD (see `make coord-e2e`).
// Usage: ./coord_registry_runner <gpu0> ... <gpuN> [--all | --case <name>]
// Cases: testecho-lifecycle
//
// What it proves (the multi-party, multi-stage state machine):
//   EMPTY --requester--> PENDING --provider(peer)--> CLAIMED --requester--> GRANTED
//         --provider+host--> FULFILLED --requester--> STALED --provider(P2P)--> CANCELED
//         --requester--> EMPTY
// Each transition is owned by a specific party; the dummy rides the SAME generic CAS
// protocol as the real ExpertShare type, differing only at the dispatched leaves.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "host_scheduler.cuh"

#ifndef TAPID_TEST_COORD
int main() {
    std::fprintf(stderr,
        "[coord-e2e] built without -DTAPID_TEST_COORD; nothing to run.\n");
    return 1;
}
#else

namespace {

const char* StatusName(CoordStatus s) {
    switch (s) {
        case CR_EMPTY:    return "EMPTY";
        case CR_PENDING:  return "PENDING";
        case CR_CLAIMED:  return "CLAIMED";
        case CR_GRANTED:  return "GRANTED";
        case CR_FULFILLED:return "FULFILLED";
        case CR_STALED:   return "STALED";
        case CR_CANCELED: return "CANCELED";
        default:          return "?";
    }
}

// Locate the slot index of the (single) TestEcho request in a CRQ snapshot. Returns
// UINT32_MAX if none present yet. The request keeps its slot for its whole lifetime.
uint32_t FindTestEchoSlot(const CoordRequestQueue& q) {
    for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
        if (q.slots[i].type == CoordType::TestEcho) return i;
    }
    return UINT32_MAX;
}

// -----------------------------------------------------------------------
// Case: testecho-lifecycle
// Inject one TestEcho request on device 0; observe its slot transition through the
// full coordination lifecycle and back to EMPTY, asserting multi-party ownership.
// -----------------------------------------------------------------------
bool RunTestEchoLifecycle(HostScheduler& scheduler) {
    // Slow every daemon loop so each state dwells long enough to be caught by host polling
    // over cudaMemcpy. Transitions are µs-fast at the default 64ns poll delay; at 5ms each
    // handshake step dwells ~5-15ms, comfortably observable. Pure timing — does not change
    // the protocol or which party owns each transition.
    constexpr uint32_t kSlowPollNs = 5'000'000u;  // 5 ms
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, kSlowPollNs,
                            std::chrono::milliseconds(2000));

    std::cout << "[CoordRegistry] Injecting one TestEcho request on dev0...\n";
    scheduler.InjectTestCoord(0);

    // Poll dev0's CRQ tightly; record the ordered sequence of distinct statuses on the
    // TestEcho slot, plus the provider device that claimed it.
    std::vector<CoordStatus> seq;
    uint32_t tracked_slot = UINT32_MAX;
    uint32_t provider_dev = UINT32_MAX;
    bool saw_active = false;          // observed any status in [PENDING..CANCELED]
    bool returned_to_empty = false;

    CoordRequestQueue q{};   // reused buffer; non-copyable (atomics), filled via out-param
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline) {
        scheduler.ReadAgentCRQ(0, q);

        if (tracked_slot == UINT32_MAX) tracked_slot = FindTestEchoSlot(q);
        if (tracked_slot != UINT32_MAX) {
            const CoordRequest& r = q.slots[tracked_slot];
            CoordStatus st = r.status.load(cuda::memory_order_relaxed);
            if (seq.empty() || seq.back() != st) {
                seq.push_back(st);
                std::cout << "[CoordRegistry] dev0 slot" << tracked_slot
                          << " -> " << StatusName(st)
                          << " (prov_dev=" << r.provider_device_id << ")\n";
            }
            if (st >= CR_PENDING && st <= CR_CANCELED) saw_active = true;
            if (r.provider_device_id != UINT32_MAX && provider_dev == UINT32_MAX)
                provider_dev = r.provider_device_id;
            // Terminal: the lifecycle ran (we saw an active status) and the slot is now EMPTY.
            if (saw_active && st == CR_EMPTY) { returned_to_empty = true; break; }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // ---- Assertions ----
    // Host polling over cudaMemcpy may miss an individual transient transition, so the
    // assertions verify the ORDER and the key milestones rather than requiring every one of
    // the seven states to be sampled. Correct ordering of whatever WAS observed, plus the
    // milestones below, is sufficient to prove the multi-party, multi-stage state machine.
    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    CoordStatus max_st = CR_EMPTY;
    for (CoordStatus s : seq) if (s > max_st) max_st = s;

    // Observed statuses form an ordered subsequence of the canonical lifecycle: strictly
    // increasing, except the single terminal reset to EMPTY after CANCELED.
    bool monotonic = !seq.empty();
    for (size_t i = 1; i < seq.size() && monotonic; i++) {
        bool forward  = seq[i] > seq[i - 1];
        bool terminal = (seq[i] == CR_EMPTY && i == seq.size() - 1);
        monotonic = forward || terminal;
    }
    auto saw = [&](CoordStatus s) {
        return std::find(seq.begin(), seq.end(), s) != seq.end();
    };

    check("a peer device claimed it (prov_dev != 0, valid)",
          provider_dev != UINT32_MAX && provider_dev != 0 && provider_dev < N_DEVICES);
    check("observed GRANTED (requester-owned permit)", saw(CR_GRANTED));
    check("reached FULFILLED (provider+host finalize completed)", max_st >= CR_FULFILLED);
    check("observed retraction phase (STALED or CANCELED)",
          saw(CR_STALED) || saw(CR_CANCELED));
    check("slot returned to EMPTY (requester-owned cleanup)", returned_to_empty);
    check("transitions ordered through the lifecycle", monotonic);

    return pass;
}

bool RunCase(HostScheduler& scheduler, const std::string& name) {
    if (name == "testecho-lifecycle") return RunTestEchoLifecycle(scheduler);
    std::cerr << "[coord-e2e] Unknown case: " << name << std::endl;
    return false;
}

constexpr const char* kAllCases[] = { "testecho-lifecycle" };

}  // namespace

int main(int argc, char** argv) {
    if (argc < (int)(N_DEVICES + 2)) {
        std::fprintf(stderr,
            "Usage: %s <gpu0> ... <gpuN> [--all | --case <name>]\n"
            "Cases: testecho-lifecycle\n", argv[0]);
        return 1;
    }

    int gpu_ids[N_DEVICES];
    for (int i = 0; i < (int)N_DEVICES; i++) gpu_ids[i] = std::atoi(argv[i + 1]);

    std::vector<std::string> cases;
    for (int i = (int)N_DEVICES + 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--all") { for (const char* c : kAllCases) cases.emplace_back(c); }
        else if (arg == "--case" && i + 1 < argc) cases.emplace_back(argv[++i]);
    }
    if (cases.empty()) for (const char* c : kAllCases) cases.emplace_back(c);

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids)) {
        std::cerr << "[coord-e2e] Failed to initialize" << std::endl;
        return 1;
    }
    scheduler.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    bool all_passed = true;
    for (const std::string& c : cases) {
        std::cout << "[coord-e2e] RUN " << c << std::endl;
        bool passed = RunCase(scheduler, c);
        std::cout << "[coord-e2e] RESULT " << c << " " << (passed ? "PASS" : "FAIL") << std::endl;
        all_passed = all_passed && passed;
    }

    scheduler.Shutdown();
    std::cout << "[coord-e2e] " << (all_passed ? "ALL PASS" : "SOME FAIL") << std::endl;
    return all_passed ? 0 : 1;
}

#endif  // TAPID_TEST_COORD
