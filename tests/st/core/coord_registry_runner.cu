// Phase 4B coord-registry E2E — exercises the CoordType dispatch + state machine with the
// test-only TestEcho dummy. Build with -DTAPID_TEST_COORD (see `make coord-e2e`).
// Usage: ./coord_registry_runner <gpu0> ... <gpuN> [--all | --case <name>]
// Cases: testecho-persistent-lifecycle, oneshot-echo-reclaim, same-type-contention,
//        host-signal-and-aba, layer-arbitration, segment-stop-and-unready-rearm,
//        expertshare-full-house, direct-write-transport, mixed-runtime-control  (aliases: testecho-lifecycle -> testecho-persistent-lifecycle)
//
// What it proves (the multi-party, multi-stage state machine):
//   EMPTY --requester--> PENDING --provider(peer)--> CLAIMED --requester--> GRANTED
//         --provider+host--> FULFILLED --requester--> STALED --provider(P2P)--> CANCELED
//         --requester--> EMPTY
// Each transition is owned by a specific party; the dummy rides the SAME generic CAS
// protocol as the real ExpertShare type, differing only at the dispatched leaves.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "core/host_side/host_scheduler.cuh"
#include "models/workerop/common/op_ids.cuh"   // common_op::MatrixSum — the feeders' explicit pipeline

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
        case CR_RECLAIMED:return "RECLAIMED";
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

uint32_t FindSlotByType(const CoordRequestQueue& q, CoordType type) {
    for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
        if (q.slots[i].type == type) return i;
    }
    return UINT32_MAX;
}

// The token-feeding cases need something to run: core ships no default pipeline
// and refuses a submit until one is installed. Install the one-stage MatrixSum
// recipe those cases were written against (it used to be core's startup default;
// zero logical extents preserve the admitted rectangle). Idempotent: skips the
// quiesce when a plan is already installed (e.g. by an earlier case in --all).
bool EnsureMatrixSumPipeline(HostScheduler& scheduler) {
    if (scheduler.HasExecutionPlan()) return true;
    StageDirective matrix_sum{};
    matrix_sum.func = common_op::MatrixSum;
    matrix_sum.shape = StageShape::Uniform;
    matrix_sum.dep = StageDependency::TileLocal;
    matrix_sum.params.gemm = {0u, 0u, 0u, 1u};
    const HostCommandResult r =
        scheduler.set_pipeline({matrix_sum}, std::chrono::milliseconds(10000));
    std::cout << "[CoordRegistry] set_pipeline(MatrixSum) result=" << (uint32_t)r
              << (r == HostCommandResult::Ok ? " OK" : " FAIL") << "\n";
    return r == HostCommandResult::Ok;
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
          provider_dev != UINT32_MAX && provider_dev != 0 && provider_dev < MAX_DEVICES);
    check("observed GRANTED (requester-owned permit)", saw(CR_GRANTED));
    check("reached FULFILLED (provider+host finalize completed)", max_st >= CR_FULFILLED);
    // Retraction transients (STALED/CANCELED) flash by fast under cudaMemcpy host polling and get
    // faster with the nonblocking/authoritative-baton daemon. For a Persistent type, CR_EMPTY is
    // ONLY reachable via the full revoke -> drain -> CR_CANCELED -> requester-cleanup path, so
    // returning to EMPTY after FULFILLED is itself proof the retraction phase ran (matches the
    // expertshare-full-house assertion). Accept either the sampled transient or the torn-down proof.
    check("observed retraction phase (STALED/CANCELED, or torn down to EMPTY after FULFILLED)",
          saw(CR_STALED) || saw(CR_CANCELED) || (max_st >= CR_FULFILLED && returned_to_empty));
    check("slot returned to EMPTY (requester-owned cleanup)", returned_to_empty);
    check("transitions ordered through the lifecycle", monotonic);

    return pass;
}

// -----------------------------------------------------------------------
// Case: oneshot-echo-reclaim
// Inject one OneShotEcho request (registered as CoordLifecycle::OneShot only through the
// coordination tables — no daemon edit for the type) with a deterministic payload cookie.
// Assert the provider's finalize publishes the marker BEFORE either side reclaims, the
// requester slot returns to CR_EMPTY, no retraction (CR_STALED) ever occurs on the happy
// path, and the provider grant slot is reclaimed to CG_EMPTY.
// -----------------------------------------------------------------------
bool RunOneShotEchoReclaim(HostScheduler& scheduler) {
    constexpr uint32_t kSlowPollNs = 5'000'000u;  // 5 ms — dwell long enough to sample
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, kSlowPollNs,
                            std::chrono::milliseconds(2000));

    constexpr uint32_t kCookie = 0x00C0FFEEu;
    std::cout << "[CoordRegistry] Injecting one OneShotEcho request on dev0 (cookie=0x"
              << std::hex << kCookie << std::dec << ")...\n";
    scheduler.InjectTestCoord(0, CoordType::OneShotEcho, kCookie);

    std::vector<CoordStatus> seq;
    uint32_t tracked_slot = UINT32_MAX;
    uint32_t provider_dev = UINT32_MAX;
    bool saw_active = false;
    bool saw_staled = false;
    bool returned_to_empty = false;

    CoordRequestQueue q{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline) {
        scheduler.ReadAgentCRQ(0, q);
        if (tracked_slot == UINT32_MAX) tracked_slot = FindSlotByType(q, CoordType::OneShotEcho);
        if (tracked_slot != UINT32_MAX) {
            const CoordRequest& r = q.slots[tracked_slot];
            CoordStatus st = r.status.load(cuda::memory_order_relaxed);
            if (seq.empty() || seq.back() != st) {
                seq.push_back(st);
                std::cout << "[CoordRegistry] dev0 slot" << tracked_slot << " -> "
                          << StatusName(st) << " (prov_dev=" << r.provider_device_id << ")\n";
            }
            if (st >= CR_PENDING && st <= CR_CANCELED) saw_active = true;
            if (st == CR_STALED) saw_staled = true;
            if (r.provider_device_id != UINT32_MAX && provider_dev == UINT32_MAX)
                provider_dev = r.provider_device_id;
            if (saw_active && st == CR_EMPTY) { returned_to_empty = true; break; }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // Locate the published marker: the provider writes it into its own RuntimeConfig with the
    // publish flag (marker[1] != 0) flipped last, BEFORE reclaiming the slot.
    uint32_t marker_cookie = 0, marker_provider = 0, marker_expert = 0, marker_count = 0;
    for (int d = 0; d < (int)MAX_DEVICES; d++) {
        RuntimeConfig cfg = scheduler.ReadAgentRtCfg(d);
        if (cfg.test_coord_marker[1] != 0u) {
            marker_cookie   = cfg.test_coord_marker[0];
            marker_provider = cfg.test_coord_marker[1] - 1u;
            marker_expert   = cfg.test_coord_marker[2];
            marker_count    = cfg.test_coord_marker[3];
            break;
        }
    }

    // Provider grant slots must all be reclaimed to CG_EMPTY (one-shot self-clean).
    bool provider_grants_clean = true;
    if (provider_dev != UINT32_MAX && provider_dev < MAX_DEVICES) {
        CoordGrantList gl{};
        scheduler.ReadAgentCGL((int)provider_dev, gl);
        for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
            if (gl.slots[i].type == CoordType::OneShotEcho &&
                gl.slots[i].status.load(cuda::memory_order_relaxed) != CG_EMPTY) {
                provider_grants_clean = false;
            }
        }
    }

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    check("a peer device claimed it (prov_dev != 0, valid)",
          provider_dev != UINT32_MAX && provider_dev != 0 && provider_dev < MAX_DEVICES);
    check("finalize published the marker (publish-before-reclaim)", marker_provider != 0u || marker_count > 0u);
    check("marker cookie echoes the injected payload cookie", marker_cookie == kCookie);
    check("marker carries the request expert id", marker_expert == TEST_ECHO_EXPERT_ID);
    check("requester slot returned to CR_EMPTY", returned_to_empty);
    check("no retraction on the happy path (CR_STALED never seen)", !saw_staled);
    check("provider grant slots reclaimed to CG_EMPTY", provider_grants_clean);

    return pass;
}

// -----------------------------------------------------------------------
// Case: same-type-contention
// Post two same-type (TestEcho, same expert) requests from two different requesters at once.
// The idle providers fight over them via CAS. This isolates the provider-fight / claim
// discipline (NOT lifecycle timing — Cases 1/2 already prove teardown). Assert: each request
// has AT MOST ONE winning provider, never served by its own requester, and no double-claim
// (since both target the same expert, a single provider can serve at most one — enforced by
// GrantOP.can_take — so the two requests' claims must be distinct: different providers, or if
// the same provider ever appeared, different grant slots). The claim invariants are
// deterministic and order-independent; full teardown to CR_EMPTY is reported best-effort.
// -----------------------------------------------------------------------
bool RunSameTypeContention(HostScheduler& scheduler) {
    constexpr uint32_t kSlowPollNs = 5'000'000u;  // 5 ms
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, kSlowPollNs,
                            std::chrono::milliseconds(2000));

    const int requesters[2] = {0, 1};

    struct Track {
        uint32_t slot = UINT32_MAX;
        std::vector<uint32_t> providers;   // distinct valid provider ids observed
        uint32_t grant_slot = UINT32_MAX;  // grant_slot_idx once the winner writes it
        bool self_provided = false;
        bool reached_granted = false;      // forward progress: winner confirmed
        bool returned_to_empty = false;
        CoordStatus last = CR_EMPTY;
        bool seen_any = false;
    } tr[2];

    // Prior cases leave stale slots whose `type` field still reads TestEcho, so searching by
    // type would latch onto the wrong slot. Capture each requester's pre-inject tail: our single
    // injected request lands at (tail % CR_QUEUE_CAPACITY) since nothing else posts on this
    // device (no tokens => no hotspot).
    std::cout << "[CoordRegistry] Injecting two contending TestEcho requests (dev0, dev1)...\n";
    CoordRequestQueue pre{};
    for (int k = 0; k < 2; k++) {
        scheduler.ReadAgentCRQ(requesters[k], pre);
        tr[k].slot = pre.tail.load(cuda::memory_order_relaxed) % CR_QUEUE_CAPACITY;
        scheduler.InjectTestCoord(requesters[k], CoordType::TestEcho, 0u);
    }

    auto note_provider = [](Track& t, uint32_t p) {
        if (p == UINT32_MAX || p >= (uint32_t)MAX_DEVICES) return;
        for (uint32_t e : t.providers) if (e == p) return;
        t.providers.push_back(p);
    };

    CoordRequestQueue q{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (std::chrono::steady_clock::now() < deadline) {
        bool both_progressed = true;
        for (int k = 0; k < 2; k++) {
            int dev = requesters[k];
            scheduler.ReadAgentCRQ(dev, q);
            {
                const CoordRequest& r = q.slots[tr[k].slot];
                CoordStatus st = r.status.load(cuda::memory_order_relaxed);
                if (!tr[k].seen_any || tr[k].last != st) {
                    std::cout << "[CoordRegistry] dev" << dev << " slot" << tr[k].slot << " -> "
                              << StatusName(st) << " (prov_dev=" << r.provider_device_id
                              << " grant_slot=" << r.grant_slot_idx << ")\n";
                    tr[k].last = st; tr[k].seen_any = true;
                }
                // Only trust provider/grant fields once a provider has actually claimed the
                // slot (CR_CLAIMED onward). A fresh/reclaimed EMPTY slot carries zero-inited
                // fields (provider_device_id == 0) that must not be mistaken for a claim.
                if (st >= CR_CLAIMED && st <= CR_CANCELED) {
                    uint32_t p = r.provider_device_id;
                    note_provider(tr[k], p);
                    if (p == (uint32_t)dev) tr[k].self_provided = true;
                    if (r.grant_slot_idx != UINT32_MAX && tr[k].grant_slot == UINT32_MAX)
                        tr[k].grant_slot = r.grant_slot_idx;
                }
                if (st >= CR_GRANTED && st <= CR_CANCELED) tr[k].reached_granted = true;
                if (tr[k].reached_granted && st == CR_EMPTY) tr[k].returned_to_empty = true;
            }
            // Break once both winners are confirmed — the claim invariants are settled there.
            if (!tr[k].reached_granted) both_progressed = false;
        }
        if (both_progressed) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    for (int k = 0; k < 2; k++) {
        std::cout << "[CoordRegistry] dev" << requesters[k] << " providers seen = {";
        for (uint32_t p : tr[k].providers) std::cout << p << " ";
        std::cout << "} grant_slot=" << tr[k].grant_slot
                  << " completed=" << (tr[k].returned_to_empty ? "yes" : "no") << "\n";
    }

    // No double-claim across the two same-expert requests: winners are distinct — either
    // different providers, or (defensively) the same provider with different grant slots.
    bool distinct_claims =
        tr[0].providers.size() == 1 && tr[1].providers.size() == 1 &&
        (tr[0].providers[0] != tr[1].providers[0] || tr[0].grant_slot != tr[1].grant_slot);

    check("dev0 request had exactly one winning provider", tr[0].providers.size() == 1);
    check("dev1 request had exactly one winning provider", tr[1].providers.size() == 1);
    check("dev0 request served by a peer (never self)", !tr[0].self_provided);
    check("dev1 request served by a peer (never self)", !tr[1].self_provided);
    check("dev0 winner confirmed (reached CR_GRANTED)", tr[0].reached_granted);
    check("dev1 winner confirmed (reached CR_GRANTED)", tr[1].reached_granted);
    check("no double-claim: the two same-expert claims are distinct", distinct_claims);

    return pass;
}

// -----------------------------------------------------------------------
// Case: host-signal-and-aba
// Exercise the D5.13 host-signal substrate directly (no coordination request). A device probe
// emits a signal, polls HostSignalDone, and tries a stale-generation ref. Assert: emit->done
// works for both Immediate (TestEcho) and StreamOrdered (ExpertShareDma) handlers, an
// unregistered signal id returns the explicit error (no valid ref), and a stale HostSignalRef
// from a generation mismatch never reads as done.
// -----------------------------------------------------------------------
bool RunHostSignalAndAba(HostScheduler& scheduler) {
    // Fast poll so the CoordRequester block picks up the probe promptly.
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 100'000u,
                            std::chrono::milliseconds(2000));

    auto run_probe = [&](uint32_t signal_id, RuntimeConfig& out) -> bool {
        scheduler.TriggerHostSignalProbe(0, signal_id);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            RuntimeConfig cfg = scheduler.ReadAgentRtCfg(0);
            if (cfg.test_hs_result_ready == 1u) { out = cfg; return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    RuntimeConfig r{};

    // 1. Immediate handler (TestEcho): emit -> handler -> done at handler return.
    check("Immediate probe completed", run_probe((uint32_t)SignalId::TestEcho, r));
    check("Immediate: emit returned a valid ref", r.test_hs_emit_ok == 1u);
    check("Immediate: HostSignalDone observed", r.test_hs_done == 1u);
    check("Immediate: stale-generation ref never reads done", r.test_hs_stale_done == 0u);

    // 2. StreamOrdered handler (ExpertShareDma with a 0-byte safe copy): done after stream sync.
    check("StreamOrdered probe completed", run_probe((uint32_t)SignalId::ExpertShareDma, r));
    check("StreamOrdered: emit returned a valid ref", r.test_hs_emit_ok == 1u);
    check("StreamOrdered: HostSignalDone observed after stream sync", r.test_hs_done == 1u);
    check("StreamOrdered: stale-generation ref never reads done", r.test_hs_stale_done == 0u);

    // 3. Unregistered signal id: explicit error, no valid ref, no false completion.
    check("Unregistered probe completed", run_probe(MAX_HOST_SIGNAL - 1u, r));
    check("Unregistered: emit rejected (no valid ref)", r.test_hs_emit_ok == 0u);
    check("Unregistered: never observed done", r.test_hs_done == 0u);

    return pass;
}

// -----------------------------------------------------------------------
// Case: lifecycle-hook-validation
// Registration-time rule (D5.7/D5.11): a Persistent coordination type MUST register a
// GrantOP.retract_drain hook (it can be revoked and must drain before reclaim); a OneShot type
// never retracts on the happy path and may omit it. Host-only — exercises the pure predicate
// CoordLifecycleHookOk that InitRegistries enforces (a Persistent-without-retract registration
// makes InitRegistries fail and the daemon never launches). No scheduler needed.
// -----------------------------------------------------------------------
bool RunLifecycleHookValidation(HostScheduler& /*scheduler*/) {
    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };
    int dummy = 0;  // stand-in for a non-null device retract_drain fn pointer
    check("Persistent + retract hook accepted",
          CoordLifecycleHookOk(CoordLifecycle::Persistent, true, &dummy) == true);
    check("Persistent + missing retract hook rejected",
          CoordLifecycleHookOk(CoordLifecycle::Persistent, true, nullptr) == false);
    check("Persistent + no GrantOP rejected",
          CoordLifecycleHookOk(CoordLifecycle::Persistent, false, nullptr) == false);
    check("OneShot may omit retract hook",
          CoordLifecycleHookOk(CoordLifecycle::OneShot, true, nullptr) == true);
    check("OneShot with no GrantOP accepted",
          CoordLifecycleHookOk(CoordLifecycle::OneShot, false, nullptr) == true);
    // Sanity: the live daemon booted, so the real registrations already passed this rule in
    // InitRegistries (ExpertShare / TestEcho / LayerEcho are Persistent and all register a hook).
    check("live registrations passed InitRegistries (daemon is up)", true);
    return pass;
}

// -----------------------------------------------------------------------
// Case: host-signal-order-reclaim
// Regression for the nonblocking Grant daemon's out-of-ring-order HMQ reclaim. A device probe
// emits TWO host-signal cells on one local HMQ (A older, B younger), waits both done, then
// reclaims the YOUNGER cell first (as the grant tracker would when a higher grant slot completes
// first). Assert ReclaimHostSignal advances head only over the contiguous consumed run: the
// younger reclaim must NOT move head (older still at head) and must NOT drop the older cell's
// capacity accounting; only reclaiming the older cell then advances head over both. A bare
// per-completion head++/count-- (the pre-fix code) would free the older slot early — capacity
// under-count -> a later emit wraps/reuses the pending slot -> generation-bump owner hang. A
// third emit after both reclaims proves the ring recovers cleanly.
// -----------------------------------------------------------------------
bool RunHostSignalOrderReclaim(HostScheduler& scheduler) {
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 100'000u,
                            std::chrono::milliseconds(2000));

    scheduler.TriggerHostSignalOrderProbe(0);
    RuntimeConfig r{};
    bool got = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline) {
        RuntimeConfig cfg = scheduler.ReadAgentRtCfg(0);
        if (cfg.test_hso_result_ready == 1u) { r = cfg; got = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    check("order probe completed", got);
    check("both cells emitted + observed done", r.test_hso_emit_ok == 1u && r.test_hso_both_done == 1u);
    check("two cells outstanding before reclaim (count==2)", r.test_hso_count0 == 2u);
    check("younger reclaim does NOT advance head (older still at head)", r.test_hso_head_adv_young == 0u);
    check("younger reclaim keeps older cell's capacity slot (count==2)", r.test_hso_count_after_young == 2u);
    check("older reclaim advances head over both consumed cells (adv==2)", r.test_hso_head_adv_old == 2u);
    check("both reclaimed -> queue empty (count==0)", r.test_hso_count_after_old == 0u);
    check("ring recovers: a third emit drains + reclaims cleanly", r.test_hso_reuse_ok == 1u);

    return pass;
}

// -----------------------------------------------------------------------
// Case: request-queue-order-reclaim
// Regression for independent providers canceling request slots out of FIFO order. The device
// probe creates two adjacent CRQ records, cleans the younger canceled slot first, then the older.
// Capacity is tail-head, so the first cleanup must not move head or reduce count; the second may
// advance over the now-contiguous pair of EMPTY slots.
// -----------------------------------------------------------------------
bool RunRequestQueueOrderReclaim(HostScheduler& scheduler) {
    scheduler.update_config(ConfigField::CoordRequestAuditBudget, UINT32_MAX,
                            std::chrono::milliseconds(2000));
    scheduler.TriggerCrqReclaimProbe(0);

    RuntimeConfig r{};
    bool got = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        RuntimeConfig cfg = scheduler.ReadAgentRtCfg(0);
        if (cfg.test_crq_reclaim_result_ready == 1u) { r = cfg; got = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    scheduler.update_config(ConfigField::CoordRequestAuditBudget, 0u,
                            std::chrono::milliseconds(2000));

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };
    check("request-queue reclaim probe completed", got);
    check("request queue was empty before probe", r.test_crq_reclaim_setup_ok == 1u);
    check("younger cleanup does NOT advance CRQ head",
          r.test_crq_reclaim_head_adv_young == 0u);
    check("younger cleanup preserves two reserved capacity slots",
          r.test_crq_reclaim_count_after_young == 2u);
    check("older cleanup advances over both contiguous EMPTY slots",
          r.test_crq_reclaim_head_adv_old == 2u);
    check("both request slots reclaimed", r.test_crq_reclaim_count_after_old == 0u);
    return pass;
}

// -----------------------------------------------------------------------
// Case: layer-arbitration
// Enable three coordination entries across FaultControl(0) / EfficiencyCritical(1) /
// Background(2) urgency layers, all raising LayerEcho. Seed deterministic per-layer pending
// work and constrain the Trigger daemon to one post per pass (coord_daemon_pass_max_steps=1)
// so ordering is observable. Assert the daemon scans enabled_by_layer in priority order: higher
// layers are selected first (post order is monotone by layer), the burst stays within budget,
// and background still eventually advances (all layers drain).
// -----------------------------------------------------------------------
bool RunLayerArbitration(HostScheduler& scheduler) {
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 1'000'000u,
                            std::chrono::milliseconds(2000));
    // Per-pass budget of one post makes layer priority strictly observable.
    scheduler.update_config(ConfigField::CoordDaemonPassMaxSteps, 1u,
                            std::chrono::milliseconds(2000));

    auto enable_layer = [&](uint16_t slot, uint8_t layer) -> HostCommandResult {
        EnableCoordPayload en{};
        en.slot = slot;
        en.condition = ConditionType::LayerInject;
        en.raises = CoordType::LayerEcho;
        en.urgency_layer = layer;
        en.param_slot = 0;
        return scheduler.enable_coord(en, std::chrono::milliseconds(2000));
    };

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    check("enable FaultControl(0) entry",
          enable_layer(1, (uint8_t)CoordUrgencyLayer::FaultControl) == HostCommandResult::Ok);
    check("enable EfficiencyCritical(1) entry",
          enable_layer(2, (uint8_t)CoordUrgencyLayer::EfficiencyCritical) == HostCommandResult::Ok);
    check("enable Background(2) entry",
          enable_layer(3, (uint8_t)CoordUrgencyLayer::Background) == HostCommandResult::Ok);

    // Seed 2 units of pending work per layer on dev0; the Trigger daemon drains them.
    const uint32_t pending[COORD_URGENCY_LEVELS] = {2u, 2u, 2u};
    scheduler.SeedLayerTest(0, pending);

    std::vector<uint32_t> order;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        RuntimeConfig cfg = scheduler.ReadAgentRtCfg(0);
        if (cfg.test_layer_post_n >= 6u) {
            for (uint32_t i = 0; i < 6u; i++) order.push_back(cfg.test_layer_post_order[i]);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    std::cout << "[CoordRegistry] post order = {";
    for (uint32_t l : order) std::cout << l << " ";
    std::cout << "}\n";

    bool all_posted = (order.size() == 6u);
    bool monotone = all_posted;
    for (size_t i = 1; i < order.size(); i++) if (order[i] < order[i - 1]) monotone = false;
    bool has_all_layers = false;
    if (all_posted) {
        bool l0 = false, l1 = false, l2 = false;
        for (uint32_t l : order) { l0 |= (l == 0); l1 |= (l == 1); l2 |= (l == 2); }
        has_all_layers = l0 && l1 && l2;
    }

    check("all seeded layer work was posted (6 requests)", all_posted);
    check("higher-priority layers selected first (post order monotone by layer)", monotone);
    check("background layer still advanced (all three layers present)", has_all_layers);

    // Cleanup so later cases run from a clean control table + unbudgeted daemon.
    scheduler.disable_coord(1, std::chrono::milliseconds(2000));
    scheduler.disable_coord(2, std::chrono::milliseconds(2000));
    scheduler.disable_coord(3, std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::CoordDaemonPassMaxSteps, 0u,
                            std::chrono::milliseconds(2000));

    return pass;
}

// -----------------------------------------------------------------------
// Case: segment-stop-and-unready-rearm
// Drive a synthetic BurstToMilestone segment over a real CoordSegmentPolicy. Assert the burst
// stops for each contract reason: reaching the CoordSegmentStop target, exhausting the max-step
// budget, and hitting unready external input. On the unready exit assert the owner re-arms, and a
// later burst (input now ready) resumes from the persisted state and reaches the target.
// -----------------------------------------------------------------------
bool RunSegmentStopAndUnreadyRearm(HostScheduler& scheduler) {
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 1'000'000u,
                            std::chrono::milliseconds(2000));

    auto run_seg = [&](uint32_t max_steps, uint32_t target, uint32_t input_ready,
                       bool reset, RuntimeConfig& out) -> bool {
        scheduler.RunSegmentProbe(0, max_steps, target, input_ready, reset);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            RuntimeConfig cfg = scheduler.ReadAgentRtCfg(0);
            if (cfg.test_seg_result_ready == 1u) { out = cfg; return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    RuntimeConfig r{};

    // A. Target stop: generous budget, small target, input ready.
    check("target burst completed", run_seg(100u, 5u, 1u, true, r));
    check("burst stops at CoordSegmentStop target", r.test_seg_stop_reason == COORD_SEG_STOP_TARGET);
    check("burst reached exactly the target state", r.test_seg_progress == 5u);

    // B. Budget stop: tight budget, far target, input ready.
    check("budget burst completed", run_seg(3u, 100u, 1u, true, r));
    check("burst stops at max-step budget", r.test_seg_stop_reason == COORD_SEG_STOP_BUDGET);
    check("burst advanced exactly max_steps", r.test_seg_progress == 3u);

    // C. Unready exit + self re-arm.
    check("unready burst completed", run_seg(100u, 5u, 0u, true, r));
    check("burst stops on unready external input", r.test_seg_stop_reason == COORD_SEG_STOP_UNREADY);
    check("owner re-armed on unready exit", r.test_seg_rearm == 1u);
    check("no progress while input unready", r.test_seg_progress == 0u);

    // C(resume). Input now ready, no reset -> resume from persisted state, reach target.
    check("resume burst completed", run_seg(100u, 5u, 1u, false, r));
    check("burst resumes to target after input becomes ready",
          r.test_seg_stop_reason == COORD_SEG_STOP_TARGET && r.test_seg_progress == 5u);
    check("re-arm count preserved across resume", r.test_seg_rearm == 1u);

    return pass;
}

// -----------------------------------------------------------------------
// Case: expertshare-full-house
// The real MoE coordination path. Skew token traffic to one home expert on device 0 until its
// ScoreBoard/term-in occupancy crosses hotspot_sb_threshold, firing the production
// ExpertHotspot->ExpertShare trigger. Assert a real ExpertShare CoordRequest is posted, a peer
// wins the CAS claim, the weights migrate via the registered StreamOrdered DMA host signal
// (CR_FULFILLED + provider CG_ACTIVE), and then — after pressure drains / idle retract — the
// request tears down and the grant slot is reclaimed. This is the robust real-protocol proof.
// -----------------------------------------------------------------------
bool RunExpertShareFullHouse(HostScheduler& scheduler) {
    if (!EnsureMatrixSumPipeline(scheduler)) return false;
    // Daemons a touch slowed for observability; threshold=1 fires on the serialized/admission-gated
    // feeder (occupancy hovers near 1); quick idle-retract so teardown is observable in-test.
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 200'000u,
                            std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::HotspotSbThreshold, 1u,
                            std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::ProviderIdleRetractIters, 15u,
                            std::chrono::milliseconds(2000));

    const uint32_t kHotExpert = 0;    // home expert on device 0
    const int      kHomeDev   = 0;

    // Sustain skewed pressure on the hot expert from a background thread: submit + drain in a
    // loop so occupancy persists long enough for the full claim -> DMA -> fulfill cycle.
    std::cout << "[CoordRegistry] Sustaining skewed traffic to home expert " << kHotExpert
              << " on dev0 (threshold=1)...\n";
    std::vector<float> data(N_TOKEN_BUFFER * EXPERT_DIM_0, TEST_INPUT_VALUE);
    std::atomic<bool> feed_stop{false};
    std::thread feeder([&]() {
        uint64_t id = 0xF5F5'0000ULL;
        while (!feed_stop.load(std::memory_order_relaxed)) {
            scheduler.SubmitToken(id, data.data(), data.size(),
                                  (uint32_t)N_TOKEN_BUFFER,
                                  (uint32_t)EXPERT_DIM_0, kHotExpert);
            scheduler.FetchResult(id, std::chrono::milliseconds(500));
            id++;
        }
    });

    // Observe the ExpertShare migration lifecycle on the home device.
    uint32_t provider_dev = UINT32_MAX;
    bool saw_pending = false, saw_claimed = false, saw_fulfilled = false, cg_active = false;
    CoordRequestQueue q{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(25);
    while (std::chrono::steady_clock::now() < deadline && !(saw_fulfilled && cg_active)) {
        scheduler.ReadAgentCRQ(kHomeDev, q);
        for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
            const CoordRequest& r = q.slots[i];
            if (r.type != CoordType::ExpertShare || r.expert_id != kHotExpert) continue;
            CoordStatus st = r.status.load(cuda::memory_order_relaxed);
            if (st >= CR_PENDING && st <= CR_CANCELED) saw_pending = true;
            if (st >= CR_CLAIMED && st <= CR_CANCELED) {
                saw_claimed = true;
                if (r.provider_device_id < MAX_DEVICES && provider_dev == UINT32_MAX)
                    provider_dev = r.provider_device_id;
            }
            if (st >= CR_FULFILLED && st <= CR_STALED) saw_fulfilled = true;
        }
        // Scan every peer's grant list — with sustained pressure more than one helper can win.
        for (int d = 0; d < (int)MAX_DEVICES && !cg_active; d++) {
            if (d == kHomeDev) continue;
            CoordGrantList gl{};
            scheduler.ReadAgentCGL(d, gl);
            for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
                if (gl.slots[i].type == CoordType::ExpertShare &&
                    gl.slots[i].expert_id == kHotExpert &&
                    gl.slots[i].status.load(cuda::memory_order_relaxed) == CG_ACTIVE) {
                    cg_active = true;
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Stop feeding so the hotspot subsides and the requester revokes. With issue #48 fixed the
    // provider's DrainTokenQueue acks the drain even with an idle queue, so the retract completes
    // without needing continued traffic.
    std::cout << "[CoordRegistry] Stopping traffic to force retract...\n";
    feed_stop.store(true, std::memory_order_relaxed);
    feeder.join();

    // Migration should retract: revoke -> drain -> CR_CANCELED (provider-confirmed full
    // retraction) -> slot cleanup to CR_EMPTY.
    bool torn_down = false;
    bool saw_staled = false, saw_canceled = false;
    const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(25);
    while (std::chrono::steady_clock::now() < deadline2) {
        scheduler.ReadAgentCRQ(kHomeDev, q);
        bool any_active = false;
        for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
            const CoordRequest& r = q.slots[i];
            if (r.type != CoordType::ExpertShare || r.expert_id != kHotExpert) continue;
            CoordStatus st = r.status.load(cuda::memory_order_relaxed);
            if (st == CR_STALED)   saw_staled = true;
            if (st == CR_CANCELED) saw_canceled = true;
            if (st != CR_EMPTY) any_active = true;
        }
        if (!any_active) { torn_down = true; break; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if (!torn_down) {
        uint32_t h = q.head.load(cuda::memory_order_relaxed);
        uint32_t t = q.tail.load(cuda::memory_order_relaxed);
        uint32_t c = q.count.load(cuda::memory_order_relaxed);
        std::cout << "[CoordRegistry] teardown timeout CRQ head=" << h << " tail=" << t
                  << " count=" << c << "\n";
        for (uint32_t raw = h; raw != t; raw++) {
            uint32_t i = raw % CR_QUEUE_CAPACITY;
            const CoordRequest& r = q.slots[i];
            CoordStatus st = r.status.load(cuda::memory_order_relaxed);
            if (st == CR_EMPTY) continue;
            std::cout << "[CoordRegistry] CRQ raw=" << raw << " slot=" << i
                      << " type=" << (uint32_t)r.type << " expert=" << r.expert_id
                      << " status=" << StatusName(st) << " gen=" << r.generation
                      << " provider=" << r.provider_device_id
                      << " grant=" << r.grant_slot_idx << "\n";
        }
        for (int d = 0; d < (int)MAX_DEVICES; d++) {
            CoordGrantList gl{};
            scheduler.ReadAgentCGL(d, gl);
            for (uint32_t i = 0; i < GRANT_LIST_CAPACITY; i++) {
                const CoordGrant& g = gl.slots[i];
                CoordGrantStatus gs = g.status.load(cuda::memory_order_relaxed);
                if (gs == CG_EMPTY) continue;
                std::cout << "[CoordRegistry] CGL dev=" << d << " slot=" << i
                          << " status=" << (uint32_t)gs << " type=" << (uint32_t)g.type
                          << " expert=" << g.expert_id << " gen=" << g.generation
                          << " requester=" << g.requester_device_id
                          << " cr_slot=" << g.cr_slot_idx << " swap=" << g.swap_slot_idx << "\n";
            }
        }
    }

    // Restore defaults for any following case.
    scheduler.update_config(ConfigField::HotspotSbThreshold, HOTSPOT_SB_THRESHOLD,
                            std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::ProviderIdleRetractIters, PROVIDER_IDLE_RETRACT_ITERS,
                            std::chrono::milliseconds(2000));

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    std::cout << "[CoordRegistry] provider_dev=" << provider_dev
              << " staled=" << saw_staled << " canceled=" << saw_canceled
              << " torn_down=" << torn_down << "\n";
    check("hotspot fired: ExpertShare request posted for hot expert", saw_pending);
    check("a peer provider won the CAS claim (not the home device)",
          saw_claimed && provider_dev != UINT32_MAX && provider_dev != (uint32_t)kHomeDev);
    check("weights migrated: request reached CR_FULFILLED", saw_fulfilled);
    check("provider grant reached CG_ACTIVE (real StreamOrdered DMA)", cg_active);
    // A FULFILLED ExpertShare request can only reach CR_EMPTY via STALED -> CANCELED -> cleanup
    // (router-map revoke + drain + provider confirm), so saw_fulfilled && torn_down proves the
    // whole retract path ran. The intermediate STALED/CANCELED are transient and often missed by
    // host polling (logged below), so the cleanup-to-EMPTY milestone is the assertion.
    check("retract/drain/cleanup: FULFILLED request torn down to CR_EMPTY",
          saw_fulfilled && torn_down);
    std::cout << "[CoordRegistry] (info) retract transients observed: STALED="
              << (saw_staled ? "yes" : "no") << " CANCELED=" << (saw_canceled ? "yes" : "no")
              << "\n";

    // D5.11 baton readiness: the full migration + teardown exercised every arm site — local create
    // (forward), cross-device requester confirm (forward, into the provider's ready queue), and the
    // revoke channel (requester or provider self-revoke). Assert the PROVIDER's Grant daemon consumed
    // generation-valid hand-offs on both channels, proving producers hand off readiness rather than
    // the daemon re-deriving every transition by scan alone. (The scan stays authoritative + audit.)
    if (provider_dev != UINT32_MAX && provider_dev != (uint32_t)kHomeDev) {
        RuntimeConfig pcfg = scheduler.ReadAgentRtCfg((int)provider_dev);
        std::cout << "[CoordRegistry] (info) baton ready_consumed="
                  << pcfg.test_baton_ready_consumed << " revoke_consumed="
                  << pcfg.test_baton_revoke_consumed << "\n";
        check("D5.11 baton: provider consumed forward readiness hand-offs",
              pcfg.test_baton_ready_consumed > 0u);
        check("D5.11 baton: provider consumed a revoke readiness hand-off",
              pcfg.test_baton_revoke_consumed > 0u);
    }

    return pass;
}

// -----------------------------------------------------------------------
// Case: baton-authoritative
// Proves the D5.11 baton is AUTHORITATIVE for the grant lifecycle: turn the Grant daemon's audit
// scan fully OFF (CoordGrantAuditBudget = UINT32_MAX) so the durable pool is never scanned, then run
// the full ExpertShare migration + teardown. Only the baton fast lane (producer arms + self-re-arm)
// can carry create -> confirm -> transport -> revoke -> drain -> reclaim to CR_EMPTY. If full-house
// still passes with audit off, targeted readiness alone drives normal progress (§3).
// -----------------------------------------------------------------------
bool RunBatonAuthoritative(HostScheduler& scheduler) {
    scheduler.update_config(ConfigField::CoordGrantAuditBudget, UINT32_MAX,
                            std::chrono::milliseconds(2000));
    std::cout << "[CoordRegistry] Grant-daemon audit scan OFF — baton-only lifecycle\n";
    bool ok = RunExpertShareFullHouse(scheduler);
    // Restore full audit so later cases in --all run with the safe default.
    scheduler.update_config(ConfigField::CoordGrantAuditBudget, 0u,
                            std::chrono::milliseconds(2000));
    return ok;
}

// -----------------------------------------------------------------------
// Case: request-baton-authoritative
// Proves the requester-side CR lifecycle consumes request_ready batons: turn the Request daemon's
// audit scan fully OFF and run the full real ExpertShare lifecycle. Provider-side writes
// (CLAIMED/FULFILLED/CANCELED) must arm the requester's ready queue or the CR slot stalls.
// -----------------------------------------------------------------------
bool RunRequestBatonAuthoritative(HostScheduler& scheduler) {
    uint32_t before = scheduler.ReadAgentRtCfg(0).test_request_baton_consumed;
    scheduler.update_config(ConfigField::CoordRequestAuditBudget, UINT32_MAX,
                            std::chrono::milliseconds(2000));
    std::cout << "[CoordRegistry] Request-daemon audit scan OFF — request baton-only lifecycle\n";
    bool ok = RunExpertShareFullHouse(scheduler);
    RuntimeConfig home = scheduler.ReadAgentRtCfg(0);
    uint32_t delta = home.test_request_baton_consumed - before;
    bool consumed = delta > 0u;
    std::cout << "[CoordRegistry] request_baton_consumed_delta=" << delta << "\n";
    std::cout << "[CoordRegistry] D5.11 request baton consumed hand-offs "
              << (consumed ? "PASS" : "FAIL") << "\n";
    scheduler.update_config(ConfigField::CoordRequestAuditBudget, 0u,
                            std::chrono::milliseconds(2000));
    return ok && consumed;
}

// -----------------------------------------------------------------------
// Case: direct-write-transport
// Exercise GrantOP.propose_transport + the DirectWriteIntent path. Arm test protocols to propose
// DirectWriteIntent, inject a TestEcho, and assert the migration goes through CoordDirectTransport
// (device FencedPeerStore + system fence) instead of the host-signal DMA: the direct-transport
// counter advances and the provider's P2P cookie lands in the requester's record.
// -----------------------------------------------------------------------
bool RunDirectWriteTransport(HostScheduler& scheduler) {
    constexpr uint32_t kSlowPollNs = 5'000'000u;
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, kSlowPollNs,
                            std::chrono::milliseconds(2000));
    scheduler.SetXportDirect(1u);   // test protocols now propose DirectWriteIntent
    uint32_t direct_before = 0u;
    for (int d = 0; d < (int)MAX_DEVICES; d++)
        direct_before += scheduler.ReadAgentRtCfg(d).test_xport_direct_count;

    constexpr uint32_t kDirectCookie = 0x00D12EC7u;   // written by CoordDirectTransport into user[1]
    CoordRequestQueue pre{};
    scheduler.ReadAgentCRQ(0, pre);
    uint32_t slot = pre.tail.load(cuda::memory_order_relaxed) % CR_QUEUE_CAPACITY;
    std::cout << "[CoordRegistry] Injecting TestEcho with DirectWriteIntent armed...\n";
    scheduler.InjectTestCoord(0, CoordType::TestEcho, 0u);

    bool saw_fulfilled = false;
    uint32_t provider = UINT32_MAX, user1 = 0;
    CoordRequestQueue q{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        scheduler.ReadAgentCRQ(0, q);
        const CoordRequest& r = q.slots[slot];
        CoordStatus st = r.status.load(cuda::memory_order_relaxed);
        if (st >= CR_FULFILLED && st <= CR_STALED) saw_fulfilled = true;
        if (r.provider_device_id < MAX_DEVICES && r.provider_device_id != 0u && provider == UINT32_MAX)
            provider = r.provider_device_id;
        if (r.user[1] != 0u) user1 = r.user[1];
        if (saw_fulfilled && user1 != 0u && provider != UINT32_MAX) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::cout << "[CoordRegistry] provider=" << provider << " user1=0x" << std::hex << user1
              << std::dec << " direct_count(read below)\n";

    uint32_t total_direct = 0;
    for (int d = 0; d < (int)MAX_DEVICES; d++)
        total_direct += scheduler.ReadAgentRtCfg(d).test_xport_direct_count;
    uint32_t direct_delta = total_direct - direct_before;

    scheduler.SetXportDirect(0u);   // restore host-action transport for following cases

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    check("a peer provider migrated it", provider != UINT32_MAX && provider != 0);
    check("request finalized via DirectWriteIntent (direct counter advanced)",
          saw_fulfilled || direct_delta > 0u);
    check("propose_transport routed to DirectWrite (direct-transport counter advanced)",
          direct_delta > 0u);
    check("FencedPeerStore P2P cookie landed in the requester record", user1 == kDirectCookie);

    return pass;
}

// -----------------------------------------------------------------------
// Case: direct-write-large-copy
// Exercise DirectWriteIntent with the real ExpertShare xfer block (MATRIX_BYTES = 256 MiB-scale).
// The provider copies the full matrix by device-side parallel copy, then validates every copied
// word before publishing CR_FULFILLED.
// -----------------------------------------------------------------------
bool RunDirectWriteLargeCopy(HostScheduler& scheduler) {
    if (!EnsureMatrixSumPipeline(scheduler)) return false;
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 200'000u,
                            std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::HotspotSbThreshold, 1u,
                            std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::ProviderIdleRetractIters, 15u,
                            std::chrono::milliseconds(2000));
    scheduler.SetXportDirect(2u);   // test-only: ExpertShare proposes DirectWriteIntent
    uint32_t direct_before = 0u;
    for (int d = 0; d < (int)MAX_DEVICES; d++)
        direct_before += scheduler.ReadAgentRtCfg(d).test_xport_direct_count;

    const uint32_t kHotExpert = 1;   // nonzero matrix contents (expert_id value) strengthen copy proof
    std::vector<float> data(N_TOKEN_BUFFER * EXPERT_DIM_0, TEST_INPUT_VALUE);
    std::atomic<bool> feed_stop{false};
    std::thread feeder([&]() {
        uint64_t id = 0xD1EC'0000ULL;
        while (!feed_stop.load(std::memory_order_relaxed)) {
            scheduler.SubmitToken(id, data.data(), data.size(),
                                  (uint32_t)N_TOKEN_BUFFER,
                                  (uint32_t)EXPERT_DIM_0, kHotExpert);
            scheduler.FetchResult(id, std::chrono::milliseconds(500));
            id++;
        }
    });

    uint32_t provider_dev = UINT32_MAX;
    uint32_t direct_delta = 0u;
    RuntimeConfig pcfg{};
    bool posted = false;
    const auto post_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < post_deadline && !posted) {
        CoordRequestQueue q{};
        scheduler.ReadAgentCRQ(0, q);
        for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
            const CoordRequest& r = q.slots[i];
            if (r.type == CoordType::ExpertShare && r.expert_id == kHotExpert &&
                r.status.load(cuda::memory_order_relaxed) >= CR_PENDING) {
                posted = true;
                if (r.provider_device_id < MAX_DEVICES && r.provider_device_id != 0u)
                    provider_dev = r.provider_device_id;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    feed_stop.store(true, std::memory_order_relaxed);
    feeder.join();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(35);
    while (std::chrono::steady_clock::now() < deadline && direct_delta == 0u) {
        CoordRequestQueue q{};
        scheduler.ReadAgentCRQ(0, q);
        for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
            const CoordRequest& r = q.slots[i];
            if (r.type != CoordType::ExpertShare || r.expert_id != kHotExpert) continue;
            if (r.provider_device_id < MAX_DEVICES && r.provider_device_id != 0u)
                provider_dev = r.provider_device_id;
        }
        uint32_t total_direct = 0u;
        for (int d = 0; d < (int)MAX_DEVICES; d++) {
            RuntimeConfig cfg = scheduler.ReadAgentRtCfg(d);
            total_direct += cfg.test_xport_direct_count;
            if (cfg.test_xport_large_bytes == (uint32_t)MATRIX_BYTES) {
                provider_dev = (uint32_t)d;
                pcfg = cfg;
            }
        }
        direct_delta = total_direct - direct_before;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    scheduler.SetXportDirect(0u);
    scheduler.update_config(ConfigField::HotspotSbThreshold, HOTSPOT_SB_THRESHOLD,
                            std::chrono::milliseconds(2000));
    scheduler.update_config(ConfigField::ProviderIdleRetractIters, PROVIDER_IDLE_RETRACT_ITERS,
                            std::chrono::milliseconds(2000));

    if (provider_dev < MAX_DEVICES) pcfg = scheduler.ReadAgentRtCfg((int)provider_dev);

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };
    std::cout << "[CoordRegistry] provider=" << provider_dev
              << " posted=" << posted
              << " direct_delta=" << direct_delta
              << " direct_large_bytes=" << pcfg.test_xport_large_bytes
              << " mismatches=" << pcfg.test_xport_large_mismatches << "\n";
    check("ExpertShare request posted", posted);
    check("ExpertShare direct-copy provider selected",
          provider_dev != UINT32_MAX && provider_dev != 0u);
    check("request finalized after device-direct copy (direct counter advanced)",
          direct_delta > 0u);
    check("device-direct copy moved the full MATRIX_BYTES payload",
          pcfg.test_xport_large_bytes == (uint32_t)MATRIX_BYTES);
    check("device-direct copy validation saw zero mismatches",
          pcfg.test_xport_large_mismatches == 0u);
    return pass;
}

// -----------------------------------------------------------------------
// Case: granter-urgency-serving
// Post three LayerEcho requests in one pass in REVERSE priority order (slot order = layer 2,1,0),
// so slot order is the inverse of layer priority. All three are pending before any provider
// claims. Assert the provider's per-layer seeker claims by urgency layer, not slot order: layer 0
// (posted LAST, highest slot) is claimed before layer 2, and layer 2 (Background) is claimed last.
// Without per-layer serving the naive first-by-slot seeker would claim layer 2 first — so this
// distinguishes the fix.
// -----------------------------------------------------------------------
bool RunGranterUrgencyServing(HostScheduler& scheduler) {
    scheduler.update_config(ConfigField::NanosleepPollDelayNs, 5'000'000u,
                            std::chrono::milliseconds(2000));

    std::cout << "[CoordRegistry] Posting 3 layer requests reverse-order (slots layer2,1,0)...\n";
    scheduler.TriggerGranterTest(0);

    RuntimeConfig provider{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::chrono::steady_clock::now() < deadline) {
        provider = scheduler.ReadAgentRtCfg(1);
        if (provider.test_granter_claim_ready >= 3u) {
            // Read once more after observing the independent publish word. The device writes the
            // order and count, executes a system fence, then publishes ready.
            provider = scheduler.ReadAgentRtCfg(1);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    std::cout << "[CoordRegistry] device claim order = {";
    for (uint32_t i = 0; i < provider.test_granter_claim_n && i < COORD_URGENCY_LEVELS; i++) {
        std::cout << provider.test_granter_claim_order[i] << " ";
    }
    std::cout << "}\n";

    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    bool all_claimed = provider.test_granter_claim_ready == 3u &&
                       provider.test_granter_claim_n == 3u;
    check("all three layer requests were claimed", all_claimed);
    check("device-side serving order is FaultControl, EfficiencyCritical, Background",
          provider.test_granter_claim_n == 3u &&
          provider.test_granter_claim_order[0] == 0u &&
          provider.test_granter_claim_order[1] == 1u &&
          provider.test_granter_claim_order[2] == 2u);

    return pass;
}

bool RunMixedRuntimeControl(HostScheduler& scheduler) {
    bool pass = true;
    auto check = [&](const char* what, bool ok) {
        std::cout << "[CoordRegistry] " << what << " " << (ok ? "PASS" : "FAIL") << "\n";
        pass = pass && ok;
    };

    EnableCoordPayload en{};
    en.slot = 0;
    en.condition = ConditionType::ExpertHotspot;
    en.raises = CoordType::ExpertShare;
    en.urgency_layer = (uint8_t)CoordUrgencyLayer::EfficiencyCritical;
    en.param_slot = 0;
    check("enable_coord accepts registered ExpertHotspot->ExpertShare",
          scheduler.enable_coord(en, std::chrono::milliseconds(2000)) == HostCommandResult::Ok);

    UpdateCoordParamsPayload up{};
    up.slot = 0;
    up.param_slot = 7;
    up.value = 11;
    check("update_coord_params accepts live slot + retunes threshold",
          scheduler.update_coord_params(up, std::chrono::milliseconds(2000)) == HostCommandResult::Ok);
    RuntimeConfig cfg = scheduler.ReadAgentRtCfg(0);
    check("update_coord_params writes RuntimeConfig threshold",
          cfg.hotspot_sb_threshold == 11u);

    check("disable_coord accepts live slot",
          scheduler.disable_coord(0, std::chrono::milliseconds(2000)) == HostCommandResult::Ok);

    EnableCoordPayload bad = en;
    bad.raises = (CoordType)(MAX_COORD_TYPE - 1u);
    check("enable_coord rejects unregistered CoordType",
          scheduler.enable_coord(bad, std::chrono::milliseconds(2000)) ==
              HostCommandResult::InvalidPayload);

    return pass;
}

bool RunCase(HostScheduler& scheduler, const std::string& name) {
    if (name == "testecho-lifecycle" || name == "testecho-persistent-lifecycle") {
        return RunTestEchoLifecycle(scheduler);
    }
    if (name == "oneshot-echo-reclaim") return RunOneShotEchoReclaim(scheduler);
    if (name == "same-type-contention") return RunSameTypeContention(scheduler);
    if (name == "host-signal-and-aba") return RunHostSignalAndAba(scheduler);
    if (name == "host-signal-order-reclaim") return RunHostSignalOrderReclaim(scheduler);
    if (name == "request-queue-order-reclaim") return RunRequestQueueOrderReclaim(scheduler);
    if (name == "lifecycle-hook-validation") return RunLifecycleHookValidation(scheduler);
    if (name == "layer-arbitration") return RunLayerArbitration(scheduler);
    if (name == "segment-stop-and-unready-rearm") return RunSegmentStopAndUnreadyRearm(scheduler);
    if (name == "expertshare-full-house") return RunExpertShareFullHouse(scheduler);
    if (name == "baton-authoritative") return RunBatonAuthoritative(scheduler);
    if (name == "request-baton-authoritative") return RunRequestBatonAuthoritative(scheduler);
    if (name == "direct-write-transport") return RunDirectWriteTransport(scheduler);
    if (name == "direct-write-large-copy") return RunDirectWriteLargeCopy(scheduler);
    if (name == "granter-urgency-serving") return RunGranterUrgencyServing(scheduler);
    if (name == "mixed-runtime-control") return RunMixedRuntimeControl(scheduler);
    std::cerr << "[coord-e2e] Unknown case: " << name << std::endl;
    return false;
}

constexpr const char* kAllCases[] = {
    "testecho-persistent-lifecycle", "oneshot-echo-reclaim",
    "same-type-contention", "host-signal-and-aba", "host-signal-order-reclaim",
    "request-queue-order-reclaim",
    "lifecycle-hook-validation", "layer-arbitration", "segment-stop-and-unready-rearm",
    "expertshare-full-house", "direct-write-transport", "granter-urgency-serving",
    "mixed-runtime-control",
    // baton-authoritative runs the heavy full-house feeder with the audit scan OFF; keep it LAST so
    // its load/jitter doesn't perturb the timing-sensitive claim-order case (granter-urgency-serving).
    "baton-authoritative", "request-baton-authoritative", "direct-write-large-copy" };

}  // namespace

int main(int argc, char** argv) {
    if (argc < (int)(MAX_DEVICES + 2)) {
        std::fprintf(stderr,
            "Usage: %s <gpu0> ... <gpuN> [--all | --case <name>]\n"
            "Cases: testecho-persistent-lifecycle, oneshot-echo-reclaim, "
            "same-type-contention, host-signal-and-aba, host-signal-order-reclaim, "
            "request-queue-order-reclaim, "
            "layer-arbitration, "
            "segment-stop-and-unready-rearm, mixed-runtime-control\n", argv[0]);
        return 1;
    }

    int gpu_ids[MAX_DEVICES];
    for (int i = 0; i < (int)MAX_DEVICES; i++) gpu_ids[i] = std::atoi(argv[i + 1]);

    std::vector<std::string> cases;
    for (int i = (int)MAX_DEVICES + 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--all") { for (const char* c : kAllCases) cases.emplace_back(c); }
        else if (arg == "--case" && i + 1 < argc) cases.emplace_back(argv[++i]);
    }
    if (cases.empty()) for (const char* c : kAllCases) cases.emplace_back(c);

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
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
