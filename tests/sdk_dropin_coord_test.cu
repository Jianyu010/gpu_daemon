// sdk_dropin_coord_test.cu — Phase 5a Step 6 SDK drop-in gate (DESIGN §5).
//
// A BRAND-NEW developer TU includes ONLY tapid/coordination.cuh (plus standard
// headers), registers a full coordination vocabulary (trigger + RequestOP +
// GrantOP + CoordProtocol + host signal) through the public macros, and asserts
// each leaf lands in the shared RegistryList with the right plane/id/name. The
// Step-5 gate (coord_registry_test) already drives request/grant lifecycle +
// host-signal dispatch on a GPU; this drop-in test proves the narrower Step-6
// boundary contract: a fresh TU compiles public-header-only and payload fields
// ride CoordUserView<T>/HostSignalView<T> (DESIGN §5B/D5.14) without editing
// buffer_types.cuh or any coordination daemon. No GPU launch — registration
// smoke only.
//
// Build: single-shot nvcc with src/core/shared/registries.cu (Registrar ctor + RegistryList).

#include <cstdint>
#include <cstdio>
#include <cstring>

#include <cuda_runtime.h>   // cudaStream_t (host-signal handler signature); transitively from coordination.cuh

#include "tapid/coordination.cuh"   // the ONLY tapid header this TU includes

namespace {
// Test ids distinct from the built-in ExpertShare/TestEcho vocabularies so this
// drop-in TU never collides with a built-in in the same binary.
enum : uint16_t {
    SDK_DROPIN_CONDITION   = 20,
    SDK_DROPIN_COORD_TYPE  = 20,
    SDK_DROPIN_SIGNAL_ID   = 10,
};

// Protocol-private payload carried over the wildcard user[] words — the typed
// view (DESIGN §5B) is the ONLY way a protocol TU reads/writes these fields;
// the substrate never interprets them and buffer_types.cuh is never edited.
struct SdkDropinEvent {
    uint32_t magic;
    uint32_t cookie;
};

// CoordTriggerFn = bool(*)(void* context, CoordTriggerEvent* out)
__device__ bool SdkDropinTriggerFn(void* /*context*/, CoordTriggerEvent* out)
{
    out->condition = (ConditionType)SDK_DROPIN_CONDITION;
    out->raises    = (CoordType)SDK_DROPIN_COORD_TYPE;
    auto& ev = tapid::CoordUserView<SdkDropinEvent>(out->user);
    ev.magic  = 0xC0DEC0DEu;
    ev.cookie = 1u;
    return true;
}

// RequestBuildFn = void(*)(CoordRequest* out, const CoordTriggerEvent* ev)
__device__ void SdkDropinBuildRequest(CoordRequest* out, const CoordTriggerEvent* ev)
{
    out->type = (CoordType)SDK_DROPIN_COORD_TYPE;
    auto& dst = tapid::CoordUserView<SdkDropinEvent>(out->user);
    const auto& src = tapid::CoordUserView<const SdkDropinEvent>(ev->user);
    dst = src;
}

// GrantCanTakeFn   = bool(*)(const CoordRequest* req)
// GrantClaimFn     = uint32_t(*)(CoordRequest* req, uint32_t req_dev, uint32_t req_slot)
// GrantProposeTransportFn = bool(*)(CoordGrant* grant, CoordRequest* req)
// GrantFinalizeFn  = void(*)(CoordGrant* grant, CoordRequest* req, uint32_t resource_slot)
// GrantRetractDrainFn = bool(*)(CoordGrant* grant)
__device__ bool     SdkDropinCanTake(const CoordRequest* /*req*/) { return true; }
__device__ uint32_t SdkDropinClaim(CoordRequest* /*req*/, uint32_t /*req_dev*/, uint32_t /*req_slot*/) { return 0u; }
__device__ bool     SdkDropinTransport(CoordGrant* /*grant*/, CoordRequest* /*req*/) { return true; }
__device__ void     SdkDropinFinalize(CoordGrant* /*grant*/, CoordRequest* /*req*/, uint32_t /*slot*/) {}
__device__ bool     SdkDropinRetractDrain(CoordGrant* /*grant*/) { return true; }

// Host-signal handler: plain host C++ (no device symbol). HostSignalHandler =
// void(*)(const HostSignalCell&, cudaStream_t).
void SdkDropinHostSignalHandler(const HostSignalCell& cell, cudaStream_t /*stream*/)
{
    uint32_t payload[HOST_SIGNAL_PAYLOAD_WORDS]{};
    for (uint32_t i = 0; i < HOST_SIGNAL_PAYLOAD_WORDS; i++) payload[i] = cell.payload[i];
    const auto& ev = tapid::HostSignalView<SdkDropinEvent>(payload);
    (void)ev.magic; (void)ev.cookie;   // would dispatch in a real handler
}

constexpr CoordProtocol SDK_DROPIN_PROTO{
    /*lifecycle=*/CoordLifecycle::OneShot,
    /*establish=*/CoordSegmentPolicy{},
    /*steady_or_retract=*/CoordSegmentPolicy{},
};
}  // namespace

REGISTER_COORD_TRIGGER(sdk_dropin_ctrigger, SDK_DROPIN_CONDITION, (CoordType)SDK_DROPIN_COORD_TYPE,
                       SdkDropinTriggerFn);
REGISTER_REQUEST_OP(sdk_dropin_req, SDK_DROPIN_COORD_TYPE,
                     SdkDropinBuildRequest, /*retract=*/nullptr, /*finalize=*/nullptr);
REGISTER_GRANT_OP(sdk_dropin_grant, SDK_DROPIN_COORD_TYPE,
                  SdkDropinCanTake, SdkDropinClaim, SdkDropinTransport,
                  SdkDropinFinalize, SdkDropinRetractDrain);
REGISTER_COORD_PROTOCOL(sdk_dropin_proto, SDK_DROPIN_COORD_TYPE, SDK_DROPIN_PROTO);
REGISTER_HOST_SIGNAL(sdk_dropin_hsig, SDK_DROPIN_SIGNAL_ID,
                     SdkDropinHostSignalHandler, HostSignalCompletion::Immediate);

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

static bool find_entry(tapid::Plane plane, uint16_t id, const char* expect_name)
{
    const tapid::RegistrationList& reg = tapid::RegistryList();
    for (uint32_t i = 0u; i < reg.n; i++) {
        if (reg.items[i].plane == plane && reg.items[i].id == id) {
            if (expect_name != nullptr && (reg.items[i].name == nullptr ||
                std::strcmp(reg.items[i].name, expect_name) != 0)) return false;
            return true;
        }
    }
    return false;
}

int main()
{
    std::printf("sdk_dropin_coord_test:\n");

    // C1: every registered leaf lands in the shared RegistryList under the right
    // plane+id+name. (Names matter: dump_config (D6.13) reads them.)
    report("C1 CoordTrigger registered",
           find_entry(tapid::Plane::CoordTrigger, SDK_DROPIN_CONDITION, "sdk_dropin_ctrigger"));
    report("C1 RequestOp registered",
           find_entry(tapid::Plane::RequestOp, SDK_DROPIN_COORD_TYPE, "sdk_dropin_req"));
    report("C1 GrantOp registered",
           find_entry(tapid::Plane::GrantOp, SDK_DROPIN_COORD_TYPE, "sdk_dropin_grant"));
    report("C1 CoordProtocol registered",
           find_entry(tapid::Plane::CoordProtocol, SDK_DROPIN_COORD_TYPE, "sdk_dropin_proto"));
    report("C1 HostSignal registered",
           find_entry(tapid::Plane::HostSignal, SDK_DROPIN_SIGNAL_ID, "sdk_dropin_hsig"));

    // C2: the GrantOp entry carries a fetch_dev_fn (whole-struct device fetch —
    // the macro captures a __device__ descriptor of fn pointers, since taking
    // each __device__ fn address on the host is invalid).
    bool grant_fetch_ok = false;
    {
        const tapid::RegistrationList& reg = tapid::RegistryList();
        for (uint32_t i = 0u; i < reg.n; i++) {
            if (reg.items[i].plane == tapid::Plane::GrantOp &&
                reg.items[i].id == SDK_DROPIN_COORD_TYPE) {
                grant_fetch_ok = (reg.items[i].fetch_dev_fn != nullptr &&
                                  reg.items[i].payload_bytes == sizeof(GrantOP));
                break;
            }
        }
    }
    report("C2 GrantOp entry has fetch_dev_fn + GrantOP payload size", grant_fetch_ok);

    // C3: HostSignal is host-compiled (no device symbol) — fetch_dev_fn is null
    // (the device only needs the id->cell-pool mapping, not a host fn address).
    bool hsig_no_devsym = false;
    {
        const tapid::RegistrationList& reg = tapid::RegistryList();
        for (uint32_t i = 0u; i < reg.n; i++) {
            if (reg.items[i].plane == tapid::Plane::HostSignal &&
                reg.items[i].id == SDK_DROPIN_SIGNAL_ID) {
                hsig_no_devsym = (reg.items[i].fetch_dev_fn == nullptr &&
                                  reg.items[i].payload_bytes == sizeof(tapid::HostSignalEntry));
                break;
            }
        }
    }
    report("C3 HostSignal entry has no device symbol (host handler)", hsig_no_devsym);

    // C4: typed payload view is the protocol's private channel — sizeof fits the
    // wildcard word region and alignment is compatible. The view's own
    // static_assert enforces this at compile time; this is the runtime mirror.
    report("C4 SdkDropinEvent fits COORD_USER_WORDS",
           sizeof(SdkDropinEvent) <= COORD_USER_WORDS * sizeof(uint32_t));
    report("C4 SdkDropinEvent fits HOST_SIGNAL_PAYLOAD_WORDS",
           sizeof(SdkDropinEvent) <= HOST_SIGNAL_PAYLOAD_WORDS * sizeof(uint32_t));

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
