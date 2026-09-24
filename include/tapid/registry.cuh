#ifndef TAPID_REGISTRY_CUH
#define TAPID_REGISTRY_CUH

#include <cstdint>
#include <cstddef>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"

// ====================================================================
// tapid — shared registry plumbing (Step 6 §2.1, pulled forward by Step 3).
//
// One registrar/upload pattern serves every compile-time registered leaf
// (SOPs now; WorkerOP descriptors/bodies now; coordination leaves later).
// A registration macro creates (a) an entry in the process-wide host list
// and (b), for code leaves, a device-visible fn-pointer symbol. At startup,
// host bootstrap calls tapid::InitRegistries() once per device (after
// cudaSetDevice, before daemon launch): it validates the list, resolves
// device fn symbols, and uploads the device registry tables.
//
// SOP descriptors are pure data (D3.1) — no device symbol; the descriptor
// is host-mirrored at static-init time (load-time validation reads the
// mirror) and uploaded to the device SopFor table by InitRegistries().
// ====================================================================

namespace tapid {

struct KernelDescriptor;
struct SopTiling;

enum class Plane : uint8_t {
    Sop = 0,
    WorkerOp = 1,
    CoordTrigger = 2,
    RequestOp = 3,
    GrantOp = 4,
    CoordProtocol = 5,
    HostSignal = 6,
    SopTiling = 7,
    SopVariant = 8,   // issue #187: (logical kind, tp_degree) -> variant kind
};

// Payload of a SopVariant registration: maps a logical node kind under a given
// TP degree to the BlockClass of its registered variant SOP (the variant SOP is
// itself a normal REGISTER_SOP under `variant_kind`).
struct SopVariantRef {
    uint16_t logical_kind;
    uint8_t  tp_degree;      // 2/4/8 (1 = the base SOP, never registered)
    uint8_t  _pad;
    uint16_t variant_kind;
};

// One registered leaf. `payload` points at the author's static descriptor
// (SOP or KernelDescriptor). `fetch_dev_fn` (code leaves only) copies the
// registering TU's __device__ symbol back to the host (`bytes` wide) for the
// device table upload — a single fn pointer for WorkerOp, or a whole
// descriptor struct of device fn pointers for a multi-leaf coordination op
// (a struct initialized in device context is the only way to capture more
// than one __device__ fn pointer). nullptr for data-only planes.
struct Registration {
    Plane       plane;
    uint16_t    id;
    const void* payload;
    size_t      payload_bytes;
    bool (*fetch_dev_fn)(void* out, size_t bytes);
    const char* name;
};

struct RegistrationList {
    static const uint32_t CAP = 256;
    Registration items[CAP];
    uint32_t n;
    bool overflow;
};

// Single process-wide list (defined in src/core/shared/registries.cu; a header-local
// static would duplicate per TU under RDC).
RegistrationList& RegistryList();

// Host-side SOP mirror, filled at static-init by the Registrar ctor so
// load-time validation (pipeline_validate.cuh reserve_peak demand) can read
// declared block-sets without any device round-trip. Returns nullptr when
// the id is out of cap or unregistered in this binary.
const SOP* HostSopFor(uint16_t node_kind);

// Host mirror of registered WorkerOP arity/dimension descriptors. Graph
// construction uses n_inputs to retain residual sources through their final
// consumer without resolving any device function pointer.
const KernelDescriptor* HostWorkerDescriptorFor(FuncType func);

// Per-SOP production tiling policy.  Explicit duplicates are kept distinct
// from an absent registration so the graph builder cannot silently replace a
// malformed program with the SDK default.
const SopTiling* HostSopTilingFor(uint16_t node_kind);
bool HostSopTilingDuplicate(uint16_t node_kind);

struct Registrar {
    Registrar(Plane plane, uint16_t id, const void* payload, size_t payload_bytes,
              bool (*fetch_dev_fn)(void* out, size_t bytes), const char* name);
};

// 5a-slice envelope check for one SOP descriptor (the validation InitRegistries
// applies to every REGISTER_SOP entry): n_stages in [1, MAX_PIPELINE_STAGES],
// WORKER handler only (D3.7 reserved), n_pinned == 0 (reserved), multi-stage
// needs scratch, block-set within M_MAX. Host-callable so gates can unit-test
// each rejection rule directly.
bool ValidateSopEnvelope(const SOP& s, const char* name, bool verbose = true);
bool ValidateSopWeightContract(const SOP& s,
                               const KernelDescriptor* worker_descs,
                               const uint8_t* worker_available,
                               const char* name, bool verbose = true);

// Upload every registration to the CURRENT device's registry tables (caller
// selects the device with cudaSetDevice; call once per device, after pool /
// weight allocation and before daemon launch). Validates ids against table
// caps, rejects duplicate ids within a plane, and validates SOP descriptors
// against the 5a slice envelope (n_stages, block-set caps, WORKER handler).
// Returns false (with a printed reason) on any invalid registration.
bool InitRegistries();

}  // namespace tapid

#endif  // TAPID_REGISTRY_CUH
