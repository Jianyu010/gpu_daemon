// sdk_dropin_workerop_test.cu — Phase 5a Step 6 SDK drop-in gate (DESIGN §5).
//
// A BRAND-NEW developer TU includes ONLY tapid/worker_op.cuh (plus standard
// headers), defines a pure WorkerOP body + KernelDescriptor, and registers it
// with REGISTER_WORKER_OP. The Step-4 companion (workerop_test.cu + the FFN
// dogfood) already proves dispatch through PersistentCore on a GPU; this drop-in
// test proves the narrower Step-6 boundary contract: a fresh TU compiles
// public-header-only, the registrar entry lands in the shared RegistryList with
// the right plane/id/name + descriptor payload, and the body symbol links. No
// GPU launch, no InitRegistries call — registration smoke only.
//
// Build: single-shot nvcc with src/registries.cu (Registrar ctor + RegistryList).

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "tapid/worker_op.cuh"   // the ONLY tapid header this TU includes

namespace {
enum : uint8_t { SDK_DROPIN_WORKER_OP = 100 };   // test op id (no collision with builtins)
static_assert(SDK_DROPIN_WORKER_OP < MAX_WORKER_OP,
              "SDK drop-in op id must fit the public WorkerOP registry");

__device__ bool SdkDropinBody(tapid::TileCtx& ctx)
{
    // Trivial body: copy col 0 of the first input to the output. Proves the body
    // compiles against the public TileCtx surface (ctx.in()/ctx.out()/ctx.row_*).
    for (uint32_t r = ctx.row_beg; r < ctx.row_end; ++r) {
        ctx.out()[r * ctx.out_stride + ctx.col_beg] = ctx.in(0)[r * ctx.in_stride + ctx.col_beg];
    }
    return true;
}

constexpr tapid::KernelDescriptor SDK_DROPIN_DESC{
    /*n_inputs=*/1u, /*n_weights=*/0u, StageDependency::TileLocal, tapid::KernelDimRule::Identity};
}  // namespace

REGISTER_WORKER_OP(sdk_dropin_wop, (FuncType)SDK_DROPIN_WORKER_OP, SdkDropinBody, SDK_DROPIN_DESC);

static int g_pass = 0, g_fail = 0;
static void report(const char* name, bool ok) {
    std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
    if (ok) g_pass++; else g_fail++;
}

int main()
{
    std::printf("sdk_dropin_workerop_test:\n");

    // Scan the shared registrar list for this TU's WorkerOp entry.
    const tapid::RegistrationList& reg = tapid::RegistryList();
    const tapid::Registration* found = nullptr;
    for (uint32_t i = 0u; i < reg.n; i++) {
        if (reg.items[i].plane == tapid::Plane::WorkerOp &&
            reg.items[i].id == (uint16_t)SDK_DROPIN_WORKER_OP) {
            found = &reg.items[i];
            break;
        }
    }
    report("W1 WorkerOp entry in RegistryList", found != nullptr);
    report("W1 entry.name == 'sdk_dropin_wop'",
           found != nullptr && found->name != nullptr &&
           std::strcmp(found->name, "sdk_dropin_wop") == 0);
    report("W1 entry.payload_bytes == sizeof(KernelDescriptor)",
           found != nullptr && found->payload_bytes == sizeof(tapid::KernelDescriptor));
    report("W1 entry.fetch_dev_fn non-null (device symbol path wired)",
           found != nullptr && found->fetch_dev_fn != nullptr);
    report("W1 entry.payload points at the author's descriptor",
           found != nullptr && found->payload == (const void*)&SDK_DROPIN_DESC);

    // The descriptor's declared arity is what JobDecoder will read at runtime.
    bool desc_ok = (SDK_DROPIN_DESC.n_inputs == 1u) &&
                   (SDK_DROPIN_DESC.dim_rule == tapid::KernelDimRule::Identity);
    report("W1 descriptor arity/dim_rule preserved", desc_ok);

    std::printf("  %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
