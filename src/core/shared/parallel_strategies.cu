// parallel_strategies.cu — host-side invalid-plan specifics + the shared
// LowerProgram lowering authority for issue #187 (track 1: TP on 27B).
//
// ValidatePlan is host-only (it reports which launch knob to raise). LowerProgram
// lives in the header as __host__ __device__ inline so the SAME code runs in the
// host fail-fast validation and in the device install. This file also owns the
// per-device plan mailbox / installed-plan globals and the host publish helper.

#include "core/shared/parallel_strategies.cuh"

namespace tapid::ps {

ValidateResult ValidatePlan(const ParallelPlan& plan, const LaunchCaps& caps,
                            uint32_t reserve_peak_max)
{
    ValidateResult r{ValidateErr::Ok, PoolCheck{true, 0u, 0u}};
    const ParallelPlan p = NormalizePlan(plan);

    // Group masks must fit the launched device set (bits [0, active_devices)).
    const uint8_t live = (uint8_t)((1u << caps.active_devices) - 1u);
    if ((p.tp_group & ~live) != 0u)           r.err = ValidateErr::TpGroupOutOfRange;
    else if ((p.pp_group & ~live) != 0u)      r.err = ValidateErr::PpGroupOutOfRange;
    else if ((p.ep_group & ~live) != 0u)      r.err = ValidateErr::EpGroupOutOfRange;
    else if ((p.mixer_group & ~live) != 0u)   r.err = ValidateErr::MixerGroupOutOfRange;
    if (r.err != ValidateErr::Ok) return r;

    // Whole-block gather sources live in ScoreBoard so Job's fixed operand ABI
    // stays compact. The launch topology caps TP arity at MAX_GATHER_INPUTS.
    if (IsTp(p) && (uint32_t)p.tp_degree > (uint32_t)MAX_GATHER_INPUTS) {
        r.err = ValidateErr::TpDegreeUnsupported;
        return r;
    }

    // residual_owner is a logical device id (the device compared by
    // PublishTerminal), so it must name one of this TP group's set bits.
    if (IsTp(p) && ((uint32_t)p.residual_owner >= (uint32_t)MAX_DEVICES ||
                    ((uint32_t)p.tp_group & (1u << (uint32_t)p.residual_owner)) == 0u)) {
        r.err = ValidateErr::TpOwnerOutOfGroup;
        return r;
    }

    // tp_degree and pp_stages must agree with their masks' population counts.
    if (IsTp(p) && PopcountDevices(p.tp_group) != (uint32_t)p.tp_degree) {
        r.err = ValidateErr::TpDegreeMismatch;
        return r;
    }
    // PP: one device per stage (pp_group has exactly pp_stages bits) and the
    // split layers strictly increase from 1 (layer 0 always opens stage 0).
    if (p.pp_stages > 1u) {
        bool ok = PopcountDevices(p.pp_group) == (uint32_t)p.pp_stages &&
                  (uint32_t)p.pp_stages <= 4u;
        uint32_t prev = 0u;
        for (uint32_t s = 1u; ok && s < (uint32_t)p.pp_stages; s++) {
            const uint32_t split = p.pp_split[s - 1u];
            ok = split > prev;
            prev = split;
        }
        if (!ok) {
            r.err = ValidateErr::PpStagesMismatch;
            return r;
        }
    }

    // I1/I2 pool sufficiency.
    r.pool = CheckPoolSufficiency(p, caps, reserve_peak_max);
    if (!r.pool.ok) r.err = ValidateErr::PoolInsufficient;

    // I3 (TP rail order) is not a numeric load-time check: it is enforced by
    // the JobIssuer's strict feed_seq admission (EntryAdmit above). ValidatePlan
    // documents it by requiring a non-degenerate order for TP — nothing to
    // reject here beyond what I1/I2 already caught.
    return r;
}

// ---- plan transport -----------------------------------------------------
// Per-device globals (every device has its own copy of a __device__ symbol).
__device__ ParallelPlan g_plan_mailbox{1u, 0u, 0u, 0u, 1u, 0u, {0u, 0u, 0u}, 0u, 0u, 0u, 0u};
__device__ ParallelPlan g_plan_installed{1u, 0u, 0u, 0u, 1u, 0u, {0u, 0u, 0u}, 0u, 0u, 0u, 0u};

__device__ uint64_t g_next_feed_seq = 0u;
__device__ cuda::atomic<uint32_t, cuda::thread_scope_device> g_inflight{0u};

bool PublishPlanMailbox(const ParallelPlan& plan, cudaStream_t upload_stream)
{
    const ParallelPlan n = NormalizePlan(plan);
    // A pageable H2D "synchronous" copy can return after staging, before DMA
    // reaches HBM. The resident command decoder is not ordered behind that
    // copy: ringing its host-mapped doorbell early can install the OLD plan.
    // Keep the stack source alive through completion; never synchronize the
    // persistent stream or the whole device.
    if (upload_stream == nullptr) return false;
    return cudaMemcpyToSymbolAsync(g_plan_mailbox, &n, sizeof(n), 0,
               cudaMemcpyHostToDevice, upload_stream) == cudaSuccess &&
           cudaStreamSynchronize(upload_stream) == cudaSuccess;
}

}  // namespace tapid::ps
