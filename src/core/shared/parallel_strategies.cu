// parallel_strategies.cu — host-side invalid-plan specifics + the shared
// LowerProgram lowering authority for issue #187 (track 1: TP on 27B).
//
// ValidatePlan is host-only in practice (it prints/returns the knob to raise),
// but is declared in the header as a plain function so the compile-time matrix
// stays in one place. LowerProgram is __host__ __device__: the SAME code runs
// on the host (fail-fast in set_program) and on the device (ApplySetProgram),
// which is what keeps the two views of a plan bit-for-bit consistent.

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

    // tp_degree and pp_stages must agree with their masks' population counts.
    if (IsTp(p) && PopcountDevices(p.tp_group) != (uint32_t)p.tp_degree) {
        r.err = ValidateErr::TpDegreeMismatch;
        return r;
    }
    if (p.pp_stages > 1u && PopcountDevices(p.pp_group) + 1u != (uint32_t)p.pp_stages &&
        PopcountDevices(p.pp_group) != (uint32_t)p.pp_stages) {
        r.err = ValidateErr::PpStagesMismatch;
        return r;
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

// ---- LowerProgram -----------------------------------------------------
// S3 fills in the physical-lowering expansion. This S2 shape handles the two
// degrees that must be bit-identical to today (deployment=None and tp=1 with no
// marks): a verbatim copy. Any actual lowering request returns 0, which the
// callers turn into InvalidPayload until S3 lands the insertion rules.
uint32_t LowerProgram(const ParallelPlan& plan, const Step* logical, uint32_t n_logical,
                      Step* physical, uint32_t physical_cap)
{
    const ParallelPlan p = NormalizePlan(plan);
    if (logical == nullptr || physical == nullptr) return 0u;

    bool requires_lowering = false;
    for (uint32_t i = 0u; i < n_logical; i++) {
        if ((logical[i].flags & STEP_FLAG_TP_PARTIAL) != 0u) requires_lowering = true;
    }
    if (IsTp(p) || p.pp_stages > 1u || requires_lowering) {
        // TODO(#187 S3): insert core_tp_bcast/core_tp_sum around TP_PARTIAL,
        // core_pp_route at pp_split, and switch kinds via the variant table.
        return 0u;
    }

    if (n_logical > physical_cap) return 0u;
    for (uint32_t i = 0u; i < n_logical; i++) physical[i] = logical[i];
    return n_logical;
}

}  // namespace tapid::ps