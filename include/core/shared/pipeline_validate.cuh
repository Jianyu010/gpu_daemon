#ifndef PIPELINE_VALIDATE_CUH
#define PIPELINE_VALIDATE_CUH

#include <cstdint>
#include "config.cuh"
#include "buffer_types.cuh"
#include "sop_registry.cuh"   // Step 3: SopWorkDemand (declared block-set demand)
#include "parallel_strategies.cuh"   // issue #187: LowerProgram (logical -> physical)

// ====================================================================
// Phase 5a · Step 2 — the single Pipeline validation + unroll authority.
//
// ONE pure __host__ __device__ function, no d_config / no globals / no kernel.
// Reused in three places (IMPLEMENT_step2 §7a):
//   (i)  ApplySetProgram (device) — validate + unroll, then seqlock-write out.staging.
//   (ii) HostScheduler::set_program (host) — fail-fast BEFORE SendCommand (no device round-trip).
//   (iii) Gate A1 (host unit test) — call directly, no kernel launch, no mock.
// Operates on POD only (SetProgramPayload + Step[]); never instantiates PipelineProgram
// (which carries the device cuda::atomic), so the host path compiles/runs GPU-free.
// ====================================================================

struct ProgramUnroll {
    Step     staging[MAX_PROGRAM_STEPS];
    uint32_t reserve_peak[MAX_PROGRAM_STEPS];
    uint32_t n_steps;
    uint32_t entry_pc;
};

// Registered-kind check: a node kind is program-loadable exactly when a SOP is
// registered for it in this binary. Core names no kind — the vocabulary is
// whatever REGISTER_SOP put in the registry (host: static-init mirror; device:
// the uploaded g_sop_available table; see SopRegistered). No daemon branches on
// the id — this only gates a malformed program at load; runtime SopFor stays the
// availability authority for anything that got past it.
__host__ __device__ inline bool IsRegisteredNodeKind(BlockClass k)
{
    return SopRegistered(k);
}

// Step 3 (2026-07-03): per-step demand now comes from the node kind's DECLARED
// SOP block-set via SopWorkDemand (src + sink + n_pingpong + n_pinned; D6.10 —
// load computes the whole-program suffix-max, templates/authors declare only
// per-node demand). Every step reaching this has passed IsRegisteredNodeKind,
// so the SOP is always present here; SopWorkDemand's Step-2 stub fallback
// (1 source + 1 sink; terminal-meta = 1) only answers direct callers asking
// about an unregistered kind.
__host__ __device__ inline uint32_t Step2StubWorkDemand(const Step& st)
{
    return SopWorkDemand(st.node_kind, st.flags);
}

// Validate the section list, unroll it into LOGICAL steps, and (issue #187, when
// `plan` is non-null) LOWER it into the physical program via LowerProgram before
// any next_pc / reserve_peak checks. Returns Ok or InvalidPayload.
__host__ __device__ inline HostCommandResult
ValidateAndUnrollProgram(const SetProgramPayload& p, ProgramUnroll& out,
                         uint32_t work_slab_cap = (uint32_t)N_WORK_SLABS,
                         const tapid::ps::ParallelPlan* plan = nullptr)
{
    if (p.n_sections == 0u || p.n_sections > (uint32_t)MAX_PROGRAM_SECTIONS)
        return HostCommandResult::InvalidPayload;

    uint32_t n = 0u;   // running unrolled step count
    for (uint32_t s = 0u; s < p.n_sections; s++) {
        const ProgramSection& sec = p.sections[s];
        if (sec.n_steps == 0u || sec.n_steps > (uint32_t)MAX_SECTION_STEPS)
            return HostCommandResult::InvalidPayload;

        if (sec.tag == SECTION_REPEAT) {
            if (sec.count == 0u) return HostCommandResult::InvalidPayload;
            // unroll-overflow: the largest unrolled layer_idx must fit uint16_t.
            uint32_t max_layer = (uint32_t)sec.base_layer +
                                 (sec.count - 1u) * (uint32_t)sec.layer_stride;
            if (max_layer > 0xFFFFu) return HostCommandResult::InvalidPayload;
            const uint32_t section_start = n;
            const uint32_t section_total = (uint32_t)sec.count * (uint32_t)sec.n_steps;
            if (section_total == 0u ||
                section_total / (uint32_t)sec.n_steps != (uint32_t)sec.count)
                return HostCommandResult::InvalidPayload;
            for (uint32_t r = 0u; r < sec.count; r++) {
                uint16_t layer = (uint16_t)((uint32_t)sec.base_layer + r * (uint32_t)sec.layer_stride);
                for (uint32_t i = 0u; i < sec.n_steps; i++) {
                    if (n >= (uint32_t)MAX_PROGRAM_STEPS) return HostCommandResult::InvalidPayload;
                    if (!IsRegisteredNodeKind(sec.steps[i].node_kind))
                        return HostCommandResult::InvalidPayload;
                    Step st      = sec.steps[i];
                    // Direction 1 (#111): multi-layer fold unit via per-step layer_delta.
                    const uint32_t stamped_layer = (uint32_t)layer + (uint32_t)st.layer_delta;
                    if (stamped_layer > 0xFFFFu) return HostCommandResult::InvalidPayload;
                    st.layer_idx = (uint16_t)stamped_layer;
                    // A REPEAT section is a folded linear body. Body-authored
                    // next_pc is section-local placeholder data; load-time
                    // unroll owns absolute pc fallthrough across body steps,
                    // repeats, and the following section/tail.
                    if (st.flags & STEP_FLAG_TERMINAL) {
                        st.next_pc = n;
                    } else {
                        st.next_pc = section_start + r * (uint32_t)sec.n_steps + i + 1u;
                    }
                    out.staging[n] = st;
                    n++;
                }
            }
        } else if (sec.tag == SECTION_FLAT) {
            for (uint32_t i = 0u; i < sec.n_steps; i++) {
                if (n >= (uint32_t)MAX_PROGRAM_STEPS) return HostCommandResult::InvalidPayload;
                if (!IsRegisteredNodeKind(sec.steps[i].node_kind))
                    return HostCommandResult::InvalidPayload;
                out.staging[n] = sec.steps[i];
                n++;
            }
        } else {
            return HostCommandResult::InvalidPayload;
        }
    }

    if (n == 0u) return HostCommandResult::InvalidPayload;

    // Issue #187: lower the LOGICAL program into the PHYSICAL one in place (same
    // code on host and device). A null plan is today's behaviour; a zero return
    // means the plan cannot be lowered (overflow, a missing (kind, tp) variant, a
    // non-straight-line program) -> InvalidPayload. Every inserted core kind must
    // be registered in this binary, like any authored step.
    uint32_t entry_pc = p.entry_pc;
    if (plan != nullptr) {
        if (entry_pc >= n) return HostCommandResult::InvalidPayload;
        n = tapid::ps::LowerProgramInPlace(*plan, out.staging, n,
                                           (uint32_t)MAX_PROGRAM_STEPS, &entry_pc);
        if (n == 0u) return HostCommandResult::InvalidPayload;
        for (uint32_t i = 0u; i < n; i++) {
            if (!IsRegisteredNodeKind(out.staging[i].node_kind))
                return HostCommandResult::InvalidPayload;
        }
    }

    // Every next_pc in range.
    for (uint32_t i = 0u; i < n; i++) {
        if (out.staging[i].next_pc >= n) return HostCommandResult::InvalidPayload;
    }

    // entry_pc in range.
    if (entry_pc >= n) return HostCommandResult::InvalidPayload;

    // Terminal-reachable from entry_pc following next_pc (single successor in Step 2);
    // bounded by n hops = cycle guard.
    {
        uint32_t pc = entry_pc;
        bool reached = false;
        for (uint32_t hop = 0u; hop < n; hop++) {
            if (out.staging[pc].flags & STEP_FLAG_TERMINAL) { reached = true; break; }
            pc = out.staging[pc].next_pc;
        }
        if (!reached) return HostCommandResult::InvalidPayload;
    }

    // Step 2 suffix-max reserve table. Real per-SOP demand comes from Step 3's
    // registry; until then the dummy single-op path uses Step2StubWorkDemand().
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t pc = i;
        uint32_t peak = 0u;
        for (uint32_t hop = 0u; hop < n; hop++) {
            uint32_t demand = Step2StubWorkDemand(out.staging[pc]);
            if (demand > peak) peak = demand;
            if (out.staging[pc].flags & STEP_FLAG_TERMINAL) break;
            pc = out.staging[pc].next_pc;
        }
        out.reserve_peak[i] = peak;
    }

    if (out.reserve_peak[entry_pc] == 0u ||
        out.reserve_peak[entry_pc] > work_slab_cap) {
        return HostCommandResult::InvalidPayload;
    }

    out.n_steps  = n;
    out.entry_pc = entry_pc;
    return HostCommandResult::Ok;
}

#endif // PIPELINE_VALIDATE_CUH
