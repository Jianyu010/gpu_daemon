#ifndef PIPELINE_VALIDATE_CUH
#define PIPELINE_VALIDATE_CUH

#include <cstdint>
#include "config.cuh"
#include "buffer_types.cuh"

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
    uint32_t n_steps;
    uint32_t entry_pc;
};

// Step-2 lean registered-kind check: Legacy/TestA/TestB. Step 3 replaces this with a real
// SOP registry. No daemon branches on the id — this only gates a malformed program at load.
__host__ __device__ inline bool IsRegisteredNodeKind(BlockClass k)
{
    return k == BlockClass::Legacy || k == BlockClass::TestA || k == BlockClass::TestB;
}

// Validate the section list and unroll it into out.staging[]. Returns Ok or InvalidPayload.
// All gates are computable at load with no Step-3 input (the K_max>=1 gate is an inert stub).
__host__ __device__ inline HostCommandResult
ValidateAndUnrollProgram(const SetProgramPayload& p, ProgramUnroll& out)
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
            for (uint32_t r = 0u; r < sec.count; r++) {
                uint16_t layer = (uint16_t)((uint32_t)sec.base_layer + r * (uint32_t)sec.layer_stride);
                for (uint32_t i = 0u; i < sec.n_steps; i++) {
                    if (n >= (uint32_t)MAX_PROGRAM_STEPS) return HostCommandResult::InvalidPayload;
                    if (!IsRegisteredNodeKind(sec.steps[i].node_kind))
                        return HostCommandResult::InvalidPayload;
                    Step st       = sec.steps[i];
                    st.layer_idx  = layer;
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

    // Every next_pc in range.
    for (uint32_t i = 0u; i < n; i++) {
        if (out.staging[i].next_pc >= n) return HostCommandResult::InvalidPayload;
    }

    // entry_pc in range.
    if (p.entry_pc >= n) return HostCommandResult::InvalidPayload;

    // Terminal-reachable from entry_pc following next_pc (single successor in Step 2);
    // bounded by n hops = cycle guard.
    {
        uint32_t pc = p.entry_pc;
        bool reached = false;
        for (uint32_t hop = 0u; hop < n; hop++) {
            if (out.staging[pc].flags & STEP_FLAG_TERMINAL) { reached = true; break; }
            pc = out.staging[pc].next_pc;
        }
        if (!reached) return HostCommandResult::InvalidPayload;
    }

    // K_max >= 1 satisfiable — inert stub (real gate needs Step-3 block-sets). Returns true.

    out.n_steps  = n;
    out.entry_pc = p.entry_pc;
    return HostCommandResult::Ok;
}

#endif // PIPELINE_VALIDATE_CUH
