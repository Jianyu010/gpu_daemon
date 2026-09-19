#ifndef TAPID_PIPELINE_CUH
#define TAPID_PIPELINE_CUH

#include <cstdint>
#include <stdexcept>
#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"

// ====================================================================
// tapid::PipelineBuilder — minimal host-side program builder.
//
// Pulled forward from Step 6 (OVERVIEW §5 "Runtime API helper → SetProgram payload"):
// pure host DATA construction, no __device__ fn-ptr, no megakernel link, no recompile.
// This is NOT the REGISTER_SOP / REGISTER_WORKER_OP SDK (those are compiled device
// symbols — Step 3/4).
//
// INTERNAL MECHANISM (DESIGN_step6 §3.2 / D6.7, aligned 2026-07-08): this builder and
// the SetProgram host-command path are NOT a public per-model API surface. Production
// model loading goes through tapid::TapidRuntime::load_model, which resolves registered
// layer-shape templates (tapid/layer_shape.cuh), concatenates their steps[] fragments via
// this builder, and installs the result through HostScheduler::set_program. The global
// reserve_peak[] suffix-max is computed inside ValidateAndUnrollProgram during that
// set_program call (D6.10: one pass over the whole concatenated program). Direct callers
// of PipelineBuilder are therefore limited to (a) load_model's layer-shape resolution and
// (b) Step 2/3 test gates that hand-build dummy programs. A model author never calls this
// builder directly — they write a manifest or, for a new topology, a layer-shape template.
// ====================================================================

namespace tapid {

class PipelineBuilder {
  public:
    PipelineBuilder& set_entry_pc(uint32_t entry_pc) {
        entry_pc_ = entry_pc;
        return *this;
    }

    // A repeated layer body: `body[0..n)` emitted `count` times, layer_idx running
    // base_layer + r·layer_stride on repeat r.
    PipelineBuilder& add_repeat_block(const Step* body, uint8_t n, uint32_t count,
                                      uint16_t base_layer, uint16_t layer_stride) {
        ProgramSection& sec = next_section();
        sec.tag          = SECTION_REPEAT;
        sec.n_steps      = n;
        sec.base_layer   = base_layer;
        sec.layer_stride = layer_stride;
        sec.count        = count;
        copy_steps(sec, body, n);
        return *this;
    }

    // A literal tail (e.g. the OutputHead TERMINAL step), emitted once as-is.
    PipelineBuilder& add_flat_tail(const Step* tail, uint8_t n) {
        ProgramSection& sec = next_section();
        sec.tag          = SECTION_FLAT;
        sec.n_steps      = n;
        sec.base_layer   = 0;
        sec.layer_stride = 0;
        sec.count        = 1;
        copy_steps(sec, tail, n);
        return *this;
    }

    SetProgramPayload build() const {
        SetProgramPayload p{};
        p.entry_pc   = entry_pc_;
        p.n_sections = n_sections_;
        for (uint8_t s = 0; s < n_sections_; s++) p.sections[s] = sections_[s];
        return p;
    }

  private:
    ProgramSection& next_section() {
        if (n_sections_ >= MAX_PROGRAM_SECTIONS)
            throw std::runtime_error("PipelineBuilder: too many sections (raise MAX_PROGRAM_SECTIONS)");
        return sections_[n_sections_++];
    }
    static void copy_steps(ProgramSection& sec, const Step* src, uint8_t n) {
        if (n == 0 || n > MAX_SECTION_STEPS)
            throw std::runtime_error("PipelineBuilder: section body size out of range");
        for (uint8_t i = 0; i < n; i++) sec.steps[i] = src[i];
    }

    uint32_t       entry_pc_{INVALID_PC};
    uint8_t        n_sections_{0};
    ProgramSection sections_[MAX_PROGRAM_SECTIONS]{};
};

}  // namespace tapid

#endif // TAPID_PIPELINE_CUH
