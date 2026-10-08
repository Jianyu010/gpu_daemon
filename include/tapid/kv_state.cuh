#ifndef TAPID_KV_STATE_CUH
#define TAPID_KV_STATE_CUH

// ====================================================================
// tapid/kv_state.cuh — public state-binding surface (issue #190 review
// 1.1). The per-sequence persistent state channel, mirroring how the
// weight channel works: a stage NEVER looks a region up by (seq_id,
// layer_idx) and never includes core/ headers — core resolves the
// binding for the executing block in BuildTileCtx and hands the body a
// KvStateView value through TileCtx::state().
//
// Two access modes (core's ONLY state concepts, review 1.2):
//   PagedAppend — token rows appended through a per-slot page table;
//                 read with token_row(pos) (null = unmapped/out of
//                 range — keep the caller's drop/zero semantics).
//   FixedState  — one fixed-size in-place-overwrite block per
//                 (sequence, layer); base via state_block().
// Sizes, dtypes and the layer mapping are configure-time parameters:
// nothing here knows a model.
// ====================================================================

#include <cstdint>

#include "core/shared/buffer_types.cuh"   // DType (same bridge worker_op.cuh uses)

namespace tapid {

enum class KvStateKind : uint32_t { PagedAppend = 0, FixedState = 1 };

// Value-type view of ONE (sequence, layer) state region. Zero-init
// (base == nullptr) means "no binding" — golden/probe runs and
// unconfigured slots keep their exact pre-binding behavior through the
// valid() guard.
struct KvStateView {
    void*    base = nullptr;      // PagedAppend: page-pool base (shared by
                                  //   all paged rows); FixedState: block base
    uint32_t kind = 0u;           // KvStateKind
    uint32_t cap = 0u;            // PagedAppend: token capacity; FixedState: 1
    uint64_t stride_elems = 0u;   // PagedAppend: elems per token;
                                  //   FixedState: whole-block elems
    DType    dtype{};             // storage width (configure-time parameter)
    // Identity the binding was resolved under (issue #190 review 1.4): the
    // slot index and the slot-identity generation at resolution time. Core
    // validated gen at resolution; the fields ride the view for audit and
    // for the per-row checks the multi-sequence blocks will need.
    uint32_t slot = 0u;
    uint32_t gen = 0u;
    // Paged indirection payload (null / 0 for FixedState):
    const uint32_t* pages = nullptr;   // this slot's page-id row
    uint32_t page_size = 0u;           // tokens per page
    uint32_t page_row = 0u;            // layer ordinal inside a wide page
    uint32_t n_paged_layers = 0u;      // wide-page layer span

    __device__ bool valid() const { return base != nullptr; }
    __device__ bool is_paged() const
    {
        return kind == (uint32_t)KvStateKind::PagedAppend;
    }
    __device__ bool is_fixed_state() const { return valid() && !is_paged(); }

    // Token-row base at absolute position pos in paged mode. Returns
    // nullptr when unmapped / out of range — callers keep the pre-paging
    // nullptr semantics (skip the write; read 0.0, the pos-mask identity).
    __device__ void* token_row(uint32_t pos) const
    {
        if (!is_paged() || pages == nullptr || page_size == 0u ||
            pos >= cap) {
            return nullptr;
        }
        const uint32_t page = pages[pos / page_size];
        const uint64_t row =
            (uint64_t)page * ((uint64_t)page_size * n_paged_layers) +
            (uint64_t)page_row * page_size + (pos % page_size);
        const uint32_t esz = (dtype == DType::BF16) ? 2u : 4u;
        return (char*)base + row * stride_elems * esz;
    }

    // FixedState block base; nullptr unless the binding is a fixed-state
    // region (a paged region has no single block base to hand out).
    __device__ void* state_block() const
    {
        return is_paged() ? nullptr : base;
    }
};

}  // namespace tapid

#endif  // TAPID_KV_STATE_CUH
