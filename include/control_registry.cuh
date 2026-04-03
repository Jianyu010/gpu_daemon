#ifndef CONTROL_REGISTRY_CUH
#define CONTROL_REGISTRY_CUH

// Issuer-side dispatch table.
// JobIssuer calls ControlDispatch(job.directive_type, tile, job) to fill
// the job's tile-bound fields from a pre-decoded Tile.
//
// Phase 1: all DirectiveTypes use Standard2D — same 2-D row/col tiling.
// Phase 2: SplitK will add a K-dimension split and additional job fields.
//
// Adding a new DirectiveType requires:
//   1. Add the enumerator to DirectiveType in buffer_types.cuh
//   2. Add a case here that fills job fields for that tiling strategy
//   3. Recompile

#include "buffer_types.cuh"
#include "auxiliary.cuh"

__device__ __forceinline__ void ControlDispatch(
    DirectiveType dt, const Tile& tile, Job& j)
{
    // Phase 1: dt is unused — Standard2D is the only strategy.
    // Phase 2 will differentiate on dt (e.g. SplitK adds k_beg/k_end fields).
    (void)dt;
    j.output_row_beg = tile.row_start;
    j.output_row_end = tile.row_end;
    j.output_col_beg = tile.col_start;
    j.output_col_end = tile.col_end;
}

// Compile-time registration placeholder.
#define REGISTER_CONTROL(dt, fn) // expands to a case in ControlDispatch

#endif // CONTROL_REGISTRY_CUH
