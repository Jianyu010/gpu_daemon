# tools/

Leaf helper headers usable by both `core` and `models`. They depend only on the C++
standard library, CUDA, and other files in `tools/` — never on `core`, `models`, or
`tests`. They exist so model-neutral runtime code and model-specific kernels share one
copy of the same low-level building blocks.

```text
thread_layout.cuh    ThreadLayout { linear_id, stride } — block-parallel loop coordinates
tile_staging.cuh     shared-tile staging templates (split load/store phases for GEMM K-tiles)
tile_fragment.cuh    register-fragment vector loads (LoadFrag8 / LoadA4) shared by GEMM MACs
device_clock.cuh     device-global nanosecond clock and per-SM cycle counter (latency probes)
```

The first three were split out of the former core auxiliary header during the path
relayout; see `docs/PATH_MIGRATION.md`.

## Adding a helper

Add a header here only if it is a leaf utility both `core` and `models` legitimately
need, and keep it to std/CUDA/`tools/` dependencies. Files that name a specific op, SOP,
or weight role, or that include `include/core/` / `include/tapid/`, belong elsewhere —
this directory is the one place the dependency rule keeps below everything else.