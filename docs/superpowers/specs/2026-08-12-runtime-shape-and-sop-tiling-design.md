# Runtime Shape and SOP-Owned Tiling Design

**Issue:** #91
**Date:** 2026-08-12
**Status:** Approved

## Problem

The runtime mixes capacity constants with active tensor dimensions. `N_ROWS_BUFFER` was reduced to
1024, but terminal descriptors and the feeder still stamped 8192 active rows. JobIssuer then issued
jobs outside the allocated DataBlock. The same drift appears in output copying, scoreboard extents,
Tier-1 address arithmetic, and the hardcoded 128x128 issue grid.

The hardcoded issue grid also violates the intended SDK boundary. The SOP design assigns job count,
tile shape, iteration order, and per-job decoding to `ComputeTotalTile`/`JobDecoder` strategy hooks.
WorkerOP owns the SIMT mapping inside the issued tile. JobIssuer is only the bounded driver.

## Dimension Classes

Compile-time constants are capacity or ABI constants:

- DataBlock row/column and byte capacity;
- fixed persistent-worker CTA dimensions;
- queue, scoreboard, registry, and sidecar storage caps;
- fixed expert-weight storage dimensions.

Runtime values describe how much capacity is active:

- DataBlock active rows, columns, dtype, and packed payload bytes;
- per-stage logical input/output shape and inner dimension;
- SOP-derived job count, completion topology, and decoded job bounds;
- Job-stamped tensor strides and operand/target addresses.

No zero-valued or expert-dimension fallback remains in the activation data path.

## Host Boundary

Every submission supplies `{data, n_elements, rows, cols, dtype, expert_hint}`. `rows` and `cols`
must be nonzero, `n_elements == rows * cols`, and the checked 64-bit byte count must fit the terminal
DataBlock capacity. Invalid work is rejected synchronously before it enters a feeder queue.

`HostScheduler`, `TapidRuntime`, and both IPC submit formats use the same explicit shape contract.
Dimensionless IPC layouts are replaced, not inferred. Results carry `{rows, cols}` and copy only the
active payload rather than a fixed `N_TOKEN_BUFFER * EXPERT_DIM_0` count.

## DataBlock Contract

`token_col_cap` and `n_rows_meta` are capacities. `token_row_n` and `token_col_n` are the authoritative
active shape. Host payloads and returned results are tightly packed; resident DataBlock rows retain
the allocation pitch `token_col_cap`. JobIssuer stamps that physical pitch into every Job so kernels
never confuse logical width with resident row stride.
Descriptors initialize with zero active extents, admission stamps validated input extents, JobIssuer
stamps derived output extents, and release clears active extents.

Expert dimensions remain legal only for expert-weight allocation and weight strides. They do not size
activation grids, scoreboards, terminal copies, or DataBlock active extents.

## SOP-Owned Tiling

Each SOP stage selects a compiled tiling strategy. The public SOP registration binds a data descriptor
to device-callable planning and decoding hooks through the existing registrar/upload mechanism.

The planning hook receives active tensor layouts, stage parameters, BatchContext, and the stage index.
It returns a bounded `StageTilePlan` containing the active job count and completion topology. The decode
hook maps one tile index to logical bounds and completion/dependency keys. JobIssuer combines that
strategy result with common runtime state—physical tensor strides, dimensions, resolved operands,
and output targets—to stamp a complete Job.

JobIssuer performs no tile arithmetic. Its uniform flow is:

1. resolve the SOP and stage descriptors;
2. derive logical stage extents;
3. invoke the SOP planner for every stage;
4. validate every returned count/key against compile-time capacities;
5. claim the declared block set and initialize the scoreboard;
6. invoke the SOP decoder for each tile and enqueue the returned Job.

The current closed `TileHookId` mapping and hardcoded `ROW_DIM_PER_BLOCK/COL_DIM_PER_BLOCK` calculations
are replaced by registered SOP hooks. Fetch/fanout still declare movement and credit topology; they no
longer implicitly select compute tiling.

## Job and Scoreboard

Job is a concrete decoded work item, not a tiling policy. It carries tile bounds plus authoritative
`input_row_stride`, `output_row_stride`, `weight_row_stride`, and `inner_dim`. It also carries compact
completion/dependency keys supplied by the SOP decoder. Queue-slot size remains capped at 128 bytes.

Scoreboard storage is capped independently from any particular tile size, using explicit maximum jobs
and completion row/column groups per stage. `StageTilePlan` chooses the active subset. Workers publish
the Job's completion keys; dependency checks consume the decoder-stamped producer keys instead of
dividing bounds by a global 128x128 tile.

## WorkerOP SIMT Boundary

The persistent CTA dimensions remain core compile-time constants. WorkerOP receives the decoded tile,
runtime tensor layout, and `ThreadLayout`, then chooses how those threads cover the tile. TAPID defines
no universal rows-per-thread, columns-per-thread, or tile shape.

Tier-1 bodies are not migrated to TileCtx in this issue. Their existing 8x8 thread microtile becomes an
explicit built-in implementation detail. A body with fixed shared-memory microtile caps subdivides an
arbitrary SOP-issued Job rectangle internally; the SOP strategy does not have to mirror those caps.
Their address arithmetic changes to use Job-stamped strides and dimensions. New registered
WorkerOP bodies remain free to use linear grid-stride, microtile, warp-specialized, or reduction-specific
SIMT strategies.

## Failure Semantics

Host shape failures are synchronous. Device planning validates all stage shapes, plans, and decoded
tiles before any Job is published; failures release every claim and set an explicit daemon error. A
queue failure after publication stops the daemon but retains the scoreboard and claimed buffers until
host teardown, so already-visible Jobs can never dereference recycled state. CUDA matrix and sidecar
copies are checked before `B_READY` publication.

## Verification

Test-first coverage includes:

- explicit-shape validation, overflow, exact capacity, and active result size;
- SOP registration of at least two distinct tile shapes over the same runtime tensor;
- ragged and non-square tiles, dynamic job counts, and decoder-stamped bounds/strides;
- WorkerOP-specific SIMT coverage without core per-thread geometry assumptions;
- scoreboard capacity and dependency keys across differing stage plans;
- MatrixSum with explicit 15x8192 input and repeated terminal-ring reuse;
- existing source, SDK, pipeline, SOP, worker, wheel, movement, and IPC gates;
- `tapid_test` normal soak and Compute Sanitizer memcheck on reserved `gpu_node` GPUs.

Every remote run must first obtain `gpu reserve -g <count> -d <duration>`, expose only the returned
devices through `CUDA_VISIBLE_DEVICES`, and avoid processes on unreserved GPUs.

## Non-Goals

- Migrating Tier-1 bodies to TileCtx.
- Changing DataBlock capacity values, worker count, or daemon topology.
- Redesigning coordination or weight migration.
- Supporting tensor rank greater than two.
- Preserving dimensionless submission or fixed-size result behavior.
