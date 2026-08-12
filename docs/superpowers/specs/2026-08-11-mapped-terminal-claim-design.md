# Mapped Terminal Claim Design

## Problem

`DataBlock::status` is a system-scope CUDA atomic. Work-pool `DataBlock` metadata lives in
device HBM, but terminal input and output metadata lives in mapped pinned host memory so the
host can participate in the handoff without copying descriptors.

Phase 5a replaced the original acquire-load/release-store claim sequence with
`compare_exchange_strong` in generic JobIssuer claim paths. The CAS is valid for HBM work
blocks, where multiple device claimants require an atomic read-modify-write. It is invalid
for mapped terminal metadata on devices where `cudaDevAttrHostNativeAtomicSupported == 0`.
Compute Sanitizer reports the rejected operation at `JobIssuer`, at byte 136 inside the
valid 144-byte mapped `DataBlock`. Later errors in host coordination polling are sticky
error propagation, not the fault source.

## Protocol Invariant

Terminal descriptors retain the Phase 1 single-writer protocol:

| Pool and transition | Claim owner |
| --- | --- |
| `term_in`: `B_CLEANED -> B_FILLING -> B_READY` | Host feed thread |
| `term_in`: `B_READY -> B_INUSE` | JobIssuer thread 0 |
| `term_out`: `B_CLEANED -> B_FILLING` | JobIssuer thread 0 |
| `term_out`: `B_READY -> B_CLEANED` | Host result-drain thread |

The host and device do not contend for the same terminal transition. Each device has one
JobIssuer claim owner, and remote senders publish only to HBM reception-ring work blocks.
Acquire-load followed by release-store therefore provides the necessary publication order
for terminal metadata without an unsupported atomic read-modify-write.

Work-pool blocks retain CAS. They live in HBM and include paths where competing device
claimants must have a unique winner.

## Design

Add a substrate claim primitive that dispatches on `DataBlock::pool_id`:

1. For `POOL_TERMINAL`, acquire-load the current status, compare it with the requested old
   state, and release-store the new state on a match.
2. For `POOL_WORK`, retain `compare_exchange_strong` with acquire-release success ordering
   and relaxed failure ordering.
3. Return a boolean with the same claim-success meaning as the current CAS sites.

Route all JobIssuer status claims that can reach terminal metadata through this primitive:

- the Legacy terminal-input source scan;
- the Legacy terminal-output `FetchBuffer` scan;
- program and traced source claims through `TryClaimReadyBlock`;
- program terminal-output claims selected by `STEP_FLAG_TERMINAL_META` through
  `TryClaimBlockOnce`.

Claims proven to be work-pool-only remain unchanged, including ReservedSet, scratch,
pinned-source, reception-ring, queue, and counter atomics. The host-side CAS in
`DeviceAgent::DrainTokenQueue` also remains unchanged because it executes on the CPU and is
not the illegal device operation.

## Files and Compatibility

- `include/data_substrate.cuh`: define the memory-aware claim primitive.
- `src/scheduler_daemons.cu`: use it at the four terminal-reachable claim seams.
- `tests/datablock_test.cu`: extend the mapped-host zero-copy gate to exercise terminal
  claims through the production primitive.

No `DataBlock` layout, ABI, allocation, host API, terminal matrix arena, model path, or
remote transport changes are required.

## Error Handling

A status mismatch remains a normal failed claim and returns `false`. Null handling stays at
the existing caller boundaries. The helper introduces no retry loop, fallback, or new error
state. Unsupported mapped-memory CAS is eliminated by construction rather than caught after
launch.

## Verification

Follow red-green verification:

1. Preserve the observed red baseline: the unpatched `tapid_test` fails under Compute
   Sanitizer with an invalid system-scoped atomic in `JobIssuer`.
2. Extend `datablock_test` first, then observe the test fail to build because the proposed
   substrate claim primitive does not yet exist.
3. Implement the primitive and route the four claim paths.
4. Build and run `datablock_test` normally and under Compute Sanitizer on a reserved GPU.
5. Run the source-contract suite and the relevant pipeline, SOP, wheel, and movement GPU
   gates on reserved devices.
6. Run `tapid_test 0 1 2` under Compute Sanitizer and confirm zero invalid-access or atomic
   reports.
7. Run `tapid_test 0 1 2` normally for at least 30 seconds. Confirm no CUDA errors, ongoing
   JobIssuer/SBW heartbeats, rotating terminal states, bounded token queues, successful
   coordination requests/grants, and healthy output publication throughout the soak.

Every GPU run must first hold a successful `gpu reserve` allocation. Only the returned
physical devices may be exposed through `CUDA_VISIBLE_DEVICES`; processes on any other GPU
must not be touched.

## Non-Goals

- Moving terminal descriptors or status words into HBM.
- Redesigning host/device terminal ownership.
- Replacing legal HBM CAS operations.
- Refactoring unrelated JobIssuer scheduling or coordination logic.
