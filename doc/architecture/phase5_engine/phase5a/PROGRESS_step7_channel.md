# Phase 5a · Step 7 — Channel (worker-direct-write comms) (progress)

**Status: NOT STARTED.** Design: [DESIGN_step7_channel.md](DESIGN_step7_channel.md).
**Blocked on:** Steps 1, 4. **Needs:** ≥2 GPUs on node.

## Task checklist

### A. P2P + address map
- [ ] `cudaDeviceEnablePeerAccess` at init; capability probe per pair.
- [ ] Peer address map `dest → (device, DataBlock base)` in `d_config`.

### B. Issue-side remote claim
- [ ] JobIssuer CAS-claims a peer `B_CLEANED→B_FILLING` block (uses Step-1 CAS).
- [ ] Backpressure: claim-fail → defer group (D7.1, no hard block).
- [ ] `BuildTileCtx`/`Job.output` resolves to peer base + tile offset.
- [ ] Trace `DataBlock.count` scope boundary: keep it device-scope for local regroup; use static offsets
      or a separate system-scope cursor for any peer-owned row placement.

### C. Completion ordering
- [ ] `__threadfence_system()` in worker before done-count (`workers.cu`).
- [ ] SBW acquire-load on completion; remote `B_READY` flip.
- [ ] Decide D7.2 (`B_REMOTE_FILLING`?), D7.3 (fence granularity).

### D. Fallback
- [ ] No-P2P pairs route via existing host feeder path.

### E. Tests (multi-GPU)
- [ ] `tests/channel_test.cu` — 2-device deposit; correct bytes vs local reference.
- [ ] CAS exclusivity (two sources, one block).
- [ ] Fence stress (no stale value after `B_READY`; looped).
- [ ] Fallback path bytes match.
- [ ] `Makefile` target `channel-test`.

### F. Verify on node
- [ ] `make channel-test ARCH=sm_89` on ≥2 GPUs → PASS.
- [ ] Record commit + node result.

## Decisions log
- (pending) D7.1, D7.2, D7.3, D7.4 (EPLB-coordinated map updates → Step 8).

## Notes
- The win is bytes: direct-to-remote avoids the local round trip. If a Sender daemon creeps in for
  data movement, re-read the design — SBW's flip is the only coordination needed.
- System-scope fence is the one mandatory correctness change; do not ship without the fence stress test.
