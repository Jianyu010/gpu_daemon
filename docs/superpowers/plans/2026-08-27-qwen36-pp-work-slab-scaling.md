# Qwen3.6 PP work-slab scaling implementation plan

**Goal:** Admit all 15 concurrent real-weight PP requests and remeasure only the
concurrent 64/1024-token prefill waves against the prior serial baseline.

**Architecture:** Add compile-time receive-depth test override beside the
existing work-slab override, select 60/15 only for pyshim/profilepy, and add a
runner mode that imports serial summaries from a completed baseline artifact.

### Task 1: Failing contracts

- Extend the benchmark tests with a baseline loader contract and explicit
  `prefill_input_tokens_per_second` naming.
- Add a source configuration contract for pyshim/profilepy 60/15 and the
  receive-depth override/default.
- Run the focused tests and confirm failures are caused by missing behavior.

### Task 2: Minimal implementation

- Add `TAPID_TEST_RECV_RING_DEPTH` to `include/config.cuh`, retaining default 4.
- Change only pyshim/profilepy flag sets to work slabs 60 and receive depth 15.
- Add `--concurrent-only-baseline`; validate checkpoint/schema/completion and
  import serial summaries while skipping serial timing runs.
- Record `N_WORK_SLABS`, baseline path/hash, and name throughput as prefill input
  token rate while retaining the legacy JSON field for compatibility.
- Rerun the focused tests until green.

### Task 3: Build and smoke verification

- Rebuild pyshim for sm_89 in the existing NVIDIA PyTorch image.
- Run a two-GPU route smoke test and inspect initialization for 60 local slabs
  and depth-15 receive rings.
- Check GPU memory remains within card capacity.

### Task 4: Concurrent benchmark

- Run 64 and 1024 input tokens at batch counts 2, 4, 8, and 15, reusing the
  prior serial baseline JSON.
- Capture a complete log and result JSON.
- Confirm correctness and absence of work-budget starvation.
- Compare new throughput and per-batch latency with the prior 9-slab run and
  report the exact input-token-rate calculation.
