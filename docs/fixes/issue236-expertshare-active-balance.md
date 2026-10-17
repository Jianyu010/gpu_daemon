# Issue #236: opt-in ExpertShare under active peer load

This change targets `Jianyu010/gpu_daemon:vllm_qwen3-6-27B_dev`, verified at
`8f9d6053dce28d040cbae6b890d5e485f099d5d2` on 2026-10-15. The branch contains the
idle-only provider gate, busy-grant abort, and blocking one-time input routing
reported in [#236](https://github.com/Jianyu010/gpu_daemon/issues/236).

## Contract

Set `ConfigField::ExpertShareActiveBalance` (wire value 10) to 1 after launch and
before the first accepted input. The default is 0. Only 0 and 1 are accepted;
TP plans and changes after any accepted input are rejected. Use a new session to
change modes. Rebuild the whole runtime: internal config, grant, and drain-signal
layouts changed.

The mode is for row-preserving, one-input/one-output expert requests with unique
live request IDs and comparable work per row. It is used by the real FFN replay
benchmark. It does not claim support for full-model EP mixers, decode splitting,
or a time-based heterogeneous-GPU cost model. A later change of execution plan
must preserve this contract; the mode does not infer it from arbitrary SOPs.

The host counts admitted rows from queue admission through successful output
copy, per GPU and expert. This ledger begins at `DeviceAgent::FeedToken`;
requests still in the global `HostScheduler::feeder_queue_` are not counted.
Consequently it is not a complete estimate of all caller-submitted future work:
full bounded device queues can mask a larger global imbalance, and a gap before
further admission can expire a request. This is an explicit remaining policy
limitation, not proof of immediate balancing for every hotspot.
It provides telemetry; **the device coordination wheel
still detects the hotspot, chooses the provider, issues the existing weight
transport, and publishes the router map**. No host controller creates replicas.

An active-mode provider can accept while busy if its outstanding rows plus
reserved incoming rows are below the source backlog. A grant reserves up to half
of that difference, capped by the source expert's remaining rows. These are
conservative admission estimates, not a promise to migrate exactly that many rows.
Reservations remain until reclamation, including when actual received work is
already counted. Multi-provider optimality and copy-cost amortization are not
claimed by this heuristic.

After claiming ownership, an expired request is canceled without allocating a
swap slot or copying. Before transport, demand is checked again. Existing
non-ExpertShare protocols and default-mode idle admission retain their gates.
Request/grant counts are published before the corresponding visible state so an
immediate cancellation cannot underflow accounting.

Input admission retries routing when a queue is full or residency is revoked.
An unstarted queued request may hand off once, nonblocking, to a less-loaded
resident that the wheel already published. Already issued work never migrates.
Retraction preserves accepted queued/popped work and waits for input and active
jobs to drain before freeing weights. Shutdown wakes blocked admissions before
joining the feeder.

## Functional regression on two GPUs

```bash
make -j8 expertshare-balance-test \
  NVCC=/usr/local/cuda-12.6/bin/nvcc BUILD_DIR=build-236 \
  PROFILE_FLAGS="-DTAPID_WORKERS_PER_DEVICE=8 -DTAPID_MAX_TOKENS=128 -DTAPID_N_TOKEN_BUFFER=8 -DTAPID_N_WORK_SLABS=4 -I/path/to/cccl/include"
CUDA_MODULE_LOADING=LAZY timeout 120 build-236/expertshare_balance_test 0 1
```

The fixture binds a real 256 MiB matrix per primary GPU, runs actual WorkerOPs,
and checks all accepted outputs and exact row conservation. A test-only initial
200 ms tile holds the receiver busy before hot input starts; subsequent tiles
use 2 ms to expose the concurrent state. **These deliberate fixture delays are
not benchmark results and are absent from the real Qwen FFN workload.**

Required observations: both ranks perform home work; a busy provider claims;
a new replica computes; accepted outputs are preserved; changing mode after
input is rejected; zero-demand requests cancel without DMA; request slots wrap
and reclaim with both audit scans disabled. The regression requires only two
physical GPUs even though this upstream branch has a four-device compile cap.

Real-weight scripts, plots, complete logs and the matched wheel-on/off audit
are maintained separately on the owner's GitHub fork, linked from #236.
GitCode is only the execution handoff channel. Eight A100 validation and
full-model end-to-end prefill remain separate acceptance gates.
