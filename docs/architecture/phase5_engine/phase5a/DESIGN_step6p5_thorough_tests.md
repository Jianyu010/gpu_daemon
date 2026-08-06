# Phase 5a · Step 6.5 — Thorough SDK + Runtime Test Procedure

**Depends on:** Steps 1-6 complete. Step 4.5 is the closest precedent.
**Status:** DESIGN CONSOLIDATED 2026-07-08.
**Implementation notes:** [IMPLEMENT_step6p5_thorough_tests.md](IMPLEMENT_step6p5_thorough_tests.md).
**Progress:** [PROGRESS_step6p5_thorough_tests.md](PROGRESS_step6p5_thorough_tests.md).

Step 6.5 is the Phase-5a close-out test procedure. It does not add new TAPID runtime semantics. It
proves that the architecture produced by Steps 1-6 is usable in two ways:

1. A **kernel developer** can write SOPs, WorkerOPs, coordination leaves, and layer-shape templates
   through public TAPID SDKs, place them in a dedicated directory, link them into a test binary, and build
   a multi-stage, cross-device pipeline without learning daemon internals.
2. A **runtime user flow** can load a model-like manifest with deterministic arbitrary weights, feed
   tokenized embedding rows continuously, gather outputs, and check both correctness and accelerator-like
   progress. This flow has two sub-personas (§2.2): the scheduler owner that launches TAPID and the model
   operator that uses only the public runtime facade after launch.

The key difference from Step 4.5: Step 4.5 proved the JobHandling + Computation wheels and the 5b
movement slice with trivial payload bodies. Step 6.5 chains all public surfaces into a full
development-to-application procedure: SDK authoring, model/runtime facade, pipeline install, continuous
feed/gather, correctness oracle, and throughput guard.

## 1. Purpose

### In scope

- Developer-facing SDK usability:
  - public-header-only SOP authoring with `REGISTER_SOP`;
  - public-header-only WorkerOP authoring with `REGISTER_WORKER_OP`;
  - public-header-only coordination authoring with `REGISTER_COORD_TRIGGER`,
    `REGISTER_REQUEST_OP`, `REGISTER_GRANT_OP`, `REGISTER_COORD_PROTOCOL`, and optional
    `REGISTER_HOST_SIGNAL`;
  - public-header-only layer-shape authoring with `REGISTER_LAYER_SHAPE`;
  - build integration by linking new developer TUs, not editing daemon bodies.
- A dedicated SDK kernel directory containing simple but coverage-rich kernels:
  - straight affine stages;
  - multi-stage SOPs with `RowStripe` and `FullBarrier` dependencies;
  - dispatch and gather across device boundaries;
  - re-batch / regroup / combine paths inherited from Step 4.5;
  - coordination leaves that can be enabled, retuned, and observed through runtime control.
- A user-facing runtime procedure:
  - load a model-like manifest via `TapidRuntime::load_model`;
  - install deterministic arbitrary weights through the Step-6.5 test harness path, because the production
    checkpoint/tensor loader is a Phase-5.2 item;
  - repeatedly call `feed` with tokenized embedding rows;
  - repeatedly call `gather` and verify payload plus `TokenId` sidecars;
  - compare to a CPU reference;
  - measure throughput/latency enough to catch host-serialized or per-token rebuild behavior.
- Coverage analysis against existing Phase-5a gates, especially Step 4.5, Step 5, and Step 6.

### Out of scope

- New production model kernels such as full Qwen attention, RMSNorm, router, or MoE expert kernels.
  Those belong to 5b/5.2-style model work.
- A real checkpoint parser or production tensor-naming adapter. Step 6.5 may use a deterministic
  host-supplied weight bundle with arbitrary values to prove the runtime path.
- New transport semantics. P2P inline and staged-DMA portability remain the existing transport arms.
- Relaxing the Step-2 mono-program rule. Step 6.5 may install multiple model shapes only across
  quiesced subtests.
- Final official TAPID documentation/tutorial consolidation. Step 6.5 should **collect the firsthand
  usage evidence** needed for those docs, but the polished zero-prior-knowledge tutorial set lands after
  Step 6.5, once the developer and user workflows have been exercised end to end.
- New user-facing observation APIs such as `TapidRuntime::read_trace()`,
  `TapidRuntime::read_coord_events()`, or `TapidRuntime::load_test_weights()`. If implementation later
  proves one is needed, open a GitHub issue first and decide whether it belongs in 5a or 5.2 before any core
  edit. Step 6.5's default path is no new runtime semantics and no new facade observation methods.

## 2. Architecture

Step 6.5 has two test personas and one shared oracle layer.

### 2.1 Kernel-developer persona

The developer persona writes code as if they are adding kernels to TAPID without editing TAPID core.
All developer files live under a dedicated directory:

```
tests/phase5a_step6p5_kernels/
```

Developer TUs may include only public TAPID headers and standard headers. They must not include
`host_scheduler.cuh`, `scheduler_daemons.cuh`, `coordinate_daemons.cuh`, `device_agent.cuh`,
registry-storage internals, queue/pool/scoreboard internals, or kernel-private headers unless they are
explicitly public helper headers.

The developer suite registers four families:

| Family | Coverage purpose |
|---|---|
| SOPs | straight stage, multi-stage dependency mix, dispatch, regroup, combine, terminal tail |
| WorkerOPs | exact affine transform, weighted matvec/gemm-like transform, route emitter, device tag, combine |
| Coordination | one persistent protocol and one one-shot protocol, both enabled through runtime control |
| Layer shape | model-like template that emits a chain using those SOPs and declares per-fragment demand |

The core acceptance rule is ergonomic: adding this directory and linking it into the test target must be
enough. If a test requires editing `JobIssuer`, `PersistentCore`, coordination daemons, transport code, or
registry switch statements, Step 6.5 fails.

### 2.2 Runtime-user flow

The runtime-user flow is split explicitly:

- **Scheduler owner:** production deployment host or test harness that constructs `HostScheduler`,
  initializes GPUs, launches daemons, and passes the launched scheduler to `TapidRuntime`. This sub-persona
  may include `host_scheduler.cuh` because current `TapidRuntime` is a facade over an existing scheduler
  instance.
- **Model operator:** caller that uses only `TapidRuntime::load_model`, `update_config`, coordination
  control, `dump_config`, `feed`, and `gather`. This sub-persona never sees SOPs, WorkerOPs,
  `PipelineBuilder`, `DataBlock`, scoreboards, route sidecars, trace rings, or daemon state.

The operator-facing code shape is:

```cpp
tapid::TapidRuntime rt(scheduler);
auto model = rt.load_model(manifest);
auto h0 = rt.feed(InputBatch{tokens0, n0, expert_hint0, rows0});
auto h1 = rt.feed(InputBatch{tokens1, n1, expert_hint1, rows1});
auto y0 = rt.gather(h0);
auto y1 = rt.gather(h1);
```

The model is small but structurally meaningful:

1. embedding-like input rows;
2. local affine stage;
3. cross-device dispatch;
4. per-device weighted transform;
5. gather/combine by sequence;
6. optional coordination-controlled retune or host signal;
7. terminal output with payload and `TokenId` readback.

Weights are arbitrary deterministic matrices/vectors loaded by the test harness. The oracle computes the
same pipeline on CPU from the manifest, the weights, the placement rule, and the input batch. Because
`ModelManifest::checkpoint` and `tensor_map` are 5a-unused fields, this is an explicit Step-6.5 test-path
exemption: the harness may install weights through existing internal test plumbing, while the model operator
still exercises the public runtime facade for load/feed/gather.

### 2.3 Shared oracle layer

Correctness has persona-specific witnesses:

**Model-operator witnesses** use only the runtime facade:

- **Payload oracle:** exact or tolerance-bounded CPU reference, depending on the WorkerOP.
- **Identity oracle:** terminal `TokenId` sidecars prove output rows belong to the expected request,
  sequence, and row position.

**Harness-only witnesses** may use `HostScheduler` test hooks under existing test macros:

- **Trace/orchestration oracle:** boundary, ready, and runtime-control traces prove that the expected path
  happened for the right reason, not accidentally through a fallback. This is not part of the model
  operator facade because `TapidRuntime` does not expose trace rings.
- **Coordination event oracle:** request/grant/host-signal lifecycle checks use existing Step-5
  `HostScheduler` test readbacks. The operator-facing `dump_config` assertion covers static enablement and
  generation changes only.

This split preserves the user boundary without weakening the test: payload/identity prove the facade result;
trace and coordination event readbacks remain test-harness diagnostics for TAPID-core behavior.

Performance is not a final benchmark. It is a regression guard:

- no per-token `load_model` or `set_program`;
- no per-token registry upload;
- multiple in-flight requests make progress;
- GPU-side work is visible in aggregate throughput and not dominated by a sleep/poll loop;
- steady-state repeated feed/gather is within a recorded envelope for the node and commit.

## 3. Coverage Model

Step 6.5 measures coverage by capability, not by file count.

| Capability | Existing evidence | Step 6.5 additional proof |
|---|---|---|
| Multi-stage SOP | Step 3/4/4.5 SOP tests | Developer-authored multi-stage SOP chained inside a model-like layer shape |
| WorkerOP authoring | Step 4 `workerop_test`, Step 6 drop-in tests | Weighted and movement WorkerOPs authored in a dedicated SDK directory and used end-to-end |
| Cross-device boundary | Step 4.5 `movement_e2e_test` | Same boundary inside a runtime-loaded pipeline rather than a hand-built test program |
| Dispatch then gather | Step 4.5 local and remote combine | User facade feeds multiple sequences and gathers final outputs through `TapidRuntime` |
| Coordination SDK | Step 5 `coord_registry_test`, Step 6 drop-in coord test | Coordination leaves linked with the model test and controlled by user runtime APIs |
| Layer-shape / `load_model` | Step 6 layer-shape and runtime API tests | Layer shape emits the full multi-SOP chain, not a minimal repeated `TestA` chain |
| Feed/gather | Step 1/2 substrate and Step 6 facade smoke | Continuous multi-request stream with CPU oracle, sidecar oracle, and progress envelope |
| Weights | Existing tests use fixed expert hints / built-in weights; production checkpoint loader is deferred | Arbitrary deterministic test-installed weights with CPU reference, with the exemption recorded |
| Boundary discipline | Step 3/4/5/6 lints | One lint over the entire Step-6.5 developer directory |

## 4. Pass Criteria

Step 6.5 is complete only when all of these are true:

1. **Developer SDK suite passes.** A new SDK-only kernel directory builds and registers all leaves with no
   private core headers and no daemon edits.
2. **Pipeline suite passes.** The developer leaves are chained into at least one layer-shape-derived
   model program that exercises local, multi-stage, cross-device, dispatch, gather, terminal, and
   coordination-control paths.
3. **User runtime suite passes.** A user-style test loads the model, loads deterministic arbitrary weights,
   streams multiple batches, gathers outputs, and matches the CPU oracle plus `TokenId` witness. Weight
   installation may be harness-owned; operator-facing actions must stay on `TapidRuntime`.
4. **Performance guard passes.** The test records node, GPU ids, commit, batch shape, elapsed time,
   rows/sec or tokens/sec, and rejects pathological host-serialized behavior.
5. **Harness diagnostics are separate from facade assertions.** Trace/path and coordination-event assertions
   may use existing `HostScheduler` test hooks, but the model operator pass criteria are payload, identity,
   runtime control acks, `dump_config`, and performance.
6. **Coverage report is current.** PROGRESS records what is covered by Step 4.5/5/6 already, what Step 6.5
   adds, and what remains beyond Phase 5a.

## 5. Non-goals and Failure Boundary

A Step-6.5 failure is classified before fixing:

- **SDK boundary failure:** developer TU needed a private header or core edit.
- **Runtime facade failure:** user had to call internal APIs such as `PipelineBuilder` or `set_program`.
- **TAPID-core failure:** pipeline hangs, misroutes, loses `TokenId`, leaks budget, or takes a forbidden
  transport/coordination path.
- **Kernel/test failure:** CPU oracle or deterministic weight setup is wrong while TAPID traces are sane.
- **Performance guard failure:** result is correct but only by host serialization or per-request rebuild.

This classification is part of the test result. Step 6.5 should make Phase-5a failures actionable before
any real 5b model kernel work starts.

## 6. Post-Step Documentation TODO

Step 6.5 is expected to produce the raw material for an official TAPID documentation/tutorial set.
The target audience is a developer or runtime user with C++/CUDA knowledge but zero TAPID-specific
knowledge. They should be able to follow the docs to:

- understand TAPID concepts: Pipeline, SOP, WorkerOP, coordination leaves, layer-shape template,
  manifest, runtime facade, feed/gather;
- author high-quality OPs and SOPs without reading daemon internals;
- chain those OPs into a model-like TAPID pipeline;
- load the resulting model/runtime configuration;
- run inference-like service traffic and diagnose failures.

The official docs should be written **after** Step 6.5 because Step 6.5 is where the team learns which
parts of the SDK/API are actually ergonomic, which errors are common, and which examples are best. The
planned doc family is:

| Future doc | Purpose |
|---|---|
| `docs/tapid/README.md` | Zero-prior-knowledge entrypoint and learning path. |
| `docs/tapid/concepts.md` | Minimal TAPID mental model and glossary. |
| `docs/tapid/developer_tutorial.md` | Write WorkerOPs, SOPs, coordination leaves, and layer-shape templates. |
| `docs/tapid/user_tutorial.md` | Load a model/runtime, feed inputs, gather outputs, and operate the service. |
| `docs/tapid/troubleshooting.md` | Missing registry entries, load failures, hangs/timeouts, bad outputs, perf regressions. |
| `docs/tapid/reference/` | Stable API/SDK reference generated or curated from the final public headers. |

Step 6.5 should preserve enough notes, code snippets, command outputs, and failure cases to make that
documentation source-backed rather than aspirational.
