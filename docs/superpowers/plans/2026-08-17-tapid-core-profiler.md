# TAPID Core Profiler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add test-only, low-overhead TAPID core instrumentation and use it on `gpu_node` to identify the source of nonlinear 4/32/64-token prefill latency.

**Architecture:** A `TAPID_TEST_CORE_PROFILE` build owns a separate HBM `CoreProfile` sidecar. JobIssuer, SBW, and each worker CTA update single-owner aggregates; parallel issue/promotion paths block-reduce local counters before one writer commits them. A bounded transition ring is enabled only for the 4-token sampled run, while Python reads the raw snapshot, validates its schema, and emits JSON/Markdown analysis.

**Tech Stack:** CUDA C++17, `%globaltimer`, CUDA atomics, Make, ctypes, Python 3, pytest, `gpu run` on `gpu_node`.

---

## File Structure

- Create `include/core_profile.cuh`: compile-guarded profile schema, mode/state/event enums, host/device aggregation helpers, scoreboard-profile lookup, enqueue probe, and block reduction helpers.
- Modify `include/device_config.cuh`: add only the guarded `CoreProfile*` sidecar pointer.
- Modify `include/device_agent.cuh`, `src/device_agent.cu`: allocate/free/reset/read the sidecar in profile builds.
- Modify `include/host_scheduler.cuh`, `src/host_scheduler.cu`: forward profile reset/read operations.
- Modify `src/scheduler_daemons.cu`: JobIssuer, enqueue, WaitList, SBW, promotion, and terminal capture instrumentation.
- Modify `src/workers.cu`: worker state, dequeue, dispatch/body, retirement, and readiness timestamps.
- Modify `src/tapid/pyshim.cu`: flat profile size/reset/read ABI.
- Modify `Makefile`: isolated `profilepy` object set and `tapid-profile-pyshim`/`core-profile-test` targets.
- Create `tests/core_profile_test.cu`: host-side schema/helper tests compiled by nvcc.
- Create `python/tapid/bench/core_profile.py`: ctypes snapshot decoder, aggregate conversion, scaling analysis, and human-readable summary.
- Modify `python/tapid/bench/abi.py`, `python/tapid/bench/session.py`: ctypes ABI and `Session` methods.
- Create `python/tests/test_core_profile.py`: analysis and schema tests.
- Create `python/tests/test_core_profile_source.py`: compile-guard, build isolation, and required probe-site contracts.
- Create `tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py`: real-model runner for Off/Aggregate/SampledEvents and raw JSON output.
- Create `docs/superpowers/specs/2026-08-17-tapid-core-profiler-results.md`: final reproducible measurement report.

### Task 1: Lock the Compile Guard and Profile Schema

**Files:**
- Create: `python/tests/test_core_profile_source.py`
- Create: `include/core_profile.cuh`
- Modify: `Makefile`
- Create: `tests/core_profile_test.cu`

- [ ] **Step 1: Write the failing source-contract test**

Create assertions that require:

```python
def test_core_profile_has_an_isolated_build_flag_and_object_set():
    makefile = (ROOT / "Makefile").read_text()
    assert "profilepy" in makefile
    assert "-DTAPID_TEST_CORE_PROFILE" in makefile
    assert "tapid-profile-pyshim" in makefile
    assert "SETFLAGS_none  :=" in makefile


def test_core_profile_is_sidecar_only():
    header = (ROOT / "include/core_profile.cuh").read_text()
    assert "#ifdef TAPID_TEST_CORE_PROFILE" in header
    for forbidden in ("struct Job {", "struct SOP {", "struct StageDirective {"):
        assert forbidden not in header
```

- [ ] **Step 2: Run the test and verify RED**

Run: `python3 -m pytest -q python/tests/test_core_profile_source.py`

Expected: FAIL because `include/core_profile.cuh` and the profile build set do not exist.

- [ ] **Step 3: Add the guarded schema and host/device helpers**

Define these stable top-level contracts in `include/core_profile.cuh`:

```cpp
enum class CoreProfileMode : uint32_t { Off = 0, Aggregate = 1, SampledEvents = 2 };
enum class CoreWorkerState : uint8_t {
    Inactive = 0, WorkerOp, PromotionReady, JobReady,
    ReadyQueuesEmptyWaitListEmpty, ReadyQueuesEmptyWaitListNonempty,
};
enum class CoreProfileEventType : uint8_t {
    JobQueueBecameEmpty = 0, JobQueueBecameNonempty,
    PromotionQueueBecameEmpty, PromotionQueueBecameNonempty,
    WaitListBecameEmpty, WaitListBecameNonempty,
    LongIssuerWait, LongPromotionLag, LongWorkerGap,
};

struct CoreDurationAggregate {
    uint64_t count, total_ns, min_ns, max_ns;
};

__host__ __device__ inline void CoreDurationAdd(
    CoreDurationAggregate& dst, uint64_t ns);
```

Use `CORE_PROFILE_FUNC_CAPACITY = 256`, `CORE_PROFILE_EVENT_CAPACITY = 8192`,
`N_TOKEN_BUFFER`, `MAX_PIPELINE_STAGES`, and existing completion caps. Include:

- `CoreIssuerProfile` with source/sink/scoreboard/plan/pre-issue aggregates and per-function issue/enqueue data;
- `CoreSbwProfile` with promotion/check/cleanup/inactive-scan/visit-gap aggregates and counters;
- `CoreWorkerProfile[worker]` and `CoreWorkerOpProfile[func]`;
- queue-state totals/longest intervals;
- scoreboard readiness timestamps for tile, row, column, and full-stage dependencies;
- an open-addressed scoreboard-pointer-to-index table sized to the next power of two above `2*N_TOKEN_BUFFER`;
- `CoreProfileEventRing` with monotonic index and dropped counter;
- capture start/end, schema version, mode, and active WaitList job count.

Add `static_assert`s for enum widths, atomic widths, standard layout of copied records,
and the 256-entry FuncType domain.

- [ ] **Step 4: Add isolated Make targets and the host helper test**

Add `profilepy` to `SETS` with:

```make
SETFLAGS_profilepy := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_CORE_PROFILE \
                      -DTAPID_TEST_WORK_SLABS=4 -Xcompiler -fPIC
```

Build `build/libtapid_profile_py.so` from the same `PYSHIM_SRCS`, without changing
the existing `tapid-pyshim` target. Add `core-profile-test`, compiled with nvcc and
`-DTAPID_TEST_CORE_PROFILE`, whose host `main()` verifies empty/min/max/sum updates,
saturating additions, state-duration closeout, and ring overflow accounting.

- [ ] **Step 5: Run GREEN gates**

Run locally:

```bash
python3 -m pytest -q python/tests/test_core_profile_source.py
git diff --check
```

Run on `gpu_node` after explicit-path sync, without launching CUDA:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 core-profile-test
./build/core_profile_test
```

Expected: source test PASS; C++ test prints `core_profile_test: PASS` and exits 0.

- [ ] **Step 6: Commit**

```bash
git add Makefile include/core_profile.cuh tests/core_profile_test.cu \
        python/tests/test_core_profile_source.py
git commit -m "test(issue122): define guarded core profile schema"
```

### Task 2: Allocate, Reset, and Read the Sidecar

**Files:**
- Modify: `include/device_config.cuh`
- Modify: `include/device_agent.cuh`
- Modify: `src/device_agent.cu`
- Modify: `include/host_scheduler.cuh`
- Modify: `src/host_scheduler.cu`
- Modify: `src/tapid/pyshim.cu`
- Modify: `python/tapid/bench/abi.py`
- Modify: `python/tapid/bench/session.py`
- Modify: `python/tests/test_core_profile_source.py`

- [ ] **Step 1: Extend the source test and verify RED**

Require all of these guarded symbols:

```python
required = {
    "include/device_config.cuh": "CoreProfile* core_profile",
    "include/device_agent.cuh": "ResetCoreProfile",
    "include/host_scheduler.cuh": "ReadAgentCoreProfile",
    "src/tapid/pyshim.cu": "tapid_read_core_profile",
    "python/tapid/bench/session.py": "def read_core_profile",
}
```

Run the focused test and confirm it fails because the bridge is absent.

- [ ] **Step 2: Implement device ownership**

Under `TAPID_TEST_CORE_PROFILE`:

- add `CoreProfile* core_profile` to `DeviceConfig`;
- add `CoreProfile* d_core_profile_{nullptr}` to `DeviceAgent`;
- allocate and zero it in `DeviceMemAlloc()`;
- preserve the scoreboard hash keys while resetting measurement fields;
- free it in the destructor;
- wire it into `HostScheduler`'s `DeviceConfig cfg` before `UploadDeviceConfig`.

Expose:

```cpp
void ResetCoreProfile(CoreProfileMode mode);
void ReadCoreProfile(CoreProfile& out) const;
CoreProfile* GetDeviceCoreProfile() const;
```

Reset must be called only between requests. It zeroes the snapshot, restores schema
version/hash keys, then publishes the requested mode last.

- [ ] **Step 3: Implement flat C ABI and ctypes declarations**

Add:

```cpp
uint64_t tapid_core_profile_size();
int tapid_reset_core_profile(TapidSession*, int logical_id, uint32_t mode);
int64_t tapid_read_core_profile(TapidSession*, int logical_id, void* out, uint64_t cap);
```

Reject invalid modes, undersized buffers, invalid device ids, and builds without the
profile flag. In `abi.py`, declare functions and validate `tapid_core_profile_size()`
against `ctypes.sizeof(CoreProfile)`. In `Session`, expose typed reset/read methods.

- [ ] **Step 4: Verify compile isolation and round-trip**

Run:

```bash
python3 -m pytest -q python/tests/test_core_profile_source.py python/tests/test_bench_abi.py
```

On `gpu_node`, build both libraries in one clean checkout:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 tapid-pyshim tapid-profile-pyshim
```

Expected: both link independently; there is no `d_config` size mismatch. With
`TAPID_PY_LIB=build/libtapid_profile_py.so`, ABI validation passes.

- [ ] **Step 5: Commit**

```bash
git add include/device_config.cuh include/device_agent.cuh src/device_agent.cu \
        include/host_scheduler.cuh src/host_scheduler.cu src/tapid/pyshim.cu \
        python/tapid/bench/abi.py python/tapid/bench/session.py \
        python/tests/test_core_profile_source.py
git commit -m "feat(issue122): expose core profile sidecar"
```

### Task 3: Instrument JobIssuer and Enqueue Backpressure

**Files:**
- Modify: `include/core_profile.cuh`
- Modify: `src/scheduler_daemons.cu`
- Modify: `python/tests/test_core_profile_source.py`

- [ ] **Step 1: Add failing probe-site contracts**

Require named scopes/calls for `SourcePoll`, `SinkClaim`, `ScoreboardClaim`,
`PlanAndBind`, `PreIssue`, `StageIssue`, `JobQueueFull`, `WaitListFull`, and
`SlotContention`. Also require profile arguments on `enqueue_to_ring` and
`try_enqueue_waiting`.

- [ ] **Step 2: Verify RED**

Run the focused test; expected failure names the first missing JobIssuer phase.

- [ ] **Step 3: Instrument scheduling boundaries**

Use thread 0 and `%globaltimer` around the existing boundaries. Set
`capture_start_ns` exactly once when the first real source for the request is claimed.
Accumulate only while `capture_start_ns != 0 && capture_end_ns == 0`.

Do not move any claim, validation, barrier, or trace operation. The broad existing
`Issue -> StampStart` trace remains a cross-check against the sum of new phases.

- [ ] **Step 4: Instrument parallel stage issuing**

Each issuer thread accumulates a register-local `CoreEnqueueProbe` while stamping
its tiles. At the end of each stage, reduce counters/durations across the CTA by warp
shuffle plus one shared value per warp; thread 0 writes the per-`FuncType` aggregate.
Record stage wall span separately so the sum of lane wait times is not confused with
wall time. Emit queue events only when `count.fetch_add()` observes old count zero.

For WaitList publication, update `active_waitlist_jobs` from the atomic count's old
value and emit only true `0 -> 1` transitions. Record full-wait episodes by timing the
first full observation through the first non-full observation, not every retry.

- [ ] **Step 5: Run source and remote CUDA gates**

```bash
python3 -m pytest -q python/tests/test_core_profile_source.py
```

On `gpu_node`:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 core-profile-test tapid-profile-pyshim
```

Expected: build succeeds and the existing non-profile pyshim still builds unchanged.

- [ ] **Step 6: Commit**

```bash
git add include/core_profile.cuh src/scheduler_daemons.cu \
        python/tests/test_core_profile_source.py
git commit -m "feat(issue122): profile issuer scheduling and enqueue stalls"
```

### Task 4: Instrument SBW Promotion and Completion Work

**Files:**
- Modify: `include/core_profile.cuh`
- Modify: `src/scheduler_daemons.cu`
- Modify: `python/tests/test_core_profile_source.py`

- [ ] **Step 1: Add failing SBW contracts**

Require named instrumentation for `PromotionScan`, `CompletionCheck`, `Cleanup`,
`InactiveScan`, `ActiveVisitGap`, dependency-ready count, successful promotion,
PromotionQueue failure, and readiness-to-promotion lag.

- [ ] **Step 2: Verify RED**

Run the focused source test and confirm it fails before changing SBW.

- [ ] **Step 3: Add dependency-ready timestamp lookup**

Worker completion will publish timestamps into the sidecar's scoreboard readiness
arrays. Add helpers that map `ScoreBoard*` through the fixed open-addressed table and
select the correct timestamp from the previous stage according to `StageDependency`:

```text
TileLocal    -> tile_ready_ns[dependency_tile]
RowStripe    -> row_ready_ns[dependency_row]
CrossStripe  -> max(row_ready_ns[dependency_row], col_ready_ns[dependency_col])
FullBarrier  -> stage_ready_ns
```

Zero means the producer timestamp is unavailable and must not contribute a fake lag.

- [ ] **Step 4: Instrument the parallel promotion pass**

Each SBW lane keeps local slots-scanned, dependencies-ready, CAS-failed, promoted,
PQ-failed, enqueue-wait, and promotion-lag values. Reduce at the end of the pass;
thread 0 updates `CoreSbwProfile`. When WaitList `fetch_sub` observes old count one,
update `active_waitlist_jobs` and emit the real `1 -> 0` transition.

Thread 0 separately times completion checks, cleanup, inactive scoreboard visits, and
the interval between visits to each active scoreboard. Capture end is set at the final
terminal publication so worker idle loops cannot extend request totals.

- [ ] **Step 5: Build and commit**

Run local source tests and remote `core-profile-test tapid-profile-pyshim` build.
Then commit:

```bash
git add include/core_profile.cuh src/scheduler_daemons.cu \
        python/tests/test_core_profile_source.py
git commit -m "feat(issue122): profile SBW promotion and completion"
```

### Task 5: Instrument Worker Execution and Starvation States

**Files:**
- Modify: `include/core_profile.cuh`
- Modify: `src/workers.cu`
- Modify: `python/tests/test_core_profile_source.py`

- [ ] **Step 1: Add failing worker-boundary contracts**

Require calls at successful dequeue, dispatch start, post-body CTA convergence,
retirement completion, next dequeue, JobQueue/PQ `1 -> 0`, and readiness publication.

- [ ] **Step 2: Verify RED**

Run the focused test and confirm missing worker instrumentation is the cause.

- [ ] **Step 3: Instrument worker timing with one writer**

Worker thread 0 owns its profile slot. Capture:

- dequeue success;
- dequeue-to-dispatch wrapper time;
- WorkerOP body wall time, ending only after `__syncthreads_and(job_done)`;
- body-to-retirement time;
- retirement-to-next-successful-dequeue time;
- first body start, last body end, job count, output elements, and `M*N*K` work.

Use a profile-only synchronization immediately before dispatch so the start boundary is
CTA-wide. Its measured overhead is covered by the Off/Aggregate comparison.

- [ ] **Step 4: Publish readiness timestamps and worker states**

Use the old values returned by stage/tile/row/column completion atomics to stamp a
readiness timestamp only when the corresponding expected count becomes satisfied.
Resolve the scoreboard profile through the hash table, not a 15-scoreboard scan.

When both dequeue attempts fail, enter one of the two empty-ready-queue states based on
the sidecar's `active_waitlist_jobs`; do not reread `%globaltimer` until the state changes.
Successful PQ/JQ dequeue enters its respective ready state, then WorkerOP active. Close
the final state at capture end.

- [ ] **Step 5: Verify and commit**

Run focused local tests and remote builds, then:

```bash
git add include/core_profile.cuh src/workers.cu \
        python/tests/test_core_profile_source.py
git commit -m "feat(issue122): profile worker execution and queue starvation"
```

### Task 6: Decode, Analyze, and Report a Snapshot

**Files:**
- Create: `python/tapid/bench/core_profile.py`
- Create: `python/tests/test_core_profile.py`
- Modify: `python/tapid/bench/abi.py`
- Modify: `python/tapid/bench/session.py`

- [ ] **Step 1: Write failing analysis tests**

Create synthetic snapshots that assert:

```python
assert duration_summary(agg)["mean_ns"] == agg.total_ns / agg.count
assert useful_concurrency(profile) == total_body_ns / capture_span_ns
assert queue_summary(profile)["empty_waitlist_nonempty_ns"] == expected
assert dropped_events(profile) is True
assert scaling_ratio(run32, run64)["wall_ratio"] == run64.wall_s / run32.wall_s
```

Also test zero-count/min values, unknown FuncType names, schema-version rejection, and
that JSON conversion contains only Python numbers/lists/dicts.

- [ ] **Step 2: Verify RED**

Run `python3 -m pytest -q python/tests/test_core_profile.py`; expected import failure.

- [ ] **Step 3: Implement the ctypes mirror and analyzer**

Mirror every copied struct exactly, validate size against the library, convert atomics as
plain fixed-width fields, and expose:

```python
profile_to_dict(snapshot, registry_names, wall_seconds, tokens)
format_profile_summary(report) -> str
compare_scaling(reports_by_tokens) -> dict
write_profile_json(path, report)
```

Compute effective CTA concurrency from body-time sum/capture span. Report GEMM work only
where recorded `M*N*K` is meaningful; report elements/s otherwise. Never label persistent
GPU busy time as useful compute.

- [ ] **Step 4: Run GREEN**

```bash
python3 -m pytest -q python/tests/test_core_profile.py \
  python/tests/test_core_profile_source.py python/tests/test_bench_abi.py
```

- [ ] **Step 5: Commit**

```bash
git add python/tapid/bench/core_profile.py python/tapid/bench/abi.py \
        python/tapid/bench/session.py python/tests/test_core_profile.py
git commit -m "feat(issue122): analyze TAPID core profiles"
```

### Task 7: Add the Real Qwen Profile Runner

**Files:**
- Create: `tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py`
- Create: `tests/tools/qwen36_real_weights/test_qwen36_prefill_core_profile.py`
- Modify: `tests/tools/qwen36_real_weights/README.md`

- [ ] **Step 1: Write failing CLI/metadata tests**

Test parsing of `--profile-mode off|aggregate|sampled`, output filenames, exact token
metadata, repeat/warmup validation, and rejection of sampled mode above the configured
debug token limit.

- [ ] **Step 2: Verify RED**

Run the focused test; expected import failure.

- [ ] **Step 3: Implement the runner**

Reuse the existing checkpoint loading, weight binding, program, reference artifact, and
correctness comparison paths. For each measured repeat:

1. reset existing SOP trace and new core profile;
2. submit one request and time through fetch;
3. compare shape, finiteness, and numerical output against the saved Transformer artifact;
4. read the core snapshot and trace;
5. write raw profile JSON plus a compact summary.

The runner must record build library path/hash, git commit, GPU name, mode, prompt token
ids, queue/worker constants, warmup count, repeat index, wall time, and correctness error.

- [ ] **Step 4: Run unit gates and commit**

```bash
python3 -m pytest -q \
  tests/tools/qwen36_real_weights/test_qwen36_prefill_core_profile.py \
  python/tests/test_core_profile.py python/tests/test_core_profile_source.py
```

Commit:

```bash
git add tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py \
        tests/tools/qwen36_real_weights/test_qwen36_prefill_core_profile.py \
        tests/tools/qwen36_real_weights/README.md
git commit -m "test(issue122): add real prefill profile runner"
```

### Task 8: Calibrate with 4 Tokens on gpu_node

**Files:**
- Modify as evidence requires; do not make scheduler optimizations.
- Produce ignored remote artifacts under `golden/real/issue122-core-profile/`.

- [ ] **Step 1: Sync an isolated remote checkout by explicit paths**

Create `/data/ljy/software/gpu_daemon-issue122-core-profile`, copy the committed tree
without `--delete`, and verify remote source hashes/commit metadata. Never run CUDA outside
`gpu run`.

- [ ] **Step 2: Build uninstrumented and instrumented libraries**

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 \
  tapid-pyshim tapid-profile-pyshim core-profile-test
./build/core_profile_test
```

- [ ] **Step 3: Generate or verify exact 4/32/64-token Transformer references**

Use prompts whose token ids are exactly `[23066] * N` (`" hello" * N`) and verify the
manifest token counts before TAPID runs. Generate missing references in one two-GPU
`gpu run`; model load is excluded from forward timing.

- [ ] **Step 4: Run 4-token calibration**

Under one-GPU reservations, run warmed repeated measurements for:

- uninstrumented library;
- profile library with mode Off;
- profile library with mode Aggregate;
- one SampledEvents run.

Check every output against the 4-token Transformer reference. Use medians for the first
three configurations. Confirm capture span, job counts, issuer totals, SBW totals, worker
jobs, queue states, and sampled transition ordering are internally consistent.

- [ ] **Step 5: Enforce the overhead gate**

Compute both uninstrumented-to-Aggregate and Off-to-Aggregate overhead. If Aggregate is
above 5%, remove or coarsen the most expensive measurement and repeat Task 8; do not proceed
to scaling with a disturbed profiler.

- [ ] **Step 6: Commit any instrumentation corrections separately**

Each correction must have a failing focused test or reproducible counter invariant before
the code change, followed by the same remote build and 4-token gate.

### Task 9: Measure Scaling and Write the Report

**Files:**
- Create: `docs/superpowers/specs/2026-08-17-tapid-core-profiler-results.md`

- [ ] **Step 1: Run paired 32-token measurements**

Run the profile binary Off then Aggregate with identical prompt/reference/build and warmed
state. Save every raw JSON and correctness result.

- [ ] **Step 2: Run paired 64-token measurements**

Repeat the exact paired procedure at 64 tokens. Do not run 1024 tokens.

- [ ] **Step 3: Analyze nonlinear growth**

Compare wall time, per-token time, phase totals, issuer jobs/s, enqueue stalls, SBW visit and
promotion lag, WorkerOP body/concurrency, retirement gaps, and both empty-queue states.
Rank only bottlenecks supported by the measurements and state uncertainty where clocks or
aggregation cannot separate causes.

- [ ] **Step 4: Write the reproducible final report**

Include commits, remote path, GPU/build flags, prompt ids, correctness, overhead, raw artifact
paths, 4/32/64 tables, bottleneck ranking, and minimal next experiments. Explicitly separate
measured facts from inference.

- [ ] **Step 5: Run final verification**

Run locally:

```bash
python3 -m pytest -q python/tests/test_core_profile.py \
  python/tests/test_core_profile_source.py \
  tests/tools/qwen36_real_weights/test_qwen36_prefill_core_profile.py
git diff --check
```

Run remotely:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 \
  tapid-pyshim tapid-profile-pyshim core-profile-test
./build/core_profile_test
```

Confirm all measured correctness checks pass and every report table can be regenerated from
the saved JSON.

- [ ] **Step 6: Commit report and final verification state**

```bash
git add docs/superpowers/specs/2026-08-17-tapid-core-profiler-results.md
git commit -m "docs(issue122): report TAPID core profile results"
```
