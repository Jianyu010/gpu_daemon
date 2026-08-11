# Mapped Terminal Claim Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore the legal single-writer acquire-load/release-store protocol for mapped terminal descriptors while retaining CAS claims for multi-writer HBM work blocks.

**Architecture:** Add one device-side substrate primitive that dispatches by `DataBlock::pool_id`. Route every JobIssuer claim that can receive a terminal block through it, then verify the mapped path directly and through the no-program end-to-end daemon.

**Tech Stack:** CUDA C++17, libcu++ system-scope atomics, GNU Make, Compute Sanitizer, shell source-contract gates.

---

### Task 1: Add the failing mapped-terminal regression

**Files:**
- Modify: `tests/datablock_test.cu:204-235`

- [ ] **Step 1: Replace the existing mapped-status flip kernel with a claim regression**

```cpp
__global__ void claim_mapped_terminal_kernel(DataBlock* blk, uint32_t* claimed) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    blk->status.store(B_READY, cuda::memory_order_release);
    claimed[0] = SubstrateTryClaimStatus(blk, B_READY, B_INUSE) ? 1u : 0u;

    blk->status.store(B_CLEANED, cuda::memory_order_release);
    claimed[1] = SubstrateTryClaimStatus(blk, B_CLEANED, B_FILLING) ? 1u : 0u;
}
```

- [ ] **Step 2: Extend `test_host_meta_zerocopy` to exercise both terminal claims**

Set `h_blk->pool_id = POOL_TERMINAL`, allocate a two-element device result array, launch
`claim_mapped_terminal_kernel`, copy the results to the host, and require both results to be
one and the final host-visible state to be `B_FILLING`:

```cpp
h_blk->pool_id = POOL_TERMINAL;
uint32_t* d_claimed = nullptr;
CK(cudaMalloc(&d_claimed, 2 * sizeof(uint32_t)));
CK(cudaMemset(d_claimed, 0, 2 * sizeof(uint32_t)));

claim_mapped_terminal_kernel<<<1, 1>>>(d_blk, d_claimed);
CK(cudaDeviceSynchronize());

uint32_t claimed[2] = {0u, 0u};
CK(cudaMemcpy(claimed, d_claimed, sizeof(claimed), cudaMemcpyDeviceToHost));
bool ok = claimed[0] == 1u && claimed[1] == 1u &&
          h_blk->status.load(cuda::memory_order_acquire) == B_FILLING;
cudaFree(d_claimed);
```

Report the gate as `Host-meta zero-copy: mapped terminal claims use legal single-writer transitions`.

- [ ] **Step 3: Push the test-only commit and update the GPU checkout**

```bash
git add tests/datablock_test.cu
git commit -m "test: cover mapped terminal status claims"
git push -u origin debugging-coordination-wheel
ssh gpu_node 'cd "$HOME/software/gpu_daemon" && git pull --ff-only origin debugging-coordination-wheel'
```

- [ ] **Step 4: Build the test to verify RED**

Run on `gpu_node`:

```bash
PATH=/usr/local/cuda-13.0/bin:$PATH make ARCH=sm_89 datablock-test
```

Expected: compilation fails because `SubstrateTryClaimStatus` is not declared. This proves the
test requires the new production primitive rather than passing against existing behavior.

### Task 2: Implement the memory-aware claim primitive

**Files:**
- Modify: `include/data_substrate.cuh:105-120`
- Modify: `src/scheduler_daemons.cu:205-230`
- Modify: `src/scheduler_daemons.cu:497-538`
- Modify: `src/scheduler_daemons.cu:1281-1292`

- [ ] **Step 1: Add the substrate primitive**

Insert after `SubstrateReleaseToCleaned`:

```cpp
// Terminal metadata is mapped pinned host memory. JobIssuer is its sole device-side
// claimant, so preserve the Phase-1 load/store handoff; system-scope atomic RMW is not
// supported on that memory. Work-pool metadata lives in HBM and retains CAS.
__device__ inline bool SubstrateTryClaimStatus(
    DataBlock* blk, BufferStatus old_status, BufferStatus new_status)
{
    if (blk == nullptr) return false;
    if (blk->pool_id == POOL_TERMINAL) {
        if (blk->status.load(cuda::memory_order_acquire) != old_status) return false;
        blk->status.store(new_status, cuda::memory_order_release);
        return true;
    }
    BufferStatus expected = old_status;
    return blk->status.compare_exchange_strong(
        expected, new_status,
        cuda::memory_order_acq_rel, cuda::memory_order_relaxed);
}
```

- [ ] **Step 2: Route generic and program claims through the primitive**

In `FetchBuffer`, replace the local expected value and direct CAS with:

```cpp
if (SubstrateTryClaimStatus(this_buffer, old_status, new_status)) {
```

Update `TryClaimReadyBlock` to:

```cpp
__device__ bool TryClaimReadyBlock(DataBlock* blk)
{
    return SubstrateTryClaimStatus(blk, B_READY, B_INUSE);
}
```

In `TryClaimBlockOnce`, replace the direct CAS with:

```cpp
if (SubstrateTryClaimStatus(blk, old_status, new_status)) {
```

- [ ] **Step 3: Route the Legacy terminal-input scan through the primitive**

Replace its direct CAS with:

```cpp
if (SubstrateTryClaimStatus(blk, B_READY, B_INUSE)) {
    *legacy_cursor = (idx + 1u) % (uint32_t)d_config.term_in_size;
    src = blk;
}
```

- [ ] **Step 4: Build and run the dedicated gate normally**

Before the GPU run, reserve one device and derive `CUDA_VISIBLE_DEVICES` from the successful
reservation output:

```bash
gpu_reservation=$(gpu reserve -g 1 -d 20m) || exit 1
printf '%s\n' "$gpu_reservation"
gpu_list=$(printf '%s\n' "$gpu_reservation" | sed -n 's/^Reserved .*: \[\(.*\)\] for.*/\1/p')
test -n "$gpu_list" || exit 1
gpu_csv=$(printf '%s\n' "$gpu_list" | tr ' ' ',')
export CUDA_VISIBLE_DEVICES="$gpu_csv"
./build/datablock_test
```

Expected: all DataBlock substrate checks pass, including the mapped-terminal claim gate.

- [ ] **Step 5: Run the dedicated gate under Compute Sanitizer**

```bash
sanitizer_bin=/tmp/gpu-daemon-cuda-sanitizer/root/usr/local/cuda-13.0/bin/compute-sanitizer
"$sanitizer_bin" --tool memcheck --error-exitcode=99 ./build/datablock_test
```

Expected: exit zero and `ERROR SUMMARY: 0 errors`.

- [ ] **Step 6: Commit the implementation**

```bash
git add include/data_substrate.cuh src/scheduler_daemons.cu
git commit -m "fix: use legal claims for mapped terminal blocks"
```

### Task 3: Run regression and GPU gates

**Files:**
- No source changes expected.

- [ ] **Step 1: Run formatting and source contracts locally**

```bash
git diff --check
make test-contracts
make test-phase5a-step2-source-contracts
make test-phase5a-step3-source-contracts
make test-phase5a-step4-source-contracts
make test-phase5a-step4p5-source-contracts
```

Expected: every command exits zero.

- [ ] **Step 2: Build the relevant GPU gates on `gpu_node`**

```bash
PATH=/usr/local/cuda-13.0/bin:$PATH make -j8 ARCH=sm_89 \
  datablock-test pipeline-test sop-test wheel-e2e-test movement-e2e-test all
```

Expected: build exits zero.

- [ ] **Step 3: Reserve three GPUs and inspect only those devices for blockers**

```bash
gpu_reservation=$(gpu reserve -g 3 -d 40m) || exit 1
printf '%s\n' "$gpu_reservation"
gpu_list=$(printf '%s\n' "$gpu_reservation" | sed -n 's/^Reserved .*: \[\(.*\)\] for.*/\1/p')
test "$(printf '%s\n' "$gpu_list" | wc -w)" -eq 3 || exit 1
gpu_csv=$(printf '%s\n' "$gpu_list" | tr ' ' ',')
export CUDA_VISIBLE_DEVICES="$gpu_csv"
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv,noheader
```

If reservation fails, stop and report. If a process prevents testing on a returned device,
terminate only that process; do not touch processes on any unreserved device.

- [ ] **Step 4: Run the dedicated and pipeline gates**

With the successful three-device reservation still exposed through `CUDA_VISIBLE_DEVICES`:

```bash
./build/datablock_test
./build/pipeline_test 0 1 2
./build/sop_test 0 1 2
./build/wheel_e2e_test 0 1 2
./build/movement_e2e_test 0 1 2
```

Expected: all supported cases pass. Any explicitly documented hardware capability block must
be reported separately and must not conceal a failed case.

- [ ] **Step 5: Run the no-program E2E under Compute Sanitizer**

```bash
sanitizer_bin=/tmp/gpu-daemon-cuda-sanitizer/root/usr/local/cuda-13.0/bin/compute-sanitizer
timeout --signal=INT 20s "$sanitizer_bin" --tool memcheck --error-exitcode=99 \
  --log-file /tmp/tapid-issue88-sanitizer.log ./build/tapid_test 0 1 2
```

Inspect `/tmp/tapid-issue88-sanitizer.log`. Expected: no invalid system-scoped atomic, illegal
access, or CUDA 719 report before the intentional timeout.

- [ ] **Step 6: Run the normal E2E health soak**

```bash
timeout --signal=INT 30s ./build/tapid_test 0 1 2
```

Expected throughout the 30-second run: no CUDA error, continuing JobIssuer/SBW heartbeats,
terminal input/output state rotation, bounded token queues, successful coordination
requests/grants, and continued output publication. The timeout's interrupt is expected and
must lead to orderly shutdown rather than a crash.

### Task 4: Review and publish

**Files:**
- Review the complete branch diff against `origin/vllm_qwen3-6-27B_dev`.

- [ ] **Step 1: Push the implementation and update the remote GPU checkout**

```bash
git push -u origin debugging-coordination-wheel
ssh gpu_node 'cd "$HOME/software/gpu_daemon" && git pull --ff-only origin debugging-coordination-wheel'
```

- [ ] **Step 2: Request focused code review**

Review the diff for protocol correctness, terminal reachability coverage, preservation of HBM
CAS behavior, and adequacy of the sanitizer/E2E evidence. Fix all Critical and Important
findings and rerun affected verification.

- [ ] **Step 3: Verify the final branch state**

```bash
git status -sb
git diff --check origin/vllm_qwen3-6-27B_dev...HEAD
git log --oneline origin/vllm_qwen3-6-27B_dev..HEAD
```

Expected: clean working tree and only the design, plan, regression test, and implementation
commits in scope.

- [ ] **Step 4: Open a draft pull request**

Target `vllm_qwen3-6-27B_dev` from `debugging-coordination-wheel`. The PR body must explain
the mapped-memory root cause, the single-writer terminal invariant, unchanged HBM CAS paths,
the dedicated sanitizer result, and the 30-second E2E health soak.
