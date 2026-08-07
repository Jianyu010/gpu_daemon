# Qwen3.6-27B client: first real kernel slice

This directory is the model-owned side of the TAPID SDK boundary. Its CUDA
translation units include only public `tapid/*.cuh` authoring headers; the
scheduler contains no Qwen-specific branch.

## Pinned target

- Model: `Qwen/Qwen3.6-27B`
- Text implementation fingerprint: `qwen3_5_text`
- Hidden width: 5120
- Intermediate width: 17408
- Layers: 64
- Attention head dimension: 256
- RMSNorm epsilon: `1e-6`
- Checkpoint dtype: BF16

`python/tapid/qwen36.py` validates the complete fingerprint and maps the
official checkpoint keys. Do not select this adapter from the marketing name
alone.

## Implemented in this slice

1. Frozen client-owned registry ranges in `qwen36_ids.cuh`.
2. One F32 RMSNorm WorkerOP at op id 64 with descriptor
   `{1 input, 1 weight, RowStripe, NormLike}`.
3. Input, post-attention, and final RMSNorm SOPs using `DenseWeight` and
   `RowStripe1D`.
4. A core-generic full-row tiling rule, so a reduction never sees a partial
   128-column tile.
5. A logical dense-weight loader boundary. The adapter resolves checkpoint
   names to `WeightRef`; TAPID validates, aligns, uploads, and stamps the weight
   pointer without exposing tensor names to device code.
6. CPU profile/oracle tests, a GPU WorkerBody micro test, and a separate
   full-path GPU watchdog that loads two norm weights through `TapidRuntime`,
   feeds one 5120-wide row, gathers it, and checks a two-RMSNorm CPU oracle.
7. Persistent-kernel-safe cold loading: a dedicated non-blocking stream uses
   `cudaMallocAsync`, ordered H2D/table/pool copies, and a checked completion
   event before program publication. The scheduler owns both the persistent
   DenseWeight state and the all-manifest concurrent model-load gate.

Query/key norm ids and weight roles are reserved, but their SOPs are not
registered yet. In the official model they normalize per-head vectors of width
256 and require the attention reshape/layout path; registering them as width
5120 would be incorrect.

## Local gates (no GPU required)

```bash
python python/tests/test_protocol_abi.py
python python/tests/test_qwen36_profile.py
python python/tests/test_qwen36_source_contracts.py
bash tests/sdk_boundary_lint.sh --extra-dropin-dir clients/qwen36
```

The CUDA client-registration binary is also CPU-only at runtime, but building
it still requires `nvcc`:

```bash
make qwen36-client-test
./build/qwen36_client_test
```

## GPU gate to run later

```bash
make ARCH=sm_80 qwen36-rmsnorm-gpu-test qwen36-fullpath-watchdog-gpu-test
./build/qwen36_rmsnorm_gpu_test
./build/qwen36_fullpath_watchdog_gpu_test 0 1 2
```

The first harness executes the registered WorkerBody on `37 x 5120` F32 input.
The full-path watchdog is intentionally stricter: it requires `N_DEVICES`
distinct visible GPUs, replicates InputNorm/FinalNorm weights to every logical
device, drives `load_model -> feed -> gather`, checks payload plus TokenId, and
proves that neither the same facade nor a fresh facade can bypass cold-load.
Both numerical checks use explicit absolute and relative tolerances.

## Deliberate limits

- This is an F32 kernel/loader slice. The real checkpoint is BF16; native BF16
  activation and weight handling is still required before production use.
- DenseWeight loading is cold-load-only per `HostScheduler`. Host-only
  validation failure remains retryable; once device mutation begins, any CUDA
  or program-publication failure marks the scheduler Poisoned and requires
  restart. Empty/non-empty concurrent manifests and fresh facade objects share
  one scheduler-owned gate. Live model replacement still needs a later
  cross-device transaction that commits weights and program together.
- Safetensors bytes are not parsed by the core. A model/vLLM adapter must keep
  ownership of tensor names and file format, then submit validated host tensors.
- No complete 64-layer Qwen graph, attention/linear-attention implementation,
  KV cache, dense GEMM, sampler, or vLLM bridge is claimed here.
- Ray belongs above this layer as vLLM's process/placement control plane when
  multi-node execution needs it; it is not a dependency of the RMSNorm TU.

The handoff ledger is kept in the repository-root `worklog.txt`.
