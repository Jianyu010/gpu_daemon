# Qwen3.6-27B real-weight MLP gate

This test-only adapter verifies that TAPID consumes real checkpoint storage
correctly. It does not implement or import vLLM, and it is not the production
checkpoint-to-runtime integration layer.

Real-weight benchmarking and profiling tools (latency, PP throughput, backoff
sweeps, per-op and per-SOP profiling) used to live alongside these gates; they
now live under `scripts/benchmark/` — see `scripts/benchmark/README.md` — with
their `qwen36_` prefix dropped (e.g. `qwen36_prefill_latency.py` is now
`scripts/benchmark/prefill_latency.py`). This directory keeps only the
correctness gates (this README) and their shared prefill helper now lives at
`models/model_assembly/qwen3_6_27b_dense/prefill.py`.

The gate downloads (or reads from a local Hugging Face snapshot) only the shards
holding one layer's four dense-MLP tensors, validates their exact names, shapes,
and actual storage dtypes, and runs:

```text
RmsNorm -> GateUpSwiGLU(Wg, Wu) -> DownAccum(Wd, residual)
```

The checkpoint controls the default activation dtype (`--activation-dtype auto`).
F32 and BF16 are both accepted; unsupported or mixed checkpoint storage fails
closed. The adapter explicitly materializes Hugging Face Linear `[out, in]`
weights as the current TAPID WorkerOp `[K, N]` view. This conversion is test
preparation, not a production loader contract.

## Reproducible run

Build and run in the same CUDA container/runtime. A shared library built in a
container must not be loaded by a host Python that resolves a different CUDA
runtime.

```bash
python3 -m pip install -r tests/st/real_weights/requirements.txt
make ARCH=sm_80 tapid-pyshim

CUDA_VISIBLE_DEVICES=5 \
TAPID_PY_LIB="$PWD/build/libtapid_py.so" \
PYTHONPATH="$PWD/python:$PWD" \
python3 tests/st/real_weights/qwen36_mlp_gate.py \
  --gpu 0 \
  --layer 0 \
  --activation-dtype auto \
  --cache-dir /datapool/BESTTOOLBOX/hf-cache \
  --report tests/golden/real/qwen36_layer0_mlp_bf16.json
```

The default revision is an immutable official Qwen checkpoint commit. Override
it explicitly when validating a newer checkpoint. For an already downloaded
snapshot, pass `--checkpoint /path/to/snapshot`; no network call is then made.

The JSON report records the revision, index SHA256, resolved shards, every tensor
name/shape/dtype, GPU/CUDA version, tolerances, and maximum absolute/relative
error. Large model files and reports stay outside git (`tests/golden/real/` is ignored).

## Fast unit gate

```bash
PYTHONPATH="$PWD/python:$PWD" \
python3 -m pytest -q tests/ut/python/real_weights/test_qwen36_mlp_gate.py
```

## Issue #121: full real-prefill matrix comparison

The full comparison uses the official BF16 checkpoint values on both sides:

- Transformers widens those values exactly to FP32 weights and runs FP32
  activations.
- TAPID stores the checkpoint weights as BF16, widens each load in the existing
  WorkerOPs, and keeps activation storage F32.
- Qwen3.6 ordinary RMSNorm tensors are zero-centered checkpoint parameters.
  The adapter materializes `1 + weight` as a BF16 scale for the unchanged
  multiplicative RMSNorm WorkerOP; the GDN gated norm already stores its direct
  scale and is not transformed.
- Full-attention `q_proj` is deinterleaved from per-head `[q, gate]` checkpoint
  rows into TAPID's `[all_q, all_gate]` layout. The real model multiplies the
  attention output by `sigmoid(gate)`, so the FA WorkerOP and goldens use that
  semantics rather than the earlier synthetic SiLU assumption.
- Inputs are tokenizer embedding matrices. Outputs are after the model-wide
  final RMSNorm and immediately before the untied LM head.

The TAPID final norm is a test-only one-stage SOP over the existing RMSNorm
WorkerOP. Its scale uses layer 63's otherwise-unused `GdnNormScale` slot; this is
an experiment alias, not a production loader contract.

Download the immutable snapshot on `gpu_node` without holding a GPU:

```bash
python3 - <<'PY'
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="Qwen/Qwen3.6-27B",
    revision="6a9e13bd6fc8f0983b9b99948120bc37f49c13e9",
    cache_dir="/data/models",
)
print(path)
PY
```

If the official endpoint has the node's known DNS failure, rerun only the
download with `HF_ENDPOINT=https://hf-mirror.com` and keep the same immutable
revision.

Build in the isolated issue checkout without a GPU reservation:

```bash
cd "$HOME/software/gpu_daemon_issue121_prefill"
PATH=/usr/local/cuda/bin:$PATH make -j8 tapid-pyshim ARCH=sm_89
```

Capture all ten Transformers references. This is a CUDA process and must use
`gpu run`:

```bash
gpu run --gpus 2 --wait 60m --timeout 90m \
  --note "issue121 Qwen27B Transformers FP32 prefill" -- bash -lc '
issue121_checkpoint=/data/models/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
cd "$HOME/software/gpu_daemon_issue121_prefill"
PYTHONPATH=python:. python3 \
  tests/st/real_weights/qwen36_prefill_reference.py \
  --checkpoint "$issue121_checkpoint" \
  --output-dir tests/golden/real/issue121-prefill/reference
'
```

Replay the ten embeddings through TAPID. The 753 BF16 bindings are installed
once and reused across all requests:

```bash
gpu run --gpus 1 --wait 60m --timeout 120m \
  --note "issue121 Qwen27B TAPID mixed-dtype prefill" -- bash -lc '
issue121_checkpoint=/data/models/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
cd "$HOME/software/gpu_daemon_issue121_prefill"
TAPID_PY_LIB="$PWD/build/libtapid_py.so" PYTHONPATH=python:. python3 \
  tests/st/real_weights/qwen36_prefill_tapid.py \
  --checkpoint "$issue121_checkpoint" \
  --reference-dir tests/golden/real/issue121-prefill/reference \
  --output-dir tests/golden/real/issue121-prefill/tapid
'
```

Comparison is CPU-only:

```bash
PYTHONPATH=python:. python3 \
  tests/st/real_weights/qwen36_prefill_compare.py \
  --reference-dir tests/golden/real/issue121-prefill/reference \
  --tapid-dir tests/golden/real/issue121-prefill/tapid \
  --report tests/golden/real/issue121-prefill/comparison.json
```

If the report names a diagnostic prompt, rerun just that index with
`qwen36_prefill_tapid.py --boundary decoder --prompt-indices INDEX` into a
separate output directory and compare it with the saved `decoder_output`.

Never launch these Python programs directly on `gpu_node`; `gpu run` owns the
reservation, `CUDA_VISIBLE_DEVICES`, timeout, and release.

## Issue #122: TAPID core profiler

Build the isolated instrumented library without reserving a GPU, then run the
real-model profiler only through `gpu run`:

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 \
  tapid-pyshim tapid-profile-pyshim core-profile-test

gpu run --gpus 1 --wait 60m --timeout 120m \
  --note "issue122 TAPID 4-token aggregate profile" -- bash -lc '
cd /data/ljy/software/gpu_daemon-issue122-core-profile
TAPID_PY_LIB="$PWD/build/libtapid_profile_py.so" \
PYTHONPATH=python:tests/st/real_weights:. python3 \
  scripts/benchmark/prefill_core_profile.py \
  --checkpoint /path/to/Qwen3.6-27B/snapshot \
  --prompts tests/golden/real/issue122-core-profile/prompts.json \
  --reference-dir tests/golden/real/issue122-core-profile/reference \
  --output-dir tests/golden/real/issue122-core-profile/aggregate-4 \
  --prompt-indices 0 --profile-mode aggregate --warmups 1 --repeats 3
'
```

`off` works with either library and is used for the uninstrumented/profile-Off
controls. `aggregate` collects bounded counters and durations. `sampled` also
writes transition events and is deliberately rejected above four tokens. Each
measured repeat checks the full output matrix against its Transformer reference
and writes one self-describing JSON report.
