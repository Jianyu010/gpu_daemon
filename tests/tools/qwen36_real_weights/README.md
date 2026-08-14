# Qwen3.6-27B real-weight MLP gate

This test-only adapter verifies that TAPID consumes real checkpoint storage
correctly. It does not implement or import vLLM, and it is not the production
checkpoint-to-runtime integration layer.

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
python3 -m pip install -r tests/tools/qwen36_real_weights/requirements.txt
make ARCH=sm_80 tapid-pyshim

CUDA_VISIBLE_DEVICES=5 \
TAPID_PY_LIB="$PWD/build/libtapid_py.so" \
PYTHONPATH="$PWD/python:$PWD" \
python3 tests/tools/qwen36_real_weights/qwen36_mlp_gate.py \
  --gpu 0 \
  --layer 0 \
  --activation-dtype auto \
  --cache-dir /datapool/BESTTOOLBOX/hf-cache \
  --report golden/real/qwen36_layer0_mlp_bf16.json
```

The default revision is an immutable official Qwen checkpoint commit. Override
it explicitly when validating a newer checkpoint. For an already downloaded
snapshot, pass `--checkpoint /path/to/snapshot`; no network call is then made.

The JSON report records the revision, index SHA256, resolved shards, every tensor
name/shape/dtype, GPU/CUDA version, tolerances, and maximum absolute/relative
error. Large model files and reports stay outside git (`golden/real/` is ignored).

## Fast unit gate

```bash
PYTHONPATH="$PWD/python:$PWD" \
python3 -m pytest -q tests/tools/qwen36_real_weights/test_qwen36_mlp_gate.py
```
