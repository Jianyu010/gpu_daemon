# models/model_assembly/

Model assembly: the code that ties a model's WorkerOPs and SOPs into a loadable program
and describes its weights. This is where the frozen contract and the host-side loader
live, one directory per model.

## Layout

```text
qwen3_6_27b_dense/
  __init__.py                       Python package marker
  model_spec.cuh                    frozen contract: dims, op ids, node kinds, KernelDescriptors
  hf_format.cuh hf_format.cu        Hugging Face config + safetensors index/header parsing
  prefill.py                        whole-model pipeline construction and real-weight loading
  qwen27b.py                        HF config defaults, weight naming, and fixture configs
```

## What each file owns

`model_spec.cuh` is the shared ABI/vocabulary for one model. It includes only public
SDK headers and is included by every WorkerOP and SOP translation unit of that model —
it carries the model dimensions, the `FuncType` op ids, the `BlockClass` node kinds, and
the `KernelDescriptor`s. Treat edits as a contract renegotiation: changing an id or
descriptor silently invalidates the other implementation tracks.

`hf_format.cuh` / `hf_format.cu` parse the Hugging Face `config.json` and safetensors
index/header bytes into `QwenTextConfig`, `SafetensorsIndex`, and tensor classification.

`prefill.py` builds the whole-model pipeline (pure data `Node` / `Repeat` graphs) and
loads real weights; `qwen27b.py` supplies the HF config defaults, weight naming, and
truncated fixture configs so host tests run without the full checkpoint.

## Adding a model

Create `models/model_assembly/<model>/` with its own `model_spec.cuh`, a weight-format
loader, and the Python assembly that builds the pipeline and names the weights. Point the
`Makefile` `MODEL` variable at `<model>` so the matching `models/workerop/<model>/` and
`models/sop/<model>/` directories are linked alongside it.