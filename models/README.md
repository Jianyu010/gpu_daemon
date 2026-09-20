# models/

Model-specific code that turns a `Pipeline` into execution on the TAPID spine.
Everything here is client code: it links against the public SDK (`include/tapid/`),
the leaf helpers in `tools/`, and other files under `models/` — never `include/core/`
or `src/core/`. The model-neutral runtime is core; adding a model never edits it.

## Layout

```text
workerop/                             WorkerOP compute bodies, one .cu per op
  common/                             tier-1 built-ins shared by every model
  qwen3_6_27b_dense/                  Qwen3.6-27B WorkerOPs and example_workerop.cu
sop/                                  SOP issue plans (stage + dependency descriptors)
  common/                             in-tree Legacy/TestA/TestB registrations
  qwen3_6_27b_dense/                  Qwen3.6-27B SOPs and example_sop.cuh/cu
model_assembly/                       model ABI and the code that ties ops/SOPs together
  qwen3_6_27b_dense/                  model_spec.cuh, hf_format.cuh/cu, prefill.py, qwen27b.py
```

See `models/workerop/README.md`, `models/sop/README.md`, and
`models/model_assembly/README.md` for the detail of each layer.

## Dependency rule

`models/` may include only public SDK headers (`tapid/*.cuh`), files in `tools/`,
and other `models/` files. It never reaches into `include/core/` / `src/core/`, and
never names a specific op, SOP, or weight role into core. The rule is enforced by
`tests/ut/source_contracts/sdk_boundary_lint.sh` and
`tests/ut/source_contracts/core_model_boundary.sh`.

## Build wiring

The `Makefile` discovers model sources with these variables:

```make
MODEL                ?= qwen3_6_27b_dense     # selects the per-model directory
MODELS_DIR           := models
MODEL_WORKEROP_SRCS  := $(wildcard $(MODELS_DIR)/workerop/$(MODEL)/*.cu)
MODEL_SOP_SRCS       := $(wildcard $(MODELS_DIR)/sop/$(MODEL)/*.cu)
COMMON_WORKEROP_SRCS := $(wildcard $(MODELS_DIR)/workerop/common/*.cu)
SOP_COMMON_SRCS      := $(wildcard $(MODELS_DIR)/sop/common/*.cu)
```

The two `common/` wildcards are always linked; the two `$(MODEL)` wildcards pick up
whatever `MODEL` names. Point `MODEL` at a new directory and its per-model sources
are linked with no Makefile edit.

## Adding a WorkerOP

Write one `.cu` under `models/workerop/$(MODEL)/`: a body
`__device__ bool XBody(tapid::TileCtx& ctx)`, a `KernelDescriptor`, and a single
`REGISTER_WORKER_OP(tag, op_id, XBody, desc)` line. Allocate the `op_id` in
`models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`. The `MODEL_WORKEROP_SRCS`
wildcard links it. Start from
`models/workerop/qwen3_6_27b_dense/example_workerop.cu`.

## Adding a SOP

Write a `.cu` under `models/sop/$(MODEL)/`: the stage bodies (each its own WorkerOP),
a `SOP` descriptor, and `REGISTER_SOP(tag, node_kind, sop)` at the bottom. The
`MODEL_SOP_SRCS` wildcard links it. Start from
`models/sop/qwen3_6_27b_dense/example_sop.cu`.

## Adding a model

Create `models/workerop/<model>/`, `models/sop/<model>/`, and
`models/model_assembly/<model>/`, then point `MODEL` at it. Add the model's
`model_spec.cuh` first: it is the shared ABI/vocabulary (dims, op-ids, and
`KernelDescriptor`s) every op/SOP translation unit of that model includes.