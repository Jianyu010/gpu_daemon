# models/sop/

SOPs: the per-node issuing procedure. A WorkerOP is one tile of math; a SOP is the
stage plan that gets tiles of math executed in the right order against the right
buffers — how many stages, what each stage runs, what the next stage must wait for, and
how much scratch the whole thing needs. The `JobIssuer` reads it; you never edit it.

Every SOP translation unit may include only public `tapid/*.cuh` headers and a companion
header of its own. Private core headers are rejected by
`tests/ut/source_contracts/sdk_boundary_lint.sh`.

## Layout

```text
common/builtin_sops.cu             in-tree Legacy/TestA/TestB SOP registrations
qwen3_6_27b_dense/                 Qwen3.6-27B SOP descriptors and tiling
  example_sop.cuh example_sop.cu   TEMPLATE — copy these to start a real SOP
  fa_sop.cuh fa_sop.cu             full-attention SOP
  gdn_sop.cuh gdn_sop.cu           Gated DeltaNet SOP
  mlp_sop.cuh mlp_sop.cu           dense MLP SOP
  route_sop.cuh route_sop.cu       routing SOP
  final_norm_sop.cu                final-norm SOP
  qwen_tiling.cuh                  model tiling helpers
```

`common/builtin_sops.cu` is linked via `SOP_COMMON_SRCS`; the model directory is linked
via `MODEL_SOP_SRCS` in the `Makefile`.

## A SOP is two things

1. one `__device__ bool Body(tapid::TileCtx&)` per stage, each registered with
   `REGISTER_WORKER_OP`;
2. one `SOP` descriptor naming those stages, registered with `REGISTER_SOP(tag,
   node_kind, sop)`.

The `SOP` fields that decide behavior are `n_stages`, `n_pingpong`, `stage[i].dep`,
`fetch`, `fanout`, and `weight_src`. Pick the weakest legal `stage[i].dep` — too strong
serializes, too weak races.

## Adding one

Copy `qwen3_6_27b_dense/example_sop.cu` (and `example_sop.cuh` if you need companion
declarations), allocate the op ids and node kind in
`models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`, and drop the `.cu` into
`models/sop/$(MODEL)/`. The Makefile wildcard links it — nothing else in the build
changes. A SOP's stages routinely name WorkerOP bodies, so keep the model's WorkerOPs in
mind when authoring its stages.