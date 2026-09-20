# models/workerop/

WorkerOPs: the compute contract of the runtime. A WorkerOP is a pure tile body plus a
descriptor, executed by the persistent worker core — it resolves nothing, picks no
transport, and flips no block status. Everything it needs arrives pre-stamped on
`tapid::TileCtx`.

Every WorkerOP translation unit may include only public `tapid/*.cuh` headers, files in
`tools/`, and the model contract header. Private core headers are rejected by
`tests/ut/source_contracts/sdk_boundary_lint.sh`.

## Layout

```text
common/                            tier-1 built-ins shared by every model
  activations.cuh activations.cu   gemm.cuh gemm.cu   matrix_sum.cuh matrix_sum.cu
  elem_mul.cuh elem_mul.cu         softmax.cuh softmax.cu   expert_ffn.cuh expert_ffn.cu
  thin_gemm.cuh op_ids.cuh
qwen3_6_27b_dense/                 Qwen3.6-27B WorkerOP bodies, one .cu per op
  example_workerop.cu              TEMPLATE — copy it to start a real kernel
  rmsnorm_workerop.cu dense_gemm_workerop.cu down_accum_workerop.cu
  qkv_proj.cu qk_norm_rope.cu full_attn_prefill.cu attn_out_gate.cu
  gdn_*.cu fa_*.cu                 Gated DeltaNet / full-attention bodies
  fa_prefill_e2e.cuh gdn_prefill_e2e.cuh
```

The `common/` files are always linked regardless of `MODEL` (see `COMMON_WORKEROP_SRCS`
in the `Makefile`); the `$(MODEL)` directory is linked via `MODEL_WORKEROP_SRCS`.

## A WorkerOP is three things

1. a body — `__device__ bool XBody(tapid::TileCtx& ctx)` returning false only on a real
   precondition failure;
2. a `KernelDescriptor` — arity, dependency, and dim rule;
3. one registration — `REGISTER_WORKER_OP(tag, op_id, XBody, desc)`.

`tapid::InitRegistries()` uploads the body to the device tables at startup; no core
file changes and no switch statement to edit.

## Adding one

Copy `qwen3_6_27b_dense/example_workerop.cu`, rename the body/descriptor/tag, allocate a
`op_id` in `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`, and drop the `.cu`
into `models/workerop/$(MODEL)/`. The Makefile wildcard links it — nothing else in the
build changes. For a shared reusable body, put it in `common/` instead and keep the id in
`models/workerop/common/op_ids.cuh`.