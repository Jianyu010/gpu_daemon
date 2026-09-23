# KernelDescriptor ABI break (review H1) — issue #172

Date: 2026-09-23
Branch: `work/yc`
Base: `9c04f1a` (stack `stack/issue172-final`)

## 0. Base and provenance

```
$ git log --oneline -1
9c04f1a revert(gemm): keep the 2026-09-18 GEMM cost table, measured worse at 120 workers
$ git merge-base --is-ancestor 1ede72f HEAD && echo "dev 1ede72f: IN"
dev 1ede72f: IN
$ git merge-base --is-ancestor a349311 HEAD && echo "PR178 a349311: IN"
PR178 a349311: IN
```

Remote byte-identity check (the code that ran on gpu_node is the worktree code):

```
TREE_MATCH
9c04f1a49ba9232f2ed2133bb2d033a5ebac8fab
4            <- grep -c cp.async models/workerop/qwen3_6_27b_dense/qkv_proj.cu
```

PR #180 = commit `6581bdb` "perf(qwen): batch non-gemm stage tiles", which added
`uint32_t reduction_width` to `KernelDescriptor`. "Before PR180" is its parent
`6581bdb^` = `ba14f6a`.

## 1. sizeof / offsetof, before vs after

Measured with `nvcc 13.0` (`-arch=sm_89 -rdc=true`), a minimal probe that includes
only `tapid/worker_op.cuh`. "Before" uses the header at `6581bdb^` (via
`git show 6581bdb^:include/tapid/worker_op.cuh`), "after" uses the header at HEAD
before this fix.

| field | type | before PR180 | after PR180 (uint32) | after fix (uint16) |
|---|---|---|---|---|
| `n_inputs`           | uint8_t          | 0  | 0  | 0  |
| `n_weights`          | uint8_t          | 1  | 1  | 1  |
| `produces_dep`       | StageDependency  | 2  | 2  | 2  |
| `dim_rule`           | KernelDimRule    | 3  | 3  | 3  |
| `weight_layout`      | WeightLayoutRule | 4  | 4  | 4  |
| `weight_extent`      | WeightExtentRule | 5  | 5  | 5  |
| `shape`              | StageShape       | 6  | 6  | 6  |
| `smem_bytes`         | uint32_t         | 8  | 8  | 8  |
| `max_job_rows`       | uint32_t         | 12 | 12 | 12 |
| `max_job_cols`       | uint32_t         | 16 | 16 | 16 |
| `max_job_elems`      | uint32_t         | 20 | 20 | 20 |
| `expert_matrix_base` | uint8_t          | 24 | 24 | 24 |
| `reduction_width`    | —                | (absent) | 28 (uint32) | 26 (uint16) |
| **`sizeof`**         |                  | **28** | **32 (+4)** | **28** |

The tail of the struct is `uint8_t expert_matrix_base` at offset 24 followed by
3 pad bytes (25, 26, 27) to keep `sizeof` at a multiple of 4. PR180's
`uint32_t reduction_width` did not fit those 3 bytes and was laid out at offset
28, growing the struct 28 -> 32 (+4 bytes, exactly matching the prior round's
finding — the +8 in the issue text is wrong). A `uint16_t` fits into two of the
three pad bytes (offset 26), leaving the struct at 28 bytes.

## 2. Rejection behaviour is real

`src/core/shared/registries.cu:369` rejects a `Plane::WorkerOp` registration
when `r.payload_bytes != sizeof(KernelDescriptor)`:

```c
} else if (r.plane == Plane::WorkerOp) {
    ...
    if (r.payload_bytes != sizeof(KernelDescriptor)) {
        printf("[tapid] REGISTER_WORKER_OP %s: payload size mismatch\n", r.name);
        return false;
    }
```

The drop-in macro `REGISTER_WORKER_OP` (worker_op.cuh:484) stores
`sizeof(::tapid::KernelDescriptor)` as `payload_bytes`. A drop-in WorkerOP
compiled against the pre-PR180 header therefore reports 28; a runtime built
against the PR180 header compares against 32 and rejects. Reproduced directly:

```
this-runtime sizeof(KernelDescriptor) = 32
old-header drop-in reports payload_bytes = 28
[tapid] REGISTER_WORKER_OP old_header_dropin: payload size mismatch
InitRegistries returned false (REJECTED)
```

This is a genuine ABI break (not a dormant check): the rejected registration
never reaches the descriptor-mirror copy in the `Registrar` ctor
(registries.cu:148 guards on `payload_bytes == sizeof(KernelDescriptor)` too),
and `InitRegistries` returns `false` at load.

## 3. Keep `sizeof` unchanged — done, `uint16_t`

`reduction_width` is a column width: legal values are `0`, the model's `128`/`256`
(QkNormRope 256, GdnGateNorm 128), the Qwen tiling unit `2048`, bounded above by
`TOKEN_COL_CAP == 17408`. `17408 < 65536`, and the codebase already pins
`TOKEN_COL_CAP <= UINT16_MAX` (buffer_types.cuh:1014), so `uint16_t` is safe.

Change (include/tapid/worker_op.cuh):

```c
    uint8_t expert_matrix_base;
    ...
    uint16_t reduction_width;
};

static_assert(sizeof(KernelDescriptor) == 28u,
              "KernelDescriptor ABI: do not grow this struct without a migration plan");
```

Post-fix measurement:

```
sizeof(KernelDescriptor) = 28
offsetof(expert_matrix_base)= 24
offsetof(reduction_width)   = 26
```

So the struct returns to 28 bytes, and the `static_assert` pins it. A drop-in
compiled against the pre-PR180 header reads back `reduction_width == 0` from what
was previously tail padding, which is exactly the legacy full-width RowReduce
contract — so old-header drop-ins both register again and keep their old semantics.

### Verification (gpu_node, sm_89, nvcc 13.0, `make -j24 ARCH=sm_89`)

- full build (`build/tapid_test`) exit 0
- test target build exit 0
- correct-size registration accepted on-device:

```
this-runtime sizeof(KernelDescriptor) = 28
InitRegistries returned true (ACCEPTED)
```

- `runtime_shape_test`: 0 failure(s)
- `graph_builder_test`: PASS
- `graph_runtime_test`: 8 passed, 0 failed
- `group_runtime_test`: 3 passed, 0 failed
- `sop_test` (4 GPUs): 43 passed, 0 failed
- `make sdk-boundary-lint`: OK
- `make test-core-model-boundary`: OK

## 4. The comment fix

The old comment said `expert_matrix_base` "Must stay the LAST field". That is no
longer true (reduction_width follows it) and never described the actual
invariant. Replaced with the real invariant: fields must be *appended after the
current last field*, never inserted in the middle, because positional aggregate
initializers rely on the omitted trailing members being zero-initialized.

## 5. PR description text (ABI)

> **ABI**: `KernelDescriptor` stays **28 bytes**. `reduction_width` was added by
> PR #180 as `uint32_t` after `expert_matrix_base`, which grew the struct
> 28 -> 32 bytes and would have rejected any drop-in WorkerOP compiled against a
> pre-#180 header (`registries.cu` refuses `payload_bytes != sizeof(KernelDescriptor)`).
> This PR widens only the field type to `uint16_t` (a column width
> <= `TOKEN_COL_CAP` = 17408 < 65536) so it packs into the existing tail padding;
> `sizeof` is unchanged and pinned by a `static_assert`.
>
> **Drop-in impact**: none. A drop-in WorkerOP compiled against a pre-#180 header
> still reports `payload_bytes == 28 == sizeof(KernelDescriptor)` and registers;
> its `reduction_width` reads back 0 from former padding, i.e. the legacy
> full-width RowReduce contract. No action required from WorkerOP authors.
> (Had the field stayed `uint32_t`, every existing drop-in binary would have been
> rejected at `InitRegistries` until rebuilt against the new header.)
