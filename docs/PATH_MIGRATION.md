# Path migration — `47b828e` (dev) → `refactor/project-layout`

This branch relayouts the tree without changing behavior: model-neutral runtime code
consolidated under `include/core/` + `src/core/`, model-specific code (Qwen3.6-27B
WorkerOPs, SOPs, and model assembly) moved out of `tests/` and `include/models/` /
`src/kernels/` into a top-level `models/` tree (`models/workerop/`, `models/sop/`,
`models/model_assembly/`), tests reorganized into `tests/ut/` (single-component,
no daemon) and `tests/st/` (full-runtime E2E), profiling/benchmark tooling
consolidated into `scripts/benchmark/`, and `golden/` moved under `tests/golden/`.
No file's *content* changed as part of the move itself (renames only; a handful of
files were additionally split — see the `core`/`models` groups below). The table is
generated from `git diff --name-status -M 47b828e..HEAD` (250 renames detected by
git's similarity heuristic, 12 more paired by hand where a file's content changed
too much for `-M` to detect the rename, 21 genuinely new files, 9 deletions with no
successor) — see the regeneration script at the bottom.

**Dependency rule (lint-enforced):** `tools/` depends only on std/CUDA and other
`tools/` files. `core` (`include/core/`, `src/core/`, plus the public SDK surface in
`include/tapid/`) depends only on `tools/`; it never includes `models/` or `tests/`
and never names a specific op, SOP, or weight role. `models/` depends only on the
public SDK (`tapid/*.cuh`), `tools/`, and other `models/` files; every WorkerOP and
SOP it adds goes through a `REGISTER_*` macro rather than a core-side edit.
`python/tapid/` (the Python SDK) never imports `models` or `tests`. `tests/` is
unrestricted — it is what exercises everything else. These rules are enforced by
`tests/ut/source_contracts/core_model_boundary.sh` and
`tests/ut/source_contracts/sdk_boundary_lint.sh`.

## Rebasing an in-flight branch

A branch based on dev commit `47b828e` (before this relayout) that needs its own new
files placed correctly after rebasing onto this layout: rebase normally, then run the
relayout tool once per phase TSV, **in order**, against the conflicting/new paths:

```bash
python3 scripts/migrate/relayout.py scripts/migrate/p2_core.tsv    --apply
python3 scripts/migrate/relayout.py scripts/migrate/p3_models.tsv  --apply
python3 scripts/migrate/relayout.py scripts/migrate/p4_tests.tsv   --apply
python3 scripts/migrate/relayout.py scripts/migrate/p5_scripts.tsv --apply
python3 scripts/migrate/relayout.py scripts/migrate/p6_python.tsv  --apply
```

Each invocation is dry-run by default (prints the moves + include rewrites it would
make); pass `--apply` to actually `git mv` the files and rewrite `#include` lines,
Makefile/`.sh`/`.py`/README path literals accordingly. Run `--help` for
`--include-roots` / `--repo`. The tool and its five TSVs
(`scripts/migrate/p2_core.tsv` … `p6_python.tsv`) exist only to unstick branches still
mid-flight against the old layout; once those branches land, `scripts/migrate/` is
deleted.

## Golden data note

`.gitignore` tracked `golden/real/*` before this branch and now tracks
`tests/golden/real/*` instead (see the `golden` group below for the full file list).
A machine that captured real-weight golden data under the **old** `golden/real/`
path before pulling this branch must move it by hand, once:

```bash
mv golden/real/* tests/golden/real/
```

After that move, the **old** `golden/real/*` path is no longer covered by any
`.gitignore` rule — a stray, un-migrated `golden/real/` directory left behind on such
a machine will show up as untracked in `git status`, and **`git clean -fd` would
delete it**. Move the data first; do not run a clean before doing so.

## Old → new path table

The table below groups every path in `git diff --name-status -M 47b828e..HEAD` that
is not a pure content edit (`M`). "new" rows have no old path (the file did not
exist on dev). "paired by hand" rows are `D`+`A` pairs git's `-M` detector did not
connect (the content diverged too far — usually because the move also changed the
file, e.g. `.cuh`/`.cu` splitting or renaming symbols) — matched here by basename and
by the phase TSV that names both sides.

<!-- BEGIN GENERATED TABLE -->

### core (37)

| Old path | New path | Note |
|---|---|---|
| `include/coordinate_daemons.cuh` | `include/core/device_side/daemon/coordinate_daemons.cuh` |  |
| `include/graph_orchestration.cuh` | `include/core/device_side/daemon/graph_orchestration.cuh` |  |
| `include/scheduler_daemons.cuh` | `include/core/device_side/daemon/scheduler_daemons.cuh` |  |
| `include/workers.cuh` | `include/core/device_side/worker/workers.cuh` |  |
| `include/device_agent.cuh` | `include/core/host_side/device_agent.cuh` |  |
| `include/graph_builder.cuh` | `include/core/host_side/graph_builder.cuh` |  |
| `include/host_scheduler.cuh` | `include/core/host_side/host_scheduler.cuh` |  |
| `include/ipc_server.cuh` | `include/core/host_side/ipc_server.cuh` |  |
| `include/result_store.cuh` | `include/core/host_side/result_store.cuh` |  |
| `include/synthetic_expert_pool.cuh` | `include/core/host_side/synthetic_expert_pool.cuh` |  |
| `include/buffer_types.cuh` | `include/core/shared/buffer_types.cuh` |  |
| `include/models/qwen36_27b_config.cuh` | `include/core/shared/capacity.cuh` | config constants merged into `capacity.cuh` |
| `include/config.cuh` | `include/core/shared/config.cuh` |  |
| `include/core_profile.cuh` | `include/core/shared/core_profile.cuh` |  |
| `include/data_substrate.cuh` | `include/core/shared/data_substrate.cuh` |  |
| `include/device_config.cuh` | `include/core/shared/device_config.cuh` |  |
| `include/graph_instance.cuh` | `include/core/shared/graph_instance.cuh` |  |
| `include/ipc_protocol.h` | `include/core/shared/ipc_protocol.h` |  |
| `include/pipeline_validate.cuh` | `include/core/shared/pipeline_validate.cuh` |  |
| `include/sop_registry.cuh` | `include/core/shared/sop_registry.cuh` |  |
| `src/tapid_main.cu` | `src/core/apps/tapid_main.cu` |  |
| `src/coordinate_daemons.cu` | `src/core/device_side/daemon/coordinate_daemons.cu` |  |
| `src/graph_orchestration.cu` | `src/core/device_side/daemon/graph_orchestration.cu` |  |
| `src/scheduler_daemons.cu` | `src/core/device_side/daemon/scheduler_daemons.cu` |  |
| `src/workers.cu` | `src/core/device_side/worker/workers.cu` |  |
| `src/device_agent.cu` | `src/core/host_side/device_agent.cu` |  |
| `src/host_scheduler.cu` | `src/core/host_side/host_scheduler.cu` |  |
| `src/io_interface.cu` | `src/core/host_side/io_interface.cu` |  |
| `src/ipc_server.cu` | `src/core/host_side/ipc_server.cu` |  |
| `src/tapid/pyshim.cu` | `src/core/host_side/pyshim.cu` |  |
| `src/synthetic_expert_pool.cu` | `src/core/host_side/synthetic_expert_pool.cu` |  |
| `src/tapid/tapid_layer_shape.cu` | `src/core/host_side/tapid_layer_shape.cu` |  |
| `src/tapid/tapid_runtime.cu` | `src/core/host_side/tapid_runtime.cu` |  |
| `src/auxiliary.cu` | `src/core/shared/auxiliary.cu` |  |
| `src/registries.cu` | `src/core/shared/registries.cu` |  |
| `include/auxiliary.cuh` | `include/core/shared/auxiliary.cuh` | paired by hand (content also split into `tools/thread_layout.cuh` / `tile_staging.cuh` / `device_clock.cuh`, see **tools**) |
| `include/func_registry.cuh` | `include/core/device_side/worker/func_registry.cuh` | paired by hand |

### tools (3)

| Old path | New path | Note |
|---|---|---|
| `—` | `tools/device_clock.cuh` | new — extracted from `include/auxiliary.cuh` |
| `—` | `tools/thread_layout.cuh` | new — extracted from `include/auxiliary.cuh` |
| `—` | `tools/tile_staging.cuh` | new — extracted from `include/auxiliary.cuh` |

### models (52)

| Old path | New path | Note |
|---|---|---|
| `src/tapid/model_format_hf_qwen.cu` | `models/model_assembly/qwen3_6_27b_dense/hf_format.cu` |  |
| `include/tapid/model_format_hf_qwen.cuh` | `models/model_assembly/qwen3_6_27b_dense/hf_format.cuh` |  |
| `include/models/qwen27b_contract.cuh` | `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh` |  |
| `tests/tools/qwen36_real_weights/prefill_common.py` | `models/model_assembly/qwen3_6_27b_dense/prefill.py` |  |
| `python/tapid/phase5b/qwen27b.py` | `models/model_assembly/qwen3_6_27b_dense/qwen27b.py` | leaves the SDK's `phase5b` subpackage — model-owned, not SDK |
| `tests/qwen27b_sops/example_sop.cu` | `models/sop/qwen3_6_27b_dense/example_sop.cu` |  |
| `tests/qwen27b_sops/example_sop.cuh` | `models/sop/qwen3_6_27b_dense/example_sop.cuh` |  |
| `tests/qwen27b_sops/fa_sop.cu` | `models/sop/qwen3_6_27b_dense/fa_sop.cu` |  |
| `tests/qwen27b_sops/fa_sop.cuh` | `models/sop/qwen3_6_27b_dense/fa_sop.cuh` |  |
| `tests/qwen27b_sops/final_norm_sop.cu` | `models/sop/qwen3_6_27b_dense/final_norm_sop.cu` |  |
| `tests/qwen27b_sops/gdn_sop.cu` | `models/sop/qwen3_6_27b_dense/gdn_sop.cu` |  |
| `tests/qwen27b_sops/gdn_sop.cuh` | `models/sop/qwen3_6_27b_dense/gdn_sop.cuh` |  |
| `tests/qwen27b_sops/mlp_sop.cu` | `models/sop/qwen3_6_27b_dense/mlp_sop.cu` |  |
| `tests/qwen27b_sops/mlp_sop.cuh` | `models/sop/qwen3_6_27b_dense/mlp_sop.cuh` |  |
| `tests/qwen27b_sops/qwen_tiling.cuh` | `models/sop/qwen3_6_27b_dense/qwen_tiling.cuh` |  |
| `tests/qwen27b_sops/route_sop.cu` | `models/sop/qwen3_6_27b_dense/route_sop.cu` |  |
| `tests/qwen27b_sops/route_sop.cuh` | `models/sop/qwen3_6_27b_dense/route_sop.cuh` |  |
| `include/kernels/activations.cuh` | `models/workerop/common/activations.cuh` |  |
| `src/kernels/expert_ffn.cu` | `models/workerop/common/expert_ffn.cu` |  |
| `include/kernels/expert_ffn.cuh` | `models/workerop/common/expert_ffn.cuh` |  |
| `src/kernels/gemm.cu` | `models/workerop/common/gemm.cu` |  |
| `include/kernels/softmax.cuh` | `models/workerop/common/softmax.cuh` |  |
| `include/tapid/thin_gemm.cuh` | `models/workerop/common/thin_gemm.cuh` |  |
| `tests/qwen27b_ops/attn_out_gate.cu` | `models/workerop/qwen3_6_27b_dense/attn_out_gate.cu` |  |
| `tests/qwen27b_ops/dense_gemm_workerop.cu` | `models/workerop/qwen3_6_27b_dense/dense_gemm_workerop.cu` |  |
| `tests/qwen27b_ops/down_accum_workerop.cu` | `models/workerop/qwen3_6_27b_dense/down_accum_workerop.cu` |  |
| `tests/qwen27b_ops/example_workerop.cu` | `models/workerop/qwen3_6_27b_dense/example_workerop.cu` |  |
| `tests/qwen27b_ops/fa_out_proj_accum.cu` | `models/workerop/qwen3_6_27b_dense/fa_out_proj_accum.cu` |  |
| `include/models/fa_prefill_e2e.cuh` | `models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh` |  |
| `tests/qwen27b_ops/full_attn_prefill.cu` | `models/workerop/qwen3_6_27b_dense/full_attn_prefill.cu` |  |
| `tests/qwen27b_ops/gdn_conv_silu.cu` | `models/workerop/qwen3_6_27b_dense/gdn_conv_silu.cu` |  |
| `tests/qwen27b_ops/gdn_gate_norm.cu` | `models/workerop/qwen3_6_27b_dense/gdn_gate_norm.cu` |  |
| `tests/qwen27b_ops/gdn_input_proj.cu` | `models/workerop/qwen3_6_27b_dense/gdn_input_proj.cu` |  |
| `tests/qwen27b_ops/gdn_out_proj_accum.cu` | `models/workerop/qwen3_6_27b_dense/gdn_out_proj_accum.cu` |  |
| `include/models/gdn_prefill_e2e.cuh` | `models/workerop/qwen3_6_27b_dense/gdn_prefill_e2e.cuh` |  |
| `tests/qwen27b_ops/gdn_scan.cu` | `models/workerop/qwen3_6_27b_dense/gdn_scan.cu` |  |
| `tests/qwen27b_ops/gdn_scan_prep.cu` | `models/workerop/qwen3_6_27b_dense/gdn_scan_prep.cu` |  |
| `tests/qwen27b_ops/qk_norm_rope.cu` | `models/workerop/qwen3_6_27b_dense/qk_norm_rope.cu` |  |
| `tests/qwen27b_ops/qkv_proj.cu` | `models/workerop/qwen3_6_27b_dense/qkv_proj.cu` |  |
| `tests/qwen27b_ops/rmsnorm_workerop.cu` | `models/workerop/qwen3_6_27b_dense/rmsnorm_workerop.cu` |  |
| `include/kernels/elem_mul.cuh` | `models/workerop/common/elem_mul.cuh` | paired by hand |
| `include/kernels/gemm.cuh` | `models/workerop/common/gemm.cuh` | paired by hand |
| `include/kernels/matrix_sum.cuh` | `models/workerop/common/matrix_sum.cuh` | paired by hand |
| `src/kernels/activations.cu` | `models/workerop/common/activations.cu` | paired by hand |
| `src/kernels/elem_mul.cu` | `models/workerop/common/elem_mul.cu` | paired by hand |
| `src/kernels/matrix_sum.cu` | `models/workerop/common/matrix_sum.cu` | paired by hand |
| `src/kernels/softmax.cu` | `models/workerop/common/softmax.cu` | paired by hand |
| `src/sops_builtin.cu` | `models/sop/common/builtin_sops.cu` | paired by hand |
| `—` | `models/__init__.py` | new |
| `—` | `models/model_assembly/__init__.py` | new |
| `—` | `models/model_assembly/qwen3_6_27b_dense/__init__.py` | new |
| `—` | `models/workerop/common/op_ids.cuh` | new |

### tests (116)

| Old path | New path | Note |
|---|---|---|
| `include/models/golden_loader.cuh` | `tests/common/golden_loader.cuh` |  |
| `tests/coord_registry_runner.cu` | `tests/st/core/coord_registry_runner.cu` |  |
| `tests/coord_registry_test.cu` | `tests/st/core/coord_registry_test.cu` |  |
| `tests/denseweight_gpu_test.cu` | `tests/st/core/denseweight_gpu_test.cu` |  |
| `tests/ipc_e2e_runner.cu` | `tests/st/core/ipc_e2e_runner.cu` |  |
| `tests/movement_e2e_test.cu` | `tests/st/core/movement_e2e_test.cu` |  |
| `tests/phase3_e2e_runner.cu` | `tests/st/core/phase3_e2e_runner.cu` |  |
| `tests/phase4_e2e_runner.cu` | `tests/st/core/phase4_e2e_runner.cu` |  |
| `tests/pipeline_test.cu` | `tests/st/core/pipeline_test.cu` |  |
| `tests/runtime_api_test.cu` | `tests/st/core/runtime_api_test.cu` |  |
| `tests/sop_test.cu` | `tests/st/core/sop_test.cu` |  |
| `tests/sop_test_sops.cu` | `tests/st/core/sop_test_sops.cu` |  |
| `tests/phase5a_step6p5_full_procedure_test.cu` | `tests/st/core/step6p5/phase5a_step6p5_full_procedure_test.cu` |  |
| `tests/phase5a_step6p5_harness.cuh` | `tests/st/core/step6p5/phase5a_step6p5_harness.cuh` |  |
| `tests/phase5a_step6p5_kernels/README.md` | `tests/st/core/step6p5/phase5a_step6p5_kernels/README.md` |  |
| `tests/phase5a_step6p5_kernels/step6p5_coord.cu` | `tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_coord.cu` |  |
| `tests/phase5a_step6p5_kernels/step6p5_layer_shape.cu` | `tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_layer_shape.cu` |  |
| `tests/phase5a_step6p5_kernels/step6p5_sops.cu` | `tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_sops.cu` |  |
| `tests/phase5a_step6p5_kernels/step6p5_vocabulary.cuh` | `tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_vocabulary.cuh` |  |
| `tests/phase5a_step6p5_kernels/step6p5_workerops.cu` | `tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_workerops.cu` |  |
| `tests/tapid_e2e_harness.cuh` | `tests/st/core/tapid_e2e_harness.cuh` |  |
| `src/main.cu` | `tests/st/core/tapid_test_main.cu` | the self-test app entrypoint |
| `tests/wheel_e2e_sops.cu` | `tests/st/core/wheel_e2e_sops.cu` |  |
| `tests/wheel_e2e_test.cu` | `tests/st/core/wheel_e2e_test.cu` |  |
| `python/tapid/bench/cases/__init__.py` | `tests/st/models/pipeline_cases/__init__.py` | test-owned package now, not an SDK subpackage |
| `python/tapid/bench/cases/_qwen27b_reference.py` | `tests/st/models/pipeline_cases/_qwen27b_reference.py` |  |
| `python/tapid/bench/cases/example.py` | `tests/st/models/pipeline_cases/example.py` |  |
| `python/tapid/bench/cases/fa.py` | `tests/st/models/pipeline_cases/fa.py` |  |
| `python/tapid/bench/cases/fa_mlp_layer.py` | `tests/st/models/pipeline_cases/fa_mlp_layer.py` |  |
| `python/tapid/bench/cases/ffn.py` | `tests/st/models/pipeline_cases/ffn.py` |  |
| `python/tapid/bench/cases/final_norm.py` | `tests/st/models/pipeline_cases/final_norm.py` |  |
| `python/tapid/bench/cases/gdn.py` | `tests/st/models/pipeline_cases/gdn.py` |  |
| `python/tapid/bench/cases/gdn_mlp_layer.py` | `tests/st/models/pipeline_cases/gdn_mlp_layer.py` |  |
| `python/tapid/bench/cases/mlp.py` | `tests/st/models/pipeline_cases/mlp.py` |  |
| `python/tapid/bench/cases/qwen27b_four_layer.py` | `tests/st/models/pipeline_cases/qwen27b_four_layer.py` |  |
| `python/tapid/bench/cases/qwen27b_sixty_four_layer.py` | `tests/st/models/pipeline_cases/qwen27b_sixty_four_layer.py` |  |
| `python/tapid/bench/cases/route_2card.py` | `tests/st/models/pipeline_cases/route_2card.py` |  |
| `tests/sop_gate_test.cu` | `tests/st/models/sop_gate_test.cu` |  |
| `tests/tools/qwen36_real_weights/README.md` | `tests/st/real_weights/README.md` |  |
| `tests/tools/qwen36_real_weights/prompts.json` | `tests/st/real_weights/prompts.json` |  |
| `tests/tools/qwen36_real_weights/qwen36_mlp_gate.py` | `tests/st/real_weights/qwen36_mlp_gate.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_mlp_pp_gate.py` | `tests/st/real_weights/qwen36_mlp_pp_gate.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py` | `tests/st/real_weights/qwen36_mlp_stack_gate.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_pp_2card_check.py` | `tests/st/real_weights/qwen36_pp_2card_check.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_pp_2card_full.py` | `tests/st/real_weights/qwen36_pp_2card_full.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_prefill_compare.py` | `tests/st/real_weights/qwen36_prefill_compare.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_prefill_reference.py` | `tests/st/real_weights/qwen36_prefill_reference.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_prefill_tapid.py` | `tests/st/real_weights/qwen36_prefill_tapid.py` |  |
| `tests/tools/qwen36_real_weights/requirements.txt` | `tests/st/real_weights/requirements.txt` |  |
| `tests/core_profile_test.cu` | `tests/ut/core/core_profile_test.cu` |  |
| `tests/datablock_test.cu` | `tests/ut/core/datablock_test.cu` |  |
| `tests/graph_builder_test.cu` | `tests/ut/core/graph_builder_test.cu` |  |
| `tests/graph_runtime_test.cu` | `tests/ut/core/graph_runtime_test.cu` |  |
| `tests/group_runtime_test.cu` | `tests/ut/core/group_runtime_test.cu` |  |
| `tests/phase3_contracts.cu` | `tests/ut/core/phase3_contracts.cu` |  |
| `tests/phase3_decoder_contracts.cu` | `tests/ut/core/phase3_decoder_contracts.cu` |  |
| `tests/phase3_device_agent_contracts.cu` | `tests/ut/core/phase3_device_agent_contracts.cu` |  |
| `tests/phase3_host_command_contracts.cu` | `tests/ut/core/phase3_host_command_contracts.cu` |  |
| `tests/phase4_contracts.cu` | `tests/ut/core/phase4_contracts.cu` |  |
| `tests/phase5a_step5_contracts.cu` | `tests/ut/core/phase5a_step5_contracts.cu` |  |
| `tests/runtime_shape_test.cu` | `tests/ut/core/runtime_shape_test.cu` |  |
| `tests/sdk_dropin_coord_test.cu` | `tests/ut/core/sdk/sdk_dropin_coord_test.cu` |  |
| `tests/sdk_dropin_layer_shape_test.cu` | `tests/ut/core/sdk/sdk_dropin_layer_shape_test.cu` |  |
| `tests/sdk_dropin_sop_test.cu` | `tests/ut/core/sdk/sdk_dropin_sop_test.cu` |  |
| `tests/sdk_dropin_workerop_test.cu` | `tests/ut/core/sdk/sdk_dropin_workerop_test.cu` |  |
| `tests/workerop_test.cu` | `tests/ut/core/workerop_test.cu` |  |
| `tests/expert_ffn_test.cu` | `tests/ut/models/expert_ffn_test.cu` |  |
| `tests/phase5b_step1_model_format_test.cu` | `tests/ut/models/phase5b_step1_model_format_test.cu` |  |
| `tests/qwen27b_kernel_test.cu` | `tests/ut/models/qwen27b_kernel_test.cu` |  |
| `python/tests/fixtures_shadow_case.py` | `tests/ut/python/fixtures_shadow_case.py` |  |
| `tests/tools/qwen36_real_weights/test_qwen36_mlp_gate.py` | `tests/ut/python/real_weights/test_qwen36_mlp_gate.py` |  |
| `tests/tools/qwen36_real_weights/test_qwen36_pp_benchmark.py` | `tests/ut/python/real_weights/test_qwen36_pp_benchmark.py` |  |
| `tests/tools/qwen36_real_weights/test_qwen36_prefill.py` | `tests/ut/python/real_weights/test_qwen36_prefill.py` |  |
| `tests/tools/qwen36_real_weights/test_qwen36_prefill_core_profile.py` | `tests/ut/python/real_weights/test_qwen36_prefill_core_profile.py` |  |
| `python/tests/test_bench_abi.py` | `tests/ut/python/test_bench_abi.py` |  |
| `python/tests/test_bench_case.py` | `tests/ut/python/test_bench_case.py` |  |
| `python/tests/test_bench_ffn.py` | `tests/ut/python/test_bench_ffn.py` |  |
| `python/tests/test_bench_pipeline_layers.py` | `tests/ut/python/test_bench_pipeline_layers.py` |  |
| `python/tests/test_bench_runtime_shape.py` | `tests/ut/python/test_bench_runtime_shape.py` |  |
| `python/tests/test_core_profile.py` | `tests/ut/python/test_core_profile.py` |  |
| `python/tests/test_core_profile_source.py` | `tests/ut/python/test_core_profile_source.py` |  |
| `python/tests/test_daemon_client.py` | `tests/ut/python/test_daemon_client.py` |  |
| `python/tests/test_fa_denseweight_case.py` | `tests/ut/python/test_fa_denseweight_case.py` |  |
| `python/tests/test_fa_mlp_layer_case.py` | `tests/ut/python/test_fa_mlp_layer_case.py` |  |
| `python/tests/test_gdn_bench_case.py` | `tests/ut/python/test_gdn_bench_case.py` |  |
| `python/tests/test_gdn_mlp_layer_case.py` | `tests/ut/python/test_gdn_mlp_layer_case.py` |  |
| `python/tests/test_gdn_prefill_e2e.py` | `tests/ut/python/test_gdn_prefill_e2e.py` |  |
| `python/tests/test_gdn_sop_source.py` | `tests/ut/python/test_gdn_sop_source.py` |  |
| `python/tests/test_phase5b_golden.py` | `tests/ut/python/test_phase5b_golden.py` |  |
| `python/tests/test_phase5b_qwen27b_dense.py` | `tests/ut/python/test_phase5b_qwen27b_dense.py` |  |
| `python/tests/test_phase5b_reference_harness.py` | `tests/ut/python/test_phase5b_reference_harness.py` |  |
| `python/tests/test_protocol_abi.py` | `tests/ut/python/test_protocol_abi.py` |  |
| `python/tests/test_pyshim_source.py` | `tests/ut/python/test_pyshim_source.py` |  |
| `python/tests/test_qwen27b_four_layer_case.py` | `tests/ut/python/test_qwen27b_four_layer_case.py` |  |
| `python/tests/test_qwen27b_sixty_four_layer_case.py` | `tests/ut/python/test_qwen27b_sixty_four_layer_case.py` |  |
| `tests/dynamic_production_cutover_contract.sh` | `tests/ut/source_contracts/dynamic_production_cutover_contract.sh` |  |
| `tests/graph_completion_order_contract.sh` | `tests/ut/source_contracts/graph_completion_order_contract.sh` |  |
| `tests/issue142_pipeline_source_contracts.sh` | `tests/ut/source_contracts/issue142_pipeline_source_contracts.sh` |  |
| `tests/phase4b_shutdown_contracts.sh` | `tests/ut/source_contracts/phase4b_shutdown_contracts.sh` |  |
| `tests/phase5a_step2_source_contracts.sh` | `tests/ut/source_contracts/phase5a_step2_source_contracts.sh` |  |
| `tests/phase5a_step3_source_contracts.sh` | `tests/ut/source_contracts/phase5a_step3_source_contracts.sh` |  |
| `tests/phase5a_step4_source_contracts.sh` | `tests/ut/source_contracts/phase5a_step4_source_contracts.sh` |  |
| `tests/phase5a_step4p5_source_contracts.sh` | `tests/ut/source_contracts/phase5a_step4p5_source_contracts.sh` |  |
| `tests/phase5a_step5_source_contracts.sh` | `tests/ut/source_contracts/phase5a_step5_source_contracts.sh` |  |
| `tests/phase5a_step6p5_source_contracts.sh` | `tests/ut/source_contracts/phase5a_step6p5_source_contracts.sh` |  |
| `tests/rectangle_worker_contract.sh` | `tests/ut/source_contracts/rectangle_worker_contract.sh` |  |
| `tests/tile_strategy_host_contract.sh` | `tests/ut/source_contracts/tile_strategy_host_contract.sh` |  |
| `tests/phase3c_source_contracts.sh` | `tests/ut/source_contracts/phase3c_source_contracts.sh` | paired by hand |
| `tests/sdk_boundary_lint.sh` | `tests/ut/source_contracts/sdk_boundary_lint.sh` | paired by hand |
| `—` | `tests/st/core/sop_test_ids.cuh` | new |
| `—` | `tests/ut/python/conftest.py` | new |
| `—` | `tests/ut/python/test_phase1c6_source.py` | new |
| `—` | `tests/ut/source_contracts/core_model_boundary.sh` | new |
| `—` | `tests/ut/source_contracts/cpp_boundary_parser.py` | new |
| `—` | `tests/ut/source_contracts/phase1c5_rowreduce_contract.sh` | new |
| `—` | `tests/ut/source_contracts/phase1c6_node_ids_contract.sh` | new |

### scripts (46)

| Old path | New path | Note |
|---|---|---|
| `scripts/bench/README.md` | `scripts/benchmark/README.md` |  |
| `tests/tools/qwen36_real_weights/qwen36_backoff_ceiling_sweep.py` | `scripts/benchmark/backoff_ceiling_sweep.py` |  |
| `scripts/bench/buildlib.sh` | `scripts/benchmark/buildlib.sh` |  |
| `scripts/bench/ceilab.sh` | `scripts/benchmark/ceilab.sh` |  |
| `scripts/bench/ceilab_report.py` | `scripts/benchmark/ceilab_report.py` |  |
| `scripts/bench/coordrep.sh` | `scripts/benchmark/coordrep.sh` |  |
| `tests/tile_dyn_bench/op_body_bench.cu` | `scripts/benchmark/op_body_bench.cu` |  |
| `tests/tools/per_sop_profile.py` | `scripts/benchmark/per_sop_profile.py` |  |
| `tests/tools/qwen36_real_weights/qwen36_pp_2card_benchmark.py` | `scripts/benchmark/pp_2card_benchmark.py` | `qwen36_` prefix dropped |
| `tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py` | `scripts/benchmark/prefill_core_profile.py` | `qwen36_` prefix dropped |
| `tests/tools/qwen36_real_weights/qwen36_prefill_latency.py` | `scripts/benchmark/prefill_latency.py` | `qwen36_` prefix dropped |
| `tests/tools/qwen36_real_weights/qwen36_per_sop_profile.py` | `scripts/benchmark/prefill_per_sop_profile.py` | renamed (not just de-prefixed) to avoid colliding with `per_sop_profile.py` above |
| `scripts/bench/profall.sh` | `scripts/benchmark/profall.sh` |  |
| `scripts/bench/profint.sh` | `scripts/benchmark/profint.sh` |  |
| `scripts/bench/profint_report.py` | `scripts/benchmark/profint_report.py` |  |
| `scripts/bench/runint.sh` | `scripts/benchmark/runint.sh` |  |
| `scripts/eplb_sim/ACTUAL_IMPROVEMENT_INVESTIGATION.md` | `scripts/research/eplb_sim/ACTUAL_IMPROVEMENT_INVESTIGATION.md` |  |
| `scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md` | `scripts/research/eplb_sim/DIRECT_COMPARISON_PLAN.md` |  |
| `scripts/eplb_sim/README.md` | `scripts/research/eplb_sim/README.md` |  |
| `scripts/eplb_sim/analysis.py` | `scripts/research/eplb_sim/analysis.py` |  |
| `scripts/eplb_sim/compare_tapid_eplb.py` | `scripts/research/eplb_sim/compare_tapid_eplb.py` |  |
| `scripts/eplb_sim/config.py` | `scripts/research/eplb_sim/config.py` |  |
| `scripts/eplb_sim/data/coding.json` | `scripts/research/eplb_sim/data/coding.json` |  |
| `scripts/eplb_sim/data/gossip.json` | `scripts/research/eplb_sim/data/gossip.json` |  |
| `scripts/eplb_sim/data/history.json` | `scripts/research/eplb_sim/data/history.json` |  |
| `scripts/eplb_sim/data/math.json` | `scripts/research/eplb_sim/data/math.json` |  |
| `scripts/eplb_sim/data/relationship.json` | `scripts/research/eplb_sim/data/relationship.json` |  |
| `scripts/eplb_sim/data_loader.py` | `scripts/research/eplb_sim/data_loader.py` |  |
| `scripts/eplb_sim/eplb.py` | `scripts/research/eplb_sim/eplb.py` |  |
| `scripts/eplb_sim/explore.ipynb` | `scripts/research/eplb_sim/explore.ipynb` |  |
| `scripts/eplb_sim/ffn_reference.py` | `scripts/research/eplb_sim/ffn_reference.py` |  |
| `scripts/eplb_sim/main.py` | `scripts/research/eplb_sim/main.py` |  |
| `scripts/eplb_sim/sampler.py` | `scripts/research/eplb_sim/sampler.py` |  |
| `scripts/eplb_sim/scenarios.py` | `scripts/research/eplb_sim/scenarios.py` |  |
| `scripts/eplb_sim/simulator.py` | `scripts/research/eplb_sim/simulator.py` |  |
| `scripts/eplb_sim/tapid_sim.py` | `scripts/research/eplb_sim/tapid_sim.py` |  |
| `scripts/eplb_sim/test_phase_schedule.py` | `scripts/research/eplb_sim/test_phase_schedule.py` |  |
| `scripts/eplb_sim/timeline.ipynb` | `scripts/research/eplb_sim/timeline.ipynb` |  |
| `scripts/eplb_sim/vllm_moe_probe.py` | `scripts/research/eplb_sim/vllm_moe_probe.py` |  |
| `—` | `scripts/migrate/p2_core.tsv` | new — relayout tooling, see **Rebasing an in-flight branch** |
| `—` | `scripts/migrate/p3_models.tsv` | new |
| `—` | `scripts/migrate/p4_tests.tsv` | new |
| `—` | `scripts/migrate/p5_scripts.tsv` | new |
| `—` | `scripts/migrate/p6_python.tsv` | new |
| `—` | `scripts/migrate/relayout.py` | new |
| `—` | `scripts/migrate/test_relayout.py` | new |

### python (0)

No `python/tapid/**` SDK path was renamed in this relayout — those files changed
content only (`M`, not listed here since nothing moved). The python-origin path
changes that did happen landed under other areas: `python/tapid/bench/cases/*` →
`tests/st/models/pipeline_cases/`, `python/tests/*` → `tests/ut/python/`, and
`python/tapid/phase5b/qwen27b.py` → `models/model_assembly/qwen3_6_27b_dense/qwen27b.py`
(all listed under **tests** / **models** above). `python/tools/*` (one-time
issue121 probes) and `python/tests/__init__.py` were deleted outright — see
**deleted** below.

### examples (3)

| Old path | New path | Note |
|---|---|---|
| `examples/README.md` | `docs/examples/README.md` |  |
| `examples/qwen_moe_deployments_mock.cu` | `docs/examples/qwen_moe_deployments_mock.cu` | not compiled — SDK/API authoring mock |
| `examples/qwen_moe_sdk_mock.cu` | `docs/examples/qwen_moe_sdk_mock.cu` | not compiled — SDK/API authoring mock |

### golden (26)

| Old path | New path | Note |
|---|---|---|
| `golden/real/README.md` | `tests/golden/real/README.md` |  |
| `golden/real/issue122-core-profile-prompts.json` | `tests/golden/real/issue122-core-profile-prompts.json` |  |
| `golden/real/issue122-megasop-1024/prompts-1024.json` | `tests/golden/real/issue122-megasop-1024/prompts-1024.json` |  |
| `golden/tiny/attn_out_gate.tapidgold` | `tests/golden/tiny/attn_out_gate.tapidgold` |  |
| `golden/tiny/dense_gemm.tapidgold` | `tests/golden/tiny/dense_gemm.tapidgold` |  |
| `golden/tiny/down_accum.tapidgold` | `tests/golden/tiny/down_accum.tapidgold` |  |
| `golden/tiny/embed_lookup.tapidgold` | `tests/golden/tiny/embed_lookup.tapidgold` |  |
| `golden/tiny/example_dev_scale.tapidgold` | `tests/golden/tiny/example_dev_scale.tapidgold` |  |
| `golden/tiny/example_scale.tapidgold` | `tests/golden/tiny/example_scale.tapidgold` |  |
| `golden/tiny/fa_full_attn.tapidgold` | `tests/golden/tiny/fa_full_attn.tapidgold` |  |
| `golden/tiny/fa_out_proj_accum.tapidgold` | `tests/golden/tiny/fa_out_proj_accum.tapidgold` |  |
| `golden/tiny/fa_prefill_e2e.tapidgold` | `tests/golden/tiny/fa_prefill_e2e.tapidgold` |  |
| `golden/tiny/fa_qk_norm_rope.tapidgold` | `tests/golden/tiny/fa_qk_norm_rope.tapidgold` |  |
| `golden/tiny/fa_qkv_proj.tapidgold` | `tests/golden/tiny/fa_qkv_proj.tapidgold` |  |
| `golden/tiny/full_attn_prefill.tapidgold` | `tests/golden/tiny/full_attn_prefill.tapidgold` |  |
| `golden/tiny/gateup_swiglu.tapidgold` | `tests/golden/tiny/gateup_swiglu.tapidgold` |  |
| `golden/tiny/gdn_conv_silu.tapidgold` | `tests/golden/tiny/gdn_conv_silu.tapidgold` |  |
| `golden/tiny/gdn_gate_norm.tapidgold` | `tests/golden/tiny/gdn_gate_norm.tapidgold` |  |
| `golden/tiny/gdn_input_proj.tapidgold` | `tests/golden/tiny/gdn_input_proj.tapidgold` |  |
| `golden/tiny/gdn_prefill_e2e.tapidgold` | `tests/golden/tiny/gdn_prefill_e2e.tapidgold` |  |
| `golden/tiny/gdn_scan.tapidgold` | `tests/golden/tiny/gdn_scan.tapidgold` |  |
| `golden/tiny/gdn_scan_prep.tapidgold` | `tests/golden/tiny/gdn_scan_prep.tapidgold` |  |
| `golden/tiny/lm_head.tapidgold` | `tests/golden/tiny/lm_head.tapidgold` |  |
| `golden/tiny/out_proj_accum.tapidgold` | `tests/golden/tiny/out_proj_accum.tapidgold` |  |
| `golden/tiny/qk_norm_rope.tapidgold` | `tests/golden/tiny/qk_norm_rope.tapidgold` |  |
| `golden/tiny/rmsnorm.tapidgold` | `tests/golden/tiny/rmsnorm.tapidgold` |  |

### deleted (9)

| Old path | New path | Note |
|---|---|---|
| `ISSUE122_LATENCY_REPORT.md` | `—` | deleted, no successor |
| `ISSUE130_POLL_BACKOFF_RESULTS.md` | `—` | deleted, no successor |
| `include/models/qwen27b_capacity.cuh` | `—` | deleted, no successor — values merged into `include/core/shared/capacity.cuh` |
| `python/tests/__init__.py` | `—` | deleted, no successor — dropped by hand so `tests/ut/python` is not a package named `tests` |
| `python/tools/__init__.py` | `—` | deleted, no successor — one-time issue121 probe cleanup |
| `python/tools/issue121_depth_probe.py` | `—` | deleted, no successor |
| `python/tools/issue121_real_model_growth.py` | `—` | deleted, no successor |
| `scripts/phase4b_rename.pl` | `—` | deleted, no successor |
| `tests/tools/qwen36_real_weights/__init__.py` | `—` | deleted, no successor |

<!-- END GENERATED TABLE -->

## Regenerating this table

```bash
# Renames git detected on its own (similarity >= 50%, git's default):
git diff --name-status -M 47b828e..HEAD | awk -F'\t' '$1 ~ /^R/ {print $2" -> "$3}'

# Pure deletions and pure additions -- cross-reference by basename/TSV to find
# the 12 D+A pairs git's -M missed (listed by hand above) versus genuinely new
# files and genuine deletions:
git diff --name-status -M 47b828e..HEAD | awk -F'\t' '$1 == "D" {print "D "$2}'
git diff --name-status -M 47b828e..HEAD | awk -F'\t' '$1 == "A" {print "A "$2}'

# The phase TSVs are the authoritative move maps this table was cross-checked
# against:
cat scripts/migrate/p2_core.tsv scripts/migrate/p3_models.tsv \
    scripts/migrate/p4_tests.tsv scripts/migrate/p5_scripts.tsv \
    scripts/migrate/p6_python.tsv
```
