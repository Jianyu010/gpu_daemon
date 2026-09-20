# 项目目录重整 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把仓库整理成 `include/ src/`（只有 core）+ `models/`（WorkerOP / SOP / model_assembly）+ `scripts/`（一键式）+ `tests/`（ut / st）+ `docs/`，并且做到**零行为变化**（E2E 与重整前 bit-identical）。

**Architecture:** 先在旧布局上做三处代码语义改动（Phase 1 容量归 core；Phase 1b Tier-1 内建 kernel 改注册派发；Phase 1c 把 op / 权重角色 / SOP 词表移出 core，并抽出 `tools/`），GPU 验证后再分四批纯搬家（core → models → tests → scripts/python）。每批 = 一个 `git mv` 为主的 commit，由同一个映射驱动的改写工具同步修 `#include`、Makefile、脚本里的路径；每批都 docker 全量编译 + 源码契约，最后在 GPU 节点上跑全量 gate 和 4/32/64/1024 tok E2E 对拍。

**Tech Stack:** CUDA C++17 (`nvcc -rdc=true`)、GNU make、bash、python3 (ctypes over `libtapid_py.so`)、pytest。

**Base:** `origin/vllm_qwen3-6-27B_dev` @ `ed3d279`（#169 merge）。**Branch:** `refactor/project-layout`（worktree `.worktrees/project-layout`）。

---

## 0. 现状诊断（为什么乱）

| # | 问题 | 证据 |
|---|---|---|
| 1 | core 头平铺在 `include/`，与 `include/tapid/`（公共 SDK）、`include/kernels/`、`include/models/` 混在一层 | 20 个 core 头在 `include/*.cuh` |
| 2 | `src/` 与 `include/` 不对称 | `src/tapid/` 里是 runtime facade + pyshim + HF 格式适配，和 `include/tapid/` 的 SDK 头不是一一对应 |
| 3 | **core 反向依赖 model**（这是真正的结构 bug，不只是摆放） | `config.cuh`、`tapid/stage_tiling.cuh` include `models/qwen36_27b_config.cuh`；`graph_instance.cuh` include `models/qwen27b_capacity.cuh`；`graph_orchestration.cuh` include `models/qwen27b_contract.cuh`；`graph_builder.cuh`/`graph_orchestration.cu`/`device_agent.cu` 用 `qwen27b::kMax*`（其实只是 `tapid::model_config::*` 的别名）；`device_agent.cu` 从 `kernels/expert_ffn.cuh` 取 `omni_entry` 的动态 smem 预留 `WORKER_OP_MAX_SMEM_BYTES`（= 40960 = `model_config::kWorkerSmemBytes`） |
| 4 | 真正的模型算子在 `tests/` | `tests/qwen27b_ops/`（15 个 WorkerOP）、`tests/qwen27b_sops/`（6 个 SOP） |
| 5 | 非测试的东西在 `tests/` | `tests/tile_dyn_bench/`（标定工具）、`tests/tools/`（benchmark + 真权重 gate + 模型 pipeline 混在一起） |
| 6 | 真正的"整模型组装"藏在工具目录 | 64 层生产 pipeline `production_pipeline()` 在 `tests/tools/qwen36_real_weights/prefill_common.py` |
| 8 | **core 写死模型词表** | `buffer_types.cuh` 的 `FuncType` 列 10 个 op 名、`WeightRole` 列 22 个 qwen/expert 权重角色、`BlockClass` 列 Legacy/TestA/TestB；`pyshim.cu` 把角色号当 ABI 导出；`registries.cu` `UniformPlan` 对 Softmax 特判、`device_agent.cu` 默认 pipeline 用 MatrixSum、`Job` 默认 `func_type` 是 MatrixSum |
| 9 | **模型侧引用 core 内部头** | `include/models/*`、`include/kernels/*`、`include/tapid/thin_gemm.cuh` 直接 include `config.cuh` / `buffer_types.cuh` / `auxiliary.cuh`；Tier-1 kernel 直接吃内部 `Job*` |
| 7 | 一次性产物 | 顶层 `ISSUE122_LATENCY_REPORT.md`、`ISSUE130_POLL_BACKOFF_RESULTS.md`；`scripts/phase4b_rename.pl`；`python/tools/issue121_*`；孤儿 `tests/phase5a_step5_contracts.cu`、`tests/issue142_pipeline_source_contracts.sh`（Makefile / run_gates 都不引用） |

---

## 1. contract / capacity 是什么（回答"model_registration 要不要"）

**注册本身不需要单独目录。** 每个 WorkerOP / SOP 的 `.cu` 末尾写 `REGISTER_WORKER_OP(...)` / `REGISTER_SOP(...)`，这是静态注册器：TU 被链接进二进制（`sop_gate_test`、`libtapid_py.so`），加载时就进了 registry 表。Python 侧 `Node("qwen27b_gdn", layer)` 按**注册名**引用。所以"让 Python 能用某个 op"= "把它的 TU 编进 `.so`"，决定这件事的是 Makefile 里的 TU 列表（今天是 `$(wildcard tests/qwen27b_ops/*.cu)` / `$(wildcard tests/qwen27b_sops/*.cu)`）。

**`qwen27b_contract.cuh` = 模型的 ABI / 词表**（同一模型所有 WorkerOP 与 SOP TU 共同 include）：

1. 模型维度（hidden 5120、intermediate 17408、头数…）
2. `static_assert`：core 的编译期容量（`TOKEN_COL_CAP` 等）装得下这个模型
3. **op-id 分配**：`FuncType` 64+（RmsNorm=64、DenseGemm=65…）、`BlockClass` 33+（Embed=33…）。调度按整数 id 派发，所以链进同一个二进制的所有 TU 必须对 id 达成一致——这就是为什么它必须是一个共享头，而且叫 "contract"（两条开发线约定不许单方面改）
4. 每个 op 的 `KernelDescriptor`（形状规则、权重布局、smem 需求）
5. residual 约定

同一个概念在测试夹具里叫 `tests/phase5a_step6p5_kernels/step6p5_vocabulary.cuh`。

**`qwen36_27b_config.cuh` + `qwen27b_capacity.cuh` = 编译期容量包络**：`kWorkersPerDevice=80`、`kMaxTokens=10240`、`kMaxStagesPerNode=7`、`kWorkerSmemBytes=40960`、`kMaxJobsPerStage=10880`……它们决定 **core 常驻存储的大小和 persistent kernel 的发射形状**。按"core 不引用外部代码"的准则，它们改为 **core 自己的编译期上限**（`include/core/shared/capacity.cuh`，namespace `tapid::capacity`，数值不变）；模型在 `model_spec.cuh` 里 `static_assert` 自己放得下（今天 contract §2 已经在这么做 `TOKEN_COL_CAP`）。支持新模型时若上限不够，是改 core 上限并重新验收，而不是让 core 去 include 模型文件。

**结论 → `models/model_assembly/<model>/` 放：**

| 文件 | 来源 | 作用 |
|---|---|---|
| `model_spec.cuh` | `include/models/qwen27b_contract.cuh` | 模型词表：维度 + op-id + descriptor（WorkerOP/SOP 都 include） |
| `hf_format.{cuh,cu}` | `include/tapid/model_format_hf_qwen.cuh` + `src/tapid/model_format_hf_qwen.cu` | HF checkpoint → TAPID 权重格式 |
| `prefill.py` | `tests/tools/qwen36_real_weights/prefill_common.py` | 整模型 pipeline（纯数据：`Node`/`Repeat`）+ 真权重装载 |
| `qwen27b.py` | `python/tapid/phase5b/qwen27b.py` | HF config 默认值 + 权重命名（host 侧同一套数字） |

目录名叫 `model_assembly` 而不是 `model_registration`：注册发生在各 op 自己的 TU 里，这个目录装的是"用哪些 op、怎么连"。

---

## 2. 目标目录树

```
GPU_Daemon/
├── Makefile  Dockerfile  README.md  .gitignore  .dockerignore
├── docs/                              # 不动；新增 PATH_MIGRATION.md
├── include/
│   ├── tapid/                         # 公共 SDK：models/ 唯一允许 include 的 core 头（lint 强制）
│   │   sop.cuh worker_op.cuh coordination.cuh registry.cuh pipeline.cuh layer_shape.cuh
│   │   runtime_api.cuh runtime_tensor.cuh tiling.cuh stage_tiling.cuh weights.cuh weights_host.cuh
│   └── core/                          # core 内部：models/ 禁止 include
│       ├── shared/                    # host+device 共用 ABI / 编译期常量 / 注册表
│       ├── host_side/
│       └── device_side/
│           ├── daemon/
│           └── worker/
├── src/
│   └── core/                          # 与 include/core 镜像
│       ├── shared/  host_side/  device_side/{daemon,worker}/
│       └── apps/                      # 两个 main()：tapid 服务 CLI、legacy tapid_test
├── tools/                             # core 与 models 都可引用的叶子代码；自身只依赖 std/CUDA
│   thread_layout.cuh  tile_staging.cuh  device_clock.cuh
├── models/
│   ├── workerop/
│   │   ├── common/                    # expert_ffn、thin_gemm、原 Tier-1 内建 op（matrix_sum/elem_mul/gemm/softmax/activations）
│   │   └── qwen3_6_27b_dense/         # 原 tests/qwen27b_ops
│   ├── sop/
│   │   ├── common/                    # builtin_sops.cu（Legacy/TestA/TestB，原 src/sops_builtin.cu）
│   │   └── qwen3_6_27b_dense/         # 原 tests/qwen27b_sops
│   └── model_assembly/
│       └── qwen3_6_27b_dense/         # model_spec / hf_format / prefill.py / qwen27b.py
├── python/tapid/                      # Python SDK（core 的 host 侧 python 面）：IPC client + ctypes harness
├── docs/examples/                     # 原顶层 examples/（两个不参与构建的 MoE SDK mock）
├── scripts/
│   ├── run_gates.sh  kdev.sh  sdev.sh  pdev.sh  gen_golden.py     # 一键式
│   ├── benchmark/                     # E2E 时延/吞吐、profile、sweep、op_body_bench
│   ├── research/eplb_sim/             # MoE EPLB 仿真（与 dense 无关，归档性质）
│   └── migrate/                       # 临时：relayout 工具，在途分支 rebase 完即删
└── tests/
    ├── common/                        # 共享 harness / golden_loader
    ├── golden/{tiny,real}/            # 原顶层 golden/
    ├── ut/
    │   ├── core/  core/sdk/           # 单组件，不起 daemon
    │   ├── models/                    # 单 op / 模型组件（kdev 的 qwen27b_kernel_test 等）
    │   ├── source_contracts/          # 14 个 *.sh 源码契约 + sdk_boundary_lint
    │   └── python/                    # 原 python/tests + 真权重工具的纯 python 单测
    └── st/
        ├── core/                      # 起真 daemon 的 E2E（含测试专用 SOP 夹具）
        ├── models/                    # sop_gate_test（sdev）+ pipeline_cases（pdev）
        └── real_weights/              # 真 checkpoint 正确性 gate（节点专用）
```

**依赖规则（lint 强制）：**

```
tools/          → 只依赖 std/CUDA、tools/
core            → tools/；绝不 include models/ tests/，不点名任何 op / SOP / 权重角色
  (include/core, src/core, include/tapid — SDK 是 core 的公共面)
models/         → 只依赖 tapid/（SDK）、tools/、models/；WorkerOP / SOP 一律经 REGISTER_* 注册
tests/          → 不受限（测的就是内部）
```

**`include/core/` 与 `src/core/` 文件归属：**

| 目录 | include/core/… | src/core/… |
|---|---|---|
| `shared/` | `capacity.cuh` `config.cuh` `buffer_types.cuh` `device_config.cuh` `data_substrate.cuh` `pipeline_validate.cuh` `graph_instance.cuh` `auxiliary.cuh` `core_profile.cuh` `sop_registry.cuh` `ipc_protocol.h` | `auxiliary.cu` `registries.cu` |
| `host_side/` | `host_scheduler.cuh` `device_agent.cuh` `ipc_server.cuh` `graph_builder.cuh` `result_store.cuh` `synthetic_expert_pool.cuh` | `host_scheduler.cu` `device_agent.cu` `io_interface.cu` `ipc_server.cu` `synthetic_expert_pool.cu` `tapid_runtime.cu` `tapid_layer_shape.cu` `pyshim.cu` |
| `device_side/daemon/` | `scheduler_daemons.cuh` `coordinate_daemons.cuh` `graph_orchestration.cuh` | `scheduler_daemons.cu` `coordinate_daemons.cu` `graph_orchestration.cu` |
| `device_side/worker/` | `workers.cuh` `func_registry.cuh` | `workers.cu` |
| `apps/` | — | `tapid_main.cu` `main.cu` |

归属规则：同时被 daemon 和 worker（或 host 和 device）用到的放 `shared/`；`sop_registry.cuh` 是 daemon（`SopFor`）和 worker（`WorkerBodyFor`）共读的设备端表，所以在 `shared/`。`device_agent.cu` 是 host 类，但文件尾有 `omni_entry` 这个 `__global__`；本计划只搬不拆（拆成 `device_side/omni_entry.cu` 是可选的后续）。

**Tier-1 内建 kernel**（`src/kernels/{matrix_sum,elem_mul,gemm,softmax,activations}.cu`）今天由 `func_registry.cuh` 的 switch 直接调用，服务 Legacy/TestA/TestB 流水线（pipeline_test、phase3/4/ipc e2e）。**已决定：本分支内改成注册派发并搬进 `models/workerop/common/`**（Phase 1b）。注意这个 `gemm.cu` 是 FP32 legacy tiled GEMM，不是生产 GEMM；生产 GEMM 是 `thin_gemm.cuh` + `dense_gemm_workerop.cu`。

**core 点名内建 op 的两处**（`registries.cu` `UniformPlan` 对 Softmax 用整行 tile；`device_agent.cu` 默认 pipeline 用 MatrixSum）按依赖准则也要清掉，见 Phase 1c.5 / 1c.6。

---

## 3. 完整搬家映射（old → new）

### 3.1 models

| old | new |
|---|---|
| `tests/qwen27b_ops/*.cu`（15） | `models/workerop/qwen3_6_27b_dense/` |
| `include/models/fa_prefill_e2e.cuh` `gdn_prefill_e2e.cuh` | `models/workerop/qwen3_6_27b_dense/`（op 的 packed layout 依赖它们） |
| `tests/qwen27b_sops/*.{cu,cuh}`（12，含 `qwen_tiling.cuh`、`example_sop.*`） | `models/sop/qwen3_6_27b_dense/` |
| `src/kernels/expert_ffn.cu` `include/kernels/expert_ffn.cuh` | `models/workerop/common/` |
| `src/kernels/{matrix_sum,elem_mul,gemm,softmax,activations}.cu` + `include/kernels/` 同名 `.cuh` | `models/workerop/common/`（Phase 1b 已改成 TileCtx body + 自带 `REGISTER_WORKER_OP`） |
| `src/sops_builtin.cu` | `models/sop/common/builtin_sops.cu` |
| `include/tapid/thin_gemm.cuh` | `models/workerop/common/thin_gemm.cuh` |
| `include/models/qwen27b_contract.cuh` | `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh` |
| `include/models/qwen36_27b_config.cuh` + `qwen27b_capacity.cuh` | 删除，数值进 core `include/capacity.cuh`（Phase 1）→ `include/core/shared/capacity.cuh`（Phase 2） |
| `include/auxiliary.cuh` 里的 `ThreadLayout` / staging 模板 / 两个时钟 | `tools/thread_layout.cuh` `tools/tile_staging.cuh` `tools/device_clock.cuh`（Phase 1c） |
| `include/kernels/op_ids.cuh`（Phase 1c 新建：MatrixSum…Down 的 id，数值不变） | `models/workerop/common/op_ids.cuh` |
| `include/tapid/model_format_hf_qwen.cuh` `src/tapid/model_format_hf_qwen.cu` | `models/model_assembly/qwen3_6_27b_dense/hf_format.{cuh,cu}` |
| `tests/tools/qwen36_real_weights/prefill_common.py` | `models/model_assembly/qwen3_6_27b_dense/prefill.py` |
| `python/tapid/phase5b/qwen27b.py` | `models/model_assembly/qwen3_6_27b_dense/qwen27b.py` |

### 3.2 tests

| old | new |
|---|---|
| `datablock_test` `workerop_test` `graph_builder_test` `graph_runtime_test` `group_runtime_test` `runtime_shape_test` `core_profile_test` `phase3_contracts` `phase3_decoder_contracts` `phase3_device_agent_contracts` `phase3_host_command_contracts` `phase4_contracts` (.cu) | `tests/ut/core/` |
| `sdk_dropin_{coord,layer_shape,sop,workerop}_test.cu` | `tests/ut/core/sdk/` |
| `expert_ffn_test.cu` `qwen27b_kernel_test.cu` `phase5b_step1_model_format_test.cu` | `tests/ut/models/` |
| 14 个 `*_contract*.sh` + `sdk_boundary_lint.sh` | `tests/ut/source_contracts/` |
| `python/tests/*.py` | `tests/ut/python/` |
| `tests/tools/qwen36_real_weights/test_qwen36_*.py` | `tests/ut/python/real_weights/` |
| `pipeline_test` `sop_test`+`sop_test_sops` `runtime_api_test` `denseweight_gpu_test` `wheel_e2e_test`+`wheel_e2e_sops` `movement_e2e_test` `coord_registry_test`+`coord_registry_runner` `ipc_e2e_runner` `phase3_e2e_runner` `phase4_e2e_runner` `tapid_e2e_harness.cuh` | `tests/st/core/` |
| `phase5a_step6p5_full_procedure_test.cu` `phase5a_step6p5_harness.cuh` `phase5a_step6p5_kernels/` | `tests/st/core/step6p5/` |
| `sop_gate_test.cu` | `tests/st/models/` |
| `python/tapid/bench/cases/*.py` | `tests/st/models/pipeline_cases/` |
| `qwen36_mlp_gate` `qwen36_mlp_stack_gate` `qwen36_mlp_pp_gate` `qwen36_pp_2card_check` `qwen36_pp_2card_full` `qwen36_prefill_reference` `qwen36_prefill_tapid` `qwen36_prefill_compare` (.py) + `README.md` `requirements.txt` `prompts.json` | `tests/st/real_weights/` |
| `include/models/golden_loader.cuh` | `tests/common/golden_loader.cuh` |
| `phase5a_step5_contracts.cu`（孤儿，保留，不接线） | `tests/ut/core/` |
| `issue142_pipeline_source_contracts.sh`（孤儿，保留，不接线） | `tests/ut/source_contracts/` |
| `examples/` | `docs/examples/` |
| `golden/tiny/` `golden/real/` | `tests/golden/tiny/` `tests/golden/real/` |

### 3.3 scripts

| old | new |
|---|---|
| `scripts/run_gates.sh` `kdev.sh` `sdev.sh` `pdev.sh` `gen_golden.py` `README.md` | 原地不动（一键式入口） |
| `scripts/bench/*` | `scripts/benchmark/` |
| `tests/tile_dyn_bench/op_body_bench.cu` | `scripts/benchmark/op_body_bench.cu` |
| `tests/tools/per_sop_profile.py` | `scripts/benchmark/per_sop_profile.py` |
| `qwen36_prefill_latency` `qwen36_pp_2card_benchmark` `qwen36_backoff_ceiling_sweep` `qwen36_prefill_core_profile` `qwen36_per_sop_profile` (.py) | `scripts/benchmark/`（去掉 `qwen36_` 前缀：`prefill_latency.py` 等） |
| `scripts/eplb_sim/` | `scripts/research/eplb_sim/` |

### 3.4 删除（已确认）

`ISSUE122_LATENCY_REPORT.md` `ISSUE130_POLL_BACKOFF_RESULTS.md` `scripts/phase4b_rename.pl` `python/tools/`（issue121 一次性探针）。git 历史里都还在。孤儿测试与 `examples/` 保留（见 §3.2）。

---

## 4. 迁移工具（所有搬家批次共用）

`scripts/migrate/relayout.py`：读 TSV 映射（`old_path<TAB>new_path`，目录项以 `/` 结尾），dry-run 默认，`--apply` 执行：

1. `git mv old new`（自动建父目录）
2. 改写所有 `#include "X"`：X 按当前 include 解析规则（`-Iinclude`、同目录相对、`-I.`）解析回旧文件路径，再按映射换成新 include 串：`include/` 下的新文件写成去掉 `include/` 前缀的串（`core/shared/config.cuh`），其余写成仓库根相对串（`models/workerop/common/thin_gemm.cuh`，靠 `-I.`）
3. 在 `Makefile`、`*.sh`、`*.py`、`README.md`、`scripts/README.md`、`Dockerfile` 里把旧路径字面量换成新路径（按最长前缀优先，词边界匹配）
4. 打印无法解析的 include 与残留旧路径，非零退出

在途分支（issue-151/152/153、#172 等）rebase 后跑同一个工具 + 同一份 TSV 就能修自己的新增 include——这是保留它到在途分支落地的唯一理由。

---

## 5. 分阶段执行

每个 Phase 结束：**编译门禁（记为 `VERIFY`）** → commit（message 写清验证了什么、什么还欠着）→ push。GPU 验证集中在 Checkpoint A（1c 后）和 Checkpoint B（全部完成后），用 `gpu run` 排队，不 reserve。

**`VERIFY`** = 控制者提供的节点校验脚本（仓库外，含节点路径所以不入库）：把 HEAD 推到 `wip/project-layout`，在 GPU 节点上（不占 GPU）`make clean` 后用 `make -k` 逐个编译 `run_gates.sh` GATES 表里的全部二进制 + `tapid tapid_test phase3/phase4/ipc e2e runner coord_registry_runner libtapid_py.so libtapid_profile_py.so sop_gate_profile_test core_profile_test graph_builder_test op_body_bench runtime_shape_test qwen27b_kernel_test`，再跑 CONTRACTS 表里全部源码契约、`test-contracts` 等 5 个 host 编译即跑的契约、`graph-builder-test runtime-shape-test group-runtime-test`，以及 pytest。判据：结果表与 base 基线（`…-baseline.md`）逐行对比，不许多出任何 FAIL。docker 不再作为门禁（mac 上模拟 amd64 太慢，节点有真 CUDA 13 + sm_89）。

### Phase 0 — 基线与清理

- [x] **0.1** 在 base `ed3d279` 上跑 `VERIFY`，结果表写进 `docs/superpowers/plans/2026-09-18-project-layout-baseline.md`（只写 target 与 ok/FAIL、首条错误，不写节点路径）。
- [x] **0.2** 删除 §3.4 的文件。`git grep` 确认活代码（Makefile / scripts / src / include / tests / python）无引用；docs 里的历史引用不管。
- [x] **0.3** `VERIFY`，对比基线 → commit `chore(layout): drop one-shot reports and probes` → push。

### Phase 1 — 容量归 core（第一处语义改动，布局不动）

- [x] **1.1** 新建 `include/capacity.cuh`（namespace `tapid::capacity`）：今天 `include/models/qwen36_27b_config.cuh` 的全部常量**数值逐字不变**，外加派生 `kMaxEdgesPerNode = kMaxStagesPerNode * kListGroupCap`（与 `qwen27b_capacity.cuh` 的定义一致）。文件头注释：这是 core 的编译期上限，模型在自己的 spec 里 static_assert 放得下。
- [x] **1.2** 全仓替换：`tapid::model_config::X` → `tapid::capacity::X`；`qwen27b::kMaxListsPerNode / kMaxStagesPerNode / kMaxRowGroups / kMaxEdgesPerNode` → `tapid::capacity::kMaxListsPerNode / kMaxStagesPerNode / kListGroupCap / kMaxEdgesPerNode`。涉及 core（`graph_builder.cuh` 30、`graph_instance.cuh` 4、`graph_orchestration.cu` 4、`device_agent.cu` 1、`tapid/worker_op.cuh`、`config.cuh` 注释）、模型（`qwen27b_contract.cuh` 7 处 `kWorkerSmemBytes`）、测试（`graph_builder_test.cu`、`graph_runtime_test.cu`、`datablock_test.cu`）。
- [x] **1.3** `git rm include/models/qwen36_27b_config.cuh include/models/qwen27b_capacity.cuh`；原先 include 它们的地方（`config.cuh`、`tapid/stage_tiling.cuh`、`graph_instance.cuh`、`qwen27b_contract.cuh`、测试）改 include `capacity.cuh`；`graph_orchestration.cuh` 删掉 `models/qwen27b_contract.cuh` 的 include，编不过就补 core/SDK 头（不许补 model 头）。`qwen27b_capacity.cuh` 里的 `static_assert(N_ROWS_BUFFER % ROW_DIM_PER_BLOCK == 0)` 挪进 `qwen27b_contract.cuh` §2。
- [x] **1.4** `device_agent.cu`：`WORKER_OP_MAX_SMEM_BYTES` → `tapid::capacity::kWorkerSmemBytes`，删 `#include "kernels/expert_ffn.cuh"`。在 `expert_ffn.cuh` 加 `static_assert(WORKER_OP_MAX_SMEM_BYTES == tapid::capacity::kWorkerSmemBytes, "omni_entry reserves kWorkerSmemBytes; the largest registered body must match it");`（今天两者都是 40960，`==` 保证发射配置 bit-identical）。
- [x] **1.5** 新契约 `tests/core_model_boundary.sh` + Makefile `test-core-model-boundary` + 加进 `run_gates.sh` CONTRACTS。检查 core 文件（`include/*.cuh include/tapid/*.cuh src/*.cu src/tapid/*.cu`，排除模型侧的 `include/tapid/thin_gemm.cuh`、`include/tapid/model_format_hf_qwen.cuh`、`src/tapid/model_format_hf_qwen.cu`；`src/kernels/`、`include/kernels/` 本来就不在范围内）里不出现 `#include "models/`、`#include "kernels/expert_ffn`、`qwen27b::`、`model_config`。先在 1.1 之前跑一次确认它 FAIL（证明能抓到），1.4 后 PASS。Phase 1c 会给它加词表规则。
- [x] **1.6** `VERIFY` → commit `refactor(core): capacity caps are core-owned; core no longer includes model headers` → push。

### Phase 1b — Tier-1 内建 kernel 改成注册派发（第二处语义改动，布局不动）

背景：`WorkerDispatch` 今天对 7 个 Tier-1 op 走 switch（签名 `(Job*, float* expert_head, ThreadLayout)`），其余走注册的 `TileCtx` body。`sops_builtin.cu` 给这 7 个 op 注册的是**只有描述符、body 为 nullptr** 的条目（`registries.cu` 见到 nullptr body 就跳过函数表）。

- [x] **1b.1** 逐个把 `src/kernels/{matrix_sum,elem_mul,gemm,softmax,activations}.cu` 改成 `__device__ bool XBody(tapid::TileCtx& ctx)`，**算术与循环顺序逐行不变**，只换取数来源：
  | 旧 | 新 |
  |---|---|
  | `job->output_{row,col}_{beg,end}` | `ctx.{row,col}_{beg,end}` |
  | `job->input_stride` / `output_stride` / `weight_stride` | `ctx.in_stride` / `ctx.out_stride` / `ctx.weight_stride` |
  | `JobInF32(job)` / `JobOutF32(job)` | `ctx.in(0)` / `ctx.out()` |
  | `expert_head`（= `s_j.wt[0]`，见 `workers.cu:293`） | `ctx.weight(0)` |
  | `job->inner_dim` / `active_cols` | `ctx.K` / `ctx.N` |

  每个 kernel 先 `grep -n 'job->' <file>`，出现表外字段就停下来报告，不自行发明映射。F32 守卫：body 开头 `if (ctx.in(0) == nullptr || ctx.out() == nullptr) return false;`，有权重的再加 `ctx.weight(0) == nullptr`——受守卫的访问器对非 F32 返回 nullptr，与今天 `tier1_f32` 为假时返回 false 等价。

  **TileCtx& ABI adaptation:** 公开 ABI 固定为 `WorkerBodyFn = bool (*)(TileCtx&)`，因此 body 使用可变引用而不是本节早期文字的 `const TileCtx&`。这些内建 body 不修改 `ctx`；全局 ABI 改动不在本 Phase 范围内。
- [x] **1b.2** 把 `sops_builtin.cu` 里 7 行 `REGISTER_WORKER_OP(..., nullptr, DESC)` 连同描述符常量搬进各自 kernel TU，body 指针换成 1b.1 的函数；`sops_builtin.cu` 只剩 3 个 `REGISTER_SOP`。
- [x] **1b.3** `func_registry.cuh`：删掉 switch 与 5 个 `kernels/*.cuh` include，`WorkerDispatch` 只剩注册派发分支（`WorkerBodyFor` → `BuildTileCtx` → `body(ctx)`）。更新文件头注释（"加一个 FuncType 需要改这里"的 5 步说明作废）以及 `worker_op.cuh:449`、`sop_registry.cuh:46`、`registries.cu:471` 里 "Tier-1 switch / D4.1" 的注释。
- [x] **1b.4** 重复注册：今天不链 `sops_builtin.cu` 的 target（`sop_test`、`sop_gate_test`、`libtapid_py.so`、`libtapid_profile_py.so`、`sop_gate_profile_test`、wheel、movement）都链 `src/kernels/*.cu`；1b.2 之后它们会拿到 7 条新注册。其中 `tests/sop_test_sops.cu:244` 自己也注册了 `FuncType::MatrixSum`，同 id 两条注册会被 registry 标成 duplicate、两条都失效。处理：在 `tests/sop_test_sops.cu` 加 constexpr 逐字段比较，证明它的 `MATRIX_SUM_DESC` 与 builtin 的 `EXPERT_ELEMENTWISE_DESC` 相同（缺省字段 `weight_extent`/`shape` 为 0 = `ByDimRule`/`Uniform`），然后删掉夹具的那条注册；不相同就停下来报告。
- [x] **1b.5** 查 `sop_test --unsupported`、`sdk_dropin_sop_test`、`graph_builder_test` 是否依赖"某个 Tier-1 op 在该二进制里未注册"。H9/H10 用局部描述符数组，不受影响。有依赖的改用一个测试段的未注册 FuncType。
- [x] **1b.6** `VERIFY` → commit `refactor(worker): builtin ops dispatch through the registry; drop the Tier-1 switch` → push。
- [x] **Checkpoint A 追加项**（由 Checkpoint B 的两侧全量 gate 覆盖：`pipeline` `sop` `sop_unsupported` `sop_gate` `wheel` `movement` `runtime_api` `step6p5` 与 phase3/phase4/ipc runner 在 head 与 base 上都跑过且计数一致；注意 gate 是通过/失败判定，逐字节相等只由 E2E 的 rel_rms 全等证明）（在 1c 之后统一跑）：1b 用到的 GPU gate：`pipeline`（Legacy MatrixSum）、`sop`、`sop_unsupported`、`sop_gate`、`wheel`、`movement`、`runtime_api`、`step6p5`，另外 `phase3-e2e`、`phase4-e2e`、`ipc-e2e` 各跑一次（它们用 MatrixSum/ElemMul/SiLU/Gemm/Softmax/GELU）。Legacy 输出必须与 base 逐字节一致。

### Phase 1c — 词表移出 core + 抽出 tools/（第三处语义改动，布局不动，目标 bit-identical）

所有 id 保持数值不变，所以二进制里的整数不变；改的只是"名字住在哪"。

- [x] **1c.1 tools/**：新建 `tools/thread_layout.cuh`（`struct ThreadLayout`）、`tools/tile_staging.cuh`（`TAPID_STAGE_UNROLL`、`StageTileU`、`StageTile`、`PrefetchedTile`、`PrefetchTile`、`CommitPrefetchedTile`、`AsyncStageBTile`、`WaitAsyncStage`，含原注释，原样剪切）、`tools/device_clock.cuh`（`TapidGlobalClockNs`、`TapidSmClock`）。`auxiliary.cuh` 改为 include 这三个（core 继续可见），自身只留 core 内部（PollBackoff、WorkerStatus*、DaemonStatus、`ShouldRun`、`LinearThreadLayout`、`BufferStatusToString`）。tools 头只许 include std/CUDA 与 `tools/`。Makefile：`INC_FLAGS += -I.`，`HEADERS` 覆盖 `tools/`。
- [x] **1c.2 模型只走 SDK**：`include/models/*.cuh`、`include/kernels/*.cuh`、`src/kernels/*.cu`、`include/tapid/thin_gemm.cuh`、`tests/qwen27b_ops/*`、`tests/qwen27b_sops/*` 里对 `config.cuh` / `buffer_types.cuh` / `auxiliary.cuh` / 任何非 `tapid/` core 头的 include，换成 `tapid/…` + `tools/…`。SDK 公共头缺的符号，在最贴切的 `tapid/*.cuh` 里显式导出，并在 commit message 里逐个列出。
- [x] **1c.3 FuncType**：core 的 `enum class FuncType : uint8_t` 去掉全部枚举项，注释写明 id 段（0–63 common + 测试，64+ 模型；`MAX_WORKER_OP` 上限不变）。新建 `include/kernels/op_ids.cuh`（Phase 3 搬到 `models/workerop/common/op_ids.cuh`）：`namespace common_op { inline constexpr FuncType MatrixSum{0}, ElemMul{1}, Gemm{2}, Softmax{3}, ReLU{4}, GELU{5}, SiLU{6}, GateUpSwiGLU{8}, Down{9}; }`；`StageTag{7}` 放进测试夹具公共头。全仓 `FuncType::X` → `common_op::X`（测试、`sops_builtin.cu`、`examples/` 也改，保持示例准确）。core 剩下的点名：`Job` 默认 `func_type{FuncType::MatrixSum}` → `FuncType{}`（同为 0）；其余两处见 1c.5、1c.6。
- [x] **1c.4 WeightRole**：core 只留 `enum class WeightRole : uint16_t { Invalid = UINT16_MAX };`。22 个角色按原数值挪走：qwen 角色 → `qwen27b_contract.cuh`（`namespace qwen27b::role`），`ExpertGate/Up/Down` → `op_ids.cuh`（`namespace common_role`）。`pyshim.cu` 的 ABI 表删掉角色项，python `tapid/bench/abi.py` 读取点改为从模型 python 常量取（`python/tapid/phase5b/qwen27b.py`，Phase 6 随它搬走）；ABI 表后续项若因删除而移位，同一 commit 里同步 `abi.py`，并跑 `test_bench_abi.py` / `test_protocol_abi.py`。
- [x] **1c.5 Softmax 整行 tile**：`registries.cu` `UniformPlan` 今天按 `stage->func == Softmax` 决定整行。改成由描述符决定——先查 `TileStrategyInput` 能否拿到该 stage 的 `KernelDescriptor`，再枚举**所有**已注册描述符里 `shape == RowReduce` 的 op 与**所有** SOP 里用这些 op 且 stage shape 为 `Uniform` 的地方，证明新条件与旧条件选中的 (op, stage) 集合完全相同。证明不了就停下来报告（可能需要给 `KernelDescriptor` 加显式位，那是 SDK 改动，要用户点头）。
- [x] **1c.6 BlockClass / Legacy 路径（已调查，用户选方案 C，2026-09-19）**：调查结论——非 program 路径（`set_pipeline` / `update_directive` → `PipelineDescriptor`）**从不查询已注册 SOP**，node 0 只是标签（图只读 `group_count`），它的"配方"本来就内联在 core（`BuildPipelineGraph` 的 `SOP{}` + JobIssuer 的 SingleSink / RoutedExpert / `DefaultStageTiling` 默认值）；MatrixSum 只经两个 core 默认值漏进来：`device_agent.cu:925-938` 的默认 pipeline 与 `scheduler_daemons.cu:2502-2505` 读 `DataBlock.func_type`（默认 MatrixSum）的兜底。生产路径（pyshim / Qwen E2E）不走它。改动：
  1. `pipeline_validate.cuh:33-37` 删 Legacy/TestA/TestB 硬编码，改为 `return SopRegistered(k)`（或等价的注册查询）。
  2. `BlockClass` 去掉枚举名（与 FuncType 同样变成不透明 id，数值 0/1/2 由注册方命名：builtin SOP 在 `sops_builtin.cu` 里用本地常量，测试在夹具里）；`buffer_types.cuh:759` 的 `block_class{Legacy}` 默认改为 `BlockClass{}`。
  3. `device_agent.cu` 默认 pipeline 改为 `n_stages = 0`（不点名任何 op）。
  4. 删 `DataBlock.func_type` 字段及 `scheduler_daemons.cu:2502-2505` 的兜底（还有 `directive_type` 若同样只服务兜底，一并删；先 grep 全部读写点）。
  5. **既无 program 也无 pipeline 时 submit 直接拒绝并报错**（用户决定）：在 host 侧 submit / feed 入口检查 `ProgramLoaded() || pipeline.n_stages > 0`，否则返回明确错误码；今天这种 token 会卡在 `pc = INVALID_PC` 永不被捡起。
  6. 依赖默认 pipeline 的测试在 setup 里显式 `set_pipeline({common_op::MatrixSum ...})`：pipeline_test B6、coord 的 expertshare-full-house / baton-authoritative / request-baton-authoritative / direct-write-large-copy、phase4 hotspot-threshold、ipc submit-fetch / concurrent / update-directive、`tapid_test` 自检（`src/main.cu:54` → `io_interface.cu:609`）。改写 sop_test H5/H5b（"合法但无 SOP 的 kind"不再能装载）。
  7. 另一处 core 点名 op：`scheduler_daemons.cu:3291` 的 `FuncType::Down`——查清用途，改成描述符/SOP 驱动或删除，不许保留具体 op 名。
  重跑：`pipeline` `sop` `sop_unsupported` `coord` `runtime_api` `step6p5` `sop_gate` + phase3 / phase4 / ipc e2e + `tapid_test` + CONTRACTS + `test_protocol_abi.py`。
- [x] **1c.7 lint**：`sdk_boundary_lint.sh` 加模型侧规则（上面 1c.2 那些路径只许 include `tapid/`、`tools/`、`models/`、`kernels/`、同目录头、std/CUDA）与 tools 规则（只许 std/CUDA/`tools/`）；`core_model_boundary.sh` 加词表规则（core 文件不出现 `common_op::`、`common_role::`、`qwen27b::`、`FuncType::[A-Z]`、`WeightRole::` 除 `Invalid`）。每条规则都先造一个违例确认 FAIL，再恢复。
- [x] **1c.8** 每个子项各一个 commit，各自 `VERIFY` 后 push。
- [x] **Checkpoint A（GPU，`gpu run` 排队，不 reserve）**：1c 全部完成后一起跑：Phase 1b 末尾列的 gate + `phase3-e2e` `phase4-e2e` `ipc-e2e` + E2E 4/32/64/1024 tok 与 base 对拍，要求 bit-identical、时延在噪声内。

### Phase 2 — core 搬家

- [x] **2.1** 写 `scripts/migrate/relayout.py`（§4）+ 单测 `scripts/migrate/test_relayout.py`（临时目录里造 3 个文件 + 1 个 Makefile，断言 include 改写、路径改写、未解析报错）。
- [x] **2.2** 写 `scripts/migrate/p2_core.tsv`（§2 归属表的每一行；`src/tapid/{tapid_runtime,tapid_layer_shape,pyshim}.cu` → `src/core/host_side/`；`src/{main,tapid_main}.cu` → `src/core/apps/`）。
- [x] **2.3** `relayout.py p2_core.tsv` dry-run，检查输出无未解析项 → `--apply`。
- [x] **2.4** Makefile：`CU_SRCS`/`KERNEL_SRCS` 改为 `CORE_SRCS := $(wildcard src/core/shared/*.cu src/core/host_side/*.cu src/core/device_side/*/*.cu)`，入口 `src/core/apps/*.cu` 单列；`vpath %.cu` 目录表、各 `$(BUILD_DIR)/%.o: <dir>/%.cu` 规则、`LIB_CU_OBJS`、`test-daemon-layout` 的 grep 路径全部更新。`src/core/host_side/pyshim.cu`、`tapid_runtime.cu`、`tapid_layer_shape.cu` 必须**排除**在 `CORE_SRCS` 外（今天它们在 `src/tapid/` 正是为了不被通配进其他 target）。
- [x] **2.5** `sdk_boundary_lint.sh`：私有头黑名单正则换成一条规则——drop-in TU 不得 include `core/`。
- [x] **2.6** `VERIFY`（全部源码契约的路径由 relayout 改写，逐个确认 PASS）→ commit `refactor(layout): move core into include/core and src/core (host_side / device_side)` → push。

### Phase 3 — models 搬家

- [x] **3.1** `scripts/migrate/p3_models.tsv`（§3.1）→ dry-run → `--apply`。
- [x] **3.2** Makefile：`MODEL ?= qwen3_6_27b_dense`；`INC_FLAGS := -Iinclude -I.`；`QWEN27B_KERNEL_SRCS` → `MODEL_WORKEROP_SRCS := $(wildcard models/workerop/common/*.cu models/workerop/$(MODEL)/*.cu)`；`QWEN27B_SOP_SRCS` → `MODEL_SOP_SRCS := $(wildcard models/sop/common/*.cu models/sop/$(MODEL)/*.cu)`；`hf_format.cu` 进 model_format 测试的源列表。原来所有 lib 集合里的 `$(KERNEL_SRCS)` 换成 `$(COMMON_WORKEROP_SRCS)`（`models/workerop/common/*.cu`），原来含 `sops_builtin.cu` 的集合改含 `models/sop/common/builtin_sops.cu`，各 target 的链接集合保持与搬家前一一对应。
- [x] **3.2b** `HEADERS := $(shell find $(INC_DIR) -name '*.cuh' -o -name '*.h')` 扩到 `include models tests/common`——否则单次编译的 gate 二进制在 model 头改动后不会重建（Makefile 注释里写过这个"跑的是没编的代码"陷阱）。
- [x] **3.3** `sdk_boundary_lint --extra-dropin-dir` 改为 `models/workerop models/sop`；允许 models 内部互相 include `models/…` 与 `tools/…`，禁止 include `core/`。
- [x] **3.4** `VERIFY` → commit `refactor(layout): move WorkerOPs, SOPs and model spec into models/` → push。

### Phase 4 — tests 重排（ut / st）+ golden

- [x] **4.1** `scripts/migrate/p4_tests.tsv`（§3.2 的 C++/sh/golden 部分）→ dry-run → `--apply`。
- [x] **4.2** Makefile 测试规则、`vpath`、`run_gates.sh` 路径、`Dockerfile` target 列表更新；`.gitignore` 的 `golden/real/*` 规则整体改成 `tests/golden/real/*`。
- [x] **4.3** `scripts/gen_golden.py` 默认输出目录、`kdev.sh --goldens`、真权重工具的 `--reference-dir` 默认值改到 `tests/golden/`。
- [x] **4.4** 节点迁移说明写进 `tests/golden/real/README.md`：节点上 gitignored 的大文件不随 git 走，需要执行 `mv golden/real/* tests/golden/real/`（**不要** `git clean -x`，会删掉它们）。
- [x] **4.5** `VERIFY` → commit → push。

### Phase 5 — scripts 重排 + tests/tools 拆分

- [x] **5.1** `scripts/migrate/p5_scripts.tsv`（§3.3 + §3.2 里 `tests/tools` 的 real_weights 部分 + `prefill_common.py` → `models/model_assembly/…/prefill.py`）→ dry-run → `--apply`。
- [x] **5.2** 被拆开的 python 原来是同目录 import（`from prefill_common import …`）。给 `models/`、`models/model_assembly/`、`models/model_assembly/qwen3_6_27b_dense/` 加空 `__init__.py`，调用方改为 `from models.model_assembly.qwen3_6_27b_dense import prefill`；benchmark / st 脚本开头只做一件事：把仓库根和 `python/` 放进 `sys.path`。在节点上对每个脚本跑 `--help` 确认 import 通。
- [x] **5.3** Makefile `op-body-bench` 源路径 → `scripts/benchmark/op_body_bench.cu`。
- [x] **5.4** `VERIFY` + `python3 -m pytest -q tests/ut/python/real_weights` → commit → push。

### Phase 6 — python 重排

- [x] **6.1** `python/tapid/bench/cases/*.py` → `tests/st/models/pipeline_cases/`；相对 import（`from ..case import Case`）改为绝对 import（`from tapid.bench.case import Case`），同目录互引保留相对。
- [x] **6.2** `tapid/bench/runner.py` 的 `discover()`：从写死的包名 `tapid.bench.cases` 改为按目录发现，默认 `tests/st/models/pipeline_cases`，`--cases-dir` 可覆盖；`pdev.sh` 传默认目录。
- [x] **6.3** `python/tests/*` → `tests/ut/python/`；加 `tests/ut/python/conftest.py` 把 `python/` 放进 `sys.path`；`run_gates.sh` CONTRACTS 段加 `python3 -m pytest -q tests/ut/python`（不需要 GPU 的部分；需要 `.so` 的用例已有 skip 逻辑，逐个确认）。
- [x] **6.4** `python/tapid/phase5b/qwen27b.py` → `models/model_assembly/…/qwen27b.py`，更新 importers；`phase5b/` 其余（golden 生成与参考 harness）暂留。
- [x] **6.5** `VERIFY` → commit → push。

### Phase 7 — 文档

- [x] **7.1** `docs/PATH_MIGRATION.md`：由 `git diff --name-status -M ed3d279..HEAD` 生成的 old → new 全表。历史文档（milestone / superpowers / results）不改，以此表为准。
- [x] **7.2** 重写 `README.md` 的 "File Structure" 与 "Build/Tests" 两节、`scripts/README.md` 的源码→二进制矩阵、各 `models/*/README.md`（一段话：放什么、怎么加一个新 op/SOP/模型）。补 `tools/README.md`、`tests/README.md`。
- [x] **7.3** commit → push。

### Phase 8 — 验收

- [x] **Checkpoint B（GPU，节点）**（09-20 通过：head ALL GATES PASS 20/20、E2E 四种 token 数 bit-identical、kdev/sdev/pdev 各一例 PASS；`pdev` 首轮暴露的 PYTHONPATH 回归已在 2f40971 修复）：`scripts/run_gates.sh` 全量（4 卡）；E2E 4/32/64/1024 tok 与 base 同一次 reservation 对拍，bit-identical；`pdev.sh` / `sdev.sh` / `kdev.sh` 各跑一个 case。
- [ ] 开 PR → squash merge。之后提醒在途分支用 `scripts/migrate/relayout.py` + 各 TSV rebase；全部落地后删 `scripts/migrate/`。

---

## 6. 已确认的决定（2026-09-18）

1. Tier-1 内建 kernel → `models/workerop/common/`，本分支内改成注册派发（Phase 1b），不另开 PR
2. `python/tapid/` 保留在顶层 `python/`（Python SDK，属 core 的 host 侧）
3. `golden/` → `tests/golden/`（节点上手动 mv 一次）
4. 模型目录名 `qwen3_6_27b_dense`
5. 删除：顶层 ISSUE 报告、`phase4b_rename.pl`、`python/tools/issue121_*`；孤儿测试与 `examples/` 保留（搬进 tests / docs/examples）
6. `include/`、`src/` 保持单数
7. **依赖准则**（用户 2026-09-18）：core 绝不引用外部代码；模型不引用 core 内部，WorkerOP / SOP 只经 SDK 注册；双方都需要的叶子代码放顶层 `tools/`
8. 容量上限归 core（不再按模型 -I 选头文件）
9. Legacy / 非 program 路径：方案 C（保留路径，清掉 core 默认值），无 program 无 pipeline 的 submit 拒绝并报错

## 7. 风险

- **在途分支冲突**：纯 `git mv` 的 rename 检测相似度 >95%，rebase 基本能自动跟；冲突集中在 include 行与 Makefile。所以每批搬家与内容修改尽量放同一个 commit 且内容改动只限 include/路径。
- **vpath 基名冲突**：Makefile 用 `vpath` 按基名找源文件，基名必须全仓唯一；relayout 工具在 apply 前检查新增目录下的基名冲突。
- **节点上的 gitignored 数据**：`golden/real/` 搬家后旧路径的数据不会自己过去（Task 4.4）。
- **Phase 1b 的链接集合变化**：原本不链 `sops_builtin.cu` 的 target 会多出 7 个已注册 op，这改变了这些二进制的"可用 op 集合"，靠 1b.4/1b.5 把依赖找全。
- **编译 ≠ 行为**：`VERIFY` 只证明编译与静态契约；行为只能靠 Checkpoint A/B。

## 8. 进度记录

每个步骤完成（commit + 验证）后立即在此追加一行，不等整段做完。`VERIFY` 标签对应节点上的一次编译门禁运行；判据见 `2026-09-18-project-layout-baseline.md`。

**当前状态（09-20 09:45，Phase 7 完成，待开 PR）**：

- **分支**：`refactor/project-layout`（worktree `.worktrees/project-layout`），已 rebase 到 dev `47b828e`，HEAD `70768ee`。旧头备份在本地分支 `backup/layout-pre-rebase`。
- **已完成并验证**：Phase 0/1/1b/1c、Checkpoint A、Phase 2（core）、3（models）、4（tests ut/st + golden）、5（scripts/benchmark + real_weights + prefill 进 models）、6（pipeline cases、python 单测、qwen27b 角色常量进 models、pytest 接入 run_gates）、**7（文档）**。每个 Phase 都过了节点编译门禁（最后一次 `p6fix`：33/33 ok、25+ 项契约全 PASS、pytest 8 failed/166 passed 且 8 个失败 = deselect 名单）。
- **Checkpoint B（代码冻结于 `f046612`）**：4 卡 `run_gates` 全量 head ALL GATES PASS（20/20）+ base 同样通过；phase3 15/0、phase4 40/40、ipc head 29/0；`tapid_test` 自检两侧 err=0；1 卡真权重 E2E 四种 token 数 **bit-identical across every cell: True**；`kdev`/`sdev`/`pdev` 三个开发循环各一例 PASS（pdev 首轮的 PYTHONPATH 回归已由 `2f40971` 修复并加回归测试）。
- **Phase 7 收尾（本次）**：
  - 复核 `2f40971` 扫进的三份文档：`docs/PATH_MIGRATION.md` 分组与 TSV / `git diff --name-status -M` 逐条核对（doc 正确，TSV 的少数 old-path 是 per-phase 中间态，非缺陷）；`README.md` / `scripts/README.md` 里每个路径 `test -e`。
  - 修复文档缺陷：`scripts/README.md` 6 处残留旧路径（`models/golden_loader.cuh`→`tests/common/golden_loader.cuh`、`kernels/op_ids.cuh`→`models/workerop/common/op_ids.cuh`）与 pyshim `-D` 集描述（补 `-DTAPID_TEST_TOKEN_BUFFERS=2`）；`README.md` 两处 `doc/`→`docs/` 断链。
  - 7.4 新建 `models/{,workerop,sop,model_assembly}/README.md`、`tests/README.md`、`tools/README.md`。
  - 7.5 残留检查揪出 `examples/` 未搬到 `docs/examples/`（计划 §2/§3.2/§6.5 明确要搬，P4 漏了）→ `ebbd2c2` 纯改名（不参与构建，无 target 引用），并把 `phase1c6_node_ids_contract.sh` 的扫描路径指向新位置。本地 `core_model_boundary.sh` / `sdk_boundary_lint.sh --self-test` / `phase1c6_node_ids_contract.sh` 均 PASS。
  - `git diff --stat f046612..HEAD` = 文档 + pdev 修复（`2f40971`）+ `examples/` 纯改名（`ebbd2c2`，不参与构建，无需重跑 Checkpoint B）。
- **剩余**：PR 已开 → **#175**（`refactor/project-layout` → `vllm_qwen3-6-27B_dev`，squash）。合入后提醒在途分支用 `scripts/migrate/relayout.py` + 各 TSV（p2_core→p6_python 顺序）rebase，全部落地后删 `scripts/migrate/`。
- **节点注意**：GPU 一律 `gpu run`，不要 `gpu reserve`；旧 `golden/real/*` 在搬家后不再被 gitignore，`git clean -fd` 会删，编译门禁脚本已在 clean 前先 `cp -an` 到 `tests/golden/real/`。

| 日期 | 步骤 | commit | 验证 | 备注 |
|---|---|---|---|---|
| 09-18 | 计划与决定 | e358161 fec6a88 f833859 bb98694 376fd8f | — | 计划；Tier-1 搬 models、golden → tests/golden、`qwen3_6_27b_dense`；编译门禁改在节点；依赖准则（core 不引用外部，模型只走 SDK，叶子代码进 `tools/`）→ 新增 Phase 1c；Legacy 路径选方案 C，空载 submit 报错 |
| 09-18 | P0 基线与清理 | eadae78 | VERIFY `base` / `p0`：33/33 ok，契约全 PASS，pytest 6 failed / 119 passed（6 个既有失败） | 删 ISSUE122/130 报告、`phase4b_rename.pl`、`python/tools/`；spec ✅ |
| 09-18 | P1 容量归 core | 7790e2b a621d5b | VERIFY `p1` / `p1fix` 与基线一致 | `include/capacity.cuh`；`core_model_boundary.sh` 契约（RED 48 处 → 0）；spec ✅，质量评审 4 项小修已落 |
| 09-19 | P1b Tier-1 走注册派发 | e27999b 495ab00 73e961d | VERIFY `p1b` 与基线一致 | 删 switch 与 `expert_head`；夹具重复的 MatrixSum 描述符逐字段证等价后删除（重复注册会让 `InitRegistries` 整体失败）；首轮 spec 评审因限流中断，09-19 补跑 ✅（7 个 kernel 逐行等价、F32 守卫等价、每个 id 恰好一次注册） |
| 09-19 | P1c.1 抽出 tools/ | 82c784b 883a23a 6370b7e | spec ✅ 质量 ✅；节点编译并入 `p1c5` | `tools/thread_layout.cuh` `tile_staging.cuh` `device_clock.cuh` |
| 09-19 | P1c.2 模型只依赖 SDK + tools | a1921e7 | spec ✅ 质量 ✅；节点编译并入 `p1c5` | 44 个文件、10 个私有 include 归零，无 include 环 |
| 09-19 | P1c.3 FuncType 词表出 core | eb7dfc2 fcded11 3ba5bdc da11f40 | spec ✅ 质量 ✅；节点编译并入 `p1c5` | core 只留不透明 `FuncType`；common/test 词表数值不变；id 头为叶子头 |
| 09-19 | P1c.4 WeightRole 出 core | b8e8986 9fd6221 952fa2e | spec ✅ 质量 ✅；节点编译并入 `p1c5` | core 只剩 `WeightRole::Invalid`；pyshim ABI 表 40 → 21 项；python 用 `QWEN27B_ROLE_*`；`tapid.bench.abi` 不再拉 torch |
| 09-19 | 流程备注 | — | — | P1c.1–1c.4 在另一会话完成，没跑节点编译就推到了 origin；由 `p1c5` 统一补验 |
| 09-19 | P1c.5 Softmax 特判 → 描述符 shape | 6ffcb34 | VERIFY `p1c5`（首次覆盖 1c.1–1c.5）：33/33 ok；pytest 6 failed / 123 passed（同 6 个既有失败，+4 新测试）；**graph-builder-test FAIL** | `UniformPlan` 按 `desc->shape == RowReduce` 取整行；等价审计：夹具里无 RowReduce 描述符，host pipeline 只有 Softmax 走 Uniform。回归原因：该 commit 把 `sops_builtin.cu` 链进 graph_builder_test，`TestEveryDynamicQwenSopDrainsAtAcceptanceRows` 遍历到不声明 `tile_k` 的 Legacy/TestA/TestB SOP；`phase1c5` 契约未接入 CONTRACTS |
| 09-19 | P1c.5 修复 + 评审 | 577a69c | VERIFY `p1c5fix2`：33/33 ok，全部契约与 host 检查 PASS（含 graph-builder-test、phase1c5 契约），pytest 6 failed / 123 passed；spec ✅，质量 ✅ 不阻塞 | drain 扫描按 `qwen27b_` 注册名限定（断言 14 个）；契约接入 CONTRACTS。**已知行为差异**：只在合成组合（RowReduce 描述符的 op 配 Uniform stage，如单测里的 RmsNorm）上从 128 列变为整行，该测试期望 4→1；已注册 SOP 与测试里的 host pipeline 全部等价 |
| 09-19 | P1c.6a Down 特判 → 描述符 | b9b23b9 | VERIFY `p1c6a`：33/33 ok，全部契约/host 检查 PASS，pytest 6 failed / 123 passed；控制者审 diff ✅ | `KernelDescriptor` 末尾新增 `expert_matrix_base`（RoutedExpert 打包矩阵起点，Down=2，其余 0），JobIssuer 统一按 `(base + wi) * stride` 取址，地址不变；注册期拒绝非 RoutedExpert SOP 使用非零 base（唯一用 Down 的 SOP 是 RoutedExpert）；scheduler_daemons 不再 include op_ids |
| 09-19 | P1c.6b Legacy/default pipeline 方案 C | d5972b8 8073010 d816f0e 03837d4 4ac71fc 98b4466 7eb2699 | 本地 contracts / boundary lint 全 PASS，pytest 14 passed / 7 skipped；spec ✅，质量 ✅；节点 VERIFY 由 `p1c7` 补验 ✅ | `BlockClass` 变为 opaque，builtin/test node id 各自局部命名；删除 DataBlock 的 op fallback；core 默认 pipeline 为空，无 plan 的 host/IPC/pyshim/runtime submit 明确拒绝；依赖旧默认的测试与移到 `tests/tapid_test_main.cu` 的自检显式安装 MatrixSum；typed/untyped IPC 与两个 shim 分支均有契约覆盖 |
| 09-19 | P1c.7 边界 lint 自动化 | 1a00921 7529ed3 | VERIFY `p1c7`（覆盖 1c.6b + 1c.7）：33/33 ok，25 项契约/host 检查全 PASS，pytest 6 failed / 125 passed（同 6 个既有失败）；控制者注入复验 ✅ | 两个 lint 共用标准库 tokenizer `tests/cpp_boundary_parser.py`，扫描 include/models、include/kernels、src/kernels、tools/；首轮 spec 实测出 4 类绕过（尖括号项目头、递归子目录、`#include /*c*/`、`common_op /**/ ::`）已修；复验注入：模型侧尖括号 include core 私有头、core 尖括号 include 模型头、tools include SDK 均 FAIL，两个 `--self-test` 通过 |
| 09-19 | 流程备注 | — | — | 1c.6b / 1c.7 在另一会话完成（1c.6b 首个实现子代理限流中断后由其接续），本地提交未推 origin，由 `p1c7` 统一补验后推送 |
| 09-19 | Checkpoint A（部分） | 被测 7529ed3（节点冻结目录） | **E2E A/B（1 卡，2 轮）：bit-identical ✅**（4 种 token 数 rel_rms 与 base 完全一致）；ckA vs base 中位数 4/32/64/1024 tok = 0.1122/0.4180/0.8006/6.673 vs 0.1129/0.4192/0.8033/6.698 s（持平或略快）。4 卡 gates：17/20 PASS；phase3（15/15）、phase4（40/40）e2e 与 base 一致；ipc 的 `set-pipeline 3-stage InvalidPayload` 在 base 上同样失败（既有）；`tapid_test` 自检 45 s 两侧均无错误 | 未过：`graph_runtime`（1c.5 的测试回归，见下行）、`movement` T3.2b–f 5 FAIL、`coord` granter-urgency-serving FAIL（已知 flaky）——两者 base 对照与 head 重跑已用 `gpu run` 排队 |
| 09-19 | P2.1 迁移工具 | cf39ba4 | 14 个单测通过（pytest + unittest）；对真仓库 dry-run 无改动 | `scripts/migrate/relayout.py`：按 TSV 映射 `git mv`，模拟 nvcc 搜索顺序改写 `#include`，改写 Makefile/sh/py/README 路径字面量（不动 docs/），校验 `.cu` 基名唯一，事后复核所有 include 仍解析到同一文件 |
| 09-19 | 1c.5 测试回归修复 | 15ee005 | VERIFY `p1c5test`：33/33 ok，全部契约/host 检查 PASS，pytest 6 failed / 125 passed；graph_runtime 需 GPU，已排队 | graph_runtime_test / graph_builder_test 的合成 SOP 把 RmsNorm（RowReduce 描述符）放进 Uniform stage，1c.5 后变整行 tile；改用测试本地 Identity+Uniform op（id 126），恢复原断言（graph_builder_test 的 4 列组断言恢复，撤销 577a69c 的 4→1 削弱） |
| 09-19 | P2 core 搬家 | d980412 | VERIFY `p2`：33/33 ok，25 项契约/host 检查 PASS，pytest 6 failed / 125 passed；33 个 target 搬家前后 `make -n` 链接集合逐一比对完全一致 | 37 个文件 → `include/core/{shared,host_side,device_side/{daemon,worker}}` 与 `src/core/{…,apps}`；176 处 include + 218 处路径字面量改写，31 处注释手工修；pyshim / tapid_runtime / tapid_layer_shape 仍排除在 core 通配外；lint 递归扫描 `include/core/**` `src/core/**`，模型侧禁止 include `core/`。**工具缺陷**：字面量改写误改了 `scripts/migrate/test_relayout.py` 自身夹具（已手工恢复），后续批次需先让工具跳过 `scripts/migrate/` |
| 09-19 | Checkpoint A（续） | 15ee005（graph_runtime）/ ed3d279（base 对照） | graph_runtime + group_runtime GPU 复跑 ALL PASS（8/0、3/0）；base 上 movement 同样 T3.2b–f 5 FAIL（**既有，非回归**）；coord 在 base 15 例全 PASS，head 的 granter-urgency-serving FAIL 待 head 两次重跑判定 | — |
| 09-19 | **Checkpoint A 结论：无回归** | 7529ed3 vs ed3d279 | E2E bit-identical、时延持平；gate 上剩余失败全部在 base 复现：movement T3.2b–f 5 FAIL（确定性，base 同）；ipc `set-pipeline 3-stage InvalidPayload`（base 同）；coord `granter-urgency-serving`（base 8 次失败 6 次，head 8/8，高频 flaky）；coord ExpertShare 拆除竞态（`staled=1 canceled=1 torn_down=0`，CANCELED→EMPTY 清理依赖 provider arm 的 baton，偶发缺失并因 FIFO head 连带后续用例；base 9 次 1 次、head 11 次 1 次） | 交替 A/B 8 轮定性（`coord_registry_test` 直接跑）。这几项是 dev 上的既有问题，不在本分支范围，另行跟进 |
| 09-19 | P3 models 搬家 | 5a6f35b fcc179c | VERIFY `p3`：33/33 ok，全部契约/host 检查 PASS，pytest 6 failed / 125 passed；33 个 target 链接集合等价（映射 2 个改名基名） | 48 个 rename → `models/{workerop,sop}/{common,qwen3_6_27b_dense}`、`models/model_assembly/qwen3_6_27b_dense/{model_spec.cuh,hf_format.*}`、`tests/common/golden_loader.cuh`；Makefile 引入 `MODEL ?= qwen3_6_27b_dense`、`COMMON_WORKEROP_SRCS`、`MODEL_WORKEROP_SRCS`、`MODEL_SOP_SRCS`；lint 模型侧改为递归扫描 `models/**`，扩大后揪出 `hf_format.cuh` 直接 include core `buffer_types.cuh` 的旧泄漏，已改走 `tapid/weights.cuh`；迁移工具不再改写 `scripts/migrate/` 自身 |
| 09-19 | P4 tests ut/st + golden（**进行中**） | 未提交（`scripts/migrate/p4_tests.tsv`） | 未验证 | 89 个文件已 `git mv` 到 `tests/{ut/{core,core/sdk,models,source_contracts},st/{core,core/step6p5,models},golden}`，`.gitignore` 的 golden/real 规则已迁；实现子代理在 Makefile（vpath / 模式规则）途中限流中断。待办：确认 Makefile 与 33 个 target 链接集合等价、10 个契约脚本改用 git toplevel 定位仓库根、golden 路径拼接点、`tests/golden/real/README.md` 迁移说明、VERIFY |
| 09-19 | 旁路：movement + ipc 修复 | 分支 `codex/fix-movement-ipc-gates`：2290693 f3728c6（基于 ed3d279） | GPU：movement `25 passed, 0 failed, 1 blocked`（T3.3b 预期 BLOCKED）；ipc 全绿（据修复会话报告，节点上未留日志）；独立复审通过 | movement：cohort emit 复用发射 stage 的 tiling；ipc：e2e 的 3-stage pipeline 按当前 shape 契约构造（测试侧问题）。待合入 dev，再 rebase 进本分支 |
| 09-19 | 旁路：coord 拆除竞态修复（**待验证**） | 分支 `codex/fix-coord-teardown-race`：3e6ca2a … 8d21fc8（8 个 commit，基于 ed3d279） | f0aa5d7 时直接跑 10/10 通过，但 `run_gates` 高负载下 3 FAIL；7af953b 单跑 16/16 通过；**最终 8d21fc8 已编译、未跑** | 三层原因：① CANCELED 回收不校验 FIFO head 就 head++（乱序回收会跳过更老请求）→ 按 FIFO 顺序回收；② readiness baton 非原子消费会丢唤醒 → 原子消费；③ requester 在 provider 已写 CR_CANCELED 后仍无条件写 CR_STALED，终态倒退、永久堵住 FIFO head → 先发布 STALED 再允许 provider revoke，且 STALED 转换单调。另把 urgency / 拆除用例的观测改为确定性（设备侧批量发布 + 超时转储）。待办：`run_gates` 口径连续 10 轮 + 直跑 10 轮 |
| 09-20 | P4 tests ut/st + golden | dc0cd41 | VERIFY `p4`：33/33 ok，全部契约/host 检查 PASS，pytest 6 failed / 125 passed（同 6 个既有失败）；33 个 target `make -n` 链接集合按基名完全一致；本地 16 个契约 target + 两个 `--self-test` PASS，异 cwd 运行 PASS | 89 个 rename（`p4_tests.tsv`）；Makefile 平铺规则 `tests/%.cu` → `tests/st/core/%.cu` + `tests/ut/models/%.cu`；10 个契约脚本用 `git rev-parse --show-toplevel` 找仓库根；golden 路径全改 `tests/golden`，README 写明旧数据 `mv`。**评审发现并修复**：实现子代理为 `sdk_dropin_layer_shape_test.cu` 的根相对 fixture include 加的 `tests/*` 豁免对 `models/` 也生效、且不检查 fixture 头自身 → 改为只允许 `tests/` 下 TU，并对 fixture 头递归做同一检查；self-test 新增两个反例，变异注入（去掉任一检查）均被 self-test 抓到 |
| 09-20 | 旁路：coord 竞态修复 GPU 验收 ✅ | `codex/fix-coord-teardown-race` 8d21fc8 | `gpu run --gpus 4`：`run_gates --only coord` **10/10 PASS**（每轮 16 例，含 granter-urgency-serving；loadavg 9–48）+ `coord_registry_test 0 1 2 3 --all` 直跑 **10/10 PASS**（16/16） | 日志在节点 coord-race-verify 目录。本次 loadavg 多在 10 左右，第 10 轮为 48；此前 f0aa5d7 在 run_gates 下的 3 FAIL 发生时 loadavg 为 21–26，与本次同量级，所以本次是在可比负载下的通过 |
| 09-20 | 旁路：movement + ipc 复验 ✅ | `codex/fix-movement-ipc-gates` f3728c6 | 同一 reservation：`ipc_e2e_runner 0 1 2 3 --all` rc=0，26 PASS / 0 FAIL（补落盘日志）；`run_gates --only movement` 25 passed / 0 failed / 1 blocked | 两个旁路分支均待用户决定是否合入 dev |
| 09-20 | 旁路修复合入 dev | #173 e901358、#174 47b828e | 用户批准；两分支无共同文件 | dev 现为 47b828e；Checkpoint B 的 base 臂改用 47b828e（movement/ipc/coord 在 base 上应已全绿） |
| 09-20 | P5 scripts / benchmark / real_weights | 737b489 | VERIFY `p5`：33/33 ok，全部契约/host 检查 PASS，pytest python/tests 6 failed / 125 passed，tests/ut/python 2 failed / 41 passed；33 个 target 链接集合一致；节点上 15 个 argparse 脚本从 /tmp `--help` 全通（`profint_report.py` 无 argparse，本来如此） | `p5_scripts.tsv` 55 项；`qwen36_per_sop_profile.py` → `prefill_per_sop_profile.py`（避免与 `per_sop_profile.py` 撞名）；每个脚本一段幂等 sys.path 引导，去掉 `from . import` 回退；shell 用 `PYTHONPATH=python:tests/st/real_weights:.`。real_weights 的 2 个失败（`test_pyshim_concurrency_build_capacity_is_60_over_15`、`test_full_attention_uses_transformers_sigmoid_output_gate`）搬家前本地即失败，节点同；节点 base 树为 6 failed。**评审修正**：子代理把 `tests` 影子测试改成 `-c` + cwd=仓库根的 `models` 影子，必然通过；改为从无关 cwd 以 `--help` 跑一个 gate 和一个 benchmark、PYTHONPATH 首位放会 raise 的 `models` 包，引导改成 append 的变异被抓到 |
| 09-20 | rebase 到 dev 47b828e | 76a80ee（旧头备份为本地分支 `backup/layout-pre-rebase`） | VERIFY `p5rb`：33/33 ok，全部契约/host 检查 PASS，pytest python/tests 6 failed / 125 passed，tests/ut/python 2 failed / 41 passed | 54 个 commit；2 处冲突：`ipc_e2e_runner.cu`（#174 的 `shapes[3]` + 1c.3 的 `common_op::` 合并保留两者）、`phase5a_step4p5_source_contracts.sh`（#174 新检查改指 `src/core/device_side/daemon/scheduler_daemons.cu`）；#174 在 `phase3c_source_contracts.sh` 新增 3 行仍指旧 `tests/ipc_e2e_runner.cu` → 76a80ee 修正。#173/#174 合进搬家后文件的行为待 Checkpoint B GPU 复验 |
| 09-20 | Checkpoint B 准备 | — | — | 节点新建 dev 47b828e 独立工作树（base 臂，编译中，不用 `layout-base`/ed3d279）；`ab165.sh` 另存为 `ab_layout.sh`：树里有 `scripts/benchmark/backoff_ceiling_sweep.py` 就用新路径 + `PYTHONPATH=python:tests/st/real_weights:.`，否则走旧路径，两臂可混跑 |
| 09-20 | P6 python 重排（**进行中**） | — | — | 决定：6.4 连带把 `QWEN27B_ROLE_*` 从 SDK `tapid/bench/abi.py` 移到模型模块（否则 SDK 反向依赖 models/），`core_model_boundary.sh` 增加 python 检查（`python/tapid/**` 不得 import `models`/`pipeline_cases`/`tests`，AST 解析）；pytest 接入 run_gates 用 `test-python-unit`，只 `--deselect` 当前 8 个既有失败 |
| 09-20 | P6 python 重排 | c3ab1e6 dc79f4a | VERIFY `p6fix`：33/33 ok，全部契约/host 检查 PASS（含新 `test-python-unit`），pytest tests/ut/python 8 failed / 166 passed（节点有 torch，无 skip；8 个即 deselect 名单）；本地 8 failed / 159 passed / 7 skipped，失败 id 与搬家前两组之并集一致；`discover()` 前后同 13 个 case；33 个 target 链接集合一致 | `p6_python.tsv`；`load_cases_package(dir)` 把目录绑定为包 `pipeline_cases`；`--cases-dir`（pdev.sh / per_sop_profile.py / `python -m tapid.bench`）；`QWEN27B_ROLE_*` 随 `qwen27b.py` 进 models，SDK `abi.py` 不再 import 模型；`core_model_boundary.sh` 新增 AST 检查，控制者向真实 SDK 文件注入 `importlib.import_module("models…")` 与 `from pipeline_cases import` 均 FAIL。**节点首轮 `p6` 多 1 个失败**：节点 site-packages 装有无关的常规包 `tests`，压过 `tests.ut.python.fixtures_shadow_case` 这个命名空间路径 → dc79f4a 改为顶层模块名 `fixtures_shadow_case`（conftest 把本目录放进 sys.path），本地用影子 `tests` 包复现并修复 |
| 09-20 | Checkpoint B 启动 | 被测 f046612（节点冻结工作树 layout-ckB，build 拷自 `p6fix` 同代码构建）vs base dev 47b828e（独立工作树，全量编译 BUILD_RC=0） | 运行中 | `gpu run --gpus 4`：两侧 run_gates 全量 + phase3/phase4/ipc e2e runner + `tapid_test` 自检 + head 上 kdev rmsnorm / sdev example / pdev example；`gpu run --gpus 1`：`ab_layout.sh ckB-layout 1card 2`（4/32/64/1024 tok，libs 冻结拷贝 base.so=b9282709…、ckB.so=1837241f…） |
| 09-20 | **Checkpoint B 主体通过** | head f046612 vs base 47b828e | 4 卡：head **ALL GATES PASS 20/20**（movement 25/0/1 blocked、coord 16 例、含新 `test-python-unit`），base 亦全过；phase3 15/0、phase4 40/40、ipc head 29/0 vs base 26/0（#174 新增用例）；`tapid_test` 两侧 err=0。1 卡 E2E：**bit-identical across every cell: True**，中位数 0.1121/0.4173/0.8003/6.675 s vs base 0.1126/0.4191/0.8023/6.680 s | `sdev example` PASS；`pdev example` FAIL（见下行）；`kdev rmsnorm` rc=130（SIGINT，非断言失败，重跑中） |
| 09-20 | pdev PYTHONPATH 修复 | 2f40971 | 本地 `make test-python-unit` 160 passed；新增 `test_pdev_case_imports.py`，对旧写法注入验证 FAIL | Phase 6 后 pipeline case import `models.*`，而 pdev.sh 只导出 `<repo>/python` → 每个 case `ModuleNotFoundError: No module named 'models'`。这是 Checkpoint B 抓到的唯一真实回归 |
| 09-20 | 开发循环重跑 ✅ | 2f40971（节点 layout-ckB 已 checkout 到此） | 1 卡 `gpu run`：`kdev.sh rmsnorm` rc=0（`[PASS] rmsnorm [golden] max_abs=7.15e-07 max_rel=2.78e-07`）、`pdev.sh example` rc=0（ALL PASS 1/0）；`sdev.sh example` 在主轮已 PASS | 首轮 kdev rc=130 未复现（瞬时 SIGINT）。**注意**：Phase 7 已完成的三个文档文件被 2f40971 一并提交，需要复核 |
| 09-20 | Phase 7 复核 + 7.4/7.5 | — | 本地 `core_model_boundary.sh` / `sdk_boundary_lint.sh --self-test` / `phase1c6_node_ids_contract.sh` 全 PASS；PATH_MIGRATION 与 `git diff --name-status -M 47b828e..HEAD` 逐条核对（247+3 ren / 12 hand-paired / 21 new / 9 del 全吻合）；README/scripts/README 每路径 `test -e` | 复核结论：三份提交文档正确（TSV 少数 old-path 是 per-phase 中间态，非缺陷）。修复 `scripts/README.md` 6 处旧路径 + pyshim `-D` 描述、`README.md` 2 处 `doc/`→`docs/` 断链。新建 6 个 README（models/{,workerop,sop,model_assembly}、tests、tools） |
| 09-20 | 7.5 残留：examples → docs/examples | ebbd2c2 | 本地三 lint PASS；`examples/` 无任何 target 引用（不参与构建） | 计划 §2/§3.2/§6.5 明确要搬、P4 漏搬。纯 `git mv`，`phase1c6_node_ids_contract.sh` 扫描路径指向 `docs/examples`。无需重跑 Checkpoint B |
| 09-20 | Phase 7 文档收尾 | 70768ee | 同上的本地 lint + 路径核对 | `git diff --stat f046612..HEAD` = 文档 + pdev 修复 + examples 纯改名；待开 PR |
| 09-20 | 接口核查 + 文档补充 | dfd207e（PR #175 body 另加 Breaking changes 一节） | 证据：`ipc_protocol.h` 与 47b828e 只差 4 行注释；`nm -D` 两侧 `libtapid_py.so` 各 20 个 `tapid_*` 符号 diff 为空；`build/` 产物名一致；E2E 逐格 bit-identical。最终门禁 `p7final`（HEAD 1af031f）33/33 ok、契约全 PASS、pytest 8 failed/167 passed | 运行期 ABI 未变；源码级有 6 处外部可见变化（thin_gemm/hf_format 移出 SDK、`KernelDescriptor` 尾部新增字段、角色词表出 core 使 `tapid_abi_sizes()` 40→21、空 plan submit 报错、case 发现改按目录 + `--cases-dir`、`scripts/bench`→`scripts/benchmark` 与去前缀）。其中第 5/6 条是日常直接接触的接口，已写进 `README.md` 新增 §2b「Python-side surface」与 `scripts/README.md` 新增 §0「What lives in scripts/」（含 old→new 表） |
