# 多卡工作交接：#187（parallel_strategies + TP）与 #188（EP MoE）

**Date:** 2026-09-24
**From:** Claude（协调者）。hp-laptop 的 agent 额度用尽后由我接手，现交出。
**设计依据:** [`docs/superpowers/specs/2026-09-24-multicard-tp-ep-design.md`](2026-09-24-multicard-tp-ep-design.md)（下称 spec）
**Issues:** [#187](https://github.com/Jianyu010/gpu_daemon/issues/187)（轨道 1），[#188](https://github.com/Jianyu010/gpu_daemon/issues/188)（轨道 2）

---

## 0. 一句话状态

- **#187**：共用前置已完成——S1 启动期池参数、S2 并行策略模块与 `load_model(deployment=)`、S3 加载期 lowering 与 core 通讯 SOP。其中 S3 在 4-GPU 全量 gate 上验证过，由部署计划自动插入的 PP 路径与单卡输出**逐位相同**。
  - S4（TP 的准入顺序、在途配额、多副本取回、TileCtx 的 TP 信息）和 S5a（只有 residual owner 加 residual）已写完。`deployment=None` 时的 G1.0 回归已通过（逐位相同）；**TP 路径本身还没有在 GPU 上跑过**，因为缺模型侧的变体，见 §4。
  - 剩余：S5 的其余部分（27B 的 TP 变体、按 rank 切分的 loader、逐卡绑定权重、在 pipeline 上打标记、TP 检查脚本），以及 G1.1–G1.5。
- **#188**：分支停在 `4f102fc`。E1–E4 已验收；C-EP2 只验证过编译，回归还没跑；C-EP3 及之后还没开始。

---

## 1. 代码在哪里

| 分支 | 最新提交 | 所在位置 |
|---|---|---|
| `docs/multicard-tp-ep-spec` | `6351dab`（spec） | GitHub、hp-laptop、gpu_node |
| `multicard/issue187-tp` | 见 `git log`；包含本文件和进度记录 | GitHub、gpu_node。hp-laptop 上是 `multicard/issue187-tp-handoff`，因为同名分支已被 `~/wt/mc-tp` 检出；那个 worktree 里残留的是 S3 的旧未提交改动，续用前先 `git checkout .`，再快进到 `-handoff` |
| `multicard/issue188-ep-moe` | `4f102fc` | GitHub、hp-laptop、gpu_node |

**#187 的提交序列**（从 `6351dab` 之后）：

| 提交 | 步骤 | 验证情况 |
|---|---|---|
| `e7c966d` | 计划文档 `docs/superpowers/plans/2026-09-24-multicard-tp.md` | — |
| `c735f5d` `648f745` `d7882e2` | S1 启动期池参数 | ✅ gates + G1.0 逐位相同 |
| `9b7671c` `29430e9` `abd783c` | S2 并行策略模块 + ParallelPlan + Deployment/load_model | ✅ runtime_api 23/0 + G1.0；S3 的全量 gate 覆盖了它 |
| `1f0d361` `4920335` `5159d74` `3fe63eb` | S3 LowerProgram + 计划传输 + core 通讯 SOP | ✅ 全量 4-GPU gate；PP 输出逐位相同 |
| `bea3af3` | S4 准入顺序 / 在途配额 / 多副本取回 / TileCtx 的 TP 信息 | ✅ 单元测试 31/0；G1.0 逐位相同；⚠️ TP 路径本身和全量 gate 还没跑 |
| `69ed7e3` | S5a 只有 residual owner 加 residual | ✅ G1.0 逐位相同（与 S4 同一次运行） |
| `390aa2b` | 进度记录 | — |

**gpu_node 上的 worktree**：
- `/data/ljy/worktrees/mc-tp`：停在 `3fe63eb`，gate 二进制都已编好。
- `/data/ljy/worktrees/mc-tp-s4`：停在 `69ed7e3`，已编好 pyshim。
- `/data/ljy/worktrees/mc-ep`：hp-laptop 的 agent 建的，停在 `4f102fc`。

**hp-laptop 上的 worktree**：`~/wt/mc-tp`、`~/wt/mc-ep`。主目录 `~/software/gpu_daemon` 里有 codex 的 `enabling-tensorcore` 未提交改动，**不要动**。

---

## 2. 正在排队或刚跑完的 GPU 任务

| 日志 | 内容 | 状态 |
|---|---|---|
| `/data/ljy/worktrees/mc-tp-s3-run.log` | S3 全量 gate + G1.0 + PP 检查 | 已跑完。sop 那 1 个失败（H1 里过时的字面量）已修，见下一行 |
| `/data/ljy/worktrees/mc-tp-s3b-run.log` | S3 修复后重跑 sop 和 sop_unsupported | ✅ 都是 43/0 |
| `/data/ljy/worktrees/mc-tp-s4-g10-run.log` | S4+S5a 的 G1.0 回归（`deployment=None` 要求逐位相同） | ✅ `rel_rms 0.003905662999636448`，`rel_rms_identity_ok True`，delta 0.0。S4 之后**还没跑全量 gate**，接手后先补一次 |

---

## 3. 轨道 1（#187）：已实现的内容与偏离 spec 的地方

### 3.1 模块结构

- **`include/core/shared/parallel_plan.cuh`**：叶子头文件，只依赖 `config.cuh`。放 `ParallelPlan` 这个 16 字节的 POD、`MakeDefaultPlan`、`NormalizePlan`、`IsTp`、`PopcountDevices`，以及 `g_plan_mailbox` / `g_plan_installed` 的声明和 `LoadPlan`（按字节 volatile 读取，因为结构体是 packed 的）。
  - 单独拆出来是为了打断 include 环：`worker_op.cuh` → `parallel_strategies.cuh` → `sop_registry.cuh` → `worker_op.cuh`。
- **`include/core/shared/parallel_strategies.cuh`** 与 **`src/core/shared/parallel_strategies.cu`**：策略逻辑。
  - `LowerProgramInPlace` 是 `__host__ __device__` 的原地重写，也会重映射 `entry_pc`。
  - 其余函数：`FanoutMaskFor`、`GatherArityFor`、`EntryAdmissible`、`NoteEntryAdmitted`、`NoteTerminalReached`、`ResetEntryAdmission`、`ValidatePlan`、`PublishPlanMailbox`。
- **`src/core/shared/core_comm_sops.cu`**：`core_tp_bcast`（kind 64）、`core_tp_sum`（kind 65）、`core_pp_route`（kind 66）。
  - WorkerOP 是 FuncType 160（行扇出）和 161（按来源 rank 排序后求和）。
  - 三个 SOP 都注册了 tiling。
- **`tests/ut/core/parallel_strategies_test.cu`**：不需要 GPU，`make parallel-strategies-test`，当前 31/0。

### 3.2 与 spec 不一致的地方，需要接手的人知道

1. **计划如何送到 device。** `SetProgramPayload` 的大小被钉死在 440 字节，放不下 plan。
   - 做法：host 在 quiesce 之后、发 SetProgram 之前，逐卡 `cudaMemcpyToSymbol(g_plan_mailbox)`。
   - `ApplySetProgram` 用 mailbox 里的 plan 做 lowering，然后在 seqlock 写窗口内拷到 `g_plan_installed`。
   - JobIssuer 和 TileCtx 只读 installed。
2. **core 的 route SOP 在 `stage[0].params.gemm.split_k` 里放哨兵值 `kFanoutMaskFromPlan = 0x80000000`**，由 `SopFanoutDeviceMask(sop, step)` 从已安装的 plan 解析出真正的目的地。
   - host 的 graph builder 把任何非零掩码都当作远端 ring-slot fan-out，所以不需要改它。
   - #188 的 `core_ep_*` 请沿用同一机制：在 `FanoutMaskFor` 里加上 EP 的 kind。
3. **TP 的 `core_tp_sum` 走现有的整块 gather。**
   - `MAX_JOB_INPUTS=2`，所以目前只支持 **TP2**。`ValidatePlan` 会以 `TpDegreeUnsupported` 拒绝 tp>2。
   - N 路 gather 表（spec §7.2）**还没做**，TP4 需要它。注意 `Job` 有 `sizeof(Job) <= 128` 的 static_assert，表要放在 sb 或 NodeRuntime 里，不能放进 Job。
4. **终点**：目前**每个 TP rank 都发布 terminal**。
   - host 的 `ResultStore` 按 `SetReplicaPolicy(copies, owner, verify)` 收齐 N 份，打开 VERIFY 时逐位比对，返回 owner 那份。
   - spec 说的"非 owner 的 rank 在 device 侧直接丢弃"推迟到性能阶段。
5. **在途配额**只统计从 `POOL_TERMINAL` 准入的 batch，在该卡的 terminal 输出完成时由 CleanupTail 归还。
   - 这对 TP、EP、AFD 都成立，因为它们的 terminal 都在发起卡上。
   - PP 的 terminal 在最后一张卡上，所以 PP 不要设 quota；ValidatePlan 目前没有拦这一点，可以补上。
6. **I3（严格顺序）** 的检查点在 `FetchCandidateReady`（通过 `EntryAdmissible`），推进点在 `TryReserveWorkBudget` 成功之后。
   - host 在每次 `set_program` 全部成功后把 `next_feed_seq_` 清零，device 在 `ApplySetProgram` 里清零。
   - Mode L/P 的 traced 准入路径**没有**核实过是否也经过 `FetchCandidateReady`。TP 先只用 Mode T。
7. **修复了 WIP 里的五个缺陷**，细节见 `1f0d361` 的提交说明。其中最关键的是 TP 的顺序，必须是 `[compute, bcast, sum]`。
8. **旧的 `qwen27b_route_to_dev1` 仍然可用**：S3 的 PP 检查中 B 与 A 的差为 0。

### 3.3 已知的坑

- `HostSopFor(64)` 这类"容量上限"字面量：`MAX_BLOCK_CLASS` 从 64 提到 128 之后都过时了。`sop_test` 的 H1 已修；其他测试里如果还有，请统一换成用 `MAX_BLOCK_CLASS` 表达。
- `ExpertMapLocal`、`RouteToDevice` 等旧路径没有改动；只有在 plan 是 TP 时才走新的供给逻辑。

---

## 4. 轨道 1 的下一步（按顺序）

### S5 的其余部分：27B 的 TP 变体（模型侧）

1. **变体 SOP**（`models/sop/qwen3_6_27b_dense/*_sop.cu`）：
   - `MakeFaSop(kHidden, Dims{24/N, 4/N, 256})`
   - `MakeGdnSop(kHidden, Dims{16/N, 128, 48/N, 128})`
   - `MakeMlpSop(0, kHidden, 17408/N)`
   - 每个变体都要注册 SOP、tiling 和 `REGISTER_SOP_VARIANT(tag, logical_kind, N, variant_kind)`。变体的 BlockClass 用 67–79（#187 的区间），`sop_test_ids` 里的 70–75 只在单元测试里用，注意避开。
   - body 已经从 params 读取 dims（`fa_e2e::DecodeParams` / `gdn_e2e::DecodeParams`），e2e 变体已证明其他维度能跑。
   - 需要检查各 tiling（GateUpTiling、QkvTiling、GdnInputTiling 等）在减半后的宽度下是否仍然合法。
2. **按 rank 切分权重**（Python：`tests/st/real_weights/qwen36_prefill_tapid.py` 里的 `_gdn_weights`、`_fa_weights`、`_mlp_weights`，以及 `models/model_assembly/qwen3_6_27b_dense/prefill.py` 的 layout 函数）。按 spec §7.4 切：
   - 按列切：q（含 gate，按 head）、k/v（按 kv head）、GDN 的 qkv 三段各自按 head、z/b/a、conv 通道、A_log、dt_bias、gate、up。
   - 按行切：o_proj、GDN out_proj、down。
   - GDN 的分组：v head i 属于 k head i//3。
   - 先切片，再做 K-major 转置。
3. **逐卡绑定权重**：`Session.load_model` 目前只绑定到 device 0（S2 的简化）。TP 要逐个 logical id 绑定各自的分片。可以改 `load_model`，让 `loader(deployment)` 返回按设备分组的权重。
4. **打标记**：`production_pipeline` 里 gdn、fa、mlp 三类节点加 `marks=0x08`（`STEP_FLAG_TP_PARTIAL`），`final_norm` 不打。
5. **TP 检查脚本**：照 `tests/st/real_weights/qwen36_pp_2card_check.py` 的写法。
   - 先用 4 层前缀比较 TP2 与单卡。求和顺序变了，所以不会逐位相同，按容差判定。
   - 再跑全 64 层对 golden。golden 的参数见 §6 的 G1.0 命令。

### S6：gate

- **G1.1**：TP2，4/32/64/1024 token，strict，并打开 `VERIFY_REPLICAS`。
- **G1.2**：Mode T 下 K=2，quota=2。
- **G1.3**：同一进程里依次 load 单卡、TP2、单卡。
- **G1.4**：全量 gate。
- **G1.5**：TP4，需要先做 N 路 gather 表。

---

## 5. 轨道 2（#188）：交接

- **已验收**：E1（checkpoint `dc4d348` 在 `/data/models/Qwen3.5-122B-A10B`）、E2 `3755f6b`、E3 `1409e2c`、E4 `bf46884`。
- **待补**：C-EP2（`f69cafd`）的回归，即 27B strict 逐位相同 + `run_gates.sh --only wheel,movement`。
- **C-EP3 的已知事实**（协调者核实过）：
  - worker 并不接收"每个 job 一份"的 Job。每个 stage 只有一个 prototype，放在 `d_config.node_rt[sb].proto[group]`；worker 通过 `AcquireDynamicJob` 拿到 (group, list, job)，把 prototype 拷进 `__shared__ s_j`，再覆盖矩形（`src/core/device_side/worker/workers.cu` 约 255–290 行）。
  - 所以按段区分的权重只能由 worker 在拿到 job 后，从 ExpertWeightTable 查出来填进 `s_j.wt[]`。
  - **容量坑**：一个 group 最多有 `kListGroupCap = 120` 个 list，而单卡 placement 下一个落地块可能有 258 个段（256 个 routed + shared + SELF）。"一段一个 list"放不下，必须先定方案，并写进计划文档。
- **与 #187 的对接**，已在 core 里就位：
  - `parallel_plan.cuh`（可读取已安装的 plan）；
  - 哨兵掩码机制——在 `FanoutMaskFor` 里加 EP 的 kind 即可；
  - `LowerProgramInPlace` 里**还没有** EP 标记（0x10 / 0x20）的插入规则，需要补上；
  - ValidatePlan 里 EP / AFD 的分组检查只有"是否在已启动的卡集合内"这一项。
- id 区间：#188 用 BlockClass 80–95、FuncType 180–199。两边都已把 `MAX_BLOCK_CLASS` 提到 128，改动完全相同。

---

## 6. 验证命令（都在 gpu_node 上执行）

所有远端 shell 先 `export PATH=/usr/local/cuda/bin:$PATH`。

- **编译**（不需要 GPU）：
  ```bash
  make -j32 ARCH=sm_89 tapid-pyshim parallel-strategies-test
  scripts/run_gates.sh --arch sm_89 --build-only
  ```
- **全量 gate**（在 `gpu run --gpus 4` 里跑）：
  ```bash
  scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --no-build
  ```
- **G1.0**（27B，4 token，strict）：
  ```bash
  PYTHONPATH=.:python python3 scripts/benchmark/prefill_core_profile.py \
    --checkpoint /data/models/Qwen3.6-27B \
    --reference-dir /data/ljy/GD_pr135_b152fa4/golden/real/issue122-core-profile/reference \
    --prompts tests/golden/real/issue122-core-profile-prompts.json --prompt-indices 0 \
    --profile-mode off --expect-rel-rms strict --gpu 0 --warmups 1 --repeats 1 --output-dir <dir>
  ```
  期望 `correct: true`，rel_rms 为 0.003905662999636448。
- **PP 检查**（2 GPU）：
  ```bash
  TAPID_PY_LIB=$PWD/build/libtapid_py.so PYTHONPATH=$PWD/python:$PWD \
    python3 tests/st/real_weights/qwen36_pp_2card_check.py \
    --checkpoint /data/models/Qwen3.6-27B --tokens 64 --gpu0 0 --gpu1 1
  ```
  期望 `A vs C bit-identical: True`。
- **GPU 纪律**：只用 `gpu run --gpus <实际用量> --wait … --timeout 90m -- /abs/script.sh`，不要 `gpu reserve`，不要杀别人的进程。先在不占卡的情况下编译。

---

## 7. 环境要点

- **hp-laptop**：API 额度已用尽（`Budget has been exceeded … 150.0`），加额度之前不能再派任务。其余事实：
  - 非交互 ssh 下连不上 GitHub，`gh` 也未登录；
  - opencode 会拒绝读取仓库外的文件，参考文本要直接放进 prompt；
  - 模型只要回一条不带工具调用的消息，会话就结束，prompt 里必须写明"每次回复都要带工具调用，直到打出结束标记"。
- **Mac**：本地代理 127.0.0.1:7897 间歇性掐断到 GitHub 的 SSH 连接，推送失败时稍后重试；`gh`（HTTPS）不受影响。
- **gpu_node**：卡是共用的，排队可能要几十分钟。`canhazgpu guard` 会杀掉在未归属 GPU 上运行的进程。

---

## 8. 需要用户决定的事项

1. #187 的 S1–S3 已验证，是否先单独提 PR 合入 dev？S4 以后另提。这样 #188 的多卡部分可以尽早基于它开发。
2. TP4 需要 N 路 gather 表，是否放在 TP2 的 G1.1 通过之后再做？（我的建议是：是。）
3. 两条轨道都会改 core 的 `scheduler_daemons.cu` 和 `worker_op.cuh`，合并顺序建议 #187 在前。
