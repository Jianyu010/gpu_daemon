# TAPID 月度里程碑工作计划（2026-06 至 2026-11）

本文档记录 TAPID 在 2026 年 7 月至 11 月的月度目标、关键风险、工作主干和 4 人团队分工。计划假设：

- 团队最多 4 人，均可使用强 AI coding agents 辅助开发、测试、脚本生成、文档整理和重复性代码迁移。
- 你作为主架构工程师，负责项目主干、关键 ABI、集成节奏、技术取舍和最终验收。
- TAPID 已有基础包括：GPU persistent daemon/worker、CoordSystem、ExpertShare/EPLB 基础、RuntimeConfig、PipelineDescriptor、IPC service、Python client 等。
- 模型选择固定为：
  - 早期调试模型：`Qwen/Qwen3.6-35B-A3B`。轻量、迭代快，用于单层、kernel、loader、HF oracle、MoE 层 bring-up 和端到端 bring-up。
  - EPLB 严肃目标与最终主展示模型：`Qwen/Qwen3.5-122B-A10B`。规模足够大，EP/EPLB 有意义，适合作为 TAPID 对比 vLLM 的主要证据模型。7 月不再把它作为硬性完成目标，而是在 5a architecture/registry 稳定后进入严肃 evidence path。
- TAPID core 必须保持模型无关。Qwen3.6 与 Qwen3.5 的结构差异通过 adapter/manifest 吸收，不允许把某个 checkpoint 的细节写死进 runtime 主干。
- 最终验收平台以 Ascend NPU 为准。GPU 路线用于快速开发、正确性参考、EPLB 早期证据和 vLLM 对比基线；从 9 月开始，所有核心 runtime/adapter/kernel 工作都必须同步考虑 Ascend 落地，11 月最终 evidence pack 应包含 Ascend NPU 上的 TAPID 运行结果。

---

## 0. 月度目标总览

| 截止日期 | 月度目标 | 目标简述 | 最重工作 / 最大风险 |
|---|---|---|---|
| 2026-07-15 | Phase 5a architecture freeze | 冻结 DataBlock/Pipeline/SOP/WorkerOP/RequestOP/GrantOP/SDK 的所有权边界、状态机责任、注册约定和关键 D-decisions；允许实现有 bug，但不再做概念级重排。 | 继续在 daemon 内部改策略会破坏“develop around TAPID, not inside it”的并行边界。 |
| 2026-07-31 | Registry-driven E2E smoke path | 从已有 demo 抽象出 TAPID SDK/registry 路径，用简单 Pipeline/SOP/WorkerOP/RequestOP/GrantOP 证明无需修改 daemon/core 即可跑通端到端。 | P1 主攻主线；三位新成员主要学习设计，其中两人慢慢开始 MoE kernel realization，一人开始 Ascend C 平台探索。 |
| 2026-08-31 | Qwen3.6-weight real MoE layer + Ascend C mechanism tests | 基于 TAPID SDK，用 Qwen3.6 权重实现真实 MoE layer；同时完成 Ascend C NPU 的 P2P、daemon-worker、coordination/host-action 等机制测试。 | P1 与一位成员负责把 TAPID SDK 和 kernel realization 缝合成里程碑；两位成员转入 Ascend C 专项任务。 |
| 2026-09-30 | Qwen3.6 full-loop LLM inference + TAPID Ascend migration | 基于 TAPID SDK，实现 Qwen3.6 full-loop LLM inference；同时完成 TAPID runtime/SDK/核心路径向 Ascend NPU 的迁移。 | full-loop integration 与 Ascend migration 同时发生，必须避免 GPU 主线和 NPU 主线分叉。 |
| 2026-10-31 | Ascend C full-loop accuracy tests | 完成 Ascend C 上基于 Qwen3.5-122B 和 Qwen3.6 的 full-loop inference accuracy tests；GPU 侧继续作为 reference，但重点是 NPU accuracies。 | Qwen3.5/Qwen3.6、GPU/NPU、多精度和层级对齐同时交汇，数值定位成本最高。 |
| 2026-11-30 | Ascend C NPU optimization + benchmarking | 完成 Ascend C NPU 上的优化、benchmark、对比和报告；Qwen3.5-122B 是主展示模型，Qwen3.6 保留为 debug/regression/fallback。 | 优化不能破坏 correctness；benchmark 必须可复现并诚实区分 GPU reference、NPU result 和 vLLM context。 |

---

## 1. 团队角色与并行原则

4 人团队不按“每人一个大模块完全独立”组织，而按主干风险组织。核心原则是：一个人维护 runtime 主干，其余人围绕 kernel、model/correctness、NPU/benchmark 三条线并行推进。

| 人员 | 角色 | 主责 | 副责 |
|---|---|---|---|
| P1：你 | 主架构 / runtime 集成负责人 | TAPID 主干、ABI 冻结、调度模型、CoordSystem/EPLB 接入、最终技术取舍、集成验收 | 性能瓶颈判断、跨人代码 review、风险收敛 |
| P2 | GPU kernel / MoE 计算负责人 | RMSNorm、RoPE、attention、SwiGLU、MoE expert FFN、routing/combine kernel、精度 kernel | kernel microbench、性能 profile |
| P3 | 模型接入 / correctness 负责人 | Qwen3.6/Qwen3.5 adapter、safetensors/manifest、WeightRole/TensorDesc 映射、HF oracle、layer-wise 对齐 | Python API、测试数据与 trace 管理 |
| P4 | Ascend C / benchmark 负责人 | Ascend C 机制验证、vLLM baseline、traffic generator、benchmark 自动化、最终报告数据 | CI/reproducibility、stress test |

AI agents 的定位：

- 适合承担：脚手架代码、manifest/parser 初稿、测试样例生成、benchmark 脚本、日志解析、文档表格、重复性 kernel variant、CI glue。
- 不适合替代：ABI 决策、数值漂移判断、GPU/NPU race debug、benchmark 公平性判断、性能瓶颈最终解释。

关键并行原则：

- P1 不应被所有细节实现吞没，必须保留足够时间维护主干和集成节奏。
- P2/P3 从 7 月就开始 kernel/reference/oracle，不等 EPLB 完成后再开始。
- P4 的 Ascend 工作在 8 月完成机制结论后，9 月开始转入 NPU 主干迁移；不能长期停留在 isolated spike，也不能吞掉 P1/P2/P3 的 GPU bring-up 主线。
- benchmark 从 7 月开始建设，到 11 月只是收敛和出报告，不应从零开始。
- 所有 GPU 上先跑通的模块，都必须在设计评审时说明 Ascend 映射路径；否则 10 月会变成二次开发。

---

## 2. 2026 年 7 月：Phase 5a architecture freeze + registry E2E

### 2.1 月底目标

到 2026-07-15，完成 Phase 5a architecture freeze：DataBlock substrate、Job Handling、Computation、Coordination 三个 wheel 的所有权边界固定；Pipeline、SOP、WorkerOP、RequestOP、GrantOP 五个 extension contracts 的职责固定；CoordRequester/CoordRequestTracker/CoordProvider/CoordGrantTracker 继续拥有 `CR_*`/`CG_*` lifecycle，RequestOP/GrantOP 只做 state-aware policy leaves。

到 2026-07-31，完成 registry-driven E2E smoke path：用简单函数填充 Pipeline/SOP/WorkerOP/RequestOP/GrantOP registry，证明工程师可以按照 TAPID convention “develop around TAPID, not inside it”。本月目标不是完成 TAPID 全 LLM 推理，也不再把 Qwen3.5-122B-A10B 的严肃 EPLB/vLLM 对比作为硬门槛；7 月的成功标准是 architecture/API 收敛和可并行开发边界成立。

### 2.2 骨干工作

1. 完成 Phase 5a architecture freeze：
   - 固定 DataBlock pool、resident token identity、travelling back-route、admission credit、host/device meta-pool 的职责。
   - 固定 Pipeline/SOP/WorkerOP 的 data-plane 边界：Pipeline 只管 program transition，SOP 只管 issue/fetch/fanout policy，WorkerOP body 保持 pure body + descriptor。
   - 固定 RequestOP/GrantOP 的 control-plane 边界：daemon 拥有 lifecycle 和状态机，registry 只承载 per-type policy leaves。
   - 关闭关键 D-decisions；剩余不影响架构边界的问题只能作为实现细节进入 step progress doc。

2. 跑通 registry-driven E2E smoke path：
   - Pipeline graph 能 host-load 或以等价方式注入。
   - 一个简单 SOP 能从 DataBlock 取源、申请 sink/scratch、发出 job 并 stamp successor。
   - 一个简单 WorkerOP 能通过 registry 被 PersistentCore 调用。
   - 一对简单 RequestOP/GrantOP 加 CoordTrigger 能通过 registry 跑完 request/grant lifecycle，而不修改四个 coord daemons。
   - 形成最小 SDK 使用样例：新 `.cu` 只 include TAPID SDK header + 注册宏，即可参与 E2E。

3. 保留 benchmark/correctness 早期准备：
   - HF oracle skeleton 可运行，先服务 Qwen3.6-A3B 单层和 MoE 层 bring-up。
   - vLLM baseline 环境和命令记录下来，但不要求 7 月完成严肃 comparison。
   - Qwen3.6/Qwen3.5 router trace 格式先定草案，避免后续 adapter/benchmark 重新返工。

4. 文档与验收材料：
   - `phase5a/OVERVIEW.md` 与 step progress docs 对齐，不再出现相互矛盾的所有权描述。
   - 记录 architecture freeze 的 commit、剩余 bug、风险和不再允许随意改动的边界。
   - 输出 registry E2E 的命令、日志和简短结论。

### 2.3 人力估计

约 3-4 人月。AI agents 可显著减少 step scaffolding、测试样例、SDK 样例和文档整理，但 architecture freeze、ABI 边界、状态机职责和 registry convention 必须由主架构工程师亲自把关。

预估新增代码量：约 2k-3.5k LoC。

### 2.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 冻结 5a architecture/API；关闭关键 D-decisions；确保 daemon lifecycle 与 registry policy 的边界不再漂移；验收 registry E2E。 |
| P2 | 准备 WorkerOP first clients 和 kernel/reference scaffolding；确保 FFN/MoE compute body 能贴合 pure body + descriptor ABI。 |
| P3 | 搭建 HF oracle skeleton、Qwen3.6/Qwen3.5 trace 草案、adapter 观察表；提前暴露 `WeightRole`/`TensorDesc` 压力。 |
| P4 | 搭建 vLLM baseline 与 benchmark runner 的可复现环境；同时协助 registry E2E 日志、命令和 evidence 整理。 |

### 2.5 本月最大风险

最大风险是把 7 月继续当成 demo/evidence month，而不是 architecture/API convergence month。如果 registry E2E 没有证明“新增功能只注册 op，不改 core daemon”，P2/P3/P4 进入 8-9 月后仍会被主干阻塞。7 月允许有 bug，但不允许所有权边界和 extension convention 继续漂移。

---

## 3. 2026 年 8 月：Qwen3.6-weight MoE layer + Ascend C 机制验证

### 3.1 月底目标

到 2026-08-31，基于 TAPID SDK 和 Qwen3.6 权重实现真实 MoE layer，并完成 Ascend C NPU 的初步机制验证。MoE 层必须跑在 5a registry spine 上，覆盖 routing/dispatch、local regroup、ExpertFFN、combine、back-route scatter 等关键路径；`Qwen/Qwen3.6-35B-A3B` 作为 A3/debug 路径用于快速验证。Ascend 的目标是判断 TAPID 架构如何落地，而不是仅写一个可行性报告。

人员节奏上，P1 与一位新成员共同把 TAPID SDK 和 MoE kernel realization 缝合成里程碑；另外两位新成员转入 Ascend C 专项任务。

### 3.2 骨干工作

1. Ascend C preliminary tests：
   - Host-Device shared signaling 或等价机制。
   - AICPU/AICore daemon-worker 可行性。
   - device-side queue/state machine。
   - P2P 或 peer signaling 等价路径。
   - host action / DMA trigger 等价机制。
   - 输出“可直接映射 / 需要改造 / 不可行或高风险”的机制矩阵。
   - 形成最小 NPU runtime skeleton 的目录、编译和运行约定，避免 9 月从零搭框架。

2. Qwen3.6-weight TAPID-native MoE layer：
   - 从 Qwen3.6 权重和 routing/oracle 进入真实 MoE layer，而不是只跑 synthetic demo。
   - Dispatch 使用 bulk-send/local-regroup 路径，避免 per-token remote atomic hot spot。
   - ExpertFFN 通过 WorkerOP ABI 跑 gate/up/SwiGLU/down。
   - Combine 完成 weighted scatter-add、shared expert/residual 预留或最小实现、back-route 返回。
   - 输出可与 `ffn_reference.py` 或等价 numpy/PyTorch oracle 对齐的 MoE 层结果。

3. 冻结 TAPID inference ABI 的生产化子集：
   - `ModelConfig`
   - `TensorDesc`
   - `WeightDesc` / `WeightRole`
   - dtype enum
   - activation arena contract
   - layer-loop contract
   - adapter/manifest 边界

4. GPU 单层 bring-up 准备：
   - Qwen3.6 的单层 attention + MoE FFN 数据流设计和最小路径。
   - per-kernel reference tests。
   - HF layer-wise oracle 能读出对齐目标。

### 3.3 人力估计

约 4-5 人月。Ascend 约 1.5-2 人月，TAPID-native MoE 层 + inference ABI 约 2.5-3 人月。由于最终验收在 Ascend，8 月的 Ascend 产出必须是可继续开发的 skeleton 和风险矩阵，不只是实验日志。

预估新增代码量：约 3k-5k LoC。

### 3.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 主持 inference ABI freeze；把 CUDA/TAPID 概念映射到 Ascend 概念；与 P2 缝合 TAPID SDK + MoE kernels；验收 MoE 层是否真正跑在 5a registry spine 上。 |
| P2 | 与 P1 一起完成 Qwen3.6-weight MoE layer：SwiGLU、MoE FFN、routing/combine kernel/reference 和 WorkerOP integration。 |
| P3 | 转入 Ascend C 专项之一：Qwen3.6 weight/oracle 到 Ascend op mapping，准备后续 NPU accuracy cases。 |
| P4 | 主导 Ascend C 机制测试：P2P、daemon-worker、coordination/host-action、机制矩阵和 skeleton。 |

### 3.5 本月最大风险

最大风险是 8 月只完成 Ascend 报告，或者只完成一个绕开 5a spine / 不使用真实 Qwen3.6 权重的 MoE demo。这样 9 月会同时面对 loader、kernel、ABI、layer loop、HF debug、NPU port，风险叠加。8 月必须有三个内部硬门槛：

- 2026-08-10 前后：inference ABI 冻结。
- 2026-08-31：Qwen3.6-weight TAPID-native MoE 层可跑、可对齐、可 debug。
- 2026-08-31：Ascend NPU skeleton 可编译/可运行最小机制测试。

---

## 4. 2026 年 9 月：Qwen3.6 full-loop inference + TAPID Ascend migration

### 4.1 月底目标

到 2026-09-30，基于 TAPID SDK 用 `Qwen/Qwen3.6-35B-A3B` 完成 full-loop LLM inference，并输出可与 HF 对齐的 logits 或中间层结果；同时完成 TAPID runtime/SDK/核心路径向 Ascend NPU 的主干迁移，包括 ABI、adapter、daemon-worker skeleton 和若干核心 op wrapper。随后同一套 model-neutral runtime 机制开始迁移到 `Qwen/Qwen3.5-122B-A10B`。

这里的 full-loop 指完整模型前向链路，不要求已经达到最终性能；优先级是正确性、可观测性和可继续优化。GPU 是最快的 bring-up 和 reference 平台，但不能成为最终验收平台的替代品。

### 4.2 骨干工作

1. 完成 layer loop：
   - 从 flat pipeline 扩展到多层执行。
   - 支持 attention、MoE、residual、norm、output head 的 stage/buffer 组织。
   - 每层输出可选择性 dump，用于 HF 对齐。

2. 完成 Qwen3.6 full model adapter：
   - config parser。
   - weight manifest。
   - expert placement manifest。
   - dtype/source metadata。
   - tokenizer 可先保持 host-side 或使用固定 token input，避免过早扩大范围。

3. 完成 correctness spine：
   - per-kernel correctness。
   - single-layer correctness。
   - N-layer progressive comparison。
   - full logits comparison。

4. 启动 Qwen3.5-122B-A10B 迁移：
   - 对比 Qwen3.6 与 Qwen3.5 的 config/weight/routing 差异。
   - 确认差异是否只需要 adapter 扩展。
   - 找出对 TAPID core 有压力的字段或数据流。

5. 完成 TAPID Ascend NPU 主干迁移：
   - 复用已冻结的 `ModelConfig`、`TensorDesc`、`WeightRole`、dtype 和 manifest 语义。
   - 建立 Ascend 侧 kernel wrapper / worker wrapper 的最小接口。
   - 将 daemon-worker、host action、队列状态机按 8 月结论迁入 skeleton。
   - 选择 2-3 个核心 op 做 NPU reference 对齐，优先选 norm、MoE FFN 或 routing/combine 中最能暴露数据流的部分。

6. 恢复 EPLB/vLLM evidence path：
   - 基于 8 月 TAPID-native MoE 层，而不是 isolated replay demo，重新定义 Qwen3.5-122B-A10B 的 EPLB comparison 口径。
   - 保留 vLLM baseline、Qwen router trace、balanced/skewed workload 和 TAPID runtime events 的可复现脚本。
   - 明确哪些结论是 MoE/EPLB mechanism-level，哪些结论需要等到 11 月 Ascend benchmark 才能声明。

### 4.3 人力估计

约 5-7 人月。9 月是全项目最密集的集成月，AI agents 能加快代码生成，但 full-depth numerical debug 和 Ascend 主干迁移基本无法线性外包。

预估新增代码量：约 5k-8k LoC。

### 4.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 主导 Qwen3.6 full-loop 集成；维护 runtime 主干；裁剪 scope；处理 daemon、scoreboard、buffer lifetime、ABI 冲突等系统问题。 |
| P2 | 完成 attention/MoE/routing/combine/norm kernel 的 correctness-first 版本；修复 kernel-level 数值问题；提供 microbench。 |
| P3 | 主导 Qwen3.6 full-loop adapter 与 HF oracle；定位 layer-wise drift；开始 Qwen3.5 adapter 差异表；协助 NPU acceptance case。 |
| P4 | 主导 TAPID 向 Ascend NPU 的 runtime/SDK 迁移；维持 benchmark/repro pipeline；把 GPU reference case 转成 NPU acceptance case。 |

### 4.5 本月最大风险

最大风险是 full-loop debug 缺少中间观测点，同时 Ascend 迁移晚启动。如果只能看到最终 logits，不知道哪一层开始漂移，9 月会被数值问题拖垮；如果 9 月还没有 NPU 主干，11 月验收会不可控。必须从一开始支持 per-layer dump、per-op dump、最小 synthetic cases，并把这些 case 同步用于 Ascend。

---

## 5. 2026 年 10 月：Ascend C full-loop accuracy tests

### 5.1 月底目标

到 2026-10-31，完成 Ascend C NPU 上基于 `Qwen/Qwen3.5-122B-A10B` 和 `Qwen/Qwen3.6-35B-A3B` 的 full-loop inference accuracy tests。GPU 侧继续作为 reference 和 regression target，但本月重点是 NPU accuracies：逐层对齐、full-loop logits 对齐、dtype/tolerance policy 和 GPU/NPU 差异解释。

### 5.2 骨干工作

1. correctness matrix：
   - 模型：GPU 上 Qwen3.6 必须完整；Ascend 上 Qwen3.6 至少关键路径完整，争取 full-loop；Qwen3.5 至少完成 NPU 资源、placement 和关键路径验证。
   - 精度：FP32 reference，BF16/FP16 production path；Ascend 支持的主力精度作为验收重点。
   - 范围：per-kernel、single-layer、full-loop、selected prompt set；GPU/NPU 使用同一套 reference case。

2. Ascend NPU accuracy candidate：
   - 完成 NPU 侧 daemon-worker 主循环或可接受的等价机制。
   - 完成 NPU 侧 host action / data movement 路径。
   - 完成 NPU 侧核心 op wrapper 与错误处理。
   - 对齐 GPU reference case，记录平台差异和剩余 gap。

3. Qwen3.5/Qwen3.6 accuracy matrix：
   - Qwen3.6 作为 fast debug/regression。
   - Qwen3.5-122B 作为最终主展示模型的 accuracy gate。
   - 同一组 prompt/shape/reference cases 在 GPU/NPU 间复用。

4. 稳定 runtime：
   - 明确错误处理。
   - 加强 logging/metrics。
   - 减少 benchmark 中的非确定性失败。

### 5.3 人力估计

约 5-7 人月。accuracy 阶段看似 coding 少，但 layer-wise dump、数值漂移定位、GPU/NPU 差异解释和 Qwen3.5 大模型资源压测成本高。

预估新增代码量：约 4k-6k LoC。

### 5.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 主持 NPU accuracy signoff；冻结或限制 API/ABI 变更；确保 GPU reference 与 Ascend path 不分叉。 |
| P2 | 修复 accuracy 暴露的 kernel 问题；维护 BF16/FP16 path；协助 Ascend op wrapper 对齐。 |
| P3 | 主导 correctness matrix、tolerance policy、HF regression suite；定位 Qwen3.6/Qwen3.5 precision drift。 |
| P4 | 主导 Ascend NPU accuracy candidate 收敛；stress test、CI/reproducibility；准备 11 月 benchmark 数据结构。 |

### 5.5 本月最大风险

最大风险是提前转入 optimization，导致性能变好但 NPU full-loop accuracy 还没有站稳。10 月必须坚持“GPU reference 先稳定，Ascend accuracy 对齐 reference，所有平台差异都有记录”的节奏。

---

## 6. 2026 年 11 月：Ascend C NPU optimization + benchmarking

### 6.1 月底目标

到 2026-11-30，完成 Ascend C NPU 上的 optimization、benchmark、对比和项目收口。最终主目标是 Ascend NPU 上的 `Qwen/Qwen3.5-122B-A10B`；`Qwen/Qwen3.6-35B-A3B` 保留为 debug/regression/fallback，不作为主验收替代。benchmark 不是接入真实线上服务，而是在本地模拟严肃 traffic：prompts in、prefill first token out，测 latency 和 throughput，并覆盖 skewed MoE routing 场景。GPU 结果保留为 reference 和开发对照；最终可交付结论必须说明 Ascend NPU 上 TAPID 的运行状态、正确性、性能和限制。

### 6.2 骨干工作

1. 固定 benchmark suite：
   - 主模型：Qwen3.5-122B-A10B on Ascend NPU。
   - 回归/兜底模型：Qwen3.6-35B-A3B on Ascend NPU。
   - prompt set。
   - batch/arrival pattern。
   - sequence length distribution。
   - balanced/skewed routing。
   - warmup、采样次数、统计口径。

2. 固定对比对象：
   - vLLM 版本、commit/env。
   - TAPID commit/env。
   - Ascend NPU 拓扑、CANN/驱动/固件版本、host 配置。
   - GPU reference 拓扑和 vLLM baseline 环境。
   - dtype、memory policy、parallelism 参数。

3. Ascend C NPU optimization：
   - 找出最重 bottleneck：attention、MoE dispatch/combine、expert FFN、host-device synchronization、buffer allocation、scoreboard。
   - 优先修掉结构性浪费，再做 kernel micro-optimization。
   - 每次优化前后都有 correctness regression。

4. 输出核心指标：
   - first-token latency：p50/p90/p99。
   - throughput：tokens/s、requests/s。
   - EPLB-specific：迁移次数、迁移延迟、load skew 降低、stall 避免。
   - 稳定性：失败率、长跑结果、资源占用。
   - 平台差异：GPU reference 与 Ascend NPU 结果之间的 correctness/performance 差异。

5. 完成最终材料：
   - benchmark reproduction guide。
   - result tables/plots。
   - 技术报告。
   - limitation 与 future work。
   - 下一阶段开发计划。

### 6.3 人力估计

约 4-6 人月。若 7 月开始的 benchmark spine 没有中断，且 9-10 月 Ascend candidate 持续推进，11 月主要是收敛；如果 11 月才开始 NPU benchmark，则风险极高。

预估新增代码量：约 2k-4k LoC。

### 6.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 审核 Ascend NPU benchmark 公平性和最终结论；决定哪些结果可以对外声明；主持 limitation/future work。 |
| P2 | 修复 NPU/GPU benchmark 暴露的 kernel/perf 问题；提供最终 kernel/profile 解释。 |
| P3 | correctness signoff；确保 Ascend benchmark 样本输出可信；整理 Qwen3.6/Qwen3.5 adapter 限制。 |
| P4 | 主导 Ascend NPU benchmark suite、数据采集、图表、复现脚本和最终报告数据包；维护 GPU/vLLM 对照。 |

### 6.5 本月最大风险

最大风险是 Ascend NPU benchmark 暴露出的性能或正确性问题需要架构级修改。11 月不应再做大改，只做有明确收益和低回归风险的 targeted fixes。若发现结构性问题，应如实写入 limitation 和下一阶段计划，而不是用 GPU 结果替代 NPU 验收。

---

## 7. 内部隐藏门槛

这些门槛不一定作为对外 milestone，但必须作为项目管理硬检查点。

| 日期 | 门槛 | 意义 |
|---|---|---|
| 2026-06-30 | Qwen3.6/Qwen3.5 模型选择、fallback、环境版本冻结 | 防止模型选择拖延到 adapter 阶段。 |
| 2026-07-15 | Phase 5a architecture freeze | DataBlock/Pipeline/SOP/WorkerOP/RequestOP/GrantOP/SDK 边界固定；允许实现 bug，不允许概念级重排。 |
| 2026-07-31 | Registry-driven E2E smoke path；HF oracle 和 vLLM baseline skeleton 可运行 | 第一份严肃架构证据是“无需改 daemon/core 即可扩展”的工程 convention，而不是提前完成 benchmark。 |
| 2026-08-10 | TAPID inference ABI freeze | 保护 P2/P3/P4 并行，不让 9 月全员等主干。 |
| 2026-08-31 | Qwen3.6-weight TAPID-native MoE 层 GPU correctness gate | 保护 9 月 full-loop，并给 EPLB/vLLM comparison 提供真实 runtime substrate。 |
| 2026-08-31 | Ascend C NPU mechanism tests + skeleton | 防止最终验收平台到 10/11 月才真正开始。 |
| 2026-09-15 | GPU N-layer loop 可运行，可逐层 dump；Ascend 主干迁移开始跑 reference case | 给 9 月底 Qwen3.6 full-loop 和 Ascend migration 留调试时间。 |
| 2026-10-15 | Ascend Qwen3.6 full-loop accuracy candidate 可测；Qwen3.5 accuracy path 已开始 | 给 10 月底 NPU accuracy 收敛留时间。 |
| 2026-11-15 | Ascend NPU 上 Qwen3.5-122B-A10B 主要 benchmark 数据采完 | 给报告、复验、补图和修订留时间。 |

---

## 8. Scope 控制原则

为了让 4 人团队在 2026-11-30 前完成，必须明确以下控制线：

1. 7 月目标是 architecture/API convergence + registry E2E，不是完整 TAPID serving，也不是严肃 EPLB/vLLM comparison。
2. 8 月目标是 Qwen3.6-weight TAPID-native MoE 层和 Ascend C 机制验证；MoE 必须跑在 5a registry spine 上，不能退回 isolated demo。
3. 8 月 Ascend C 是机制验证 + skeleton 起步，不是完整 NPU port，但必须给后续 port 留下可继续开发的代码主干。
4. 9 月 full-loop 优先 GPU prefill/forward correctness，同时启动 Ascend 主干迁移；不追求 decode/KV/continuous batching 的完整生产形态。
5. 10 月优先 Ascend C NPU full-loop accuracy，不把 GPU correctness 或早期性能优化当成 NPU accuracy 的替代品。
6. 11 月再集中做 Ascend C NPU optimization + benchmark；Qwen3.5-122B-A10B 是主验收模型，GPU/vLLM 作为 reference 和对照，不替代 NPU 验收。
7. TAPID core 保持 model-neutral；Qwen3.6 与 Qwen3.5 差异只应扩大 adapter/manifest，不应导致 runtime 主干重写。

如果必须压缩范围，优先保留：

1. Phase 5a registry convention 和端到端 smoke path。
2. Qwen3.6-weight TAPID-native MoE 层 correctness。
3. Qwen3.6 full-loop correctness。
4. Ascend NPU 上 Qwen3.6 可运行 candidate。
5. Ascend NPU 上 Qwen3.5 adapter 差异验证、placement 风险评估和最终 benchmark 主路径。
6. vLLM benchmark 可复现对比。

可以延后的内容：

1. 完整生产级 NPU port hardening。
2. decode/KV cache/continuous batching。
3. 低比特量化。
4. 多模型自动识别。
5. production service hardening。
