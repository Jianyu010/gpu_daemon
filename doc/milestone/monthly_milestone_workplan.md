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
| 2026-07-31 | Registry-driven E2E smoke path | 用简单函数填充 Pipeline/SOP/WorkerOP/RequestOP/GrantOP registry，证明无需修改 daemon/core 即可跑通一条端到端路径；同时保留 HF oracle、vLLM baseline、Qwen trace 的准备工作。 | 5a 步骤多且互相依赖；如果 registry/SDK 约定不收敛，P2/P3/P4 无法按 convention 并行。 |
| 2026-08-31 | 完成 TAPID-native MoE 层 + Ascend C NPU 初步机制验证 | GPU 侧完成 Qwen3.6-A3B 路径上的 MoE dispatch/combine/ExpertFFN capability test；Ascend 侧验证 P2P、Host-Device、on-device daemon-worker、host action 等机制是否可映射，并留下可继续开发的 skeleton。 | MoE 层若没有跑在 5a registry spine 上，后续 EPLB/vLLM evidence 会回到 demo；Ascend 机制不确定会拖累最终平台。 |
| 2026-09-30 | TAPID 完成小 MoE 模型 full-loop inference，并启动 Ascend NPU 主干迁移 | TAPID 在 GPU 上用 Qwen3.6 跑通完整 forward/prefill loop，同时把 runtime ABI、adapter、部分 kernel wrapper 和 daemon-worker 骨架迁到 Ascend。 | attention、MoE routing/combine、layer loop、HF 对齐调试与 NPU 抽象迁移同时汇合，容易形成集成拥塞。 |
| 2026-10-31 | 完成主要组件优化、多精度 correctness，并形成 Ascend NPU 可运行候选 | FP32/BF16/FP16 correctness matrix 基本稳定；GPU 作为 reference，Ascend NPU 上完成 Qwen3.6 关键路径或 full-loop 候选；Qwen3.5 进入 NPU 资源/placement 压测。 | 数值漂移定位、GPU/NPU 行为差异、Ascend kernel/daemon 稳定性、性能优化引入 correctness regression。 |
| 2026-11-30 | 在 Ascend NPU 上完成最终 benchmark、对比、报告和后续规划 | 最终验收以 Ascend NPU 上的 Qwen3.5-122B-A10B TAPID 为主：本地模拟真实 traffic，prompts in、prefill first token out，测 latency/throughput，并与 vLLM/GPU reference 对比，形成最终 evidence pack；Qwen3.6 保留为 debug/regression/fallback。 | Ascend benchmark 公平性、可复现性、稳定性；最后阶段发现 NPU 平台级性能或正确性问题。 |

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

## 3. 2026 年 8 月：TAPID-native MoE 层 + Ascend C 机制验证

### 3.1 月底目标

到 2026-08-31，完成 Ascend C NPU 的初步机制验证，并在 GPU 侧完成 TAPID-native MoE 层 capability test。MoE 层必须跑在 5a registry spine 上，覆盖 dispatch、local regroup、ExpertFFN、combine、back-route scatter 等关键路径；`Qwen/Qwen3.6-35B-A3B` 作为 A3/debug 路径用于快速验证。Ascend 的目标是判断 TAPID 架构如何落地，而不是仅写一个可行性报告。

### 3.2 骨干工作

1. Ascend C preliminary tests：
   - Host-Device shared signaling 或等价机制。
   - AICPU/AICore daemon-worker 可行性。
   - device-side queue/state machine。
   - P2P 或 peer signaling 等价路径。
   - host action / DMA trigger 等价机制。
   - 输出“可直接映射 / 需要改造 / 不可行或高风险”的机制矩阵。
   - 形成最小 NPU runtime skeleton 的目录、编译和运行约定，避免 9 月从零搭框架。

2. TAPID-native MoE layer capability：
   - Trace-fed routing table，暂不要求 5b on-device router。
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
| P1：你 | 主持 inference ABI freeze；把 CUDA/TAPID 概念映射到 Ascend 概念；验收 MoE 层是否真正跑在 5a registry spine 上；定义 GPU reference 与 Ascend acceptance 的边界。 |
| P2 | 实现/验证 SwiGLU、MoE FFN、routing/combine 相关 kernel/reference；准备 RMSNorm、RoPE、attention prototype 的 standalone tests。 |
| P3 | 完成 Qwen3.6 adapter 初版；实现 safetensors/manifest 到 `WeightRole` 的映射；搭建 HF/MoE 层 oracle。 |
| P4 | 主导 Ascend C 机制测试；形成机制矩阵和风险报告；维护 vLLM/benchmark runner 不掉线。 |

### 3.5 本月最大风险

最大风险是 8 月只完成 Ascend 报告，或者只完成一个绕开 5a spine 的 MoE demo。这样 9 月会同时面对 loader、kernel、ABI、layer loop、HF debug、NPU port，风险叠加。8 月必须有三个内部硬门槛：

- 2026-08-10 前后：inference ABI 冻结。
- 2026-08-31：TAPID-native MoE 层可跑、可对齐、可 debug。
- 2026-08-31：Ascend NPU skeleton 可编译/可运行最小机制测试。

---

## 4. 2026 年 9 月：TAPID full-loop inference + Ascend 主干迁移

### 4.1 月底目标

到 2026-09-30，TAPID 能在 GPU 上用 `Qwen/Qwen3.6-35B-A3B` 完成 full-loop forward/prefill，并输出可与 HF 对齐的 logits 或中间层结果；同时 Ascend NPU 侧完成 runtime 主干迁移的第一阶段，包括 ABI、adapter、daemon-worker skeleton 和若干核心 op wrapper。随后同一套 model-neutral runtime 机制开始迁移到 `Qwen/Qwen3.5-122B-A10B`。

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

5. 启动 Ascend NPU 主干迁移：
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
| P1：你 | 主导 layer-loop 集成；维护 runtime 主干；裁剪 scope；处理 daemon、scoreboard、buffer lifetime、ABI 冲突等系统问题。 |
| P2 | 完成 attention/MoE/routing/combine kernel 的 correctness-first 版本；修复 kernel-level 数值问题；提供 microbench。 |
| P3 | 主导 Qwen3.6 full-loop adapter 与 HF oracle；定位 layer-wise drift；开始 Qwen3.5 adapter 差异表。 |
| P4 | 主导 Ascend NPU runtime skeleton 迁移；维持 benchmark/repro pipeline；协助 full-loop 测试自动化；把 GPU reference case 转成 NPU acceptance case。 |

### 4.5 本月最大风险

最大风险是 full-loop debug 缺少中间观测点，同时 Ascend 迁移晚启动。如果只能看到最终 logits，不知道哪一层开始漂移，9 月会被数值问题拖垮；如果 9 月还没有 NPU 主干，11 月验收会不可控。必须从一开始支持 per-layer dump、per-op dump、最小 synthetic cases，并把这些 case 同步用于 Ascend。

---

## 5. 2026 年 10 月：优化、多精度正确性与 Ascend 候选版本

### 5.1 月底目标

到 2026-10-31，TAPID 主要组件完成第一轮优化，并能证明 FP32、BF16、FP16 等目标精度下的 correctness。GPU 侧 Qwen3.6 应作为稳定 regression target；Ascend NPU 侧应形成可运行候选，至少跑通 Qwen3.6 关键路径，理想情况下完成 full-loop candidate；Qwen3.5-122B-A10B 应进入 NPU 资源/placement 压测，用于验证最终验收风险。

### 5.2 骨干工作

1. correctness matrix：
   - 模型：GPU 上 Qwen3.6 必须完整；Ascend 上 Qwen3.6 至少关键路径完整，争取 full-loop；Qwen3.5 至少完成 NPU 资源、placement 和关键路径验证。
   - 精度：FP32 reference，BF16/FP16 production path；Ascend 支持的主力精度作为验收重点。
   - 范围：per-kernel、single-layer、full-loop、selected prompt set；GPU/NPU 使用同一套 reference case。

2. 性能优化：
   - 找出最重 bottleneck：attention、MoE dispatch/combine、expert FFN、host-device synchronization、buffer allocation、scoreboard。
   - 优先修掉结构性浪费，再做 kernel micro-optimization。
   - 保持每次优化前后都有 correctness regression。

3. Ascend NPU candidate：
   - 完成 NPU 侧 daemon-worker 主循环或可接受的等价机制。
   - 完成 NPU 侧 host action / data movement 路径。
   - 完成 NPU 侧核心 op wrapper 与错误处理。
   - 对齐 GPU reference case，记录平台差异和剩余 gap。

4. 稳定 runtime：
   - 明确错误处理。
   - 加强 logging/metrics。
   - 减少 benchmark 中的非确定性失败。

### 5.3 人力估计

约 5-7 人月。优化阶段看似 coding 少，但 profile、定位、correctness regression 和 Ascend candidate 收敛成本高。

预估新增代码量：约 4k-6k LoC。

### 5.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 决定优化优先级；处理 runtime bottleneck；冻结或限制 API/ABI 变更；确保 GPU reference 与 Ascend candidate 不分叉。 |
| P2 | BF16/FP16 kernel path；attention/MoE hot path tuning；协助 Ascend op wrapper 对齐；kernel microbench 和 profile。 |
| P3 | correctness matrix、tolerance policy、HF regression suite；定位 precision drift；维护 GPU/NPU 共用 reference cases。 |
| P4 | 主导 Ascend NPU candidate 收敛；stress test、benchmark automation、CI/reproducibility；准备 11 月 NPU 最终 benchmark 数据结构。 |

### 5.5 本月最大风险

最大风险是优化、correctness 和 Ascend port 混在一起推进，导致性能变好但不知道是否仍然正确，或者 GPU 路径稳定而 NPU 路径落后。10 月必须坚持“GPU reference 先稳定，Ascend candidate 对齐 reference，每个优化都有 regression”的节奏。

---

## 6. 2026 年 11 月：Ascend NPU 最终 benchmark、对比和项目收口

### 6.1 月底目标

到 2026-11-30，完成以 Ascend NPU 为最终验收平台的 TAPID benchmark 和对比报告。最终主目标是 Ascend NPU 上的 `Qwen/Qwen3.5-122B-A10B`；`Qwen/Qwen3.6-35B-A3B` 保留为 debug/regression/fallback，不作为主验收替代。benchmark 不是接入真实线上服务，而是在本地模拟严肃 traffic：prompts in、prefill first token out，测 latency 和 throughput，并覆盖 skewed MoE routing 场景。GPU 结果保留为 reference 和开发对照；最终可交付结论必须说明 Ascend NPU 上 TAPID 的运行状态、正确性、性能和限制。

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

3. 输出核心指标：
   - first-token latency：p50/p90/p99。
   - throughput：tokens/s、requests/s。
   - EPLB-specific：迁移次数、迁移延迟、load skew 降低、stall 避免。
   - 稳定性：失败率、长跑结果、资源占用。
   - 平台差异：GPU reference 与 Ascend NPU 结果之间的 correctness/performance 差异。

4. 完成最终材料：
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
| 2026-08-31 | TAPID-native MoE 层 GPU correctness gate | 保护 9 月 full-loop，并给 EPLB/vLLM comparison 提供真实 runtime substrate。 |
| 2026-08-31 | Ascend NPU skeleton 可运行最小机制测试 | 防止最终验收平台到 10/11 月才真正开始。 |
| 2026-09-15 | GPU N-layer loop 可运行，可逐层 dump；Ascend 主干迁移开始跑 reference case | 给 9 月底 correctness 和 NPU 迁移留调试时间。 |
| 2026-10-15 | FP32 + BF16/FP16 correctness matrix 大部分通过；Ascend Qwen3.6 candidate 可测 | 给 10 月底优化和 NPU candidate 收敛留时间。 |
| 2026-11-15 | Ascend NPU 上 Qwen3.5-122B-A10B 最终 benchmark 主要数据采完 | 给报告、复验、补图和修订留时间。 |

---

## 8. Scope 控制原则

为了让 4 人团队在 2026-11-30 前完成，必须明确以下控制线：

1. 7 月目标是 architecture/API convergence + registry E2E，不是完整 TAPID serving，也不是严肃 EPLB/vLLM comparison。
2. 8 月目标是 TAPID-native MoE 层和 Ascend C 机制验证；MoE 必须跑在 5a registry spine 上，不能退回 isolated demo。
3. 8 月 Ascend C 是机制验证 + skeleton 起步，不是完整 NPU port，但必须给后续 port 留下可继续开发的代码主干。
4. 9 月 full-loop 优先 GPU prefill/forward correctness，同时启动 Ascend 主干迁移；不追求 decode/KV/continuous batching 的完整生产形态。
5. 10 月多精度优先 FP32、BF16、FP16，不扩展到量化全家桶；Ascend candidate 比 GPU 极限优化更优先。
6. 11 月 benchmark 是 Ascend NPU 上的本地严肃 traffic 模拟，不接入真实线上服务；Qwen3.5-122B-A10B 是主验收模型，GPU/vLLM 作为 reference 和对照，不替代 NPU 验收。
7. TAPID core 保持 model-neutral；Qwen3.6 与 Qwen3.5 差异只应扩大 adapter/manifest，不应导致 runtime 主干重写。

如果必须压缩范围，优先保留：

1. Phase 5a registry convention 和端到端 smoke path。
2. TAPID-native MoE 层 correctness。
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
