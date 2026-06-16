# TAPID 月度里程碑工作计划（2026-06 至 2026-11）

本文档记录 TAPID 在 2026 年 7 月至 11 月的月度目标、关键风险、工作主干和 4 人团队分工。计划假设：

- 团队最多 4 人，均可使用强 AI coding agents 辅助开发、测试、脚本生成、文档整理和重复性代码迁移。
- 你作为主架构工程师，负责项目主干、关键 ABI、集成节奏、技术取舍和最终验收。
- TAPID 已有基础包括：GPU persistent daemon/worker、CoordSystem、ExpertShare/EPLB 基础、RuntimeConfig、PipelineDescriptor、IPC service、Python client 等。
- 模型选择固定为：
  - 早期调试模型：`Qwen/Qwen3.6-35B-A3B`。轻量、迭代快，用于单层、kernel、loader、HF oracle 和端到端 bring-up。
  - 7 月 EPLB 严肃目标与最终主展示模型：`Qwen/Qwen3.5-122B-A10B`。规模足够大，EP/EPLB 有意义，适合作为 TAPID 对比 vLLM 的主要证据模型。
- TAPID core 必须保持模型无关。Qwen3.6 与 Qwen3.5 的结构差异通过 adapter/manifest 吸收，不允许把某个 checkpoint 的细节写死进 runtime 主干。
- 最终验收平台以 Ascend NPU 为准。GPU 路线用于快速开发、正确性参考、EPLB 早期证据和 vLLM 对比基线；从 9 月开始，所有核心 runtime/adapter/kernel 工作都必须同步考虑 Ascend 落地，11 月最终 evidence pack 应包含 Ascend NPU 上的 TAPID 运行结果。

---

## 0. 月度目标总览

| 截止日期 | 月度目标 | 目标简述 | 最重工作 / 最大风险 |
|---|---|---|---|
| 2026-07-31 | GPU 上完成 TAPID vs vLLM 的真实 EPLB 对比 | 以 Qwen3.5-122B-A10B 为严肃目标，构造/捕获 MoE routing 负载，在 GPU 上比较 TAPID EPLB 与 vLLM 在 skewed expert load 下的表现；Qwen3.6-35B-A3B 用于早期 trace/debug。 | 公平且可信的 benchmark 方法；把现有 ExpertShare/CoordSystem 接到真实 MoE 负载与可解释指标上。 |
| 2026-08-31 | 完成 Ascend C NPU 初步机制验证，同时完成 GPU 单层推理内部门槛 | Ascend 侧验证 P2P、Host-Device、on-device daemon-worker、host action 等机制是否可映射；GPU 侧完成 Qwen3.6 单层 MoE/attention 关键路径 bring-up。 | Ascend 机制不确定；GPU inference ABI 若未冻结，会阻塞 9 月全链路，也会让后续 NPU port 变成重写。 |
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

## 2. 2026 年 7 月：GPU EPLB 真实对比

### 2.1 月底目标

到 2026-07-31，完成 GPU 上 TAPID 与 vLLM 的 EPLB 对比。目标模型以 `Qwen/Qwen3.5-122B-A10B` 为主，使用其 MoE 规模和 expert 分布构造严肃工作负载；`Qwen/Qwen3.6-35B-A3B` 用于更快的早期调试和 trace 管道验证。

本月目标不是完成 TAPID 全 LLM 推理，而是证明 TAPID 现有的 device-initiated coordination / ExpertShare / EPLB 机制能在真实 MoE 负载形态下产生可测优势。

### 2.2 骨干工作

1. 固定 benchmark 方法：
   - 明确 vLLM baseline 版本、启动参数、GPU 拓扑、batch/seq/prompt 分布。
   - 明确 TAPID EPLB 指标：expert load skew、迁移触发延迟、迁移完成延迟、吞吐恢复、stall 时间、GPU 利用率。
   - 明确哪些比较是 full vLLM serving，哪些是 MoE/replay 层面对比，避免口径混乱。

2. 建立 Qwen MoE trace/replay 管道：
   - 从 Qwen3.6 先跑通 router trace/debug。
   - 将 workload 映射到 Qwen3.5-122B-A10B 的 expert 规模与 top-k 形态。
   - 支持 balanced、mild skew、heavy skew 三类输入。

3. 接通 TAPID EPLB 实测路径：
   - 让现有 CoordSystem/ExpertShare 输出可观测事件。
   - 记录 request、grant、host action、migration done、router map update 等时间线。
   - 确保 benchmark 可重复运行。

4. 形成 7 月 evidence pack：
   - benchmark 命令、环境说明、原始日志、解析脚本、图表和简短结论。

### 2.3 人力估计

约 3-4 人月。AI agents 可显著减少脚本、日志解析、图表和重复 glue code，但 benchmark 方法、公平性和关键 runtime 接入仍需人工主导。

预估新增代码量：约 2k-3.5k LoC。

### 2.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 定义 EPLB comparison 口径；接入 TAPID runtime 事件；冻结 7 月 benchmark 的“可声明结论”；review 所有会影响主干 ABI 的改动。 |
| P2 | 增加 GPU 侧 MoE replay/counting 支持；补齐必要的 expert-load counter；保证 replay kernel 足够稳定可测。 |
| P3 | 搭建 Qwen3.6/Qwen3.5 router trace 格式；用 HF 侧脚本生成/验证 expert 分布；准备后续 adapter 所需的 tensor-name 观察。 |
| P4 | 搭建 vLLM baseline 和 benchmark runner；输出 latency/throughput/utilization 数据；整理 7 月 evidence pack。 |

### 2.5 本月最大风险

最大风险是 benchmark 口径不清：如果 TAPID 测的是 MoE replay，而 vLLM 测的是完整 serving，必须在报告中明确“比较的是 EPLB 机制效果”，不是完整 engine 的吞吐胜负。7 月的目标是证明 TAPID architecture differentiator，不是提前完成 11 月最终 benchmark。

---

## 3. 2026 年 8 月：Ascend C 机制验证 + GPU 单层门槛

### 3.1 月底目标

到 2026-08-31，完成 Ascend C NPU 的初步机制验证，并在 GPU 侧完成至少一个 Qwen3.6 单层推理内部门槛。Ascend 的目标是判断 TAPID 架构如何落地，而不是仅写一个可行性报告；GPU 单层门槛是为了保护 9 月 full-loop，同时为 NPU port 提供 reference。

### 3.2 骨干工作

1. Ascend C preliminary tests：
   - Host-Device shared signaling 或等价机制。
   - AICPU/AICore daemon-worker 可行性。
   - device-side queue/state machine。
   - P2P 或 peer signaling 等价路径。
   - host action / DMA trigger 等价机制。
   - 输出“可直接映射 / 需要改造 / 不可行或高风险”的机制矩阵。
   - 形成最小 NPU runtime skeleton 的目录、编译和运行约定，避免 9 月从零搭框架。

2. 冻结 TAPID inference ABI：
   - `ModelConfig`
   - `TensorDesc`
   - `WeightDesc` / `WeightRole`
   - dtype enum
   - activation arena contract
   - layer-loop contract
   - adapter/manifest 边界

3. GPU 单层 bring-up：
   - Qwen3.6 的单层 attention + MoE FFN 数据流。
   - per-kernel reference tests。
   - HF layer-wise oracle 能读出对齐目标。

### 3.3 人力估计

约 4-5 人月。Ascend 约 1.5-2 人月，GPU inference ABI + 单层 bring-up 约 2.5-3 人月。由于最终验收在 Ascend，8 月的 Ascend 产出必须是可继续开发的 skeleton 和风险矩阵，不只是实验日志。

预估新增代码量：约 3k-5k LoC。

### 3.4 分工

| 人员 | 任务 |
|---|---|
| P1：你 | 主持 inference ABI freeze；把 CUDA/TAPID 概念映射到 Ascend 概念；决定哪些抽象必须 architecture-neutral；review 单层数据流；定义 GPU reference 与 Ascend acceptance 的边界。 |
| P2 | 实现/验证 RMSNorm、RoPE、SwiGLU、MoE FFN、attention prototype 的 standalone reference tests。 |
| P3 | 完成 Qwen3.6 adapter 初版；实现 safetensors/manifest 到 `WeightRole` 的映射；搭建 HF 单层 oracle。 |
| P4 | 主导 Ascend C 机制测试；形成机制矩阵和风险报告；维护 vLLM/benchmark runner 不掉线。 |

### 3.5 本月最大风险

最大风险是 8 月只完成 Ascend 报告，却没有完成 GPU inference ABI、单层门槛和 NPU skeleton。这样 9 月会同时面对 loader、kernel、ABI、layer loop、HF debug、NPU port，风险叠加。8 月必须有三个内部硬门槛：

- 2026-08-10 前后：inference ABI 冻结。
- 2026-08-31：Qwen3.6 至少单层路径可跑、可对齐、可 debug。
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
| 2026-07-15 | vLLM baseline 和 HF oracle skeleton 可运行 | benchmark/correctness 从 7 月开始成熟。 |
| 2026-07-31 | Qwen3.5-122B-A10B EPLB comparison evidence pack | 第一份严肃架构证据。 |
| 2026-08-10 | TAPID inference ABI freeze | 保护 P2/P3/P4 并行，不让 9 月全员等主干。 |
| 2026-08-31 | Qwen3.6 单层 GPU correctness gate | 保护 9 月 full-loop。 |
| 2026-08-31 | Ascend NPU skeleton 可运行最小机制测试 | 防止最终验收平台到 10/11 月才真正开始。 |
| 2026-09-15 | GPU N-layer loop 可运行，可逐层 dump；Ascend 主干迁移开始跑 reference case | 给 9 月底 correctness 和 NPU 迁移留调试时间。 |
| 2026-10-15 | FP32 + BF16/FP16 correctness matrix 大部分通过；Ascend Qwen3.6 candidate 可测 | 给 10 月底优化和 NPU candidate 收敛留时间。 |
| 2026-11-15 | Ascend NPU 上 Qwen3.5-122B-A10B 最终 benchmark 主要数据采完 | 给报告、复验、补图和修订留时间。 |

---

## 8. Scope 控制原则

为了让 4 人团队在 2026-11-30 前完成，必须明确以下控制线：

1. 7 月 EPLB 目标是机制和架构证据，不是完整 TAPID serving。
2. 8 月 Ascend C 是机制验证 + skeleton 起步，不是完整 NPU port，但必须给后续 port 留下可继续开发的代码主干。
3. 9 月 full-loop 优先 GPU prefill/forward correctness，同时启动 Ascend 主干迁移；不追求 decode/KV/continuous batching 的完整生产形态。
4. 10 月多精度优先 FP32、BF16、FP16，不扩展到量化全家桶；Ascend candidate 比 GPU 极限优化更优先。
5. 11 月 benchmark 是 Ascend NPU 上的本地严肃 traffic 模拟，不接入真实线上服务；Qwen3.5-122B-A10B 是主验收模型，GPU/vLLM 作为 reference 和对照，不替代 NPU 验收。
6. TAPID core 保持 model-neutral；Qwen3.6 与 Qwen3.5 差异只应扩大 adapter/manifest，不应导致 runtime 主干重写。

如果必须压缩范围，优先保留：

1. Qwen3.5-122B-A10B EPLB 对比证据。
2. Qwen3.6 full-loop correctness。
3. Ascend NPU 上 Qwen3.6 可运行 candidate。
4. Ascend NPU 上 Qwen3.5 adapter 差异验证、placement 风险评估和最终 benchmark 主路径。
5. vLLM benchmark 可复现对比。

可以延后的内容：

1. 完整生产级 NPU port hardening。
2. decode/KV cache/continuous batching。
3. 低比特量化。
4. 多模型自动识别。
5. production service hardening。
