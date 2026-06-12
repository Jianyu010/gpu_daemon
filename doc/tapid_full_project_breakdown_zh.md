# TAPID — 全项目工作分解（从零开始）

**目的：** 假设从零开始干净地构建整个 TAPID 项目时的标准分解——每一个工作包（WP），按真实依赖顺序排列。**层（Tier）顺序 = 依赖顺序，而非串行执行时间表。** 执行以**四条并行泳道（G1–G4，§0.5）在依赖门禁之后**推进：ABI 冻结门禁（WP1.1 + Tier 2，含 WP2.8）解锁所有泳道；每层的可演示项是泳道检查点，不是全局栅栏；Tier 15 是横切层、明确不参与排序；刻意的重叠在原处标注（T1 的"主机先行、设备激活"与 T3 并行；G4 第 1 天即对仿真器开工）。唯一的排序规则是：任何泳道在另一层契约的门禁通过之前，不得*集成*该契约。结尾章节（《干净顺序 vs 实际探索》）将这一理想顺序映射到 TAPID 实际的探索式构建顺序，并陈述教训。审计现有代码已关闭哪些工作包是**独立的后续工作**；每个 WP 带有 `built@` 标签（实际落地的 TAPID 阶段；`—` = 尚未实现）以为该审计做预备。

**范围 = 完整愿景：** 单节点多 GPU MoE LLM 推理引擎，具备设备发起的协调通道（device-initiated coordination channel），可扩展到多节点。模块 M0–M11 定义于**附录 A**（架构定位 + 模块图）。

**高度规则（管理说明）：** 本文档为每个 WP 明确**为什么（why）、做什么（what）、目标/验收（goal/acceptance）以及冻结的契约（contract）**——并刻意止步于此。WP 边界内的实现策略属于负责该 WP 的工程师，通过门禁里程碑（契约测试 + 层级可演示项）评审，而非预先规定。**Tier 1 是唯一的全深度示范章节**——它是决定整个项目"无需重构"上限的地基，同时展示了其他 WP 负责人在*各自边界内*应达到的深度标准。WP 内的建议（recommendation）均明确标注——它们是工程师可以有理由推翻的默认值。

---

---

# 第 0 部分 — 项目范围（SOW 摘要）

*本部分即项目的 SOW——独立的 SOW 文档已合并至此并退役。内容与本文档锁定的决策一致（仅 prefill 的演示、PagedHBM 地基、注意力家族）。先读本部分理解全貌，再进入逐个工作包。*

## 0.1 论题与资助成果

TAPID 是一个**主机–XPU 协同执行运行时（co-execution runtime）**：一个常驻设备的推理服务，主机与之*协调*而非*驱动*。本次资助（4 人 × 6 个月）将现有 TAPID 演示打造为**最小化全深度推理引擎**，单节点运行一个真实 MoE 模型（DeepSeek-V2-Lite）——**全深度 prefill**，logits **对 HuggingFace 校验**、吞吐**对 vLLM 基准测试**——并在**偏斜路由下的动态 EPLB** 上演示架构差异化能力（设备发起的协调通道）。交付物：经验证的架构 + 冻结的公开 API + 可复现的基准——不是产品，不是 PyTorch/vLLM 的替代品。

## 0.2 问题（为什么需要这个架构）

传统上**主机拥有控制环路**：它发起每次 kernel/graph 启动、做出每个调度决策；XPU 是被动响应者，启动之间处于盲区。现代模型架构日益**条件化**（MoE 路由、投机解码、early-exit、变长生成）：每个条件分支都产生**只有设备在飞行中才知道**的信息，而做出反应的资源（内存、DMA、集合通信尺寸、准入、放置）却在主机上。在 TAPID 瞄准的"整环路在设备上"（常驻 megakernel）形态中，这一鸿沟若无**设备发起通道**则不可逾越——设备在 kernel 中途推送数据依赖的信号，无同步栅栏。该通道买到三样东西：观察而不停顿、提早启动慢动作以重叠、在数千个 decode 步上复利累积。当信号是数据依赖的*且*反应需要主机资源时，用例才成立——偏斜路由下的 EPLB 是典范契合。

## 0.3 定位（一段话 + 指引）

TAPID **低于 PyTorch，并吞并了如今位于 PyTorch 之上、服务调度器中的职责**——准入、专家路由、EP 负载均衡——把它们拉进设备或一条紧凑的设备↔主机反应环路。它是一个深而窄的垂直切片，不是任何一层的精简版：拥有执行运行时（常驻 `omni_entry` 取代 launch/stream/graph 重放/主机 NCCL），在 worker 契约下自带 kernel 库（block 作用域、tile 独立——原版 FlashAttention/cuBLAS 不可链接），并用声明式规格取代模型定义代码（PipelineDescriptor + 权重清单；无 autograd、无编译器）。最近邻：自动 megakernel 编译器（Mirage/MPK）——它们编译出*静态*融合 kernel；TAPID 保持*动态可调度且反应式协调*，这正是 EPLB 演示得以表达的原因。逐层对照表见附录 A.1。

## 0.4 范围立场：可比较，而非可插入

把 TAPID 插到 vLLM 调度器之下，等于把准入/批处理/KV 所有权交还给逐步主机环路——恰是设备发起通道增益最小的形态——且两个目标场景都是 vLLM 调度器已然拥有的调度层重设计。**在 vLLM 的调度器内部无法演示本论题。** 取而代之：**HuggingFace = 正确性神谕**（逐层 FP32 对比），**vLLM = 外部性能基线**（同模型、同 prompt）。vLLM 互操作列为未来工作，不在本期构建。

## 0.5 按职能组的范围（4 条工作流 × 层）

| 组 | 负责（层） | 核心交付 | 长杆 / 风险 |
|---|---|---|---|
| **G1 地基**（很可能是架构师本人） | T1 PagedHBM + T2 描述符 | 页池、区域滑块、ABI 冻结门禁（WP1.1）、ModelConfig/WeightPool/TensorDesc | epoch/收缩协议（v1 推迟为只扩张）；WP1.1 通过前阻塞所有人 |
| **G2 Kernel** | T10 | 运行时维度 GEMM、norm、SwiGLU、RoPE、**注意力家族**（MLA 先走解压路径）、**MoE 路由 kernel** | 注意力正确性——研究级；MoE kernel 触及调度 |
| **G3 主机与生命周期** | T11 + T5/T8 增量 + T12 客户端 | config/safetensors/适配器、PlanBuilder、**LoadModel**（由 T1 变为真实）、tokenizer 边界、Python API | 全深度集成调试 |
| **G4 演示与证据** | T13 + T9 增量 + WP15.6 | HF 神谕、基准、vLLM 基线、**BufferLease** + EPLB 接线、CI | 第 1 天即可对 eplb_sim 开工；随 G1–G3 落地迁移到真实运行时 |

成本结构（两个发现）：EPLB 测量装置已以可信仿真器形式存在（`scripts/eplb_sim/`），设备侧协调机制（CoordSystem）已建成且可扩展——因此**约 80% 的投入是补完引擎基底**；头条场景本身很便宜（一个 `ConditionType` + 接线）。新代码总量 ≈ 5,000–5,500 行（按现有约 6,100 行运行时校准）；**24 人月激进但可行**，前提是严格限定范围。砍掉 decode/KV（仅 prefill 演示）与加入 PagedHBM v1 大致工作量相抵。风险集中于：T1 冻结门禁延误（阻塞全体）、注意力数值正确性、对 HF 的全深度漂移（约 27 层）。

**指示性里程碑：** M1 ABI 门禁通过，T1 主机侧 + kernel 脚手架并行 · M2 T1 E2E（分页 GEMM、免重启重装）；基础 kernel 对神谕全绿 · M3 注意力路径 1 通过；单层 prefill E2E · M4 MoE 路由 + 层循环；全深度 prefill · M5 全深度 logits 与 HF 一致；LoadModel 循环；BufferLease 实测 · M6 EPLB 对 vLLM 基准；白皮书 + 可复现证据包。

## 0.6 两个场景适配（价值叙事）

本期构建的是**通用**运行时；场景是架构使之变得便宜的下游适配。**资助头条——偏斜路由下的动态 EPLB：** 每专家 token 计数是设备独有信号；反应（权重迁移/复制）需要主机 DMA + 放置——通道的典范契合，机制已建成（`ExpertShare`），演示 = 偏斜感知触发器 + 真实 router 计数 + 对 vLLM 异步 EPLB 的基准。**延伸 / 下一期——层级连续重批处理**（协作组的工作）：需要连续批处理 + 跨组集成；基底（KV 页表接口、依赖模型、BatchContext）刻意为此留门。重批处理的形态正是*制造*小而偏斜批次、令 EPLB 变难的源头——两者互相成就。

## 0.7 完成定义（已对齐）

1. DeepSeek-V2-Lite **全深度 prefill**，单节点，真实运行时端到端。
2. Logits 与 HuggingFace 逐层在 FP32 容差内**一致**（黄金神谕装置）。
3. **公开 API/ABI 冻结并文档化**（模型描述、流水线/分派、协调、主机控制四个表面）。
4. **对 vLLM 的动态 EPLB 基准**，出自固定环境、可复现、复用 eplb_sim。
5. **定位白皮书**，以基准为证据。

## 0.8 非目标

不是 PyTorch 替代品（无 autograd/张量代数/Python 建模）· 不可插入 vLLM（仅作基线）· 无多节点（Phase 6 仅留架构余量——CoordSystem 之下的传输层，见 Tier 14）· 无量化/GGUF/BF16 kernel（FP32 优先，元数据保留）· 资助演示中无 decode / KV cache / 连续批处理（仅 prefill；"always-prefill" 兜底已记录）· 仅一个手写 DSv2-Lite 适配器（无 HF 自动检测）· 无树外扩展 SDK。

---

---

# 地基块（Tier 0–2）

*这里的一切要么是约定（convention），要么是内存基底（substrate），要么是冻结的结构体签名。ABI 冻结门禁 = WP1.1 + Tier 2 联合评审。此块完成后，四名工程师即可在稳定契约之后并行工作。*

---

## Tier 0 — 平台地基

**WP0.1 构建系统与目标** `[infra · @Phase0]`
- **为什么：** 在 `make` 能产出可运行二进制之前，任何东西都无法验证；构建系统是之后每项任务的试验台。它是骨架而非冻结产物——每加一个新文件就长一行。
- **做什么：** Makefile、`ARCH=sm_89`、CUDA 工具链选择、`tapid` + 测试目标、多 GPU 可用性轮询。
- **目标：** 第一天即拥有"编译→运行→测试"循环；新增一个源文件只需改一行。

**WP0.2 设备状态模型** `[M0/core · @Phase0]`
- **为什么：** TAPID 全部的主机↔设备通信建立在三条约定之上；若不从第一行代码起统一，之后每个模块都会发明自己的版本，且彼此无法互操作。
- **做什么：** (a) 所有设备状态经由 `__constant__ DeviceConfig d_config`——共享指针不走 kernel 参数；(b) pinned-mapped 缓冲原语（`cudaHostAllocMapped`，UVA 设备指针一致性）；(c) 原子/栅栏规则——跨边界用 `thread_scope_system`，块内用 `thread_scope_device`，任何对设备外可见的发布前调用 `__threadfence_system()`。
- **目标：** 三条规则文档化 + 一个覆盖各规则的最小编译示例。

**WP0.3 状态机缓冲模式** `[M0/core · @Phase0]`
- **为什么：** TAPID 只有一种通信机制——以 `status` 字段为状态机的共享结构体。队列、计分板、命令通道、协调槽位全是它的实例。一个模式，验证一次，处处复用。
- **做什么：** 生产者写字段 → 栅栏 → release-store 状态；消费者 acquire-load 状态 → 读字段。模板 + 参考实现。
- **目标：** 用一个主机↔设备 ping-pong 测试证明该模式；之后所有结构体引用它。

**WP0.4 测试基础设施** `[infra · @Phase0–4 自然生长]`
- **为什么：** 设备端守护进程（daemon）无法像主机代码那样做单元测试；可测试性必须被*设计*出来（可注入状态、专用契约运行器），否则唯一的测试就变成"跑整个系统"。
- **做什么：** 独立工作负载（standalone-workload）约定——每层交付编译为专用运行器的设备端契约测试（`phase3_contracts.cu` 风格）外加一个 E2E 运行器；daemon 可由注入状态驱动（`CoordType::TestEcho` 模式）。
- **目标：** 每层的可演示项都是一个可执行目标，而非手工流程。

**层级可演示项：** 主机写一个 pinned-mapped 标志；一个平凡 kernel 在栅栏后观察到它；契约运行器骨架构建并通过。

---

## Tier 1 — 内存地基：PagedHBM  ★ 全深度章节

> **使命：** TAPID 中每一字节 HBM 量级的内存都是单一每设备页池中的一页，按逻辑区域（region）分组，区域大小是**运行时滑块（slider）**。不存在 HBM 量级的编译期常量。这一层决定整个项目的灵活性上限：免重启的 `LoadModel`、运行时可调的 batch/缓冲大小、设备速度的缓冲租约（lease），都*在这里成为机制上可能*——否则永无可能。本层由一名工程师端到端负责（约 2 人月）。

### 已定设计决策（理由已记录；这些是决策，不是建议）

1. **基于启动期 slab 的软件分页——而非 CUDA VMM。** 每设备在 `tapid start` 时一次 mega-`cudaMalloc`（≈ 全部可用 HBM，永不释放），按算术切分为页。理由：页表必须**可被设备操纵**（表项是普通内存；设备一次 CAS 即是一次重映射，ns–µs 级）。CUDA VMM 的转换表是硬件 MMU 页表——对设备代码不可见、不可触；重映射是主机驱动调用（µs–ms 级）。因此 VMM 完全无法服务快环路。slab + 软件页表以更少的活动部件交付全部所需灵活性。**VMM 保留为 v2 后端选项**（物理碎片整理、惰性提交、按区域的对等访问授权），靠一条纪律保持开放：页表存**页索引而非裸指针**——索引解析到什么可以改变而不触动任何消费者。
2. **双环路控制拆分。** *慢环路（主机，按 epoch）：* 总池切分、安全点上的区域再配比、模型装载/卸载。*快环路（设备，每步）：* 从已供给区域中做精确适配的页**指派**（租约、环形游标）——纯设备端记账，无驱动调用。设备永远不能映射/解除映射物理内存；它只能再指派慢环路已供给的部分。这一拆分是对"飞行中弹性"的诚实回答：容量以 epoch 速度移动，指派以设备速度移动。
3. **`PAGE_SIZE` 是启动期常量**（在 `tapid start` 时设定），而非编译期。*建议：* 默认 2 MB（与 VMM 粒度匹配以兼容 v2；页表很小——140 GB 设备约 7 万表项）；仅当 eplb_sim 轨迹显示路由块 ≪ 2 MB 时再讨论。
4. **权威页表 + 区域元数据驻留 HBM**，而非 pinned DRAM。GPU 读 pinned-mapped 内存每次访问都不带缓存地跨 PCIe——在热路径上是致命的。主机的编辑经 `HostCommandQueue` → 解码 daemon → 栅栏（既有的 `RuntimeConfig` 模式）。pinned-mapped *镜像*仅供主机观测。
5. **Worker 永不查表。** JobIssuer（设备 daemon）在**构建 job 时**把逻辑引用解析为物理指针；`Job` 携带裸指针。翻译成本按 job 计，按元素计为零。（与 JobIssuer 现有的 weight slot 处理同一模式。）
6. **常量法则：** 编译期 = kernel tile 几何 + 元结构容量（`MAX_REGIONS`、队列槽数）。启动期 = `PAGE_SIZE`、slab 大小。运行时 = 一切 HBM 量级的尺寸（区域大小、batch 容量、模型维度）。

### 工作包（按构建顺序）

**WP1.1 ABI 结构体——冻结门禁** `[M0 · —]`
- **为什么：** 这些签名将被所有模块永久读取；Tier 3 之后改一个字段就是一次横切重构。这是全项目杠杆率最高的一次评审。
- **做什么：** `RegionDesc{region_id, policy, extents[], cursor, epoch, version}`；页表布局（基于索引）；区域 id 枚举（weights | arena | routed | swap | reserved）；元容量；ABI 版本戳。每个结构体留保留字节（加法式变更的保险）。
- **与 Tier 2 的契约：** `WeightSlot`/`TensorDesc` 从第一天起就引用 `(region_id, region_offset)`——**与 Tier 2 负责人的联合签名评审即是门禁**；评审通过前 Tier 1 与 Tier 2 不写任何其他代码。
- **目标/验收：** 签字确认的头文件，带版本戳与 `static_assert` 尺寸锁。

**WP1.2 页池核心** `[M0 · —]`
- **为什么：** 上层一切假设的物理基底。
- **做什么：** `tapid start` 时按设备分配 slab；页算术（`phys = slab_base + idx × PAGE_SIZE`）；空闲页记账；按启动配置切出默认区域。
- **目标/验收：** 主机单元测试——切分算术、记账精确性、全 slab 覆盖（无一页失账）。

**WP1.3 各区域逻辑分配器** `[M0 · —]`
- **为什么：** 不同生命周期需要不同分配语义；在*这里*为每个区域选定策略，才能让碎片化在构造上不可能发生。
- **做什么：** **bump**（weights——连续 extent，仅在模型卸载时重置）；**ring**（arena——每步重置；routed 缓冲——每层重置，租约生命周期一致使 free-list 不必要）；**slot**（swap 区域）。设备端原子实现 + 主机端视图。为需要平直 stride 的张量提供 `AllocContiguous(n_pages)` 保证。
- *建议：* 区域 = **extent 列表**，而非单一连续段（单段设计会把碎片化在上一层重演：扩张区域 A 需要与其*相邻*的空闲页）。weights 分配器把每个张量放进单一 extent 内；extent 很大，张量放得下。
- **目标/验收：** 设备契约测试——多 block 争用下的分配器原子性；ring 重置 O(1)；bump 永不把张量跨 extent 切开。

**WP1.4 解析层** `[M0/M1 · —]`
- **为什么：** 让分页对 kernel 不可见——正是这一性质使 Tier 10 的所有 kernel 都能以"无分页意识"的方式编写。
- **做什么：** JobIssuer 侧辅助函数：构建 job 时 `(region_id, offset)` → 物理指针；`WeightSlot`/`TensorDesc` 查找的集成点。
- **目标/验收：** 由分页引用构建的 job 执行的 kernel 读写正确的物理页（带毒化相邻页的契约测试）。

**WP1.5 滑块协议（区域再配比）** `[M0/M3 · —]`
- **为什么：** 这使区域大小成为*运行时滑块*而非启动期切分——也使 `LoadModel`（Tier 11）成为真实功能而非变相重启。
- **做什么：** 新增 `HostCommandType::UpdateRegion`（命令集 3→4）；**扩张** = 认领空闲页，任意时刻允许；**收缩** = 仅在区域各自的安全点（arena：步边界；routed：层边界；weights：模型卸载），由设备端 epoch 栅栏强制执行。
- **分期说明：** v1 只交付**任意时刻扩张 + 仅模型卸载时收缩**；待 epoch 协议加固后再引入服务中收缩（本层唯一真正有风险的项——见风险登记表）。
- **目标/验收：** 在两次伪模型装载之间对 weights↔arena 再配比而无需进程重启；epoch 栅栏契约测试（无在途 job 触及正在收缩的区域）。

**WP1.6 租约原语** `[M0/M4 · —]`
- **为什么：** Tier 9 的 `BufferLease` 会合协议（MoE 路由缓冲的精确适配）将调用的设备速度分配钩子。把*原语*放在这里，使*协议*（握手、背压）干净地留在协调层。
- **做什么：** routed 区域上的按层 ring 分配/重置，可由设备 daemon 调用；返回页 extent（"VA 账本"条目）。
- **目标/验收：** 契约测试——n 个请求者并发租约，层边界批量重置，跨层零泄漏。

**WP1.7 可观测性 + 不变量** `[M0 · —]`
- **为什么：** 机器检查的不变量是监督的替代品——它们让违规在测试期大声暴露，而非默默腐蚀 HBM。
- **做什么：** 页记账计数器经 pinned 镜像对主机可见；**泄漏不变量：每一页 ∈ 空闲 ∪ 恰好一个区域**，作为可检查谓词；重置时调试毒化；每个发布结构体带版本戳。
- **目标/验收：** CI 中每个契约/E2E 测试后泄漏检测器绿灯。

**WP1.8 层级测试** `[infra · —]`
- **做什么：** 主机单元（切分/滑块算术）、设备契约（原子、栅栏、epoch）、以及层级 E2E。
- **层级可演示项（= WP1.8 E2E）：** 把权重装入 weights 区域 → 从分页内存跑一次 GEMM → 区域再配比 → 装载一个*更大*的伪模型——**不重启、不重编译。**

### 执行分期（化解表面上的循环依赖）

设备端部分（原子分配器、`UpdateRegion` 解码、JobIssuer 解析）在 Tier 3 的 kernel 骨架存在之前无法*执行*。但不存在循环依赖：本层分两阶段交付——**(a)** 冻结的 ABI 结构体 + 主机端实现，零 kernel 即可完整做主机单元测试；**(b)** 设备端库，在 Tier 3 骨架跑起来的那一刻激活。全程一个负责人（"主机先行，设备激活"）。现实的人员安排：Tier 1 工程师写主机端的同时，另一名工程师在冻结的 WP1.1 ABI 之后并行搭建 Tier 3。

### 风险登记表（层内）

| 风险 | 缓解 |
|---|---|
| 收缩/静默正确性（唯一吓人的项） | v1 只扩张 + 卸载时收缩；epoch 协议加固后才做服务中收缩 |
| WP1.1 单人设计导致 ABI 反复 | WP1.1 + Tier 2 联合评审是硬门禁；评审前不写代码 |
| 分配器争用 | 设计上有界——请求者 ≈ GPU 数；ring 重置是批量 O(1) |
| 热路径误用 pinned 镜像 | 上文规则 4 + 断言设备热路径不读镜像的契约测试 |

### 工作量

约 1,700 行（结构体+池+分配器 ~600 · 滑块+解码 ~300 · 解析 ~300 · 测试 ~500）≈ **2 人月**，一名工程师，按现有 daemon 子系统（每个 600–1100 行）校准。部分自筹资金：原固定区域 WeightPool 计划缩减为 Tier 2 的一个薄客户端。

---

## Tier 2 — 模型内存描述符

*Tier 1 之上的命名/描述层：存在哪些数据、住在哪里、什么形状。这里所有结构体在 WP1.1 联合门禁处冻结。实际构建中这一层被推迟到了 Phase 5——代价最高的一次顺序错误（见结尾教训）。*

**WP2.1 ModelConfig（运行时维度）** `[M0 · @Phase5]`
- **为什么：** kernel 硬编码 `EXPERT_DIM_*` 意味着换模型要重编译——与常驻服务的理念背道而驰。必须有唯一结构体作为运行时维度的单一事实来源。
- **做什么：** `d_model, n_heads, d_head, d_ffn, n_layers, vocab_size, seq_len_max, norm_eps` + MoE 元数据（n_experts、top-k、共享专家）+ **注意力变体描述符**（`n_kv_heads`、`kv_lora_rank`、`qk_rope_dim`、`qk_nope_dim`），使 MHA/GQA/MLA 成为模型数据而非 kernel 分叉。
- **目标：** Tier 10 之后任何 kernel 中不存在维度字面量；超出容量上限的配置在装载时被拒绝。

**WP2.2 WeightPool** `[M0 · @Phase5]`
- **为什么：** 真实模型权重是异构的（从 176 MB 的 FFN 矩阵到 16 KB 的 norm 向量）；均匀槽位存储无法表示。
- **做什么：** bump 分配器**作为 Tier 1 weights 区域的客户端**；`WeightSlot{region_offset, rows, cols, dtype}`；推理中不释放；模型卸载时重置。
- **目标：** 异构形状可装载可解析；路由身份（`expert`）与内存放置（`weight_slot_id`）是两个不同概念。

**WP2.3 TensorDesc + 激活 arena** `[M0 · @Phase5]`
- **为什么：** transformer 图有许多命名中间量（hidden、Q/K/V、gate/up、logits）；没有描述符，每个算子都要靠缓冲顺序和隐式形状走私语义。
- **做什么：** arena 区域（ring，每步重置）上的 `TensorDesc{slot, dtype, rows, cols, stride, role}`。静态图描述——不是动态图运行时。
- **目标：** 原型图显式化；加一个算子 = 加一个描述符，而非重新推导约定。

**WP2.4 WeightRole / WeightId + 阶段绑定** `[M0 · @Phase5]`
- **为什么：** `expert` id 是放置/协调概念，不足以承载模型身份（嵌入、投影、norm、router 权重）。
- **做什么：** `WeightRole` 枚举（TokEmbed、Q/K/V/OProj、Router、ExpertGate/Up/Down、DenseGate/Up/Down、RmsNorm、LmHead）+ `WeightMeta{role, layer_idx, expert_id, shape, dtype, owner_device}`；阶段以显式引用绑定权重，而非 `job->expert` 约定。
- **目标：** 数学身份与 EP 放置身份完全解耦；适配器把 checkpoint 名映射到 role，核心永远看不到名字。

**WP2.5 DType 策略** `[M0 · @Phase5]`
- **为什么：** checkpoint 以 BF16/FP16 发行；量化格式需要元数据。装载时抹掉源 dtype 会堵死未来的 kernel。
- **做什么：** 模型/张量/权重元数据上的 `DType` 枚举；原型可把 BF16 驻留转换为 F32，但同时记录源与驻留 dtype。
- **目标：** dtype 永远可从元数据恢复；转换是策略，不是信息丢失。

**WP2.6 BatchContext（静态批处理元数据）** `[M0 · —]`
- **为什么：** 形状 ABI 若永远假设单一 `[seq, hidden]` 矩阵，之后做批处理就是一次 ABI 重写。（评审后恢复——原 Gap 5.0-H。）
- **做什么：** `batch_size`、`seq_lens[]`、每序列行偏移 + 状态。先实现 `batch=1`；有了 Tier 1，batch 容量是 arena 背书上的运行时滑块。
- **目标：** 之后的 batch>1 = 填充已存在的字段，而非改签名。

**WP2.7 连接器结构体冻结（token 缓冲）** `[M0↔M6 ABI · @Phase2.5]`
- **为什么：** token 缓冲是主机↔设备数据 ABI——双方都依赖它构建；它属于地基，不属于任何一侧的层。
- **做什么：** `TokenInBuffer`/`TokenOutBuffer` 环形结构体定义（状态机模式，WP0.3）；*使用*它们的线程住在 Tier 5。
- **目标：** Tier 3（设备）与 Tier 5（主机）针对同一冻结头文件并行开发。

**WP2.8 其余连接器签名冻结** `[全模块 ABI · —]`
- **为什么：** 按模块图的唯一排序规则，*所有*共享连接器都必须在泳道并行化之前冻结——不只是内存结构体（WP1.1）与 token 缓冲（WP2.7）。没有这个 WP，`Job`/队列/命令/协调签名将在各自所属层隐式冻结，恰恰重演了本地基块旨在消除的横切重构风险。
- **做什么：** 冻结签名（非实现）：`Job`/`JobQueue`、`ScoreBoard`、`HostCommandQueue` + 命令载荷、`CoordRequestQueue`/grant 结构体、`PipelineDescriptor`/`StageDirective`、`RuntimeConfig`、IPC 消息头。每个均含保留字节 + 版本戳。实现落在各自所属层（T3/T6/T7/T8/T9），针对这些冻结头文件开发。
- **目标/验收：** 地基门禁处一套签字确认的连接器头文件；`static_assert` 尺寸锁；之后任何字段新增必须使用保留空间或递增 ABI 版本。

**层级可演示项：** 分页内存中非方形、运行时维度的 weight slot 上的 GEMM 与 CPU 参考一致；描述符往返（主机写、设备读）验证通过。

---

---

# 执行块（Tier 3–15）

---

## Tier 3 — 单设备计算核心

**WP3.1 常驻 megakernel + block 分派** `[M1 · @Phase0]`
- **为什么：** 取代"每算子一次启动"的执行形态：一次启动，block 永久特化，调度变成内存写入而非 kernel 启动。
- **做什么：** 经 `cudaLaunchCooperativeKernel` 的 `omni_entry`；`blockIdx.x` → 永久角色；daemon 与 worker 分区；永不退出。
- **目标：** kernel 在线，全部角色就位，干净关停路径验证通过。

**WP3.2 Worker 循环** `[M1 · @Phase0]`
- **为什么：** 计算原语；其简单性（无 worker 间通信）正是日后 tile 可迁移的前提。
- **做什么：** 一个 worker = 一个 block；出队 → 计算 → 原子完成；每 worker 一个 `JobQueue`。
- **目标：** 饱和合成负载下 worker 占用率 ≥ `pipeline_bench` 首次基线锁定的阈值（T13 规则）；构造上零跨 worker 依赖。

**WP3.3 JobIssuer + Job/JobQueue** `[M1 · @Phase0]`
- **为什么：** 设备上的调度器——"吞并调度层"论题的前半部分。
- **做什么：** tile 分解 → 每 tile 一个 `Job` → 轮转入队；消费 WP1.4 的解析。
- **目标：** 饱和负载下发射速率 ≥ worker 总出队速率（发射器不饿死任何 worker——`pipeline_bench` 两者皆测）；相对裸指针 job，构建期解析在同一基准的 A/B 中无可测的发射速率回退。

**WP3.4 ScoreBoard + ScoreBoardWatcher** `[M1 · @Phase0]`
- **为什么：** 完成必须可观测且无需主机轮询计算状态——计分板是"批次完成"的单一事实来源。
- **做什么：** 每批次计数器；watcher 回收缓冲、清零输入、发布完成。
- **目标：** 每批次恰好检测一次完成；缓冲回收无竞态。

**WP3.5 第一个计算 kernel（GEMM）** `[M2 · @Phase0]`
- **为什么：** 用真实 kernel 证明 worker 契约（block 作用域、tile 独立）。
- **做什么：** 契约之下的 tiled 共享内存 GEMM。
- **目标：** 与 CPU 参考一致；tile 独立性验证（任意 worker、任意 tile）。

**层级可演示项：** 一个 GEMM 端到端常驻运行；主机经计分板观察到完成。*（激活 Tier 1 的设备端 (b) 阶段。）*

---

## Tier 4 — 分派通用化

**WP4.1 FuncType worker 注册表** `[M2 · @Phase2]`
- **为什么：** 新 kernel 必须是注册表条目而非 daemon 修改——这是 Tier 10 能成为按 kernel 并行工作流的原因。
- **做什么：** `FuncType` 枚举 + `WorkerDispatch` switch；worker 按 `job.func_type` 选择。（`REGISTER_WORKER` 目前是 switch 之上的文档宏；真宏在 WP15.5。）
- **目标：** 加一个 kernel 只触碰分派表 + 它自己的文件。

**WP4.2 DirectiveType 控制注册表** `[M1 · @Phase2]`
- **为什么：** tiling 策略是按阶段可选的调度策略——不是硬编码几何。
- **做什么：** JobIssuer 内的 `ControlDispatch` switch；按 `DirectiveType` 选策略。
- **目标：** 换 tiling 不触碰发射器逻辑。

**层级可演示项：** 仅凭 job 元数据把 GEMM 换成第二个 kernel；daemon 零修改。

---

## Tier 5 — 主机数据面与 IO

**WP5.1 DataFeeder 线程** `[M6 · @Phase2.5]`
- **为什么：** token 流水线的主机半边；之后是 EP 路由的消费者（`ExpertRouterMap`）。
- **做什么：** 填充 `TokenInBuffer` 环（结构体已在 WP2.7 冻结）；之后按 router map 选设备。
- **目标：** 持续投喂不饿死 JobIssuer。

**WP5.2 ResultStore + 收集器** `[M6 · @Phase2.5]`
- **为什么：** 调用方需要在异步流水线之上按 id 阻塞取结果的语义。
- **做什么：** `request_id → result` 映射，条件变量阻塞的 `FetchResult`；MoveOut 排空 `TokenOutBuffer`。
- **目标：** 并发提交下每个 request id 取回正确结果。

**层级可演示项：** 主机提交输入、阻塞、按 request id 收到正确结果。

---

## Tier 6 — 多阶段流水线

**WP6.1 PipelineDescriptor + StageDirective** `[M3 · @Phase3]`
- **为什么：** 声明式的"模型"——取代模型定义代码的结构。
- **做什么：** pinned-mapped、带版本戳的 N 阶段描述符；每阶段 tiling + 依赖类别。
- **目标：** 流水线形状运行时可改，不重编译。

**WP6.2 条带计分板 + 依赖类别** `[M1 · @Phase3]`
- **为什么：** 链式阶段必须在条带（stripe）粒度重叠，而非在全栅栏处串行。
- **做什么：** `StageDependency{TileLocal, RowStripe, CrossStripe, FullBarrier}`；每阶段行/列计数器；生产者条带完成时晋升停泊 job。
- **目标：** 实测跨阶段重叠 > 全栅栏基线。

**WP6.3 发射顺序策略** `[M1 · @Phase5-plan]`
- **为什么：** 生产者 tile 的*顺序*影响下游条带解锁的早晚——免费的关键路径缩短。
- **做什么：** 每阶段 `EmitOrder` 标签（输出作为下游左操作数则行主序；右操作数则列主序）。
- **目标：** 链式 GEMM 上可测的跨阶段延迟下降。

**WP6.4 多生产者依赖** `[M1 · @Phase5-plan]`
- **为什么：** 双输入算子（`S=Q·Kᵀ`、SwiGLU、残差）的操作数来自*两个不同*生产者阶段；线性 `stage_idx−1` 链无法表达。
- **做什么：** 每 job 第二个源阶段索引；就绪性对两个生产者各按其轴做 AND；`UINT8_MAX` = 线性默认（向后兼容）。
- **目标：** 双输入阶段正确运行且无过度同步（不退化为 FullBarrier）。

**层级可演示项：** GEMM→GEMM→GEMM 链 + 一个双输入阶段，正确，无死锁。

---

## Tier 7 — 动态重配置（主机→设备反应式）

**WP7.1 HostCommandQueue + HostCommandDecoder** `[M3 · @Phase3]`
- **为什么：** 唯一的主机→设备控制通道；主机在运行时改变的一切都经它流动（包括 Tier 1 的 `UpdateRegion`）。
- **做什么：** 单一解码 daemon；命令类型 `SetPipeline`、`UpdateDirective`、`UpdateConfig`（+ WP1.5 的 `UpdateRegion`，共 4 种）。原子应用 + 栅栏。
- **目标：** 命令应用不暂停计算。

**WP7.2 RuntimeConfig** `[M3 · @Phase4A]`
- **为什么：** 可调参数（阈值、轮询延迟、重试上限）必须是运行时旋钮；编译期常量只作默认值。
- **做什么：** HBM 驻留结构体；热路径只读 HBM（不跨 PCIe）。
- **目标：** 在线改阈值；行为变化无需重启。

**层级可演示项：** 运行时重排流水线 + 重调一个阈值；效果实时可见。

---

## Tier 8 — 服务层

**WP8.1 IPC 服务器（UDS）** `[M7 · @Phase4.5]`
- **为什么：** TAPID 是服务；用户连接运行中的 daemon，而非链接一个库。
- **做什么：** Unix 域套接字上的 `IpcServer` → `HostScheduler` 分派。
- **目标：** 并发客户端可服务；协议带版本校验（WP15.1）。

**WP8.2 HostScheduler + 服务生命周期** `[M7 · @Phase4.5]`
- **为什么：** 命令序列化与 `tapid start/stop/status/ping` 需要单一负责人。
- **做什么：** 命令编组到 `HostCommandQueue`；干净启停（不泄漏 HBM、无僵尸 kernel）。
- **目标：** stop→start 循环后设备干净（挂接 WP15.4）。

**WP8.3 Python DaemonClient** `[M8 · @Phase4.5]`
- **为什么：** 面向用户的表面；纯标准库使采用零依赖成本。
- **做什么：** 连接、submit/fetch、`set_pipeline`、`update_config`、`update_region`、`on_metric`。
- **目标：** 远程 Python 会话驱动完整 job 往返。

**层级可演示项：** `tapid start`；Python 客户端跨套接字提交并取回。

---

## Tier 9 — 多设备与设备发起的协调  ★ 论题所在

**WP9.1 DeviceAgent（每 GPU 运行时所有者）** `[M5 · @Phase1]`
- **为什么：** 每个设备级资源（context、stream、分配、kernel 启动、关停）需要恰好一个所有者，否则生命周期 bug 随 GPU 数翻倍。
- **做什么：** `DeviceAgent[i]`：设备选择、slab + 缓冲分配（承载 Tier 1 的池）、MoveIn/MoveOut、命令队列、`ActionMonitor`、干净关停。
- **目标：** N-GPU 启停对称且无泄漏。

**WP9.2 P2P 直连控制面** `[M4 · @Phase1]`
- **为什么：** 亚微秒级跨 GPU 控制且无主机往返——论题的传输层。
- **做什么：** 对等 pinned-mapped 槽位上的跨 GPU CAS（UVA）；控制 O(bytes) GPU 直达；数据 O(GB) 升级到主机 DMA。
- **目标：** 对等 CAS 延迟有基准数据；控制/数据分离强制执行。

**WP9.3 CoordSystem——设备发起的通道** `[M4 · @Phase1→4B]`
- **为什么：** 架构差异化所在：设备在 kernel 中途推送数据依赖的信号，无同步栅栏；主机/对等方在计算继续的同时响应。
- **做什么：** `CoordRequester/Provider/Trackers`；`ConditionDispatch`（设备检测什么）；`FulfillPreClaimCheck`/`FulfillResourceAlloc`（按类型响应）；通用 CAS 请求生命周期。首个条件：`ExpertHotspot → CoordType::ExpertShare`。
- **目标：** 新用例 = 一个 `ConditionType` + 一个 fulfillment case（由 `TestEcho` 证明）。

**WP9.4 主机重动作面** `[M5 · @Phase1]`
- **为什么：** SM 线程不能调 CUDA API；O(GB) 动作必须委托主机执行。
- **做什么：** `HostActionQueue` → `ActionMonitor` 执行 DMA（`cudaMemcpyPeerAsync`）。
- **目标：** 设备请求的主机 DMA 完成并确认，同时 kernel 持续计算。

**WP9.5 专家权重迁移 + ExpertRouterMap** `[M4/M5 · @Phase1]`
- **为什么：** 第一个端到端的论题演示：热点 → 借用算力 → 再平衡，环路中无主机调度。
- **做什么：** 需求驱动迁移；router map 仅在权重落位后由 provider 写入；DataFeeder 按其路由；撤销/排空路径。
- **目标：** 诱导热点迁移一个专家；迁移后吞吐恢复比 + helper 激活延迟达到 `eplb_bench` 首次基线锁定的阈值（T13 规则）；撤销后零残留状态（泄漏检测器绿灯）。

**WP9.6 BufferLease 会合协议（精确适配的路由缓冲）** `[M4 · — · 新增]`
- **为什么：** MoE 路由块大小不可预测；常规 EP 要么按最坏情况预分配（容量因子浪费），要么丢 token。精确适配的指派回收这部分 HBM——可量化的"同样设备承载更多用户 / 更少芯片装下更大模型"主张。
- **做什么：** CoordSystem 机制之上的会合协议——发送方发布 RTS（路由后已知的按接收方页数）；接收方的 fulfillment 经 WP1.6 从其**预供给的** routed 区域指派 extent（纯设备端记账——绝不是页映射，那是主机专属）；CTS 携带 extent 账本；发送方精确写入。释放 = 层边界 ring 重置。背压：部分/拒绝 CTS → top-k 重路由到备选专家；持续耗尽则向主机慢环路发信号扩张区域（WP1.5）。
- **诚实声明：** 轮询 daemon 上的每次握手预算 10–30 µs（不是裸 CAS 可见性的 3 µs）；与发送方 permute/打包重叠是强制要求而非可选项。在动工前先用 eplb_sim 的真实 router 轨迹量化 HBM 节省（WP13.1 方法论）。
- **目标：** 真实轨迹上 routed 缓冲占用 ≈ 实际需求（模页大小取整）；零 token 丢弃；prefill 中握手延迟被重叠掩盖。

**层级可演示项：** 跨 GPU 的热点诱导专家迁移并恢复吞吐；精确适配租约往返实测。

---

## Tier 10 — Transformer Kernel

*全部遵循 worker 契约（block 作用域、tile 独立），全部无分页意识（WP1.4），全部运行时维度（WP2.1）。在 WP4.1 之后是完全并行的按 kernel 工作流。*

**WP10.1 运行时维度 GEMM** `[M2 · @Phase5-plan]`
- **为什么/做什么：** 从 kernel 中剥离 `EXPERT_DIM_*`；`k_dim`/`n_dim` 经参数来自 `ModelConfig`。
- **目标：** 一个 GEMM 服务模型中所有投影形状。

**WP10.2 RMSNorm / LayerNorm** `[M2 · @Phase5-plan]`
- **做什么：** 行规约 + 缩放；gamma/beta 经 `secondary_input`。**目标：** 与 HF 逐层一致。

**WP10.3 SiLU / SwiGLU** `[M2 · @Phase5-plan]`
- **做什么：** 逐元素；SwiGLU 双输入（gate、up）——WP6.4 的首个消费者。**目标：** 同上。

**WP10.4 RoPE** `[M2 · @Phase5-plan]`
- **做什么：** 成对旋转；主机预计算 cos/sin 表经 `secondary_input`；`pos_id` 入 Job。
- **目标：** 与 HF 一致，含位置偏移。

**WP10.5 嵌入 Gather** `[M2 · 演示可选]`
- **为何可选：** 演示在主机侧计算嵌入矩阵（Python ids→rows）直接投喂，prefill 后反 token 化；kernel 留待自包含服务时落地。

**WP10.6 注意力——按家族设计** `[M2 · 研究型 · 人员到位后的第二张全深度卡]`
- **为什么：** softmax 的整行规约破坏 tile 独立性；且原版 FlashAttention 假设独占整个 GPU——在 worker 契约下不可链接。必须 TAPID 原生。
- **做什么（核心契约，覆盖 MHA + GQA）：** 每 `(seq, head, query-block)` 一个 Job；worker 拥有一个 query tile，循环 K/V tile，本地维护在线 softmax `(m, l, O)`；GQA = 头组索引映射（一个 kernel 参数）。
- **MLA（DeepSeek-V2），两条路径：** *路径 1（演示）：* 适配器声明一个**解压阶段**——latent → 完整 K/V，经现有 GEMM kernel——然后标准注意力 kernel 运行（先求正确，内存开销更大，零新注意力代码）。*路径 2（之后）：* 原生 `FuncType::AttnMLA` 直接消费 latent——一个注册表条目，不是重新设计。
- **通用性法则：** 变体参数住在 `ModelConfig` + 适配器清单（WP2.1/WP11.3）；PlanBuilder 组合阶段序列。kernel 中无模型专属数学。
- **延伸目标：** split-KV decode 合并；异构注意力 worker 池。
- **目标：** DSv2-Lite 形状上 prefill 注意力与 HF 在 F32 容差内一致。

**WP10.7 MoE 路由路径——按负责人拆分（kernel 数学 vs 调度）** `[M2/M1 · —]`
*原为一个 WP；因横跨两个负责人而拆分——这是结构性缺陷，不只是体量问题。*

- **WP10.7a Router/gating kernel** `[M2]` — router logits 上 softmax + 每 token top-k；产出每 token 专家指派 + `n_tokens_per_expert` 计数器（承重信号：供给 10.7c 发射 *与* EPLB 触发器 WP13.6）。纯 worker 契约 kernel。
  **目标：** 真实 router 权重上指派 + 计数与 HF 逐 token 一致。
- **WP10.7b Dispatch/combine kernel** `[M2]` — token 置换到按专家连续分块（目标 extent 由外部提供——来自 WP9.6 租约或静态兜底）；combine/反置换按路由权重加权合并回 token 顺序。纯数据搬运 kernel。
  **目标：** 置换∘合并对载荷为恒等；合并输出与 HF 一致。
- **WP10.7c 调度集成** `[M1]` — JobIssuer 消费 `n_tokens_per_expert` 确定专家 GEMM 发射规模；消费租约 extent（WP9.6）作目标缓冲；共享 + 路由专家阶段接线由 PlanBuilder（WP11.4）组合。跨模块胶水——由 M1 工程师负责，而非 kernel 作者。
  **目标：** 完整 MoE 层（路由 → dispatch → 专家 FFN → combine）端到端与 HF 一致。

**层级可演示项：** 每个 kernel 对 `oracle` 协议（WP13.2）在其锁定的逐 kernel F32 容差内全绿。

---

## Tier 11 — 模型生命周期（ModelManager / PlanBuilder）

**WP11.1 config.json 解析器** `[M7 · @Phase5-plan]`
- **做什么：** HF 元数据 → `ModelConfig`（含 MoE + 注意力变体字段）。**目标：** DSv2-Lite 配置可解析；超容量在装载时拒绝。

**WP11.2 safetensors 装载器** `[M7 · @Phase5-plan]`
- **做什么：** 头部解析 → `WeightPool::Alloc` → BF16→F32 转换 → 拷贝 → 名字→`WeightSlot` 表。
- **目标：** 第 0 层权重驻留且可解析。

**WP11.3 模型适配器清单 + 专家放置** `[M7 · @Phase5-plan]`
- **为什么：** 架构中立——核心只知道 role，永不知道 checkpoint 名；放置是*运行时策略*，不是装载期硬编码。
- **做什么：** `{name, role, layer_idx, expert_id, shape}` 清单（DSv2-Lite 先手写）；专家放置 = 哪个设备的池持有哪个专家的页，可选复制，可被 CoordSystem 迁移；有了 Tier 1，swap 容量也是滑块。
- **目标：** 换 checkpoint = 换清单；核心不动。

**WP11.4 PlanBuilder** `[M7 · @Phase5-plan]`
- **为什么：** 必须有东西把"一个模型"翻译成 TAPID 的声明式运行时对象——这是"没有编译器的编译步骤"。
- **做什么：** role + 维度 + 注意力变体 → `PipelineDescriptor`（含 MLA 解压阶段、MoE dispatch/combine 阶段）+ 每层权重绑定 + arena 尺寸。
- **目标：** 全深度 DSv2-Lite 计划可构建并静态校验。

**WP11.5 LoadModel 生命周期 + IPC 操作** `[M7/M8 · @Phase5-plan]`
- **为什么：** Tier 1 使之诚实的 API——装载/卸载/换模型，不重启不重编译。
- **做什么：** 新 `LoadModel` IPC 操作（区别于 `SetPipeline`）：排空 → 重置 weights 区域 → 再配比（WP1.5）→ 装载 → 发布 ModelConfig/描述符 → 恢复。
- **目标：** 运行中服务上模型 A → 模型 B 切换；Tier 1 的 E2E 用真实 checkpoint 落地。

**层级可演示项：** `tapid` 装载 DeepSeek-V2-Lite 并报告就绪；重装循环干净。

---

## Tier 12 — 序列运行时  *（资助演示重定标：仅 prefill）*

*演示 = 真实句子的全深度 **prefill**；对 HF 校验 logits；基准为**准确性 + 吞吐**（TAPID 的预期优势是经常驻执行 + 设备上调度获得的吞吐；不主张延迟）。decode 及其下游全部移至 LATER。*

**WP12.1 Tokenizer 边界（薄，主机侧）** `[M8 · 演示范围]`
- **做什么：** Python 客户端中使用模型自带的 HF tokenizer；直接投喂嵌入矩阵（WP10.5 推迟）；prefill 后反 token 化。永远不做 GPU tokenizer。

**WP12.2 层循环** `[M1 · @Phase5-plan]`
- **为什么：** 全深度 = n_layers；扁平描述符只装一层。
- **做什么：** JobIssuer 对 `n_layers` 外层循环；每层权重绑定表。
- **目标：** 27 层 DSv2-Lite prefill 跑通。

**WP12.3 残差加法** `[M2 · @Phase5-plan]`
- **做什么：** `FuncType::Add`，双输入（WP6.4 消费者）。真实输出在数学上必需。

**WP12.4 分页 KV cache** `[M0/M4 · LATER]`
- Tier 1 池上的按序列分页；注意力接受 `KVPageTable*`（nullptr = 稠密）。*随 decode 推迟；预算已转投 Tier 1。*

**WP12.5 Decode 循环 + 采样** `[M6/M8 · LATER]`
- 主机自回归循环；argmax/top-k 主机侧。若有紧急需要的演示兜底："always-prefill" 伪 decode（追加 + 全量重算）——浪费但正确，离完整流水线只差一步。

**WP12.6 连续批处理** `[M6/M1 · LATER]`
- 设备发起的*准入*用例住在这里；资助范围之外。

**层级可演示项（演示范围）：** 全深度 prefill logits 与 HF 在 `oracle` 协议（WP13.2——在任何 kernel 门禁引用之前锁定）的逐层容差内一致；在 `pipeline_bench` 条件下实测对 vLLM 的 prefill 吞吐。*（完整范围，LATER：短生成与 HF 贪心一致。）*

---

## Tier 13 — 正确性与基准测试装置

**验收阈值规则（全文档适用）：** 凡标准给出数字者，数字即约束。凡指名测试协议者（`oracle` = WP13.2、`kernel_bench` = WP13.3、`pipeline_bench` = WP13.4、`eplb_bench` = WP13.5），其数值阈值**在该协议首次基线运行时锁定并记录于本文档**——定性词（"持续""恢复"）是待锁定数字的占位符，绝非最终标准。在基线存在之前编造阈值是伪精确；本规则是诚实的折中。

**WP13.1 仿真先行的场景研究** `[M-X · @Phase5 之前，eplb_sim]`
- **为什么（方法论，非工具）：** 在为某场景构建运行时特性之前，先构建该场景的可信仿真器——真实轨迹、基线策略、候选策略。`scripts/eplb_sim/` 是范例；它在写任何运行时代码之前就为 EPLB 演示去了险，其轨迹现在还能提前量化 WP9.6 的 HBM 节省主张。

**WP13.2 黄金参考神谕** `[M-X · @Phase5.6-plan]`
- **做什么：** HF 逐层 + 最终 logit 对比，按 dtype 的最大绝对/相对误差，先 FP32。
- **目标：** 静默数学漂移不可能发生；每个 kernel/集成门禁都引用神谕数字。

**WP13.3 Kernel 微基准** `[M-X · @Phase5.6-plan]`
- GEMM/注意力对 cuBLASLt/FA 参考——在主张系统级优势之前先知道裸 kernel 站在哪里。

**WP13.4 流水线基准** `[M-X · @Phase5.6-plan]`
- help 开/关、栅栏摆放、prefill 长度；把传输时间与 GPU 驻留时间分开。

**WP13.5 EP/EPLB 基准** `[M-X · @Phase5.6-plan]`
- 均衡/偏斜路由（先合成后真实轨迹）；迁移成本、helper 激活、尾延迟。复用 eplb_sim 场景。

**WP13.6 EPLB 演示接线** `[M4/M-X · —]`
- **做什么：** 真实 `n_tokens_per_expert`（WP10.7）→ 偏斜感知 `ConditionType` 触发器 → 现有 CoordSystem 迁移；反应容量 = 空闲页（Tier 1）。把仿真器主张变成运行时演示的那个薄 WP。

**WP13.7 vLLM 基线** `[M-X · @Phase5.6-plan]`
- 可比较而非可插入（comparable-not-pluggable）；同模型、同 prompt、固定环境（WP15.6）。

**层级可演示项：** 可复现的正确性报告 + EPLB-vs-vLLM 证据包。

---

## Tier 14 — 分布式（Phase 6，推迟）

**WP14.1 传输抽象层（TAL）** `[M9 · LATER]` — CoordSystem 之下的选择器：按 `NodeTopology`（仅主机可变）选 {P2P | NVSHMEM | NetworkProxy}。
**WP14.2 NVSHMEM 控制传输** `[M9 · LATER]` — 跨节点 GPU↔GPU 对称内存原子；仅限对称地址；绝不与同一地址上的 `thread_scope_system` CAS 混用。
**WP14.3 NetworkProxyDaemon** `[M10 · LATER]` — 桥接 SM 线程 → 主机网络中继的设备 block（`ActionMonitor` 委托的跨节点孪生）。
**WP14.4 主机 NetworkDaemon + 集群管理** `[M11 · LATER]` — UCX/RDMA 端点、GPUDirect 数据面、HeartBeat + ClusterRegistry、拓扑发布、自举/会合、分区/重启恢复。
**WP14.5 分布式执行 / 集合通信** `[M11+ · LATER · 与传输层分立]` — TP/PP 执行计划、激活传输、结果聚合、分布式放置。*文档所述 Phase 6 仅是跨节点协调**传输**；真正的多节点**推理**是这个独立模块——勿混为一谈。*

**层级可演示项：** 经 NVSHMEM/RDMA 的跨节点专家迁移；（另行，WP14.5）分片模型产出正确输出。

---

## Tier 15 — 横切关注点（贯穿所有层）

**WP15.1 ABI/schema 版本管理** `[M-X]` — 版本戳 + 不匹配时握手拒绝；C 类破坏性变更大声失败而非静默腐蚀。
**WP15.2 错误 / 取消 / 背压** `[M-X]` — 结果错误码、队列满策略、请求取消；异步流水线缺了这些就以挂死的方式失败。
**WP15.3 可观测性** `[M-X]` — 计数器 + `on_metric` 主机回调；含 Tier 1 的页记账。
**WP15.4 生命周期与故障恢复** `[M-X]` — 干净启/停/重启，不漏 HBM，无僵尸 kernel；常驻 kernel 的排空语义并不平凡，归属于此。
**WP15.5 扩展 SDK** `[M-X · Phase6 之后]` — `REGISTER_*` 变成真宏；针对稳定头文件 + 载荷契约的树外 worker/control/condition/fulfillment 模块。
**WP15.6 CI + 可复现环境** `[infra · 部分存在：已有 Dockerfile]`
- **为什么：** 单人时，你*就是*集成本身；四人时，坏掉的 `main` 会静默阻塞所有人，且 CUDA 故障常常仅在运行时显现（GPU 节点上可见，编译期不可见）。基准数字（WP13.7）只有出自固定环境才站得住。
- **做什么：** `make ci`（构建 + 契约测试 + 3-GPU 冒烟 E2E）经 GPU 节点上的自托管 runner 或合并后脚本在 push/merge 时自动运行；容器钉死 CUDA/驱动/Python。
**WP15.7 文档交付物** `[M-X]` — 定位白皮书、公开 API 参考、各模块架构文档。SOW 承诺的产物；列入预算，不是默认存在。

---

---

## 干净顺序 vs 实际探索（教训）

**理想顺序 = 本文档自上而下：T0 → T15**——指*依赖*顺序（执行以门禁后的并行泳道推进；见"目的"）。这是对教训最干净的陈述——把内存（T1–T2）紧排在平台约定（T0）之后的这次重组，*就是*教训的落实。

**实际 TAPID 顺序**（按上文层号）：Phase 0（T3）→ **Phase 1（T9 协调）** → Phase 2（T4）→ 2.5（T5 + WP2.7）→ 3（T6、T7.1）→ 4A（T7.2）→ 4.5（T8）→ 4B（T9 通用化）→ **Phase 5 计划（T1、T2、T10、T11、T12——整个内存地基与引擎，排在最后）**。

**两处偏离及其代价：**
1. **内存地基（T1–T2）排在最后而非最前。** 早期阶段使用合成的均匀 `EXPERT_DIM_0×EXPERT_DIM_1` 矩阵，权重/维度/张量模型因此一直是隐式的。真实模型形状异构、维度运行时可变 → Phase 5 必须把 ModelConfig/WeightPool/TensorDesc 改装进每个 kernel 和每个 job 构建点——即文档标注的高重构风险项。在本干净顺序中，kernel 从第一天起就以模型无关、无分页意识的方式编写，因为 T1/T2 契约先于任何 kernel 存在。
2. **协调（T9）出现在 Phase 1，引擎尚不存在之时。** 这是*正确的研究押注*——它早早地浮现了论题并强制了 pinned-mapped/P2P 纪律——但该机制是在合成 tile 窃取上验证的，而非真实专家路由，因此 Phase 5/6 必须用真实权重与真实 router 信号（WP13.6）将其重新落地。

**为何这不算失败：** 探索优先浮现出了一个自顶向下规划可能永远不敢押注的架构（常驻 megakernel + 设备发起通道）。代价是 Phase 5 的改装。给*下一次*干净构建的法则：**在写任何计算 kernel 之前，冻结连接器 ABI 与内存地基；协调可以作为早期研究尖兵——但要建立在已经认识真实形状的基底之上。**

---

## 后续工作（独立）：已关闭工作包审计

将每个 WP 映射到实际代码状态——`done / partial / not-started`——附文件证据。待验证的用户估计：Tier 3–9 大体完成（模块图中的 M1、M3、M4、M5、M6、M7）；Tier 0 自然完成；Tier 1–2 部分设计、未构建；Tier 10–13 开放（Phase 5）；Tier 14–15 推迟/部分。该审计是独立的一轮工作。

---

---

# 附录 A — 架构定位与模块图

*由 `doc/tapid_module_decomposition.md` 合并而来（原文件已退役）。这是稳定的架构轴：TAPID 在技术栈中的位置，以及每个 WP 标签 `[Mx · …]` 所引用的模块/连接器图。*

## A.1 TAPID 的位置——垂直切片

TAPID 不是任何一层的精简版。它切出一个**深而窄的垂直切片**：拥有中下部（调度器移到设备上 + 自有 kernel + 执行运行时 + 驱动），把模型定义/编译器折叠为声明式规格，并让 kernel 编写在契约之下保持手工。

```
   传统 LLM 推理技术栈                          TAPID 在该层做什么
┌────────────────────────────────┐        ┌──────────────────────────────────────────────┐
│ L1  服务 / API                 │        │ 薄。DaemonClient submit/fetch + 计划中的       │
│     HTTP、请求生命周期、        │   ~     │ tapid.Model()；tokenize + 采样在主机侧。       │
│     tokenize、采样策略          │        │ 不是完整服务器。                               │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L2  请求调度器                  │        │ 拥有——且把它搬到设备上。                       │
│     批处理、准入、KV 块管理、    │  ███   │ JobIssuer/ScoreBoard 在 GPU 上调度；           │
│     抢占（vLLM 住在这里）       │  拥有   │ CoordSystem 在设备侧做 EP 协调。               │
│                                │        │ ← 吞并。这就是论题。                           │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L3  模型定义                    │        │ 被声明式规格取代，而非代码。                    │
│     Python nn.Module + autograd│   ✗    │ "模型" = PipelineDescriptor（有序 FuncType）   │
│                                │        │ + 权重清单。无 autograd、无 Python 图、        │
│                                │        │ 仅推理。                                       │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L4  编译器 / 图捕获             │        │ 不存在。无融合、无自动调优、无代码生成。        │
│     torch.compile→Inductor、   │   ✗    │ 流水线是手工声明的。常驻 megakernel 是          │
│     XLA、TRT builder、CUDAGraph│        │ 运行时的形态，不是编译器的产物。                │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L5  Kernel 编写 / 代码生成      │        │ 不自动化——但施加契约。                         │
│     Triton、CUTLASS 模板、      │  ▓▓▓   │ TAPID 既不生成 kernel 也不接受任意 kernel。     │
│     手写 CUDA → kernel 源/PTX  │  契约   │ 每个算子 = 一个手写的、符合 TAPID 契约的        │
│                                │        │ kernel（block 作用域、tile 独立）。             │
│                                │        │ ← 原版 FlashAttn 不可链接的原因。              │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L6  Kernel 库                  │        │ 在 L5 契约下自带小型库。                        │
│     cuBLAS、cuDNN、FlashAttn、 │  ███   │ 无法链接原版 cuBLAS/FA——                       │
│     CUTLASS 实例               │  拥有   │ 它们假设独占整个 GPU。                          │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L7  执行运行时                  │        │ 拥有——核心替换。一个常驻 omni_entry kernel     │
│     启动、stream、CUDAGraph     │  ███   │ + 设备上 block 分派，取代                       │
│     重放、NCCL                  │  拥有   │ 启动/stream/图重放/主机 NCCL。                  │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L8  CUDA 驱动 / 硬件            │  ███   │ 直接。P2P 原子、pinned-mapped UVA、VMM。       │
└────────────────────────────────┘        └──────────────────────────────────────────────┘

   ███ = TAPID 深度拥有   ▓▓▓ = 施加契约（手工）   ✗ = 不存在/被规格取代   ~ = 薄
```

**模块 ↔ 层映射：** L2 → M1（调度）+ M4（协调）；L6 → M2（kernel）；L7 → M1 megakernel 分派；L1 → M8 + 薄 M6/M7；模型描述规格（取代 L3/L4）→ M0 + M7 装载器/适配器。

## A.2 模块图（所有权视图，由内向外：设备 → 主机）

层（T0–T15）是*工作*轴；模块是*所有权/连接器*轴——每位工程师拥有什么、其连接器是什么、能否并行化。

| # | 模块 | 侧 | 拥有 | 连接器 | 可单人负责？ |
|---|------|----|------|--------|------------|
| **M0** | **模型内存基底**（最内层；最先冻结） | 设备 | PagedHBM（T1）、`ModelConfig`、`WeightPool`/`WeightSlot`、arena + `TensorDesc`、`WeightRole`/`WeightId` | 所有人读取的纯 HBM/pinned 结构体 = **ABI** | 是，但阻塞所有人 → 最先落地 |
| **M1** | **设备上计算流水线** | 设备 | token 缓冲（=ABI）、`Job`/`JobQueue`、JobIssuer、Worker 封装、ScoreBoard + Watcher（+ 跨阶段依赖模型） | 读 M0；FuncType 注册表 → M2；token 缓冲 ↔ M6 | 是 |
| **M2** | **Kernel 库** | 设备 | 符合契约的 kernel（GEMM、注意力家族、RMSNorm、SwiGLU、RoPE、MoE 路由…）+ `REGISTER_WORKER`/`REGISTER_CONTROL` 表 | FuncType 分派表（最薄的连接器） | **是——完全并行，每 kernel 一人** |
| **M3** | **设备上动态重配置** | 设备 | `HostCommandDecoder` daemon + `PipelineDescriptor` + `RuntimeConfig` | 来自 M7 的 `HostCommandQueue`（pinned）；写 M1 读的结构体 | 部分——M1 所读结构体的写侧（与 M1 耦合） |
| **M4** | **★ CoordSystem（论题）** | 设备 | `CoordRequester`/`CoordProvider`/Trackers、condition + fulfillment 注册表、BufferLease | P2P CAS（↔ 对等 GPU）；HostActionQueue（↔ 主机 M5） | 是（daemon 集群） |
| **M5** | **多设备代理**（EPLB 所需） | 主机 | `DeviceAgent[i]`（MoveIn/Out、ActionMonitor）、`ExpertRouterMap` | 每设备 pinned 缓冲；执行 M4 的重型 DMA | 是；EPLB 演示需 ≥2 GPU |
| **M6** | **主机数据面** | 主机 | 输入队列、DataFeeder（查询 ExpertRouterMap）、ResultStore、收集器 | token 缓冲（= ABI ↔ M1）；ExpertRouterMap（← M4/M5） | 是 |
| **M7** | **主机控制面** | 主机 | HostScheduler、IpcServer（UDS）、safetensors 装载器 + 模型适配器 + PlanBuilder（填充 M0） | IPC 协议（↔ M8）；HostCommandQueue（→ M3）；权重文件 → M0 | 是（装载器工作量可观） |
| **M8** | **用户接口** | API | `DaemonClient`：submit/fetch、`LoadModel`、`update_config`/`update_region`、`on_metric` | IPC 协议（→ M7） | 是 |

**Phase 6 扩展（推迟）：** 节点间是 **M4 之下的传输层**，不是第二套协调系统——M4 逻辑不变，经选择器分派。

| # | 模块 | 侧 | 角色 |
|---|------|----|------|
| **M9** | 传输抽象层（TAL） | 设备 | M4 之下的选择器；读 `NodeTopology`；把每个协调操作路由到 P2P / NVSHMEM / NetworkProxy |
| **M10** | NetworkProxyDaemon | 设备（新 block） | 桥接 SM 线程 → 主机网络中继（ActionMonitor 委托的跨节点孪生） |
| **M11** | 主机 NetworkDaemon + 集群管理 | 主机 | UCX/RDMA 端点、GPUDirect 数据面、HeartBeat + ClusterRegistry、发布 `NodeTopology` |

## A.3 分解修正（历史记录）

针对初版分解的三处修正，作为教学点保留：(1) "动态运行时"不是平级模块——它是 M3，即 M1 所读结构体的*写侧*（流水线 vs 配置 = 同一解码器上的命令类型，不是独立模块）；(2) kernel 是独立模块（M2）——独立技能、持续产出、按 kernel 完全并行；(3) token/中间缓冲是共享的主机↔设备 ABI 桥，作为命名张量定义一次（M0 的 `TensorDesc`/arena），绝不是匿名设备暂存区。

---

---

# 附录 B — 项目目录骨架（NPU 移植）

*干净构建的骨架布局。镜像 GPU_Daemon 的结构，但有一个结构性差异：不存在覆盖所有角色的单一 megakernel。在 NPU 上，**daemon（M1 调度、M3 解码、M4 协调）作为常驻 AICPU kernel 运行**，**worker 封装作为常驻 AICORE kernel 运行**，计算 kernel 是在其内部分派的 AICORE 代码。因此执行侧的划分体现在 `src/`，而不是 `include/`。骨架级：`src/`、`demos/`、`tests/` 内的文件清单会增长；头文件集合与下面的 TU 规则才是冻结部分。*

## B.1 TU 规则（构建约定）

三种编译语言；头文件一律为普通 `.h`，三侧均可包含。**扩展名 ≠ 硬件侧**：`.asc` 是异构 Ascend C TU 类型（启动边界），不是"AICORE 文件"——AICORE kernel 在其中*定义*，且所有 `<<<>>>` 启动（AICORE *与* AICPU）都住在这里。*（已对照 asc-devkit 官方编译文档核实。）*

| TU | CMake 语言 | 内容 |
|---|---|---|
| `.cpp` | CXX | 纯主机：device pool/manager、paged-HBM 切分 + 滑杆、数据面、IPC、main——绝无 `<<<>>>`；调用 `.asc` 导出的 `extern "C"` 封装 |
| `.aicpu` | AICPU | `__global__ __aicpu__` kernel **仅定义**：daemon 循环 + AICPU 侧 paged-HBM 分配器 |
| `.asc` | ASC（bisheng 异构） | `__global__ __aicore__` kernel 定义；`.aicpu` kernel 的 `extern` 声明；所有 `<<<grid, …, stream>>>` 启动；导出给主机的 `extern "C"` 入口 |

配对规则：**每个 AICPU daemon 需要一个 `.aicpu` 定义 TU + 一个 `.asc` 胶水 TU**（extern 声明 + 启动封装）——bisheng 拒绝在 `.asc` TU 中*定义* AICPU kernel（"can only be extern declaration"）。AICORE kernel 无需配对：定义与启动封装共存于同一 `.asc` TU。跨多个 `.asc` TU 的设备代码需 `-dc`（单独编译）；默认每 TU 全程序编译。

CMake：`find_package(ASC)`/`find_package(AICPU)` 须在 `project(... LANGUAGES ASC AICPU CXX)` 之前；扩展名自动映射（`asc`→ASC、`aicpu`→AICPU）；`LINKER_LANGUAGE ASC` 自动拉入 AICPU 依赖库。`Makefile` 是 CMake 之上的薄封装。

## B.2 骨架

```
tapid/
├── include/                  # 普通 .h —— 冻结 ABI + 各侧接口
│   ├── auxiliary.h           # 游离辅助：FlagsToString、计时、日志——永不关键
│   ├── config.h              # 编译期元容量 + 启动期常量（PAGE_SIZE）
│   ├── buffers.h             # 连接器 ABI（WP1.1+WP2.7+WP2.8）：Job/JobQueue、WaitQueue、
│   │                         #   ScoreBoard、TokenIn/OutBuffer、HostCommandQueue、CoordRequestQueue
│   │                         #   ——版本戳、static_assert 尺寸锁、保留字节
│   ├── descriptors.h         # T2：ModelConfig、WeightPool/WeightSlot、TensorDesc、BatchContext、
│   │                         #   PipelineDescriptor、RuntimeConfig
│   ├── paged_hbm.h           # T1：RegionDesc、页表（基于索引）、分配器 API——普通 .h；
│   │                         #   主机实现在 src/host/，设备实现在 src/aicpu/；AICORE 永不可见
│   ├── device_pool.h         # 主机：拥有 DeviceManager[i]          （原 host_scheduler.cuh）
│   ├── device_manager.h      # 主机：每 NPU 所有者——slab、stream、MoveIn/Out、ActionMonitor、
│   │                         #   启动 + 关停                        （原 device_agent.cuh）
│   ├── daemons.h             # AICPU daemon 单一头文件：JobIssuer、ScoreBoardWatcher、
│   │                         #   HostCommandDecoder；HelpRequester/Provider、trackers、
│   │                         #   condition+fulfillment 分派（拆分在 src/，不在头文件）
│   ├── worker_wrapper.h      # AICORE：PersistentCore 封装 + FuncType 分派表
│   └── kernels/              # 每 kernel 参数/声明（gemm.h、rmsnorm.h、…）
├── src/
│   ├── host/                                 # .cpp（CXX）
│   │   ├── main.cpp                          #   tapid start/stop/status 入口；服务生命周期（T8）
│   │   ├── device_pool.cpp                   #   DeviceManager[i] 启停、N-NPU 对称（T9）
│   │   ├── device_manager.cpp                #   slab+stream、MoveIn/Out、ActionMonitor、启动+关停
│   │   ├── paged_hbm.cpp                     #   slab 切分、region 记账、滑杆协议（WP1.2/1.5）
│   │   ├── data_plane.cpp                    #   DataFeeder、ResultStore、收集器（T5）
│   │   ├── ipc_server.cpp                    #   UDS 服务器 + 编组（T8）
│   │   └── auxiliary.cpp
│   ├── aicpu/                                # .aicpu——仅定义，经 launch/ 启动
│   │   ├── scheduler_daemon.aicpu            #   JobIssuer + ScoreBoardWatcher + HostCommandDecoder 循环
│   │   ├── coordinator_daemon.aicpu          #   HelpRequester/Provider、trackers、fulfillment
│   │   └── paged_hbm.aicpu                   #   设备分配器 bump/ring/slot + lease（WP1.3/1.6）
│   ├── aicore/                               # .asc——定义与启动封装同 TU
│   │   ├── worker_wrapper.asc                #   常驻 worker kernel + FuncType 分派
│   │   └── kernels/                          #   gemm.asc、rmsnorm.asc、swiglu.asc、rope.asc、
│   │                                         #   attention.asc、moe_route.asc、…
│   └── launch/                               # .asc——.aicpu daemon 胶水：extern 声明 +
│       ├── scheduler_daemon.asc              #   <<<>>> 封装 + extern "C" 主机入口
│       └── coordinator_daemon.asc            #   （每 daemon TU 一个）
├── demos/                    # 各层可演示物，每个一个 runner
├── tests/                    # 契约 runner（phaseN_contracts 风格）+ E2E
├── scripts/                  # eplb_sim、bench 工具
├── python/                   # DaemonClient（仅 stdlib）
├── CMakeLists.txt
└── Makefile                  # 薄封装：make / make test / make ci
```

## B.3 GPU_Daemon → tapid 映射

| GPU_Daemon | tapid | 侧 |
|---|---|---|
| `auxiliary.cuh`（辅助函数） | `auxiliary.h` | 共享 |
| `auxiliary.cuh`（结构体）+ `buffer_types.cuh` | `buffers.h` | 共享 ABI |
| `config.cuh` + `device_config.cuh` | `config.h` | 共享 |
| —（Phase 5 计划） | `descriptors.h`、`paged_hbm.h` | 共享 ABI |
| `host_scheduler.cuh` | `device_pool.h` | 主机 |
| `device_agent.cuh` | `device_manager.h` | 主机 |
| `scheduler_daemons.cuh` + `coordinate_daemons.cuh` | `daemons.h`（实现拆分在 `src/aicpu/`） | **AICPU** |
| `workers.cuh` | `worker_wrapper.h` | **AICORE** |
| `kernels/` | `include/kernels/` + `src/aicore/kernels/` | AICORE |
| `func_registry.cuh` / `control_registry.cuh` | 分派表并入 `worker_wrapper.h` / `daemons.h`（WP15.5 时拆出） | 各侧 |
| `ipc_protocol.h` / `ipc_server.cuh` / `result_store.cuh` / `io_interface.cu` | `src/host/`（头文件在 T5/T8 落地） | 主机 |

两点说明。(1) `paged_hbm.h` 不需要设备语言扩展名：头文件只是结构体 + 索引算术；AICPU 侧原子分配器是实现 TU。(2) GPU 的 `omni_entry` 变为两次常驻启动——daemon kernel 在 AICPU stream，worker kernel 在 AICORE stream——均由 `src/launch/` / `src/aicore/` 的 `.asc` 封装发起，只通过 `buffers.h` 的状态机同步，绝不通过 stream。

**推迟的优化（非架构）：** worker 封装的 `FuncType` 分派阶梯与 CANN AICPU-tiling 下沉中移到设备侧的 tiling-key 分派同形，后者曾因 icache miss 损失约 5%；`AscendC::ICachePreLoad` 反转为 +15%。在第一次 `pipeline_bench` 基线（T13）时再考虑，之前不动。
