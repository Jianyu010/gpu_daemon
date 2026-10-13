# 多卡路线设计：并行策略模块 + TP 机制（Qwen3.6-27B）+ EP 原生 MoE（Qwen3.5-122B-A10B）

**Date:** 2026-09-24
**Base:** `vllm_qwen3-6-27B_dev` @ `8eccc54`（文中行号均指该提交）
**Status:** draft v2，待整体评审

v2 相对 v1 的变化：
- 新增独立的 `parallel_strategies` 模块。
- 部署方式在 load 时传入，不需要重新编译。
- 一个模型只写一条逻辑 pipeline，不同部署在加载时被降级（lowering）成不同的物理 pipeline。
- 通讯 SOP 全部归 core。

## 0. 目标与范围

**最终目标**：Qwen3.5-122B-A10B 在 gpu_node 8×L20X 上运行：非 expert 部分 TP，expert 部分 EP；AFD 是同一模型的另一种部署。主战场是小 batch decode。

**本设计覆盖**：
- 并行策略模块及其与 host 调度、JobIssuer、程序加载的关系。
- 两条并行轨道的跑通（correctness）。
- 跑通之后 8 卡化与性能阶段的边界和顺序。

**不在范围**：CP；跨节点（phase6_distributed）；接收端提前启动（远端 RowStripe）；FP8 权重；Ascend 移植；decode 的 KV / GDN state 归属（随 vLLM 那条线另议）；运行中热切换部署。

## 1. 已确认决策

1. **路线 B**：轨道 1 在已跑通的 Qwen3.6-27B dense 上验证 TP 所需的 core 机制；轨道 2 并行开发 122B 的 MoE。两轨共用的 core 原语只做一次。
2. **第一道退出条件**：两轨都是 prefill 前向对 HF golden（沿用 `prefill_core_profile.py` 与 strict rel_rms 判定）。decode 等 vLLM 线就绪后再接。
3. **跑通阶段通讯做成独立 SOP**，机制跑通后再融合进计算 SOP。
4. **`MAX_DEVICES` 保持 4**。TP 先在双卡上跑通，8 卡放到阶段 3。
5. **不做接收端提前启动**：落地块按 terminal 处理，等价于 full barrier；靠 Mode T 让 worker 保持忙碌。单 batch 时延最后再看。
6. **跳过 35B-A3B**，直接用 122B；开发时用截断到 4 层的 122B fixture。
7. **AFD 是一等公民的部署方式**，按实际工作点测量来定取舍。
8. **并行策略是独立的 core 模块**：`include/core/shared/parallel_strategies.cuh` 加 `src/core/shared/parallel_strategies.cu`。host_scheduler 和 scheduler_daemons 依赖它，它不反向依赖任何一方。
9. **部署在加载时传入，不需要重新编译**：从 Python 透传一个可选参数，load 时用来指导权重分配和调度器的进入方式。下一次 load 可以换一种部署；不做运行中热切换。
10. **一个模型一条逻辑 pipeline**：模型只写计算节点加语义标记。部署相关的通讯 SOP 由策略模块在加载时插入，变体选择也在加载时完成。
11. **TP 的静态信息进 graph；每个 batch 不同的槽位地址进 NodeRuntime**；worker 用 smem 缓存。
12. **CP 推迟**：只服务长 prefill，decode 用不上。

## 2. 事实基线

### 2.1 硬件

- gpu_node：8×L20X，sm_89，132 SM，每卡 143,771 MiB HBM，约 864 GB/s。
- **NVSwitch 全互联**：`nvidia-smi topo -m` 每一对都是 `NV18`，18 条 link × 26.5 GB/s ≈ 478 GB/s/卡/方向。
- 每卡 grid = 120 worker + 6 daemon（占 126 个 SM）。

### 2.2 模型

| | Qwen3.6-27B（dense） | Qwen3.5-122B-A10B（MoE） |
|---|---|---|
| hidden | 5120 | 3072 |
| 层 | 64 = 48 GDN + 16 FA | 48 = 36 GDN + 12 FA |
| FA heads | 24 q / 4 kv × 256 | 32 q / 2 kv × 256 |
| GDN heads | 16 k / 48 v × 128 | 16 k / 64 v × 128 |
| GDN qkvz 宽度 | 16384 | **20480** |
| MLP / expert | intermediate 17408 | 256 expert，top-8，moe_inter 1024；shared 1024 |
| 权重（BF16） | 约 49 GB | 244 GB（expert 232 GB，每个 expert 每层 18.9 MB） |

- 122B 的 checkpoint 尚未下载到 gpu_node；该机器能访问 HF，`/data` 还剩 68 TB。
- transformers 5.14.1 已支持 `qwen3_5_moe`（在 gpu_node 上验证过）。

### 2.3 Decode roofline（122B，BF16，不计 KV / state）

| 每步 | B=1 | B=64 |
|---|---:|---:|
| DP-attn + EP8 | ~15 ms | ~42 ms |
| TP8（非 expert）+ EP8 | ~4 ms | ~31 ms |

- 当前每个 SOP 边界约 100–120 µs。
- MoE 在跑通形态下每层 6 个 SOP，48 层约 290 个边界，折合每步约 30 ms。所以跑通阶段不看性能，融合阶段才看。

### 2.4 现有 core 能力（dev `8eccc54`）

- **已放行的拓扑组合**（`SopTopologySupported`，`sop_registry.cuh:103`）：(Single, SingleSink)、(Single, BulkByDevice)、(Gather, SingleSink)、(Single, LocalScatter)。跑通阶段所需的通讯形态全部落在这四种组合之内。
- **SDK 里已经有"按部署生成 pipeline"的钩子**：`tapid/layer_shape.cuh` 的 layer-shape 模板签名是 `(params, Placement, out_steps)`。注释里写明它是"given structural hyperparameters and a placement/deployment plan, emits the node-kind sequence"，并预留了 `MoeEpDecoderLayer` / `MoeTpDecoderLayer`。
  - 但目前只有测试在用；27B 的生产路径走 Python 的 `Pipeline` 加 `tapid_set_program`，绕过了 `load_model`。
  - `Placement` 只有 `n_devices` / `n_local_experts` 两个字段。
- **与部署有关的编译期常量**：`N_WORK_SLABS`、`N_RECV_RING_DEPTH`（`config.cuh:139–157`），以及测试开关 `TAPID_TEST_WORK_SLABS` / `TAPID_TEST_RECV_RING_DEPTH`。改它们要重新编译。
- **`d_config` 是 `__constant__` 的启动快照**（`device_agent.cu:24`）。常驻 kernel 运行期间，池的指针和尺寸不能变。
- **需要改动或受限的 core 事实**：
  - 目的地掩码存在 `stage[0].params.gemm.split_k` 里（`route_sop.cu:48`）。
  - gather 最多 `MAX_JOB_INPUTS=2` 个源，而 `Job` 有 `static_assert(sizeof(Job) <= 128)`，不能直接调大。
  - gather key 是 `(pc, request_id)`（`SameGatherKey`）。
  - BulkByDevice 的所有目的地共用同一个行数：`fanout_outputs[i]->token_row_n = final_rows`（`scheduler_daemons.cu:2944`）。
  - batch 离开发送卡时释放发送端 ledger（`:2883`）；落地块在接收卡上重新走 `TryReserveWorkBudget`。
  - `ExpertMapLocal`：64 个槽、没有 layer 维、`uint32` 元素偏移，放不下 122B。
  - 程序编码：`MAX_SECTION_STEPS=8`、`MAX_PROGRAM_SECTIONS=4`，受 `CMD_PAYLOAD_BYTES=440` 钉死。
  - `TOKEN_COL_CAP=17408`。
  - `MAX_COMBINE_WINDOWS=2`、`MAX_WINDOW_SEQS=8`；combine window 的 consume 是串行的。
  - host 的 `RouteToDevice` 只选一张卡。
- **机制证据**：`movement_e2e` 覆盖了 T2.1 zig-zag（AFD 形状）、T3.1 dispatch/regroup/return/combine、T3.2 按序列 emit；dev 上 4-GPU gates 全绿。

## 3. 部署的三个层次：编译期 / 启动期 / 加载期

| 层次 | 内容 | 改动方式 |
|---|---|---|
| **编译期（容量）** | `MAX_DEVICES`、`TOKEN_COL_CAP`、`kMaxTokens`、`MAX_PROGRAM_STEPS`、`MAX_WORK_SLABS_CAP`、`MAX_RECV_RING_DEPTH_CAP`，以及已注册的 SOP / WorkerOP 词汇 | 模型容量需要变时才重编；**与部署方式无关** |
| **启动期（资源）** | 物理卡集合（#63 已有 `active_device_count`）、**work slab 数、接收环深度** | `tapid_open` / `launch` 的参数，不用重编。池在启动时按参数分配，受 `d_config` 快照约束，整个服务生命周期内不变 |
| **加载期（部署）** | `ParallelPlan`、expert placement、在途配额、权重分片、物理 pipeline | `load_model(..., deployment=...)`。下一次 load 可以换一种部署，不重编也不重启 |

- **启动期改造**：`N_WORK_SLABS`、`N_RECV_RING_DEPTH` 改成"编译期上限 + 启动期实际值"，与 #63 的 `MAX_DEVICES` / `active_device_count` 同一模式。
  - 实际值进 `d_config`（`work_slabs`、`recv_ring_depth`）。
  - 需要机械替换的约 20 处：`host_scheduler.cu:279,322,361,958`、`device_agent.cu:65–67,1004–1071`、`scheduler_daemons.cu:534–593,1593`、`tapid_runtime.cu:156`、`pyshim.cu:200,210,425`。
  - `TAPID_TEST_WORK_SLABS` / `TAPID_TEST_RECV_RING_DEPTH` 退化为默认值来源，最终删除。
- **加载时的校验**：部署所需的池超过启动时分配的量，`load_model` 就报错，并指出应该调大哪个启动参数。这属于重启服务，不需要重新编译。
- **重新加载的语义**：沿用现有的静默流程（`BlockInputAdmission`，再 `WaitAcceptedInputDrained`），然后依次重绑权重、安装程序、切换 host 的供给策略。

## 4. 并行策略模块 `parallel_strategies`

### 4.1 位置与依赖

```
include/core/shared/parallel_strategies.cuh   // ParallelPlan, marks, __host__ __device__ pure policy functions
src/core/shared/parallel_strategies.cu        // host-side validation + lowering helpers that need tables

依赖它的：host_scheduler      （供给 / 取回策略、加载时校验）
          scheduler_daemons   （入口准入、目的地掩码、gather lane、终点策略）
          pipeline_validate   （ValidateAndUnrollProgram 中的 lowering）
          graph_builder       （每节点的静态 TP 信息）
          tapid_runtime / pyshim （把部署参数透传进来）
它只依赖：buffer_types / config / capacity / sop_registry（shared ABI）
```

### 4.2 ParallelPlan

```cpp
struct ParallelPlan {          // 16 bytes; carried in the program header
    uint8_t  tp_degree;        // 1 = off
    uint8_t  tp_group;         // logical-device bitmask of the TP group
    uint8_t  ep_group;         // devices that own routed experts; 0 = no EP
    uint8_t  mixer_group;      // devices that accept host feed and run mixers (DP set / AFD A set); 0 = legacy
    uint8_t  pp_stages;        // 1 = off; >1 = contiguous layer ranges over pp_group
    uint8_t  pp_group;         // devices of the PP chain, in order of set bits
    uint16_t pp_split[3];      // first layer of stage 1..3 (up to 4 stages at MAX_DEVICES=4)
    uint8_t  inflight_quota;   // per-origin admitted-batch cap C; 0 = unlimited (legacy)
    uint8_t  residual_owner;   // logical device id in tp_group; adds residual and owns terminal
    uint8_t  flags;            // PLAN_VERIFY_REPLICAS = 0x1
    uint8_t  _pad[3];
};
```

- 掩码用 uint8，因为 `MAX_DEVICES ≤ 8`；超过 8 卡时再加宽。
- 与 `SchedMode`（T/L/P）正交：SchedMode 管多个 batch 怎么交错，ParallelPlan 管一个 batch 怎么映射到卡上。
- 本设计不另立名字叫"P 模式"，因为 `SchedMode::P` 已经表示 pipelined。
- C++ SDK 的 `tapid::Placement`（`layer_shape.cuh:73`）扩展为包含 `ParallelPlan`，layer-shape 模板可以直接读到它。

### 4.3 模块职责（纯函数，host 和 device 共用）

| 函数 | 调用方 | 作用 |
|---|---|---|
| `ValidatePlan(plan, launch_caps, program, weight_manifest)` | host，load 时 | 检查 group 与已启动的卡集合是否一致、TP 能整除 head、权重分片数是否一致、I1–I3（§5）、池是否足够。失败就报错 |
| `LowerProgram(plan, logical_steps) → physical_steps` | `ValidateAndUnrollProgram`（host 和 device 同一份代码） | 插入通讯 SOP、替换成对应变体（§4.4） |
| `FeedTargets(plan, hint) → device mask` | host_scheduler | 单卡或 PP：沿用现有 `RouteToDevice`；DP / EP / AFD：在 mixer_group 内按队列长度选一张；TP：整个 tp_group（`RouteToAllRanks`） |
| `EntryAdmit(plan, state, block) → bool` | JobIssuer | 在途配额；TP 下按严格的 `feed_seq` 顺序准入 |
| `FanoutMask(plan, sop_kind, step, self) → mask` | JobIssuer | core 通讯 SOP 按类型从 plan 取掩码；旧的模型 route SOP 沿用 `split_k` |
| `GatherLanes(plan, node) → lanes` | JobIssuer，graph builder | TP 的 sum 节点只在这些 lane 上找输入 |
| `TerminalAction(plan, self) → Publish / Drop` | JobIssuer，host 取回 | TP 默认只有 residual owner 发布 terminal；`VERIFY_REPLICAS` 时所有 rank 都发布 |

## 5. 准入与死锁：通用多卡规则

**存在环的部署**：AFD（A→F→A）、DP+EP（dispatch d→e，return e→d）、TP（all-reduce 对称环）。PP 是链，不受影响（quota=0 维持现状）。

**为什么可能死锁**：发起 batch 的卡不计在途数，系统总在途数没有上界。于是四种资源可以形成环形等待：发送卡 slab、接收环、接收卡 slab、返程环。

**在途配额**：
- 在 JobIssuer 对 `POOL_TERMINAL` 来源做准入时扣减，每卡一个计数器，不超过 `plan.inflight_quota`。
- 落地块的重新准入不扣减。
- 在该卡的 terminal 发布或丢弃时归还。
- EP / AFD 的 terminal 都在发起卡上（combine 回到发起卡）；TP 的 terminal 在各 rank 本地。所以**不需要跨卡归还信号**，零远端原子。
- 所有 SchedMode 都生效。

**不变量（由 `ValidatePlan` 在加载时校验，失败就报错）**：

- **I1（所有带环的 plan）**：每张卡都满足
  `F × reserve_peak_max + MAX_COMBINE_WINDOWS ≤ work_slabs`。
  - F 是一张卡上可能同时存在、需要预留 slab 的在途碎片数。
    - DP+EP / AFD：每个 batch 在每张卡上同一时刻最多只有 1 个需要预留 slab 的碎片（下一层的 dispatch 要等本层 combine 完成）。所以 F = `Σ_origin quota_o`。
    - TP：副本只落在本 rank，所以 F = `quota`。
  - 含义：任何在途 batch 的碎片都能在任何一张卡上同时被准入，所以落地块总能跑起来，接收环总能腾空。
  - 例子：27B 每个 batch 的峰值预留是 4 个 slab。TP2、quota=2 时 2×4 + 2 = 10；EP2、每个发起卡 quota=1 时同样是 10。启动参数 `work_slabs ≥ 10` 即可。
- **I2（TP：gather 把多条 lane 耦合在一起）**：`recv_ring_depth ≥ 2 × quota`。
  - 推导：rank q 发出 X 第 j 层的 partial，前提是 q 完成了第 j−1 层的 sum；那需要 r 的第 j−1 层 partial；r 发出它，又要求 r 已经消费了 q 的第 j−2 层。所以每条 lane 上，每个在途 batch 最多有 2 份未消费的 partial。
  - 满足后接收环永远不会满，也就不会出现跨 lane 的循环等待。
  - EP 的 combine 是逐个到达、各自消费，在 I1 成立时接收环深度只影响时延，所以不需要 I2。
- **I3（TP）**：各 rank 入口准入顺序一致。
  - 实现：host 盖一个单调递增的 `feed_seq`；JobIssuer **只准入 `feed_seq == next_seq`** 的那一批，不是取当前最小值。取最小值时，某个 rank 若还没收到第 k 批，会先准入 k+1。
  - 反例：quota=1，rank0 先准入 X，rank1 先准入 Y，两边互等对方的 partial，死锁。

## 6. 逻辑 pipeline 与加载时 lowering

### 6.1 分工

**模型只写一条逻辑 pipeline**：计算节点加语义标记。它不写通讯 SOP，也不知道部署方式。

**策略模块在 `ValidateAndUnrollProgram` 中做 lowering**，把逻辑 pipeline 变成物理 pipeline：
1. 按 plan 插入 core 自带的通讯 SOP；
2. 把逻辑节点替换成与当前部署匹配的变体。

lowering 是 `__host__ __device__` 的纯函数，host 校验和 device 安装走同一份代码。payload 仍然传逻辑形态（折叠后的 section），所以体积不随部署膨胀。

### 6.2 语义标记（`Step.flags` 的空闲位，Step 仍为 12 字节）

| 位 | 名字 | 含义 | lowering 插入的内容 |
|---|---|---|---|
| `0x08` | `STEP_FLAG_TP_PARTIAL` | 该步输出是 TP partial | tp>1 时：`core_tp_bcast`、`core_tp_sum` |
| `0x10` | `STEP_FLAG_EP_DISPATCH` | 该步输出是一个路由载体（§8.3） | 有 EP 时：`core_ep_dispatch` |
| `0x20` | `STEP_FLAG_EP_RETURN` | 该步输出是 expert 贡献 | 有 EP 时：`core_ep_return`、`core_ep_combine` |

- PP 不需要标记：lowering 按 `plan.pp_split` 在层的边界上插入 `core_pp_route`。这会取代手写的 `production_pp_2card_pipeline` 和 `qwen27b_route_to_dev1`；旧的节点在迁移完成前保留。
- 没有 EP 时（单卡、纯 TP），EP 标记也照样降级成同一组 core 通讯 SOP，只是目的地只有自己（self-lane）。这样**单卡和 EP 走同一条物理路径**，避免出现两套 MoE 实现。

### 6.3 变体：按 `(逻辑类型, tp_degree)` 注册

- TP 会改变计算 SOP 的维度（每个 rank 分到的 head 数、intermediate 宽度）。
- 模型用 `REGISTER_SOP_VARIANT(logical_kind, tp_degree, sop)` 为支持的并行度 {1, 2, 4, 8} 预先注册变体；lowering 按 plan 查表替换。
- 逻辑 pipeline 里只写逻辑名（如 `qwen27b_gdn`），不写 `_tp2` 这种后缀。
- 请求了一个没有注册变体的并行度，加载时报错，不会退回到默认实现。
- 所有变体都编进同一个二进制，**换并行度不需要重新编译**。
- 变体表和 `g_sop_table` 一样上传到 device，因为 device 侧的 unroll 也要执行 lowering。

### 6.4 core 自带的通讯 SOP（与模型无关，注册在 core，使用保留的 BlockClass id）

| SOP | 拓扑 | body |
|---|---|---|
| `core_tp_bcast` | (Single, Bulk)，目的地为 tp_group（包括自己） | 把每一行复制到每个 rank，`expected=1` |
| `core_tp_sum` | (Gather, SingleSink)，`expected = tp_degree` | 按**固定 rank 顺序**求和，保证各副本逐位一致 |
| `core_pp_route` | (Single, Bulk)，目的地为 PP 的下一段 | 行拷贝（沿用现有 `route_to_dev1` 的逻辑，改为参数化） |
| `core_ep_dispatch` | (Single, Bulk)，目的地为 ep_group ∪ {self} | 读路由载体；计数排序后按 (dest, expert) 散射；给每个目的地写各自的行数（C-EP2） |
| `core_ep_return` | (Single, Bulk)，目的地为 mixer_group | 按 `DestRoute.dest` 回到发起卡，`ContribCount expected` 取自载体 |
| `core_ep_combine` | EmitPerSequence window | 按 TokenId 累加 `Σ w · payload`；一条序列凑齐后按原行序 emit |

### 6.5 Python 与 C++ 两个入口

**Python**：
- `Node` 增加 `marks` 字段；`Pipeline` 写逻辑名和标记。
- 新增 `Deployment` dataclass，字段与 `ParallelPlan` 一一对应，外加 `expert_placement`。
- `session.load_model(pipeline, loader, deployment=None)` 依次做：
  1. 模型 loader 按 deployment 切分并绑定权重；
  2. 设置 expert placement（router map）；
  3. 安装"程序 + plan"。
- pyshim 新增 `tapid_load_program(payload, plan)`；也可以把 plan 放进 `SetProgramPayload` 头部，两种做法二选一，实现时定。
- `deployment=None` 等于单卡，也就是现有行为。

**C++**：`TapidRuntime::load_model(ModelManifest)` 从 `manifest.placement` 里取 plan，layer-shape 模板照常输出逻辑 steps。

两个入口最终汇合到 host_scheduler 的同一个安装路径：`ValidatePlan`，然后安装，然后切换供给策略。

## 7. 轨道 1：在 Qwen3.6-27B 上跑通 TP

### 7.1 程序

- 逻辑 pipeline 就是现有的 `production_pipeline`：每层 mixer + mlp，重复组 8 步。只需要在 mixer 和 mlp 两个节点上打 `TP_PARTIAL`。
- tp=2 时 lowering 展开为每层 6 步，64×6 + final_norm = 385 ≤ `MAX_PROGRAM_STEPS=512`。payload 仍然是 8 步一组，不需要扩展。
- **回归保证**：`deployment=None` 或 tp=1 时不插入任何节点，程序与现状逐位相同。

### 7.2 N 路 gather 输入表

- **静态部分**（graph builder 在安装时写入 GraphProgram 的 sum 节点）：`n_gather = tp_degree`，lane 集合 = `GatherLanes(plan)`。
- **每个 batch 的部分**：partial 落在哪个槽由 `i % depth` 决定，每批不同。JobIssuer 在 issue 时把 N 个输入地址写进 NodeRuntime / sb 的 `gather_in[MAX_DEVICES]`。`Job` 只保留 `in[0]`，128 字节的 pin 不受影响。这沿用了 `recv_blocks[]` 放在 ScoreBoard 的 A0 先例。
- **`ClaimGatherInputs`**：开了 TP 时，只在 tp lane 的 D 个槽里找 `(pc, request_id)` 匹配的块，不再扫整个 work pool。
- **worker**：已有 `__shared__ Job s_j`。在 `n_in > 1` 时再把表拷进 smem，以 `(sb, stage)` 为缓存键，同一 batch 连续的 job 不重复读取。
- **TileCtx 新接口**：`ctx.n_inputs()`、`ctx.input(i)`、`ctx.input_src_rank(i)`。

### 7.3 residual 与终点

- 只有 `plan.residual_owner` 那个 rank 在 accumulate 类 body（`fa_out_proj_accum`、`gdn_out_proj_accum`、`down_accum`）里加 residual；其他 rank 只输出纯 partial。N 份求和后自然带上 residual。body 通过 `TileCtx` 读取当前 rank 和 plan。
- **终点**：
  - 默认只有 owner 发布 terminal，其余 rank 在终点直接释放为 CLEANED。
  - `VERIFY_REPLICAS` 打开时，所有 rank 都发布；host 按 `request_id` 收齐 N 份，逐位比对后返回 owner 那份。`ResultStore` 要能为同一个 request_id 暂存 N 份结果，现在是一个 id 对应一份。
  - gates 里一律打开 VERIFY。
- **供给**：`RouteToAllRanks`，由 host 盖全局单调的 `feed_seq`。`feed_seq` 是 DataBlock 的新字段，只在 terminal-input 块上使用。

### 7.4 分片加载（Python，由 `Deployment` 驱动）

**按列切**：
- FA：q_proj（含 gate，按 head）、k/v_proj（按 kv head）。
- GDN：in_proj_qkv 分 q / k / v 三段各自按 head 切；in_proj_z / b / a、conv1d 通道、A_log、dt_bias 都按 v head 切。
- MLP：gate、up。

**按行切（输入维）**：o_proj、GDN out_proj、down。

**复制到每个 rank**：所有 norm、final_norm。

**GDN 的分组约束**：v head i 属于 k head i//3，所以 TP4 时 rank r 拿 k head [4r, 4r+4)，对应 v head [12r, 12r+12)。

切片之后再做 K-major 转置；按 logical id 分别 bind，同时记录 shard_count，供 `ValidatePlan` 核对。

### 7.5 推进顺序与退出条件

- **G1.0**：`deployment=None`，以及 tp=1 加标记，输出与 dev 逐位相同。
- **G1.1**：TP2，4 / 32 / 64 / 1024 token 对 HF golden，采用 **1% 相对 rel_rms 容差**（不是 strict 逐位）：分片累加重排了 FP32 求和顺序，最坏实测偏差 0.047%，所以不要求逐位一致；且各副本逐位一致。
- **G1.2**：TP2 在 Mode T 下连续提交 K=2 个 batch（quota=2，启动参数 `work_slabs ≥ 10`）；全部完成、budget 归还、无超时。
- **G1.3**：**同一个进程里，不重启、不重编**，依次 load 单卡、TP2、单卡，三次输出都正确。这一条验证"部署在加载时切换"。
- **G1.4**：`run_gates.sh` 全量（4 GPU）全绿；已知 flaky 的用例单独列出。
- **G1.5**：TP4 重复 G1.1–G1.2。TP4 最干净：24q / 4kv / 16k / 48v 都能被 4 整除。
- **只记录、不作门槛**：wall，以及 core profiler 的每边界开销。

## 8. 轨道 2：EP 原生的 MoE（Qwen3.5-122B-A10B）

### 8.1 fixture 与 golden

- 下载 checkpoint 到 `/data/models`；记录 revision 和 transformers 版本。
- **4 层截断 fixture**：`num_hidden_layers=4`，层 0–2 为 GDN、层 3 为 FA，只加载这 4 层的权重，约 20 GB。
- HF 的 FP32 reference 放一张 GPU 即可（约 46 GB）。
- dump 名沿用 phase5b §4.2：`layer.N.{pre_norm_out, mixer_out, router_logits, router_topk_ids, router_topk_weights, expert_out, recombine_out, residual_out}`。
- **全 48 层的 golden 按层流式生成**：逐层加载，上一层输出作为下一层输入。

### 8.2 容量改动

- **`TOKEN_COL_CAP` 从 17408 改为 20480**，以容纳 122B GDN 的 qkvz，同时覆盖 27B。每个 slab 从 713 MB 变为 839 MB，仍小于 `kMaxDataBlockBytes` 的 1 GiB。
- **program payload v2**（`MAX_SECTION_STEPS` 从 8 改为 32，`CMD_PAYLOAD_BYTES` 相应扩大）：**只有全 48 层程序需要**。逻辑形态下每层 3 个节点（mixer、router、expert），重复组 12 步，超过 8。4 层 fixture 的逻辑程序共 13 步，现有编码装得下。
- **`kMaxTokens=10240`**：placement {dev0} 下 1024 token × 10 份贡献 = 10240 行，正好顶到上限。gate 的 token 集合止于 1024。

### 8.3 路由载体（core 定义的布局）

- 模型的 router 节点输出一个路由载体：payload 列之后跟着 `R` 个路由槽，每个槽是 `{expert_id: u32, weight: f32, payload_idx: u8}`。
- `core_ep_dispatch` 只认这个布局，不需要知道具体模型。
- Qwen3.5 的用法：
  - payload 0 = x_norm，payload 1 = h1。
  - R = 10：8 个 routed、1 个 shared（id 256，权重 σ(x·w_shared)，payload 0）、1 个 residual（`EXPERT_SELF`，权重 1，payload 1）。
  - 载体宽度 3072×2 + 10×3 = 6174 列。**不需要新 sidecar**。
- 这个布局也适用于其他 top-k MoE：R、payload 数、是否有 shared / residual 都由模型自己决定。

### 8.4 逻辑 pipeline（每层）与物理展开

```
逻辑:  mixer ──→ moe_router[EP_DISPATCH] ──→ moe_expert[EP_RETURN] ──→ (下一层 mixer)
物理:  mixer → moe_router → core_ep_dispatch → moe_expert → core_ep_return → core_ep_combine → ...
```

- **mixer**：复用 27B 的 SOP 和 body，换成 122B 维度（body 已支持运行时维度，`has_dims` / `has_tail`），输出 `h1 = h + attn`。
- **`moe_router`**（模型）：RMSNorm(h1) → router GEMM（3072→256）→ fp32 softmax → top-8 → renorm；再算 shared gate；最后写出路由载体。
- **`moe_expert`**（模型；在每个落地块上跑，Single）：
  - 行已按 expert 连续排好。issue 时按分段切 job（C-EP3），job 不跨段。
  - stage 0：gate_up + SwiGLU。SELF 段跳过。
  - stage 1：down × 权重。**SELF 段直接拷贝 SOP 源行**。down 是 accumulate 类的两输入 body，本来就能读到 SOP 源。
- **结果**：`out = h1 + w_shared·shared(x) + Σ w_k·expert_k(x)`；物理程序 4 层共 25 步，48 层共 289 步。
- **已知的非确定性**：combine 按到达顺序累加，EP 下各次运行之间不会逐位相同，按 golden 容差判定。按贡献序号排序的确定性累加放到阶段 4。

### 8.5 为 EP 新增的 core 项

- **C-EP1：ExpertWeightTable**（每卡一份，常驻显存）：
  ```cpp
  struct ExpertWeightEntry { uint64_t gate_up; uint64_t down; DType dtype; };
  struct ExpertWeightTable {
      uint16_t local_slot[MAX_LAYERS][MAX_EXPERTS_PER_LAYER + 1];   // +1 = shared; 0xFFFF = not resident
      ExpertWeightEntry entry[MAX_LOCAL_EXPERT_SLOTS];               // 4096
  };
  ```
  - 新增 bind 接口 `bind_expert_weights(logical_id, [(layer, expert, gate_up_ptr, down_ptr, dtype)])`，沿用"调用方持有设备指针、TAPID 借用"的模型。
  - JobDecoder 按 job 所在的 expert 段填 `wt[0] / wt[1]`。
  - `ExpertMapLocal` 保留给现有的 coord gates，MoE 路径不再使用。
- **C-EP2：BulkByDevice 各目的地行数不同**。body 通过 `ctx.set_dest_rows(d, n)` 写到 sb 的 `dest_rows[MAX_DEVICES]`，CleanupTail 按目的地分别盖远端的 `token_row_n`，替换现在统一的 `final_rows`。0 行的目的地也照常发布（G2.3 覆盖）。
- **C-EP3：按分段切 job**。
  - JobIssuer 在 issue 时扫描已排好序的 `DestRoute.expert_id`，得到分段 `(expert_id, row_begin, n_rows)`。
  - `TileQuery` 增加分段视图；JobDecoder 按段从 ExpertWeightTable 解析权重。
  - 不采用 5a 那种"每个 expert 一个 slab"的 regroup：那样每层每个 expert 各跑一次 SOP，边界数和 slab 用量都线性增长。
- **C-EP4**：`core_ep_dispatch` / `core_ep_return` / `core_ep_combine` 与路由载体布局（§6.4、§8.3）。
- **placement**：
  - `Deployment.expert_placement` 在加载时写入 `ExpertRouterMap.expert_to_devices`（`MAX_EXPERT_ID=256`，当 `MAX_DEVICES=4` 时正好等于 256）。静态 placement 下每层相同。
  - shared expert 常驻每张 mixer 卡（每卡 0.9 GB）。
  - 权重的切分与绑定由 Python loader 按 placement 完成。

### 8.6 模型侧 body 清单（`models/workerop/qwen3_5_122b_moe/`）

**新增**：router_topk（fp32 softmax / top-8 / renorm + shared gate + 写路由载体）。

**复用**：
- 分组 expert 的 gate_up + SwiGLU 与 down，直接复用 dense GEMM / MLP body，按 job 传入权重，SELF 分支在 down body 里处理。
- mixer 相关 body 全部复用，换维度。
- 3072 宽度的 tiling 成本表需要重新测量。

dispatch / return / combine 已经移到 core（C-EP4），模型侧不再有这三类 body。

### 8.7 部署推进顺序与退出条件（同一个二进制，只换 `Deployment`）

- **G2.0**：router_topk 和 core_ep_* 各 body 的单元测试，对照 numpy / torch 参考实现。
- **G2.1**：单卡 {dev0}（256 个 expert 全在本地，所有贡献走 self-lane），4 层 fixture。4 / 32 / 64 / 1024 token 的逐层 dump 与最终 hidden 都对 golden（strict）。
- **G2.2**：EP2 + DP-attn，两张卡各 128 个 expert，4 层，对 golden。
- **G2.3**：倾斜与 0 行的情况：构造一张卡收不到任何 routed 行的 placement 和输入，要求能跑完、budget 归还。
- **G2.4**：Mode T 下 K=2（quota 按 I1 设定），无挂起。
- **G2.5**：同一个进程里依次 load {dev0}、EP2、AFD 1A+1F，不重启、不重编，三次都对 golden。
- **G2.6**：EP4 跑 4 层；然后 EP4 跑全 48 层（每卡 61 GB，需要 payload v2，对照按层流式生成的 golden）。
- **G2.7**：AFD 2A+2F 跑 4 层 fixture，对 golden。全模型 AFD 在 BF16 下至少需要 3 张 F 卡（232 GB / 143 GB），放到阶段 3。

## 9. 阶段 3：8 卡与组合（单独出 spec）

- `MAX_DEVICES` 改为 8，gates 在 8 卡上跑。
- TP8 on 27B：4 个 kv head 分到 8 个 rank，每个 kv head 复制到 2 个 rank。
- EP8 跑全模型。
- 全模型 AFD：至少 3 张 F 卡，配比按测量决定。
- **TP×EP 组合**：
  - 由 lowering 在 TP 段和 EP 段之间插入过渡：每个 rank 只 dispatch 自己那份行（行 r::N），combine 后再 all-gather 回所有 rank。
  - 这里需要把切片拼接回整块（`CombineOp::SliceAssembleThenSum` 已有预留）。
  - 模型的逻辑 pipeline 不需要改。
  - 这部分单独设计。

## 10. 阶段 4：性能（前提是 correctness 已通过）

1. **融合**：放行 (Gather, Bulk) 和 (Gather, LocalScatter)，由 lowering 选择融合后的物理形态（通讯并进相邻的计算 SOP）。模型的逻辑 pipeline 不变，目标是每层边界数回到 2–3。
2. **expert 侧跨发送方合并**：同一 pc 跨请求开窗（phase5b Step 7）。对 EP 是去掉权重重复读取；**对 AFD 是前提**，否则 F 卡上同一个 expert 的权重要按发送方数读多次。
3. **slab 按大小分级**（decode 用 256 行一档），作为启动参数，让配额 C 能调大，Mode T 才能把边界开销藏住。
4. **combine window**：扩容、consume 并行化、确定性累加。
5. **边界开销**（#172 Step 4）。
6. **coordination wheel** 迁到 ExpertWeightTable 上，用真实的路由倾斜数据驱动复制。
7. **decode 接入**：vLLM 那条线，含 KV / GDN state 的归属。

## 11. 归属与 ABI

| 层 | 本设计中的改动 |
|---|---|
| **core：`parallel_strategies`（新）** | ParallelPlan；ValidatePlan；LowerProgram；FeedTargets / EntryAdmit / FanoutMask / GatherLanes / TerminalAction |
| **core：其他** | 启动期池参数（work_slabs、recv_ring_depth）；六个 core 通讯 SOP 与路由载体布局；变体注册表；N 路 gather 表与 worker smem 缓存；`feed_seq`；配额计数；终点丢弃与 ResultStore 多份暂存；RouteToAllRanks；ExpertWeightTable；各目的地行数；按分段切 job；`TOKEN_COL_CAP`；payload v2 |
| **SOP（模型）** | 逻辑节点加语义标记；按 (kind, tp) 注册的 TP 变体；moe_router、moe_expert；分段 tiling 策略 |
| **WorkerOP（模型）** | 分片维度下的 accumulate 类 body（只有 owner 加 residual）；router_topk；down 的 SELF 分支 |
| **Python** | `Deployment`、`load_model`、`Node.marks`；TP 分片加载器；122B loader、截断 fixture、按层流式 golden |

**ABI 变更汇总**：
- 程序头加入 ParallelPlan（16 字节）；`Step.flags` 新增三个位，Step 大小不变。
- DataBlock 新增 `feed_seq`（+8 B）。
- NodeRuntime / sb 新增 `gather_in[]`、`dest_rows[]`。
- `TileCtx` 与 `TileQuery` 扩展。
- 新增 ExpertWeightTable 和路由载体布局。
- `tapid::Placement` 包含 ParallelPlan。
- `d_config` 新增 `work_slabs`、`recv_ring_depth`。
- `TOKEN_COL_CAP` 改为 20480；payload v2 在全 48 层时引入。

## 12. 依赖与并行

```
共用前置: parallel_strategies 骨架 + ParallelPlan + 启动期池参数 + Python Deployment/load_model
轨道 1: lowering(TP) → core_tp_* → gather 表 → 准入(配额+feed_seq) → 终点/ResultStore → 分片 loader + 变体 → G1.0–G1.5
轨道 2: fixture+golden ─┐
        TOKEN_COL_CAP ───┼→ C-EP1 ExpertWeightTable → router_topk / moe_expert → C-EP2/3/4 → G2.0 → G2.1({dev0})
                         │
        共用前置 + 轨道1 的准入 ───→ G2.2–G2.7（多卡部署）
```

- 共用前置最先做，两轨都依赖它。
- 轨道 2 在共用前置落地之前，可以先做 fixture、golden、ExpertWeightTable 和 router body。

## 13. 风险

- **checkpoint 下载**：244 GB。
- **gpu_node 排队与 guard**：沿用 `gpu run` 纪律；4-GPU gates 与双卡开发会抢队列。
- **device 侧 lowering 的复杂度**：LowerProgram 要在 device 上运行，必须保持为纯函数且有上界的循环；host 与 device 的一致性由 source-contract 测试钉住。
- **consume 串行的延迟**：EP 下每层每个 batch 约 8 次到达，跑通阶段可以接受。
- **`kMaxTokens` 顶格**：1024 token 在 {dev0} 下正好 10240 行。
- **与 NPU 路线的关系**：`docs/milestone/monthly_milestone_workplan.md` 仍把 10–11 月的主验收写在 Ascend NPU 上。多卡原语保持"SOP 不含传输方式"的边界，P2P store 只出现在 `emit_row` 内部。
