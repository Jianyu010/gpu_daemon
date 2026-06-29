# TAPID Phase 5a - 概览

## 0. 目标

Phase 5a 将 TAPID 从一组临时拼装的调度器/运行时部件，推进为一个**由注册表驱动的运行时架构**：**一个数据基底** + **三个协同的运行时模块**（“轮子”）。完成 5a 之后，构建一个模型 = **注册 ops + 编写 Pipeline 程序**，不再需要改核心代码或 daemon。这条边界的含义是：在 TAPID **外围**开发，而不是钻进 TAPID **内部**开发。

两条正交轴线不能混淆：
- **模块图**（§1）= **运行时所有权**。运行时由哪个轮子拥有哪类结构。
- **步骤 DAG**（§7）= **实现/验证顺序**。构建与测试闸门。

各 step 文件是实现闸门，**不是**架构所有权边界。

五个运行时扩展契约 - **Pipeline, SOP, WorkerOP, RequestOP, GrantOP** - 是扩展点（§2），不是模块。
Step 6 还把 `CoordTrigger`、`CoordProtocol` 和编译期 config 暴露为 SDK/API surface。

**范围：仅 prefill，且无状态** - 5a 不包含 KV-cache，也不包含 decode；所有 buffer 都是短生命周期，数据基底固定大小。KV/decode 只预留 hook，在 5b 中落地。

---

## 1. 一个基底，三个轮子

```
                      ┌───────────────────────────────────────────────┐
   Wheel 1            │              DATA SUBSTRATE                     │
   Job Handling  ───▶ │  DataBlock pool · slab alloc · descriptors ·   │ ◀─── Wheel 3
   Wheel 2            │  route maps · token identity · move primitives │      Coordination
   Computation   ───▶ │  (physical storage + data identity only)       │
                      └───────────────────────────────────────────────┘
```

所有轮子都在数据基底**之上**工作。数据基底不决定任何策略 - 不决定 job，不决定 compute，也不决定 coordination。状态拆分如下：**轮子拥有运行时的*控制*状态**（队列、scoreboard、request/grant 生命周期）；**数据基底拥有物理*数据/存储*状态**。轮子是围绕基底中数据进行策略分发的调度者，而不是数据本身的持有者。

### 1.1 数据基底（foundation）

拥有：
- `DataBlock` 池 - In/Out/scratch 是**某一时刻的角色**（`SOURCE / SINK / SCRATCH / PINNED`），不是类型。仅承载短生命周期的 *activations*。
- Slab allocator（`Claim/Release`，统一大小，短生命周期 -> 无碎片化）。
- **持久化权重存储** - 模型参数（attention、expert FFN 矩阵）是长生命周期的，**不**放在角色可翻转的池里。数据基底拥有持久权重区域；Wheel 2 通过 WorkerOP descriptor 的 weight-source 读取；Wheel 3 迁移条目（EPLB）。（旧称 `local_expert_matrices`。）
- **Expert-location map（带版本）** - EPLB router map，用来标明哪个设备托管哪个 expert。**可变共享状态：**Wheel 3 在迁移时*写入*；Wheel 1/2 在每次 dispatch 时*读取*，用于解析目的地。数据基底拥有存储**以及一致性契约**：W3 通过**带版本、可撤回**的更新来修改；W1/W2 的读取带版本检查，保证正在飞行的 dispatch 不会 scatter 到刚刚迁移走的 expert。（例如 batch/dispatch context version + retraction contract。）
- Block descriptor、per-token route map、位置元数据。
- **per-token identity**（§1.1.1）。
- 移动原语（裸基底操作；*managed* transport 属于 Wheel 3，见 §4）。在这里**只实现一次** `PeerWrite` 原语（从 peer map 解析 peer address -> system-scope fenced store -> 翻转远端 status）；数据平面（compute worker，dispatch `WriteRemote`）和控制平面（Grant daemon 的 `CG_*` 生命周期执行，expert migration）都只是它的**调用者**，绝不重复实现。
- 物理存储 + 数据身份。

一个 round 会 claim 一个 `B_READY` source + 一个 `B_CLEANED` sink（再加 SOP 所需的 scratch/pinned blocks）；完成后 source -> `B_CLEANED`，sink -> `B_READY`，并打上 successor `pc'`。`FetchBuffer` 是 CAS，因此多源远端 claim 是安全的。

#### 1.1.1 Per-token identity - 两类移动方式不同的身份

TAPID 不保留固定 batch：token 在 pipeline 内流动并重新分批（按 expert dispatch、跨设备 regroup、返回并 reassemble）。per-*buffer* 的 correlation key 无法追踪单个 token。身份按照**移动方式**拆成两类：

**A. Logical identity - 随 token 一起移动（`TokenId` sidecar）**
```
seq_id   : 哪条 sequence
pos      : sequence 内的位置
```
由 feeder 在 ingest 时设置一次。**2026-06-25 更新（disaggregated 部署）：** 身份**随行移动**，作为 packing 保留的 per-row sidecar（与 dest-route arena 并列）—— 因为在 attention↔FFN 解耦部署下，**下一层 attention 运行在与 home slot 不同的设备上**，身份不能留在 home。读取方：**attention**（RoPE position + intra-sequence mask）、**Recombine / re-batch SOP**（`seq_id` = contribution gather key + per-sequence fire signal）、以及**最终输出**（reassembly）。*（旧模型：resident-at-home / 永不移动 —— 仅当下一层 attention 与 home slot 同设备时成立；disaggregation 打破了这一点，所以身份上线。）*

**B. Travelling return address - 随 dispatch 移动，由 Combine 消费（`DestRoute` sidecar）**
```
home_device : 来源设备
home_row    : 写回结果的 slot
expert_id   : 接收端 gather tag
```
per-token 物理路由；bulk-send 保持很小，并且对 skew 足够稳健。

**Reassembly。** Combine 将每个 token 的 contributions 按 `seq_id`/`DestRoute` key 累加到 accumulator；输出按移动过来的 `(seq_id,pos)` 排序读取完成的行。home slot 仍然锚定 zig-zag-return 布局，但**移动的身份**才能让 **forward / disaggregated** 布局在运行下一层 attention 的任意设备上按 sequence 重新分批。

**Daemon 法则（不变）：**daemon 只按**物理地址**移动行 - 不关心身份。`TokenId` 作为**不透明乘客**随行（像 `DestRoute` 一样在 packing 下被拷贝）；没有 daemon **解释**或传递 `seq_id`/`pos` —— 只有 attention / re-batch / output 读取它。

### 1.2 Wheel 1 - Job Handling

拥有：host feeder threads · Pipeline setup route · Pipeline 程序 · SOP registry · `JobIssuer` · ScoreBoard daemons / progress tracking · job queues、waitlists、dependency labels · **Job Handling SDK**。

```
Pipeline 程序 ─▶ SOP registry entry ─▶ issued jobs ─▶ scoreboard progress
```
- Pipeline 是**全局/注入式**的 - 它是覆盖 SOP entries 的程序，不是 per-block 对象。数据进入时携带递增的 **program-counter 索引 `pc`**，并沿程序前进。**node_kind**（SOP key，= 旧的 `BlockClass`）表示一个 step *是什么*；**`pc`** 表示它在程序中的*位置*。
- **默认的 Pipeline 是一个扁平、完全动态的端到端程序 - 不是图。** `program[pc] → {node_kind, layer_idx, next_pc}`；按 `pc → next_pc`（默认 `pc+1`）前进，遇到 `TERMINAL` step 终止。任意 step 都可以与其它 step 不同（dense vs MoE 层、不规则的头/尾），**无需**任何特殊处理 - 没有 layer-loop，也没有 layer-band keying。
- **Replay 是一个 load-time 快路径，是 CUDA graph 的直接模仿 - 不是结构本身。** LLM 栈大多是重复的层（相同的 node_kind 序列，权重按 `layer_idx` 不同），因此 host 可以把程序**折叠**注册（一个重复块 + count + `layer_stride`），由 loader **展开**成扁平 `program[]`（5a 默认），或为超深模型保留折叠 + O(1) 解码。重复只是对*相同结构的压缩* - instantiate-once / replay，与 CUDA graph 完全一致 - **绝不**是运行时约束，运行时只看到扁平 `pc`。
- `JobIssuer` 读取 buffer 的 `pc` -> 执行 `SOP(program[pc].node_kind)` -> 从程序取得 successor `pc'`，在**发出 job 时**把它打到 output 上。output 永远不会成为孤儿。
- SOP = **一个 stage 如何发 job**：什么进入 JobQueue，什么进入 Waitlist，dependency labels，scoreboard expectations，每个 job 的 WorkerOP id，stage-local routing/fanout。数据相关的 fan-out（routing）放在 **SOP 内部**，从而让 Pipeline 程序在每个 step 层面保持简单。

### 1.3 Wheel 2 - Computation

拥有：`PersistentCore` · WorkerOP registry · WorkerOP ABI · function registry · worker-side payload contract · completion signaling · **Computation SDK**。

```
issued job ─▶ WorkerOP id ─▶ worker registry ─▶ PersistentCore executes
```
**两个契约：**
- **Compute body**（WorkerOP ABI）= 一个*纯* `(TileCtx) -> done` + 一个 **descriptor**（`n_inputs, n_weights, produces_dep, dim_rule`）。它不知道输入来自哪里，也不知道结果落到哪里。op 内部 fusion + L1 ping-pong 都在*内部*处理。body 只 include ABI header。
- **JobDecoder + Wrapper I/O。** `JobDecoder` 解析所有可在 issue 时确定的 input、weight 和 output target；`PersistentCore` 只在 body 周围执行机械动作。写 output 是 wrapper 的职责，不是 body 的职责。按 job label 区分 output modes：**`WriteLocal`** / **`WriteRemote`**（materialize 已 stamp 的 target 并调用 transport）。Scheduler 读取 descriptor -> 对 dim 和 weight count 无感。

SOP（Wheel 1）和 WorkerOP（Wheel 2）由用户设计进行**耦合**，但**所有权属于不同轮子**。TAPID 提供 registry/ABI 基底，而不是固定 kernels。**completion signal** 是 Wheel 2 -> Wheel 1 的交接点（worker 发出；SBW 消费并翻转 `B_READY`）。

### 1.4 Wheel 3 - Coordination

**服务级，而不是任务级。**Coordination 移动资源/数据，并运行 help/grant 生命周期。这里有两层意识，需要保持区分：
- **Compute-body-agnostic** - 它永远不知道 kernel *算什么*（没有 op 语义，也没有数学含义）。
- **Resource-type-aware** - 它*确实*知道自己移动的是什么类型的资源：expert weights、KV blocks、slots、reception buffers。Migration 是 resource-typed（EPLB expert-weight move，§1.1；KV-block move，§4），不是 compute-typed。

因此 EPLB weight migration 和 KV migration 都不是例外 - 二者都是 **resource-type-aware、compute-body-agnostic** 的具体实现。

拥有：Request registry · Grant registry · RequestOP registry · GrantOP registry · request/grant state-machine executors · retraction/drain/failure contracts · **CoordTransportService** · transport abstraction（intra/inter-node）· **Coordination SDK**。

```
RequestRecord + RequestOP hooks               (requester half)
GrantRecord   + GrantOP hooks                 (provider half)
TransportAction descriptors ─▶ CoordTransportService
```

Coordination op 有两个，**不是一个**：RequestOP（requester-side hooks）+ GrantOP（provider-side hooks），二者由用户设计配对。一个 **trigger table** 将*何时请求*与*协议本身*拆开（不是 1:1）：
```
CoordTrigger : ConditionType → CoordType
```

Coordination 平面拥有**全部**生命周期以及 `CR_*`/`CG_*` 状态机，运行时角色拆成 trigger/post、request-track、provider-seek、grant-track。Step 5 保留 phase-2 realization 已有的**四个协同 daemon loop**，只是改为 registry 驱动——一个 `{requester, provider} × {originate, track}` 的对称 2×2：**Trigger daemon**（按 urgency layer 扫描 enabled coordinations、评估 condition、发布普通 request）、**Request daemon**（`CR_*` 生命周期：permit、observe、retract、clean）、**Provider daemon**（seek/claim peer request、post `CoordGrant`）、**Grant daemon**（`CG_*` 生命周期：conduct、publish、drain）。Trigger/Provider（origination）在 post 之后不拥有生命周期；Request/Grant（tracking）按 urgency/segment policy 推进合法 action，且不做无限阻塞。四个 loop 的边界（每一侧 origination 与 tracking 分离）继承自 realization，不是新拓扑，也不是每个 protocol 新增 daemon。RequestOP/GrantOP hooks **知道状态但不拥有状态**：它们指示运行时何时/如何推进状态、提出什么 action、以及何时 retract/drain。这个重构只把每个类型的策略叶子移动到 registry。

**两个跨轮子接入 Job Handling 的面（彼此不同）：**
- **Observation（只读）。**典型 trigger（“scoreboards-in-use > threshold -> post request”）意味着 Coordination **读取** Wheel-1 的调度压力。这是显式设计，不是偶然依赖。
- **Control（写入）。**KV-migration 必须对某个 slot-set **pause/resume** issue（`FENCE_COMPUTE`/`RESUME`，§4）- 这是 coordination 在*控制* Job Handling，而不是观察它。Wheel 1 暴露一个 **issue-fence control point**（对 slot-set fence/resume）。**现在只是预留**（类似 `kv_loc`）：这个 hook 在 Step 2/3 的 W1 设计中存在，使 5b KV-migration 是增量加入，而不是重做 W1。5a 不使用。

**身份分类（不要重载 `request_id`）：**
```
batch_id          外部/客户端 batch 身份
seq_id, pos       per-token 逻辑身份（travelling — `TokenId` sidecar；§1.1.1）
home_dev, row     per-token return address（travelling；§1.1.1）
job_id            issued-job 身份
coord_req_id      coordination request demand 身份
grant_id          provider-side grant 身份
action_id         transport / host action 身份
```

### 1.5 跨切面的运行时契约

这不是一个轮子 - 而是每个轮子都依赖的三个契约。

**Host Runtime / bootstrap。**Host-side launcher（不是轮子；runtime/device wheels 在它之后启动）只在 launch 前拥有一次性 **init order**：为各 regime 分配 pools + weight region -> load weights -> `InitRegistries()`（§5）-> 计算并 assert `K_max`（Step-1 §3d）-> launch daemons + feeder threads。它与 Wheel-1 feeder threads 共享 host process。坏配置（`K_max < 1`）在**这里**失败，而不是变成运行时 hang。

**Flow control（谁 throttle 谁）。**五个 throttle 点；其中两个是**独立 backpressure domains**（1 和 3），必须拆开，避免彼此死锁（Step-1 §3d）：

| # | Throttle | Blocks | Protects | Signal |
|---|----------|--------|----------|--------|
| 1 | Admission credit (`K_max`) | JobIssuer 接收新的 stage-0 batch | pipeline HBM pool（死锁） | `credits` atomic |
| 2 | Data dependency (WaitList) | job 等待 deps 满足 | 正确性/顺序 | scoreboard |
| 3 | Dispatch free-list | remote sender 的 claim -> defer | reception / expert-slab pools（skew） | CAS-claim fail |
| 4 | Coord fence (`FENCE_COMPUTE`) | JobIssuer 对 slot-set issue | KV migration（5b） | control surface（§1.4） |
| 5 | Host I/O rate | feeder / drain claim | PCIe entry / exit | block status |

**Fault model - 5a 是 fail-stop。**5a 不做 pipeline 中途故障恢复：任何故障（hung tile、永不完成的 worker、sender 死亡导致的 partial bulk-send）都会**中止整个 run**。恢复策略延后，因为需要稳态 timings 才能区分长 stall 和 hang。现在预留**两个 hook**，让未来恢复是增量能力而非重构：（a）每个 daemon 暴露 **liveness signal**（progress counter / last-advance epoch）；（b）daemons 遵守 **global abort**（现有 `stop_flag`/`drain_sig`）。未来的 **HealthMonitor** 是一个**coordination-plane daemon**（服务级；读取 liveness、设置 abort、之后通过 transport service 驱动 recovery actions）- **5a 不实现**。

---

## 2. 扩展契约：Pipeline · SOP · WorkerOP · RequestOP · GrantOP

五类 op，两个平面，**一种形状**：轻量 wrapper 拥有生命周期；device-resident registry 拥有每个 op 的策略叶子。

```
DATA plane :  Pipeline ─▶ JobIssuer + PersistentCore ─registry─▶ {SOP, WorkerOP}
CTRL plane :  Enabled Trigger ─▶ Trigger daemon + Request daemon + Provider daemon + Grant daemon ─registry─▶ {RequestOP, GrantOP}
```

- **Pipeline** - host-loaded 的**扁平端到端程序**，覆盖已注册 SOP（图/replay 是重复层的 load-time fold，§1.2）。回答：下一步是哪个 step（node_kind）（`pc → next_pc`）；哪些 transition 合法；数据如何前进。不回答：job 如何 issue、kernel 如何运行、coordination 如何发生。
- **SOP** - stage issuing policy（以 `BlockClass` 为 key）：JobQueue/Waitlist membership、dependency labels、scoreboard expectations、每个 job 的 WorkerOP id、stage-local fanout。
- **WorkerOP** - computation execution contract（以 op id 为 key）：worker fn、payload ABI、tile/block interpretation、compute-side I/O、completion semantics。纯 body + descriptor。
- **RequestOP** - requester-side policy hooks：什么时候需要 help（通过 trigger）、发布什么 `RequestRecord`、如何解释观测到的 grants、何时 retract，以及哪些 state-aware advancement conditions 成立。它**不**拥有 `CR_*` 状态机。
- **GrantOP** - provider-side policy hooks：哪些 `RequestRecord` 有资格、provider 是否能满足、claim 什么、提出哪些 `TransportAction` 或 direct-write intents、如何 drain/revoke/finalize，以及哪些 state-aware advancement conditions 成立。它**不**拥有 `CG_*` 状态机或 transport（§4）。

---

## 3. Coordination 状态机

Coordination daemons 是**运行时执行器**。它们拥有持久状态机，并按 urgency/segment policy 推进每条 active record 的合法 action。“合法”指 runtime-owned state machine 根据当前 record state、owner、generation、readiness bit、lifecycle class 和 segment policy 判断下一步已经 enabled。RequestOP/GrantOP hooks 是知道状态的策略叶子，用来告诉运行时某一步是否 enabled、要提出什么 payload/action、以及是否应该开始 retraction/drain。

Trigger daemon:
```
scan enabled coordination entries by urgency layer
evaluate CoordTrigger condition
if needed, post RequestRecord / coord_req_id through RequestOP.build_request
repeat
```

Request daemon:
```
scan active local RequestRecords / consume request-ready refs
advance runtime-owned CR_* state by legal step(s) allowed by segment policy
permit grants / observe fulfillment or cancellation
apply RequestOP retraction contract where applicable
clean requester-owned records
repeat
```

Provider daemon:
```
scan open peer RequestRecords across devices
evaluate GrantOP eligibility / can-take hook
claim/take if possible
post GrantRecord and arm grant-ready ref
repeat
```

Grant daemon:
```
scan active local GrantRecords / consume grant-ready refs
invoke GrantOP conduct hook for the current CG_* state
advance runtime-owned CG_* state by legal step(s) allowed by segment policy
apply GrantOP retraction/drain contract where applicable
repeat
```

状态转移本身由运行时定义：
```
(state, record, hook_result, action_completion) -> next_state
```

hook 的形状更窄：
```
(runtime_state, record, observed_context) -> decision / action proposal / retraction signal
```

**新增一个 coordination protocol = 注册一个 RequestOP + 一个 GrantOP + 一个 CoordProtocol metadata entry（再为新 condition 添加一个 CoordTrigger）- 不碰任何 daemon。**

**与数据平面的不对称是有意设计的。**数据平面的 SOP 真正就是该 stage 的 issuing policy（较丰富）；坏 SOP 只会把自己的 stage 调度错（局部影响半径）。但坏 coordination *state machine* 可能破坏跨设备状态（全局影响半径）。因此 coordination 保持 SM **由运行时拥有**，并把 OP 收窄为 hooks - deadlock/drain/retraction 的正确性由运行时保证，绝不委托给用户 op。

---

## 4. CoordTransportService - managed-transport 执行器

这是 coordination 拥有的执行器，用于需要**托管通道**的 transport（host runtime call 或 device-side queue）。分叉依据是**driver，而不是链路类型**：运行时能否选择由 worker/wrapper inline 执行的 direct peer write，还是必须调用 managed runtime call/queue？

| Transport | Driver | Executor | Service? |
|---|---|---|---|
| Intra-node P2P **direct access** | raw device store | data plane: compute **worker**；control plane: **Grant daemon**（`CG_*` 生命周期执行）- 二者都调用 substrate `PeerWrite`（§1.1） | **No** - direct |
| Intra-node P2P **host-init** (`cudaMemcpyAsync`) | host runtime call | CoordTransportService | **Yes** |
| Inter-node **RDMA**（host- 或 device-triggered） | managed queue | CoordTransportService | **Yes** |
| **Host-staged** copy | host thread | CoordTransportService | **Yes** |

分叉依据是**driver，而不是链路类型**：raw device store 由 caller inline 执行；managed runtime call/queue 则进入托管路径。store **primitive** 只有一个（substrate `PeerWrite`）；只有**caller** 不同 - data-plane dispatch 使用 compute worker，control-plane migration 使用 Grant daemon（运行 `CG_*` 生命周期，含 transport 执行）。两者都不重新实现 fence/peer-map。

```
GrantOP either proposes:
  (a) DirectWriteIntent(...)           // runtime validates → Grant daemon (CG_* exec) calls substrate PeerWrite (direct P2P)
  (b) TransportAction(...)             // host-init P2P | RDMA | host-staged
       → CoordTransportService selects transport (by peer reachability) + executes + publishes completion
```

Service 拥有：device-visible HBM/mailbox queues；host worker thread(s)；`TransportAction` descriptors；completion publication；failure/retraction interaction；transport selection。Direct-access P2P 从不进入它。GrantOP 既不拥有 managed transport，也不拥有 direct store；它只为当前 grant state 提出合法的 movement intent。

**KV-migration 的实现方式**（compute-aware coordination，被吸收到这里 - 不是特殊情况）：
```
GrantOP emits: [ FENCE_COMPUTE(slot_set),   // quiesce: pause JobIssuer for the slot-set
                 MIGRATE(kv, src, dst),
                 RESUME(slot_set) ]
executor runs them in order
```

需要 Wheel-1 的 observation **和** control surfaces（§1.4）- `FENCE_COMPUTE` 是 executor 对 Wheel 1 强制执行的 control action。KV-awareness 存在于这个 realization 的 action vocabulary 中，**不**存在于 service layer 中。（5b。）

---

## 5. SDK 模型 - 不是第四个轮子

每个轮子暴露自己的 surface；共享的小节只承载 registry plumbing。
```
Job Handling SDK:   REGISTER_SOP
Runtime API helper: tapid/pipeline.cuh builder -> SetProgram payload (runtime data, no registration)
Computation SDK:    REGISTER_WORKER_OP ; worker payload ABI helpers
Coordination SDK:   REGISTER_COORD_TRIGGER ; REGISTER_REQUEST_OP ; REGISTER_GRANT_OP ; REGISTER_COORD_PROTOCOL
Config SDK surface: 编译期 capacity/namespace 常量 (include/config.cuh) — 与 runtime UpdateConfig 区分

Shared registry plumbing (one mechanism):
   hook macros (SOP/WorkerOP/Request/Grant/Trigger) → __device__ fn-ptr symbol + host registrar
   protocol/config metadata (REGISTER_COORD_PROTOCOL, config caps) → descriptor registrar (no fn-ptr)
   host discovery → cudaMemcpyFromSymbol → InitRegistries() device upload (once, pre-launch)
```

没有中心文件列出所有 ops。添加一个 op = 编写一个 `.cu`，面向公开的 `tapid/*.cuh` headers + 一行 `REGISTER_*` + 重新编译；**不编辑任何核心文件**（CI 会拒绝 include core header 的 TU）。重新编译是下限 - `__device__` fn 必须链接进 megakernel；不存在 runtime `.so`。

---

## 6. Realizations - 数据基底上的第一批客户

它们不是轮子 - 而是**跨越**多个轮子、并证明数据基底可用的第一批客户。

- **Channel - device↔device comms。**Producer 填充并翻转 status；consumer 用 CAS claim。Device↔device 使用 **worker-direct-write**（worker 将自己的 output tile 直接写入 peer-mapped DataBlock；SBW 翻转**远端** status word）。这迫使两个核心原语成形：**system-scope completion fence** + **peer address map**。非 P2P 对回退到 host-staged。*使用 Computation + Coordination + Data substrate。*
- **Dispatch / Aggregate / Combine。**MoE 的 routing barrier（top-k 之后才知道目的地）通过预先 claim 的 per-device reception table + worker-direct write 解决，而不是再发起第二个 issue round。JobIssuer stamp `recv_blocks[]`；routing worker 把 row 写到所选 reception block 的 static offset，并设置 byte-per-row 的 `valid` occupancy sidecar；SBW 干净地 publish 用到的 block 为 `B_READY`。**没有 per-token remote atomic** -> 对 skew 稳健。Receiver gather-and-group SOP 消费 `valid`，调用 core `MoveRow`，将数据 regroup 到每个 expert 的统一 `max_batch` slab（把 sparse pack 成 dense - 这是 EPLB 的杠杆）；FFN in-place 运行；Combine 通过 `DestRoute` scatter 结果。Backpressure = reception/slab free-list exhaustion。*使用 Job Handling + Computation + Data substrate。*

---

## 7. Step DAG - 构建/验证顺序

模块图（§1）描述运行时所有权。Step DAG 描述构建顺序。每个 step 最多依赖之前的 steps，并且完成后都可以完整测试。

```
  Step 1  Data substrate (unified DataBlock pool) .......... (foundation)  [v1 GPU-verified; ContribCount ABI pending]
     ▼
  Step 2  Pipeline setup route / program .................. Job Handling   (needs 1)
     ▼
  Step 3  SOP registry ..................................... Job Handling   (needs 1,2)
     ▼
  Step 4  WorkerOP ABI ..................................... Computation    (needs 1,3; ExpertFFN first client)
     ▼
  Step 5  RequestOP + GrantOP .............................. Coordination   (needs 4)
     ▼
  Step 6  SDKs + runtime APIs .............................. all wheels     (needs 1,2,3,4,5)
     ▼
  Step-5 PeerWrite/channel revision ........................ (needs 1,4; +5 for managed transport)
     ▼
  5b MoE dispatch / aggregate / combine realization ........ (needs 1,3,+channel)
```

PeerWrite/channel 依赖细节：**direct-P2P worker-direct-write 只需要 `1,4`**（substrate `PeerWrite` + peer map - 不需要 coordination）。**managed-transport path**（host-staged fallback、host-init P2P、经由 `CoordTransportService` 的 RDMA）额外**需要 `5`**（RequestOP/GrantOP + service）。如果 direct-P2P 先落地，就把 channel 工作相应拆分。

`CoordTransportService` abstraction 随 Step 5 落地（Coordination 拥有它）；第一个 managed-transport realization 随 Step-5 PeerWrite/channel revision 落地。

---

## 8. Non-goals / boundaries（防漂移）

- Pipeline **不是** per-block（它是一个覆盖 SOP entries 的全局程序）。
- Pipeline 的默认形态是**扁平端到端程序**（单个递增 `pc`），**不是**图。图/replay 形态是重复层的 **load-time 压缩**（CUDA-graph 式 instantiate-once/replay），绝不是运行时结构 - 运行时只看到扁平 `pc`（§1.2）。
- SOP **不是** compute execution。
- WorkerOP **不是** issuing policy。
- RequestRecord **不是** batch request（`coord_req_id` ≠ `batch_id`）。
- GrantOP **不**拥有 transport（只提出 `TransportAction`s 或 `DirectWriteIntent`s）。
- CoordTransportService 的范围 = 仅 **managed** transports；direct-access P2P 由 caller inline 调用 substrate `PeerWrite`（data plane 的 `WriteRemote` 由 worker/wrapper 调用；control plane 在验证 `DirectWriteIntent` 后由 Grant daemon 的 `CG_*` 生命周期调用）。
- Per-token `(seq_id,pos)` 作为 `TokenId` sidecar **随行移动**（disaggregation 需要身份在运行下一层 attention 的设备上；§1.1.1）—— 但 daemon 仍不**解释**它（不透明乘客）。
- Daemons **不关心身份**（只处理物理行）。
- Coordination 是**服务级**：**compute-body-agnostic** 但 **resource-type-aware**（expert weights / KV blocks / slots）；EPLB + KV migration 是 realizations，不是例外。
- SDK **不是**第四个 runtime subsystem。
- Step files **不是** architecture modules。
- Model **weights** **不**在角色可翻转的 DataBlock pool 中（而是在 substrate persistent region，§1.1）。
- Expert-location map **不是**无约束的 lock-free read - 读取会针对 W3 migration writes 做**版本检查**（§1.1）。
- `PeerWrite` primitive **不**按 caller 重复实现（只有一个 substrate fn；§1.1，§4）。
- W3 -> W1 coupling **不是**纯只读 - 已预留 **issue-fence control** surface（§1.4）。
- 5a **不**从故障中恢复 - **fail-stop**；HealthMonitor 延后（§1.5）。

---

## 9. 开放设计点

1. 精确的 `RequestRecord` / `GrantRecord` state enum（超出现有 `CR_*` / `CG_*` 的部分）。
2. `TransportAction` descriptor vocabulary（`MIGRATE_EXPERT`, `FENCE_COMPUTE`, `RESUME`, ...）。
3. Coord executor layout：每个 `CoordType` 一个 warp，还是可配置 lanes？（会限制最大并发 coordinations - 只要明确说明就是可接受的。）**Daemon count 已在 Step 5 决定：四个角色**，继承自 phase-2 realization 并改为 registry 驱动 - Trigger daemon 负责 enabled-coordination scan 和 request posting，Request daemon 负责 `CR_*` 生命周期，Provider daemon 负责 peer-request seek + grant posting，Grant daemon 负责 `CG_*` 生命周期。拆分原则是每一侧的 **origination vs tracking**（对称 2×2）：origination 扫描尚未拥有 record 的表（enabled-coordination 表 / peer request lists），tracking 推进已拥有的 record。这样 origination scan 不会 gate 对应的 tracker。仍开放：每个 loop 内的 lanes-per-`CoordType` 并发策略。
4. RequestOP/GrantOP pairing：是否允许单边 registration（ask-only / grant-only roles）？
5. 第一个 `CoordTransportService` realization：串行 host thread 还是 host worker pool。
6. 是否需要 window/round id 来界定 backpressure scope，还是 free-list exhaustion 足够？
   *倾向：free-list 足够；跳过 window id。*
7. `seq_id` 宽度/来源 - client-assigned 64-bit，还是 TAPID 在 ingest 时内部单调分配？
   *倾向：client-assigned；ingest 时提供 monotonic fallback。*
8. Expert-location map 的**版本机制** - epoch counter、seqlock，还是 double-buffer，用于 W3-write / W1-W2-read 的一致性契约（§1.1）。（这是细节；*契约*已定，机制未定。）
9. **Weight region** layout + migration 如何原地重写，还是写入 shadow slot（§1.1）。
10. `PeerWrite` signature + system-scope fence 相对于 remote status flip 的位置（§1.1；在 Step-5 PeerWrite/channel revision 中钉住）。
11. HealthMonitor（5b）：liveness-signal 粒度（per-daemon 还是 per-job）+ timeout policy（§1.5）。

---

## 10. 文档地图

- 本 overview - 模块图 + 扩展契约 + step DAG（三轮模型的事实来源）。
- `DESIGN_step<N>_*.md` - scope、struct/file diffs、contract、test gate、open questions（按 step）。
- `PROGRESS_step<N>_*.md` - task checklist + status（按 step）。
- [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) - MoE compute design；Step 4 的输入。
- [../GOVERNANCE.md](../GOVERNANCE.md) / [../PROGRESS.md](../PROGRESS.md) - phase 级。

> **Per-step 文件部分对齐（更新于 2026-06-29）。**Steps 1–5 已在 substrate、identity（TokenId **travels**）、术语、D1.15 Recombine、WorkerOP 输出所有权、以及 `RequestOP`/`GrantOP` 控制平面拆分上对齐。旧的 channel/dispatch realization 命名被 Step-5 PeerWrite/channel revision 与 5b MoE dispatch/combine realization 文档取代。
