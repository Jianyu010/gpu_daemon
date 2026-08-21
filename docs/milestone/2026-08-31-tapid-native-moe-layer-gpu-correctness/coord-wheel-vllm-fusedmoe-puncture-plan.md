# Coordination Wheel × vLLM FusedMoE Single-Layer EP Puncture Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 8 张 GPU 上用真实 Qwen3.6-35B-A3B 权重、真实 prefill/decode token trace 和 vLLM FusedMoE 数据面，完成单层真实 EP harness，测量 mode-aware coordination wheel 在 30 秒以内短窗口中的净吞吐与尾延迟收益。

**Architecture:** 保留 vLLM 的 Expert Parallel dispatch、FusedMoE、combine 和跨卡通信，只把 TAPID coordination wheel 的高频观测、hotspot 判定、helper/swap 生命周期与 router-map publication 移植成一个 test-only control plane。每卡固定保存完整且全局唯一覆盖的 base experts，额外配置 active swap slots 与 staging slots；GPU persistent observer 每 1 ms 异步发布聚合状态，CPU controller 在不阻塞计算路径的前提下执行 prefill replica split 或 decode owner migration。

**Tech Stack:** Python 3.11、PyTorch distributed、CUDA/C++ extension、vLLM FusedMoE/RoutedExperts、NCCL 或 vLLM 已有 expert-transfer path、Transformers、safetensors、pytest、Nsight Systems。

---

## 0. Milestone 定位与主航道变更

本方案是 2026-08-31 原 “Qwen3.6-Weight TAPID-Native MoE Layer” 里程碑下的**穿刺实验替代路径**，不是 TAPID runtime 的正式 MoE 交付。

变更原因：项目主航道已经转向 **Qwen3.6-27B dense 模型在 vLLM 上的完整推理流程跑通与性能优化**。现阶段继续补齐完整 TAPID-native MoE layer、WorkerOP/SOP、Tensor Core kernel 和全流程集成，会同时消耗主航道所需的 runtime、kernel 与 vLLM 集成人力，也会让 coordination-wheel 的策略价值被尚未优化的 TAPID core 性能掩盖。

因此 8-31 MoE 工作收敛为一个有明确结论边界、可以独立停止的 spike：

- **证明对象：** coordination-wheel policy + 高频异步 telemetry + 动态 expert placement。
- **计算与通信数据面：** vLLM native FusedMoE/EP。
- **不证明：** 完整 TAPID 比 vLLM 快、TAPID WorkerOP/SOP 已满足生产推理、TAPID-native Tensor Core MoE kernel 已完成。
- **与主航道关系：** 复用主航道已经验证的 vLLM 环境和真实模型捕获工具；不得阻塞 Qwen3.6-27B full-loop bring-up 和性能优化。
- **停止规则：** preloaded scheduling 上界不足，或真实 trace 不具备可利用的热点持续性时，及时形成负结论，不继续扩大工程范围。

## 1. 固定实验合同

### 1.1 模型与层

- 模型：`Qwen/Qwen3.6-35B-A3B`。
- Routed experts：256。
- Top-k：8。
- Hidden size：2048。
- Expert intermediate size：512。
- 权重：真实 checkpoint BF16，单个 expert 的 gate/up/down 合计约 6 MiB。
- 范围：只运行一个 sparse MoE FFN layer，不运行 attention、KV cache、LM head 或其他 transformer layer。
- 层选择：先从真实生成 trace 的 warmup 部分计算所有 MoE 层的 imbalance 与 hotspot lifetime；按照预先固定的 score 选择一个层，正式测量窗口不得参与选择。

层选择 score：

```text
layer_score = p95(max_rank_cost / mean_rank_cost)
              * median(hotspot_lifetime_ms)
```

若多个层相同，选择 layer index 最小者。报告必须同时给出全部候选层的 warmup score，避免只展示一个不可复现的“最佳层”。

### 1.2 真实输入与 oracle

Transformers 运行真实 prompt 和真实 generated tokens，并在目标 MoE 层捕获：

- `post_attention_residual`：attention 后、post-attention norm 前的 hidden states；
- `moe_input`：实际传给 sparse MLP/router 的 hidden states；
- `topk_ids` 与 `topk_weights`；
- 原始 microbatch sequence、prefill/decode token 标签和时间顺序；
- 该 MoE layer 的 reference output；
- model revision、tokenizer revision、Transformers/PyTorch/CUDA 版本与 prompt hash。

harness 使用 `moe_input`、`topk_ids` 和 `topk_weights`，不重新运行 attention。`post_attention_residual` 只用于证明输入确实来自真实 attention 路径和定位 hook 边界。

### 1.3 8 卡 expert 布局

默认布局：

```text
per GPU:
  32 fixed base slots
   8 active swap slots
   2 staging slots
```

不变量：

1. base expert `e` 的固定存储卡为 `e // 32`。
2. 256 个 base experts 全局恰好保存一份并完整覆盖。
3. base slot 永不被覆盖或回收，但可以退出 router map。
4. swap slot 保存可参与路由的 replica 或 migrated owner。
5. staging slot 只用于异步传输；copy 完成后通过 slot rotation 直接转为 active slot。
6. 任意 logical expert 在任何 map epoch 中至少存在一个 `ACTIVE` physical slot。

`8 + 2` 只是默认参数；正式报告必须记录实际 slot 数、每卡额外显存和 expert blob 字节数。

### 1.4 四个运行点

| Arm | Observer | Swap memory | Dynamic copy/map | Router 使用 replica | 用途 |
|---|---:|---:|---:|---:|---|
| `native` | 否 | 否 | 否 | 否 | 原生 vLLM EP FusedMoE 基线 |
| `wheel-off` | 是 | 是 | 否 | 否 | 测 observer、map indirection 与预留空间开销 |
| `wheel-preloaded` | 是 | 是 | 否 | 是 | coordination policy 的调度收益上界 |
| `wheel-dynamic` | 是 | 是 | 是 | 是 | 包含真实 copy/publication 的 headline 结果 |

正式三点对比是 `native / wheel-off / wheel-dynamic`；`wheel-preloaded` 只作为诊断 gate，不代替 dynamic 结果。

三组都必须关闭 CUDA Graph 或使用完全相同的 graph policy。不得让 native 使用 graph、dynamic 使用 eager 后直接比较。

### 1.5 测量窗口

- warmup：不进入 headline，负责 kernel warmup、初始 replica 选择和 EWMA 稳定。
- measured window：每次不超过 30 秒，推荐 20 秒。
- 至少 5 次 paired repetition，运行顺序使用固定随机种子交错，而不是先跑完所有 native 再跑 wheel。
- prefill-only 与 decode-only 分开测量；mixed continuous batching 留作非阻塞扩展。

## 2. 运行时结构

```text
real trace microbatch
        │
        ▼
vLLM route/EP dispatch ───────────────► vLLM FusedMoE ──► combine/output
        │                                      ▲
        │ device event ring                    │ active physical slots
        ▼                                      │
persistent observer CTA                        │
  collector warp                               │
  reporter warp ── 1 ms snapshot ──► CPU WheelController
                                      │
                                      ├─ prefill: ADD_REPLICA + SPLIT
                                      └─ decode: MOVE_OWNER + DISABLE_OLD
                                                   │
                                      async copy stream + RCU map publish
```

CPU controller 不参与每个 token 或 microbatch 的 dispatch。计算路径不等待 snapshot、不等待 controller decision，也不做 `torch.distributed.gather`。

## 3. Observer 与 snapshot 合同

每卡启动一个低资源 persistent CTA；一个 warp 消费 router/dispatch 写入的 device event ring，另一个 warp 每 1 ms 把累计状态写入 mapped pinned host ring。

第一版 snapshot ABI：

```cpp
enum class TokenPhase : uint8_t { Prefill = 0, Decode = 1 };

inline constexpr uint32_t kLogicalExperts = 256;
inline constexpr uint32_t kMaxPhysicalSlots = 48;

struct alignas(64) ExpertSnapshot {
  uint64_t sequence;
  uint64_t gpu_clock;
  uint32_t map_epoch;
  uint32_t rank;
  uint32_t physical_slot_count;
  uint32_t prefill_tokens[kLogicalExperts];
  uint32_t decode_tokens[kLogicalExperts];
  uint32_t physical_blocks[kMaxPhysicalSlots];
  uint32_t dropped_events;
};
```

观察值至少区分 logical demand 和 physical served work：

- `prefill_tokens[e]` / `decode_tokens[e]`：logical expert demand；
- `physical_blocks[p]`：physical slot 实际执行的 FusedMoE block 数；
- `dropped_events`：ring overflow，非零时该窗口不能用于 controller 决策或性能结论。

observer 使用一个 CTA 而不是两个 CTA，避免额外永久占用第二个 SM。`wheel-off` 必须保持相同 observer 运行，以隔离观测成本。

## 4. Slot 与 router-map 状态机

存储身份与路由可用性必须分离：

```cpp
enum class RouteState : uint8_t {
  Empty,
  Copying,
  Active,
  Draining,
  StoredDisabled,
};

struct PhysicalSlot {
  int16_t logical_expert;
  int16_t owner_rank;
  uint16_t generation;
  RouteState state;
  bool fixed_base;
};
```

状态转换：

```text
EMPTY -> COPYING -> ACTIVE -> DRAINING -> EMPTY             (swap/staging)
ACTIVE -> DRAINING -> STORED_DISABLED -> ACTIVE             (fixed base)
STORED_DISABLED 保留权重，不允许被覆盖
```

每个 rank 保存 active/inactive 两份 logical-to-physical map。publication 使用 RCU/epoch 语义：

### 添加 replica

1. source 与 destination 在独立 transfer stream 上完成 expert blob 复制。
2. destination 记录 ready CUDA event。
3. event 完成后向各 rank 发布 `ADD_REPLICA(expert, physical_slot, epoch)`。
4. rank 异步更新 inactive map 后切换本地 epoch。
5. 新旧 map 短暂并存是安全的，因为 primary 与新 replica 都有效。

### 迁移唯一 owner

1. 先在 destination staging slot 准备完整权重。
2. 发布新 owner 为 `ACTIVE`。
3. 发布旧 owner 为 `DRAINING`，不再接受新 route。
4. 等所有可能引用旧 epoch 的 kernel event 退休。
5. fixed base 进入 `STORED_DISABLED`；swap slot 进入 `EMPTY`。

禁止在 weight ready 之前发布路由，也禁止在旧 epoch 退休之前覆盖 swap slot。

## 5. Hotspot 判定与执行策略

### 5.1 统一执行成本

raw token count 不直接等于 expert cost。对 mode `m` 使用由真实 FusedMoE microbench 拟合的成本：

```text
C_m(n) = alpha_m * ceil(n / tile_m) + beta_m * I[n > 0]
```

- prefill 中 `alpha_prefill` 主导，代表计算 block 成本；
- decode 中 `beta_decode` 主导，代表激活一个 physical expert 的权重读取与固定 kernel 成本。

对当前 map 计算每卡预计负载：

```text
L[g] = sum(C_mode(tokens[e, g]))
makespan = max(L[g])
```

“hot expert”不是全局 token count 最大者，而是 critical GPU 上对预计 makespan 贡献最大、且候选动作能产生最大正向边际收益的 expert。

### 5.2 稳定性过滤

controller 每 1 ms 更新：

```python
fast = ewma(snapshot, half_life_ms=2)
slow = ewma(snapshot, half_life_ms=16)
```

一个动作只有同时满足以下条件才能执行：

- 连续 3 个有效 snapshot 都预测正收益；
- 预计 makespan 降幅至少 5%；
- `gain_per_ms * expected_remaining_lifetime` 大于 copy、publication 和安全余量；
- expert 与 destination 不处于 `COPYING`/`DRAINING`；
- 同一 expert 不在 8–16 ms cooldown；
- 动作不会破坏每个 logical expert 至少一个 active route 的不变量。

初始阈值是实验参数而不是最终产品常量；报告必须包含参数扫描，至少覆盖 trigger window `{1, 3, 5} ms` 和 improvement threshold `{2%, 5%, 10%}`。

### 5.3 Prefill policy：复制并分流

prefill 执行 `ADD_REPLICA`：

1. 找到当前预计负载最高的 GPU。
2. 枚举该 GPU 上 marginal cost 最大的 active experts。
3. 枚举具有 staging/swap capacity 的目标 GPU。
4. 模拟增加 replica 后的 weighted split。
5. 选择 makespan 降幅最大的 `(expert, destination, split)`。
6. 若满足稳定性与回本条件，执行异步 copy 和 publication。

同构 GPU 的第一版可以用 50/50 split；正式策略使用：

```text
x* = argmin_x max(
       L_primary + C_prefill(x),
       L_helper  + C_prefill(n - x))
     )
```

base expert 保持 active，helper 承担部分后续 microbatch 流量。全局 FLOPs 不变，目标是降低 critical-rank FLOPs 与 MoE makespan。

### 5.4 Decode policy：迁移唯一 owner

decode 默认每个 logical expert 只有一个 routable owner。执行 `MOVE_OWNER`：

1. 找到预计负载最高的 GPU。
2. 枚举其 active experts，计算移除该 expert 后的负载下降。
3. 枚举最冷且有 staging capacity 的 destination。
4. 模拟 owner 迁移后的全局 makespan。
5. 选择收益最大的迁移，copy ready 后启用新 owner并 drain 旧 owner。

结果是热门 owners 被分散，冷门 experts 在较少的非关键 GPU 上共同承担权重访问。fixed base 仍保留权重，但可以成为 `STORED_DISABLED`。

decode 不将“永不复制”写死。如果测得：

```text
C_decode(n) > 2 * C_decode(n / 2) + transfer_and_replica_penalty
```

则允许极端热点临时使用第二个 active replica；这必须作为单独计数的 exception action 出现在报告中。

### 5.5 Prefill/decode 转换

进入 decode 时优先复用已经存在的 prefill replicas：

- 理想位置上的 replica 直接成为唯一 owner；
- 其他 replica 进入 `STORED_DISABLED` 或 `DRAINING`；
- 只有 staging slot 不足时才回收物理空间。

阶段切换尽量只改变 map，避免无必要的重复权重复制。

## 6. 正确性与公平性

### 6.1 数值正确性

- native、wheel-off、wheel-preloaded、wheel-dynamic 使用同一 trace、同一权重和同一 top-k。
- 每次复制后校验 source/destination expert blob 的 hash 或抽样 checksum。
- 每个 arm 的输出与 Transformers reference 比较：shape、finite、max absolute error、relative RMS、cosine similarity。
- dynamic map 切换前后必须保持 logical expert output 等价；任何 token 丢失、重复或错误 physical expert 都使该次运行无效。

### 6.2 性能公平性

- native 与 patched arms 使用同一个 vLLM commit、相同 dtype、EP backend、kernel config 和 eager/graph policy。
- `wheel-off` 预留与 wheel-on 相同的 swap/staging 显存并开启 observer，但不允许 router 使用 replica。
- dynamic arm 的 copy、controller 和 publication 全部包含在 measured wall-clock 中；允许自然 overlap，但不得从计时中删除。
- 初始 replica 只能根据 warmup 决定；warmup 与 measured trace 必须物理分段并记录 hash。
- 不与 vLLM async EPLB 比较；本 milestone 只回答 30 秒以内 coordination on/off 与 native 的差异。

## 7. Metrics 与结论格式

Headline：

- MoE layer tokens/s；
- microbatch latency p50/p95/p99；
- `wheel-dynamic / wheel-off` throughput speedup；
- `native / wheel-off` instrumentation overhead；
- prefill 与 decode 分开报告。

机制指标：

- max-rank/mean-rank predicted cost；
- physical FusedMoE blocks per rank；
- hotspot lifetime；
- detection latency；
- expert copy latency；
- copy-ready 到 first-token-served latency；
- successful、aborted、expired 和 exception replica actions；
- helper utilization 与无效复制率；
- observer CTA 占用、ring overflow 和 CPU controller utilization；
- transfer 与 compute overlap ratio。

结果表固定为：

| Phase | Arm | tokens/s | p50 ms | p95 ms | p99 ms | max/mean load | observer overhead | copies | invalid actions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|

允许的结论措辞：

> 在真实 Qwen MoE 权重、真实生成 trace 和 vLLM FusedMoE/EP 数据面上，mode-aware coordination-wheel policy 在指定 8-GPU 拓扑与短窗口内产生了 X% 的净收益/未产生净收益。

禁止的结论措辞：

> TAPID as a whole 比 vLLM 快 X%。

后者必须等待 TAPID core、Tensor Core WorkerOP 和完整推理后端达到可比状态。

## 8. Stage gates 与终止条件

| Gate | 通过条件 | 未通过处理 |
|---|---|---|
| G0 trace | 真实 prefill/decode trace 可重放，oracle 对齐 | 修复 hook/schema，不进入 8 卡 |
| G1 native EP | 单层 8 卡输出正确，5 次运行稳定 | 不实现 wheel |
| G2 preloaded upper bound | 至少一个真实 workload 的预计/实测收益 ≥5% | 形成负结论，停止 dynamic CUDA 工作 |
| G3 wheel-off overhead | 相对 native 吞吐损失 ≤2% | 优化 observer/report path 后重测一次 |
| G4 dynamic correctness | 100% map transition 无错误、无 overflow | 禁止发布性能结论 |
| G5 dynamic value | dynamic 的净收益为正且重复结果置信区间不跨 0 | 记录 copy/publication 为瓶颈，不包装成正结果 |

若真实 trace 的 hotspot median lifetime 小于 `sample + decision + copy + publish`，应报告“该 workload 不具备 coordination 可利用的时间局部性”，不人工修改 expert IDs 制造热点。

## 9. 文件结构

所有 spike 代码保持 test-only，不进入 TAPID core：

```text
tests/tools/qwen36_moe_coord_wheel/
  README.md                         # 环境、命令、claim boundary
  requirements.txt                 # pinned Python dependencies
  trace_schema.py                   # trace manifest/dataclasses/validation
  capture_trace.py                  # Transformers real-token capture
  select_layer.py                   # warmup-only layer score
  cost_model.py                     # prefill/decode kernel cost calibration
  placement.py                      # constrained placement simulator
  controller.py                     # EWMA、candidate scoring、action lifecycle
  run_ep_harness.py                 # torchrun entry and four arms
  report.py                         # paired statistics and final tables
  cuda/
    observer_bindings.cpp           # PyTorch extension ABI
    observer_kernel.cu              # persistent CTA and snapshot ring
    observer_state.cuh              # shared structs/state enums
  vllm_patch/
    0001-wheel-route-state.patch     # storage map、route state、double map
    0002-wheel-observer-hook.patch   # router event publication
    0003-wheel-async-transfer.patch  # staging、events、RCU retirement
  tests/
    test_trace_schema.py
    test_cost_model.py
    test_placement.py
    test_controller.py
    test_report.py
```

生成 trace 和 benchmark 结果写入 ignored 路径：

```text
golden/real/qwen36-moe-wheel/
  capture/
  calibration/
  runs/
  report/
```

## 10. 实施任务

### Task 1: 固定环境、版本与实验 manifest

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/README.md`
- Create: `tests/tools/qwen36_moe_coord_wheel/requirements.txt`
- Create: `tests/tools/qwen36_moe_coord_wheel/trace_schema.py`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_trace_schema.py`

- [ ] **Step 1: 写 manifest round-trip 与 fail-closed 测试**

测试固定要求：model revision、vLLM commit、layer index、phase、trace hash、GPU topology、dtype、slot count 缺一项即拒绝加载。

- [ ] **Step 2: 运行测试并确认因 schema 尚不存在而失败**

Run:

```bash
pytest -q tests/tools/qwen36_moe_coord_wheel/tests/test_trace_schema.py
```

Expected: import or validation failure.

- [ ] **Step 3: 实现最小 schema**

核心接口必须固定为：

```python
@dataclass(frozen=True)
class TraceManifest:
    model_id: str
    model_revision: str
    vllm_commit: str
    layer_idx: int
    phase: Literal["prefill", "decode"]
    dtype: Literal["bfloat16"]
    hidden_size: int
    num_experts: int
    top_k: int
    trace_sha256: str
    topology: dict[str, object]

def load_manifest(path: Path) -> TraceManifest: ...
def verify_trace(manifest: TraceManifest, tensor_path: Path) -> None: ...
```

- [ ] **Step 4: 运行测试并确认通过**

Run: `pytest -q tests/tools/qwen36_moe_coord_wheel/tests/test_trace_schema.py`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "test: scaffold qwen36 moe wheel experiment"
```

### Task 2: 捕获真实 prefill/decode trace 并选择目标层

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/capture_trace.py`
- Create: `tests/tools/qwen36_moe_coord_wheel/select_layer.py`
- Modify: `tests/tools/qwen36_moe_coord_wheel/README.md`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_trace_schema.py`

- [ ] **Step 1: 增加 fake-module hook 测试**

测试必须证明一个 microbatch 同时保存 post-attention residual、MoE input、top-k、phase、sequence 与 oracle output，且 prefill/decode 不混写。

- [ ] **Step 2: 运行测试并确认 capture API 尚未实现**

Run: `pytest -q tests/tools/qwen36_moe_coord_wheel/tests/test_trace_schema.py -k capture`

Expected: FAIL.

- [ ] **Step 3: 实现捕获 CLI**

CLI 合同：

```bash
python tests/tools/qwen36_moe_coord_wheel/capture_trace.py \
  --model Qwen/Qwen3.6-35B-A3B \
  --prompts tests/tools/qwen36_real_weights/prompts.json \
  --max-new-tokens 128 \
  --output golden/real/qwen36-moe-wheel/capture
```

捕获所有 MoE 层的 route histogram，但只为最终选择的层保存完整 hidden states 和 oracle output；若完整 tensor 必须二次运行，第二次运行需验证 prompt、seed 和 generated token ids 完全一致。

- [ ] **Step 4: 实现 warmup-only layer selector**

接口：

```python
def score_layer(rank_costs: np.ndarray, hotspot_lifetimes_ms: np.ndarray) -> float:
    return float(np.percentile(rank_costs.max(1) / rank_costs.mean(1), 95)
                 * np.median(hotspot_lifetimes_ms))
```

- [ ] **Step 5: 运行 CPU 测试**

Run: `pytest -q tests/tools/qwen36_moe_coord_wheel/tests/test_trace_schema.py`

Expected: PASS.

- [ ] **Step 6: 在 GPU 节点捕获并记录 immutable revision**

Expected artifacts: prefill/decode manifests、token tensors、route tensors、oracle tensors、layer score table。

- [ ] **Step 7: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "feat: capture real qwen36 moe traces"
```

### Task 3: 拟合 prefill/decode cost model

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/cost_model.py`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_cost_model.py`

- [ ] **Step 1: 写拟合与单调性测试**

测试数据必须覆盖 decode 的固定激活成本和 prefill 的 block scaling，并拒绝负系数与非单调预测。

- [ ] **Step 2: 运行失败测试**

Run: `pytest -q tests/tools/qwen36_moe_coord_wheel/tests/test_cost_model.py`

Expected: FAIL because `ModeCostModel` is absent.

- [ ] **Step 3: 实现固定接口**

```python
@dataclass(frozen=True)
class ModeCostModel:
    alpha_us: float
    beta_us: float
    tile_m: int

    def predict_us(self, tokens: int) -> float:
        if tokens == 0:
            return 0.0
        return self.alpha_us * math.ceil(tokens / self.tile_m) + self.beta_us
```

- [ ] **Step 4: 增加真实 FusedMoE calibration CLI**

测量 `M={0,1,2,4,8,16,32,64,128,256,512,1024}`，分别保存 prefill/decode kernel config、原始 CUDA event samples 和拟合残差。

- [ ] **Step 5: 运行测试与一次 GPU calibration**

Expected: CPU tests PASS；calibration manifest 无缺失点，拟合预测单调。

- [ ] **Step 6: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel/cost_model.py \
        tests/tools/qwen36_moe_coord_wheel/tests/test_cost_model.py
git commit -m "feat: calibrate qwen36 fused moe cost model"
```

### Task 4: 实现受约束 placement 与 hotspot candidate evaluator

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/placement.py`
- Create: `tests/tools/qwen36_moe_coord_wheel/controller.py`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_placement.py`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_controller.py`

- [ ] **Step 1: 写 placement invariants 测试**

测试必须覆盖：256 base 唯一覆盖、fixed slot 不覆盖、prefill add-replica、decode move-owner、disabled base、无 slot 时拒绝动作、任意 epoch 至少一个 active route。

- [ ] **Step 2: 写策略测试**

构造两个热点专家位于同一 base GPU 的 decode case，期望 controller 将其中一个 owner 移到冷卡并 disable 原 physical route；构造 prefill case，期望保留 primary 并增加 helper split。

- [ ] **Step 3: 运行测试并确认失败**

Run:

```bash
pytest -q \
  tests/tools/qwen36_moe_coord_wheel/tests/test_placement.py \
  tests/tools/qwen36_moe_coord_wheel/tests/test_controller.py
```

Expected: FAIL.

- [ ] **Step 4: 实现 placement 数据结构**

```python
class RouteState(Enum):
    EMPTY = auto()
    COPYING = auto()
    ACTIVE = auto()
    DRAINING = auto()
    STORED_DISABLED = auto()

@dataclass
class Action:
    kind: Literal["add_replica", "move_owner", "remove_replica"]
    expert: int
    source_rank: int
    destination_rank: int
    source_slot: int
    destination_slot: int
    predicted_gain_us: float
    map_epoch: int
```

- [ ] **Step 5: 实现 fast/slow EWMA、candidate simulation、payback 与 cooldown**

controller 必须返回 `None` 而不是执行低于阈值的动作，并为每个拒绝原因计数。

- [ ] **Step 6: 运行测试并确认通过**

Expected: all placement/controller tests PASS.

- [ ] **Step 7: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel/placement.py \
        tests/tools/qwen36_moe_coord_wheel/controller.py \
        tests/tools/qwen36_moe_coord_wheel/tests
git commit -m "feat: add mode-aware wheel placement policy"
```

### Task 5: 跑通无 wheel 的单层真实 8-GPU EP harness

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/run_ep_harness.py`
- Create: `tests/tools/qwen36_moe_coord_wheel/vllm_patch/0001-wheel-route-state.patch`
- Modify: `tests/tools/qwen36_moe_coord_wheel/README.md`

- [ ] **Step 1: 增加 single-rank synthetic smoke mode**

`--smoke` 使用 4 experts/top-2 的小 tensor，验证 load、route、FusedMoE 与 combine 边界，不下载 checkpoint。

- [ ] **Step 2: 跑 smoke 并修复 harness 初始化问题**

Run:

```bash
python tests/tools/qwen36_moe_coord_wheel/run_ep_harness.py --smoke --arm native
```

Expected: output matches PyTorch reference.

- [ ] **Step 3: 增加 8-rank native CLI**

```bash
torchrun --standalone --nproc-per-node=8 \
  tests/tools/qwen36_moe_coord_wheel/run_ep_harness.py \
  --arm native \
  --trace golden/real/qwen36-moe-wheel/capture/selected-layer \
  --duration-s 20 \
  --output golden/real/qwen36-moe-wheel/runs/native-001
```

- [ ] **Step 4: 只实现 route-state patch 的 storage/routing 分离**

patch target：

- `vllm/model_executor/layers/fused_moe/router/base_router.py`
- `vllm/distributed/eplb/eplb_state.py`

固定 base physical slot 即使不在 logical routing list 中也不能被标记为空或覆盖。

- [ ] **Step 5: 验证 8 卡 native 输出**

Expected: 所有 rank 完成；输出与 capture oracle 在约定 BF16 tolerance 内；5 次重复无 hang、无 token count mismatch。

- [ ] **Step 6: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "feat: add real single-layer vllm ep harness"
```

### Task 6: 实现 persistent observer 与 wheel-off

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/cuda/observer_state.cuh`
- Create: `tests/tools/qwen36_moe_coord_wheel/cuda/observer_bindings.cpp`
- Create: `tests/tools/qwen36_moe_coord_wheel/cuda/observer_kernel.cu`
- Create: `tests/tools/qwen36_moe_coord_wheel/vllm_patch/0002-wheel-observer-hook.patch`
- Modify: `tests/tools/qwen36_moe_coord_wheel/run_ep_harness.py`

- [ ] **Step 1: 写 CPU ABI/static assertions 和 synthetic ring test**

验证 snapshot alignment、sequence publication、wrap-around、prefill/decode counters 与 overflow fail-closed。

- [ ] **Step 2: 实现一个 CTA/两个 warp 的 observer**

collector 消费 device event ring；reporter 每 1 ms 使用 system-scope fence 发布 snapshot sequence。kernel 必须支持 stop flag，使 harness 能无泄漏退出。

- [ ] **Step 3: patch router/dispatch publication hook**

hook 只写固定大小 event descriptor，不启动新 histogram kernel；event 必须带 phase、logical ids/counts、physical block counts 和 map epoch。

- [ ] **Step 4: 实现 wheel-off arm**

wheel-off 创建 base/swap/staging layout、启动 observer 和 CPU snapshot reader，但 controller 永远返回 no-op。

- [ ] **Step 5: 验证 overhead gate**

运行 native 与 wheel-off paired 5 次。Expected: correctness 相同、无 overflow、throughput loss ≤2%；否则只优化 observer 一轮再决定是否停止。

- [ ] **Step 6: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "feat: publish asynchronous moe load snapshots"
```

### Task 7: 实现 staging、异步 transfer 与 RCU map publication

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/vllm_patch/0003-wheel-async-transfer.patch`
- Modify: `tests/tools/qwen36_moe_coord_wheel/run_ep_harness.py`
- Modify: `tests/tools/qwen36_moe_coord_wheel/controller.py`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_controller.py`

- [ ] **Step 1: 写 action lifecycle 测试**

覆盖 copy ready 前不可 route、ADD 可混合 epoch、REMOVE 必须等待 drain、generation 防 ABA、失败 copy 回滚为 EMPTY。

- [ ] **Step 2: 实现独立 transfer stream 与 ready event**

优先复用 pinned vLLM commit 中已有的 expert relocation primitive；若其要求全局 collective，则改用 source/destination rank point-to-point command，不允许 compute stream 等待 unrelated ranks。

- [ ] **Step 3: 实现 slot rotation**

staging slot 在 ready 后直接变 active；旧 active slot drain 完成后变成下一 staging slot，不执行 temp-to-final 二次复制。

- [ ] **Step 4: 实现双 map 与 epoch retirement**

ADD 允许 rank 异步采用；REMOVE 记录每个 rank 的 last-seen epoch 和 CUDA completion event，全部退休后才复用 physical slot。

- [ ] **Step 5: 注入故障验证**

人为延迟一个 destination copy、丢弃一次 publication、触发 ring wrap，确认不会出现错误 expert 输出或提前覆盖。

- [ ] **Step 6: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "feat: add asynchronous expert slot rotation"
```

### Task 8: 接入 prefill/decode controller 和 preloaded/dynamic arms

**Files:**
- Modify: `tests/tools/qwen36_moe_coord_wheel/controller.py`
- Modify: `tests/tools/qwen36_moe_coord_wheel/run_ep_harness.py`
- Modify: `tests/tools/qwen36_moe_coord_wheel/README.md`
- Test: `tests/tools/qwen36_moe_coord_wheel/tests/test_controller.py`

- [ ] **Step 1: 接入真实 calibration cost model**

runner 必须拒绝缺失 calibration manifest 的 wheel-on 运行，不允许静默使用 token count 作为成本。

- [ ] **Step 2: 实现 preloaded arm**

根据 warmup 生成 placement，测量窗口前完成复制；测量期间只允许 map split/owner selection，不允许新 copy。

- [ ] **Step 3: 运行 G2 上界 gate**

prefill 和 decode 分开测。若所有真实 workload 都低于 5% 上界，停止 Task 8 后续 dynamic 性能工作并形成负报告。

- [ ] **Step 4: 实现 dynamic arm**

controller 每 1 ms 处理最新完整 snapshot，执行最多一个 in-flight action per destination；所有决策写 append-only action log。

- [ ] **Step 5: 验证 prefill 与 decode 动作类型**

Expected: prefill 主要产生 ADD_REPLICA；decode 主要产生 MOVE_OWNER，exception replica 单独计数；任何 base overwrite 立即失败。

- [ ] **Step 6: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "feat: enable mode-aware dynamic moe coordination"
```

### Task 9: 自动化 paired benchmark 与结果报告

**Files:**
- Create: `tests/tools/qwen36_moe_coord_wheel/report.py`
- Create: `tests/tools/qwen36_moe_coord_wheel/tests/test_report.py`
- Modify: `tests/tools/qwen36_moe_coord_wheel/README.md`

- [ ] **Step 1: 写 paired statistics 测试**

验证固定随机运行顺序、warmup 排除、p50/p95/p99、bootstrap confidence interval、invalid-run 排除规则和负收益呈现。

- [ ] **Step 2: 实现 run matrix**

```text
phase={prefill,decode}
arm={native,wheel-off,wheel-preloaded,wheel-dynamic}
repeat=5
duration=20s
```

- [ ] **Step 3: 实现 provenance-complete report**

JSON 保存原始 samples、snapshots 和 actions；Markdown 保存固定 headline 表、机制指标、stage gates 和 claim boundary。

- [ ] **Step 4: 运行 CPU tests**

Run:

```bash
pytest -q tests/tools/qwen36_moe_coord_wheel/tests
```

Expected: PASS.

- [ ] **Step 5: 运行正式 8 卡矩阵与一次 Nsight Systems profile**

Nsight 只 profile 每个 arm 的一个短样本，确认 observer、copy stream、FusedMoE 与通信 overlap；profile 开销数据不进入 headline。

- [ ] **Step 6: Commit**

```bash
git add tests/tools/qwen36_moe_coord_wheel
git commit -m "bench: report qwen36 moe wheel puncture results"
```

### Task 10: 回填 8-31 milestone 结论

**Files:**
- Modify: `docs/milestone/2026-08-31-tapid-native-moe-layer-gpu-correctness/README.md`
- Create: `docs/milestone/2026-08-31-tapid-native-moe-layer-gpu-correctness/coord-wheel-vllm-fusedmoe-results.md`

- [ ] **Step 1: 填写结果而不是复制计划**

results 文档必须包含：环境/commit/model revision、trace、四 arms、prefill/decode、stage gates、负结果、Nsight 解释和未完成项。

- [ ] **Step 2: 明确 milestone 状态**

只允许以下三种状态：

```text
SPIKE-POSITIVE       策略有净收益，进入 TAPID 工程化 backlog
SPIKE-NEGATIVE       真实 workload 无净收益或无可利用局部性
SPIKE-INCONCLUSIVE   correctness/infra 未满足，禁止性能结论
```

- [ ] **Step 3: 最终复现检查**

从 clean repository checkout 按 README 执行 manifest validation、CPU tests 和 report regeneration；GPU trace 可以复用，但必须通过 hash/provenance 检查。

- [ ] **Step 4: Commit**

```bash
git add docs/milestone/2026-08-31-tapid-native-moe-layer-gpu-correctness \
        tests/tools/qwen36_moe_coord_wheel
git commit -m "docs: close 8-31 moe coordination spike"
```

## 11. 非目标

- 不完成完整 TAPID-native MoE layer。
- 不优化当前 TAPID ExpertFFN/WorkerOP 到 vLLM FusedMoE 性能水平。
- 不把 coordination wheel 直接集成进生产 vLLM serving engine。
- 不运行全模型或 attention；attention 只在离线 trace capture 时运行。
- 不与 vLLM async EPLB 对比。
- 不用 synthetic expert ids 替代真实 router trace。
- 不以 preloaded upper bound 冒充 dynamic copy 的实际收益。
- 不把单层结果外推为完整 serving tokens/s。

## 12. 完成定义

本穿刺实验在以下条件全部满足时完成：

1. 真实 Qwen3.6-35B-A3B prefill/decode trace 和单层 oracle 可复现。
2. 8 卡 native EP harness 正确运行。
3. base expert 全局唯一覆盖，swap/staging 生命周期无错误。
4. wheel-off 量化 observer/map 开销。
5. preloaded 与 dynamic arms 均有明确结果或按 gate 正式停止。
6. prefill 使用 replica split，decode 使用 owner migration/disabled route，策略行为与日志一致。
7. 报告诚实区分 coordination policy 证据、vLLM 数据面和未完成的 TAPID 工程化工作。
8. 方案没有反向阻塞 Qwen3.6-27B vLLM full-loop 主航道。
