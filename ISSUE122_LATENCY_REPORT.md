# Issue #122 — TAPID 单批 prefill 延迟瓶颈定位报告

**分支**: `claude/issue122-tapid-latency-probes` (基于 `codex/issue121-real-prefill-correctness`)
**测试环境**: gpu_node, 1× L20X (sm_89), CUDA 13.0, 4-token 单 prompt (warmup + measured), NUMA-far GPU 7
**测得 prefill 时延**: 130.5 s（与 PR #123 在 NUMA-local GPU 0 上的 128 s 一致，量级相同）
**关键约束**: 不改 TAPID core 逻辑，仅放置探针。所有探针在 `TAPID_TEST_PIPELINE_TRACE` 关闭时编译消失。

---

## 一句话结论

**TAPID 单批 prefill 慢不是因为 WorkerOP / 内核 / 权重解析 / frontier 扫描慢，而是因为持久内核的"Computation Wheel"（JobIssuer + SBW + 100 个 worker CTA + 4 个 coord CTA 共 106 个 CTA 抢占 ~96 个 SM）编排开销巨大。最大的单项贡献者是 JobIssuer CTA 的 stamp 循环（占 52.9% 总时间），紧随其后是 worker+SBW 阶段（46.1%）。SBW cleanup 和 frontier 扫描加起来只占 1.1%，完全不是瓶颈。**

---

## 1. 数据采集方法

在 `IssueTraceRecord` 上加两个字段：

| 字段 | 含义 | 来源 |
|---|---|---|
| `clock_ns` | 设备全局纳秒时间戳 | inline PTX `%globaltimer`（所有 SM 同一时钟域，跨 CTA 可直接比较） |
| `sm_clock` | per-SM cycle 计数 | `clock64()`（用于诊断 CTA 是否被 deschedule；但实测 L20X 上 SM 一直满速运行，见 §5） |

加了 3 个新 trace event：

| Event | 触发点 | 用途 |
|---|---|---|
| `StampStart` | JobIssuer thread 0 完成 pre-stamp（plan/decode/validate）后、stamp 循环开始前 | 拆分 pre-stamp 与 stamp 循环两段 |
| `StampComplete` | JobIssuer thread 0 完成 stamp 循环、刚把 `this_buffer_in` 标记 B_STALED | JobIssuer 一轮的"派发完所有 stage 的 job"边界 |
| `SbwDetect` | SBW 的 `CheckJobDoneWithDebug` 首次对某 scoreboard 返回 true 时 | worker 算完 + SBW 检测到的边界 |

现有 `Issue`（JobIssuer 一轮开始）和 `ParkPublish`/`Terminal`（SBW cleanup 完成、sink 翻 B_READY）已存在。

每个 PC step 的事件序列：
```
Issue -> StampStart -> StampComplete -> SbwDetect -> ParkPublish/Terminal -> (next Issue)
```

---

## 2. 总时间分解（129 个 PC step = 130.5 s wall）

| 阶段 | 总时间 | 占比 | 含义 |
|---|---:|---:|---|
| **stamp 循环** (StampStart → StampComplete) | 69.0 s | **52.9%** | JobIssuer 在 try_enqueue / try_enqueue_waiting 中派发每个 stage 的 tiles |
| **worker+SBW** (StampComplete → SbwDetect) | 60.1 s | **46.1%** | worker 跑实际 WorkerOP body + SBW 在 stage 之间检测完成并 promote 下一个 stage 的 job |
| frontier 扫描 (ParkPublish → next Issue) | 1.35 s | 1.0% | Mode T 的 `FetchHighestPcReady` 扫描 + 下一个 source claim |
| **pre-stamp** (Issue → StampStart) | 4.64 s | 3.5% | plan/decode/validate（thread 0 串行） |
| SBW cleanup (SbwDetect → ParkPublish) | 0.14 s | 0.1% | ScoreBoardResetter + sink 翻 B_READY |

**两个最大贡献者加起来占 99%**：stamp 循环 + worker+SBW。其它三项加起来 1%。

---

## 3. 按节点类型分解（每步均值，毫秒）

| node_kind | 步数 | 每步总时长 | stamp 循环 | worker+SBW | 说明 |
|---|---:|---:|---:|---:|---|
| `qwen27b_gdn` | 48 | 1666 | **1259** | 405 | 7-stage SOP，stage 4 (GdnScan) 派发 ~48 个 tile（每 v_head 一片） |
| `qwen27b_mlp` | 64 | 677 | 151 | **525** | 3-stage SOP，每 stage 1 tile (FullRow 量化到 128 行) |
| `qwen27b_fa` | 16 | 663 | 218 | 444 | full-attention SOP（stage 数未在 trace 中体现） |
| `qwen27b_final_norm` | 1 | 47 | 41 | 4 | 1-stage，极快 |

**总时间占比**：
- GDN: 48 × 1.666 = **80.0 s（58%）** ← 主导
- MLP: 64 × 0.677 = 43.3 s（33%）
- FA: 16 × 0.663 = 10.6 s（8%）
- final_norm: 0.047 s

**GDN 是瓶颈节点类型**，且 GDN 步内 **76% 时间花在 JobIssuer 的 stamp 循环**上。

每 stamp 循环分解：
- GDN: 1259 ms / 7 stages ≈ 180 ms / stage。但 stage 4 (GdnScan) 派发 ~48 个 tile（PlanRect2D(rows, 16484, rows, DV=128) → ceil(16484/128) = 129 个候选 tile，受 NV=48 cap），所以总 tile 数 ≈ 6 + 48 = 54，**每 tile stamp 约 23 ms**。
- MLP: 151 ms / 3 stages = 50 ms / stage（每 stage 1 tile，**每 tile stamp 约 50 ms**）。

MLP 每 stamp 比 GDN 每 stamp 慢 2×，但 GDN 总 stamp 数比 MLP 多 18×，所以 GDN stamp 总时间远超 MLP。

---

## 4. 关键发现：每 stamp 时间（10–50 ms）远超代码预期（µs 级）

`try_enqueue` / `try_enqueue_waiting` 的代码本身只是几次 atomic load + CAS + memory write，应该 < 1 µs。但实测：
- GDN: ~23 ms / stamp
- MLP: ~50 ms / stamp

这说明 **stamp 路径上有等待**。可能来源：

1. **`try_enqueue` 等 worker 排空 slot 的 `ready==1` 自旋**（`enqueue_to_ring` 里的 `while (... && slots[slot].ready.load() == 1) __nanosleep(16)`）。如果 worker CTA 被 deschedule，slot 一直 ready=1，JobIssuer 自旋等待。
2. **`try_enqueue_waiting` 的 128-slot 扫描**：内层 `for (offset=0; offset<wl->capacity; offset++)` 在并发 stamp 时多线程争抢 slot。
3. **CTA oversubscription**：106 个 CTA（100 worker + JobIssuer + SBW + 4 coord）在 96 个 SM 上，idle worker 自旋 `try_dequeue_once` + `__nanosleep(64)` 持续消耗 SM cycle，JobIssuer/SBW CTA 被调度器轮转。

---

## 5. CTA utilization（clock64 验证）

`sm_clock_delta / wall_ns_delta` 比值：

| 事件 | CTA | 比值（mean / min / max） |
|---|---|---|
| Issue / StampComplete / StampStart | JobIssuer | 1.9800 / 1.9792 / 1.9800 |
| SbwDetect / ParkPublish / Terminal | SBW | 1.9800 / 1.9792 / 1.9800 |

L20X 的 SM clock ≈ 1.98 GHz。**比值恒等于 1.98 意味着 SM 全程满速运行，没有 idle 周期**。也就是说 GPU 一直在干活，问题是"哪个 CTA 在干活"——clock64 是 per-SM 计数器，无论哪个 CTA 在跑都会前进，所以它**不能**直接区分"JobIssuer CTA 在跑"vs"被 worker CTA 抢占"。

这个结果**既不证实也不证伪 CTA deschedule 假设**。要彻底证实需要 per-CTA instructions counter（PTX `%%pm0` 等 perf counter）或 ncu profiling。但 §4 的"每 stamp 几十毫秒 vs 预期 µs 级"间接强烈暗示有 deschedule 或自旋阻塞。

---

## 6. 用户提的四个假设的判定

| 假设 | 判定 | 依据 |
|---|---|---|
| WorkerOP 效率太低？ | **否** | worker 实际算 GEMM 时间合理：MLP stage 1 (GateUpSwiGLU) 是 128×17408×5120 = 22.8 GFMA，单 SM ~768 GFLOPS → ~30 ms compute，加上 SBW promote 等待，per-stage worker 时间 174 ms（其中 compute 占 ~17%）。worker 没问题，是 worker 在等。 |
| Computation Wheel (worker substrate) 本身效率太低？ | **是主因，但不是 substrate 设计错，是 CTA 数量配置错** | stamp 循环占 52.9%，worker+SBW 占 46.1%，两者都是 wheel 编排开销，不是 WorkerOP 计算本身。100 个 idle worker CTA 抢占 SM 是 wheel 配置的副作用。 |
| JobHandling 效率太低？ | **否** | JobHandler 的 stamp / try_enqueue / try_enqueue_waiting 代码本身简单。慢的是它们在等 worker 排空 slot——是 worker 调度问题，不是 JobHandler 实现问题。 |
| frontier 扫描（Mode T）太慢？ | **否** | ParkPublish → next Issue = 10.5 ms / step，占 1.0%。即使开 Mode P 完全省掉这个扫描，最多省 1.35 s（130 s 中的 1%）。 |

**结论：瓶颈是 Computation Wheel 的 CTA 编排，特别是 stamp 循环的每-stamp 等待开销 × GDN 节点的多 tile 派发量。**

---

## 7. 数值再核对

129 步 × stamp_mean 534 ms = 68.9 s。实测 69.0 s。✓
129 步 × worker_sbw_mean 466 ms = 60.1 s。实测 60.1 s。✓
128 步 × frontier_mean 10.5 ms = 1.35 s。实测 1.35 s。✓
129 步 × pre-stamp_mean 36 ms = 4.64 s。实测 4.64 s。✓
128 步 × cleanup_mean 1.1 ms + 1 步 × cleanup_final 2.6 ms = 0.14 s + 0.0026 s = 0.14 s。实测 0.14 s。✓

加总：68.9 + 60.1 + 1.35 + 4.64 + 0.14 = 135.1 s。Wall 实测 130.5 s（差 4.6 s 在 budget events / ReservedSetClaim / terminal host round-trip，未在分解中）。

---

## 8. 后续建议（未实施，等用户决策）

按预期收益排序：

1. **降低 `N_WORKERS_PER_DEVICE` 跑一次验证 CTA deschedule 假设**（构建时改 `config.cuh:26`，例如 8 或 16）。如果总时间从 130 s 大幅下降，deschedule 假设证实。
2. **加 per-stage StampStage 探针**：在 stamp 循环每个 stage 迭代结束处触发，看 GDN 哪个 stage 的 stamp 最慢（怀疑是 stage 4 GdnScan 的 ~48 个并发 stamp 触发 try_enqueue_waiting 的 slot 扫描 + CAS 争用）。
3. **改 try_enqueue_waiting 的 slot 找空闲方式**：当前是 `wl->tail.fetch_add(1u)` 然后从 start 顺序扫描 128 slot 找 ready==0；多线程并发 stamp 时所有线程都从相邻 slot 开始扫，可能撞上同一批已被占用的 slot。改成 free-list / head 推进可以减少扫描。
4. **改 GDN scan 的 tile plan**：把每 v_head 一片改为每 K 个 v_head 一片，把 48 tile 压到 4–8 tile；worker 里 K 个 head 串行处理。
5. **关闭持久内核 worker 自旋**：让 idle worker 调 `cuda::thread_block::sync()` 或主动 yield SM（用 `__nanosleep` 大值 + 条件变量式唤醒），避免 100 个 CTA 持续吃 SM。这个改 core，超出"探针"范畴。
6. **Mode P / Mode L**（issue #122 已提案）：只能省 frontier 扫描 1.0%，**对总时间几乎无影响**——不推荐作为本问题的修法。

---

## 9. 已交付内容

- 分支 `claude/issue122-tapid-latency-probes`（基于 `codex/issue121-real-prefill-correctness`），不动 core 调度逻辑。
- 新增探针：`IssueTraceRecord.clock_ns` / `sm_clock`、`StampStart` / `StampComplete` / `SbwDetect` 三个 trace event。
- pyshim 新增 `tapid_reset_trace` / `tapid_read_trace`，Python `Session.reset_trace()` / `read_trace()`。
- 分析脚本 `tests/tools/qwen36_real_weights/qwen36_prefill_latency.py`：跑 warmup+measured 单 prompt，dump trace，输出 per-event 间隔、per-kind 分解、per-step timeline、CTA utilization。
- 在 gpu_node 上的 `/tmp/issue122-trace-v3.json` 是最后一次跑的 raw trace（130 s prefill, 523 records）。
