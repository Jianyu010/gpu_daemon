# Qwen3.6-27B 双卡 PP：work-slab 扩容复测结果（60 slabs / recv depth 15）

> 日期：2026-08-27 · 节点 `gpu_l20`（2 × L20，sm_89，PCIe Gen3，无 NVLink）
> 分支 `pp_2card_qwen36_27b`（改动未提交）
> 结果文件：`/home/jylong/qwen36-pp-benchmark/pp_concurrent_workslabs60.json`
> SHA-256：`01d4d5fb196dd40c6585d6509223a122e60489cd530bb6b4d9ca042ff7dae338`
> 串行基线：`pp_latency_throughput.json`，SHA-256 `19a4f504…3d03aa`（哈希已在结果文件中记录并校验一致）

## 1. 结论

**扩容无效，且在高并发下是负收益。work slab 不是并发瓶颈。**

- batch=15 吞吐：64-token **−8.2%**（49.56 → 45.51 input tok/s），1024-token **−12.1%**（166.70 → 146.52 input tok/s）。
- 每卡多分配约 4.85 GiB（60 local + 30 recv slab，68 MiB/slab，约 6.0 GiB），换来的是吞吐下降。
- 唯一实现的目标是「全部 15 个请求真的被同时准入」，日志中 work-slab budget starvation 完全消失（0 次匹配）。但准入放开本身不产生额外并行度。

建议：把 `SETFLAGS_pyshim` / `SETFLAGS_profilepy` 的 work slab 与 recv depth 退回原值，工作点取 batch=2~4。

## 2. 口径

`prefill input tok/s = batch 数 × 每请求 input tokens ÷ 整波墙钟时间`

墙钟窗口 = 本波第一个请求提交 → 最后一个结果取回，含提交/排队/取回开销，不含任何生成 token。BF16 权重、F32 activation，权重加载与 warmup 不计时。per-batch latency 仍是客户端按提交顺序 fetch 的观测值，不是设备内部 completion timestamp。

## 3. 新旧对比

### 64 tokens

| batch | 旧 tok/s | 新 tok/s | Δ吞吐 | 旧平均 latency | 新平均 latency | Δlatency |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1（串行） | 19.85 | 19.85 | — | 3.22 s | 3.22 s | — |
| 2 | 30.81 | 27.57 | −10.5% | 4.08 s | 4.57 s | +12.0% |
| 4 | 36.51 | 37.80 | +3.5% | 5.72 s | 6.42 s | +12.2% |
| 8 | 42.29 | 43.89 | +3.8% | 8.36 s | 11.22 s | +34.1% |
| 15 | 49.56 | 45.51 | **−8.2%** | 11.76 s | 20.85 s | +77.3% |

### 1024 tokens

| batch | 旧 tok/s | 新 tok/s | Δ吞吐 | 旧平均 latency | 新平均 latency | Δlatency |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1（串行） | 88.54 | 88.54 | — | 11.57 s | 11.57 s | — |
| 2 | 96.52 | 99.75 | +3.4% | 20.93 s | 19.83 s | −5.3% |
| 4 | 128.26 | 119.00 | −7.2% | 25.28 s | 29.58 s | +17.0% |
| 8 | 152.16 | 140.45 | −7.7% | 36.70 s | 41.54 s | +13.2% |
| 15 | 166.70 | 146.52 | **−12.1%** | 56.02 s | 66.61 s | +18.9% |

串行行为导入的基线（`source = external_completed_baseline`），未重测。

## 4. latency 变化要分两部分读

平均 latency 上升有两个成因，只有第二个是真实劣化：

**(a) 准入顺序假象。** 旧配置下请求分批准入，先进入的请求早早完成，拉低平均值。原始 latency 序列直接暴露了准入深度：

```
64 tok, batch=15
旧: 4.5 4.8 | 6.6 6.9 | 8.8 9.1 | 11.0 11.4 | 13.1 13.7 | 15.3 15.9 | 17.6 18.2 | 19.4
新: 20.3 20.7 20.7 20.7 20.8 20.8 20.8 20.9 20.9 20.9 21.0 21.0 21.0 21.1 21.1
```

旧序列**成对**完成 → 同时在跑的批次数恰好是 2。新序列 15 个请求几乎同刻返回（mean/wall = 0.988）→ 15 个全部同时准入。所以 64-token 的 +77.3% 平均 latency 绝大部分是「不再有人插队先走」，不是每个请求变慢了 77%。

**(b) 真实劣化。** 整波墙钟时间：64-token batch=15 从 19.37 s 涨到 21.09 s（+8.9%）；1024-token batch=15 从 92.14 s 涨到 104.83 s（+13.8%）。这部分是纯损失。

1024-token 即使放开准入也仍然是**阶梯式**顺序完成（新 mean/wall = 0.635，间隔约 5–6 s），说明设备侧早已饱和：多准入的批次只是排队等同一批 worker，没有换来并行度，只增加了调度与访存争用。

## 5. 已验证项

| 项 | 结果 |
| --- | --- |
| ABI（直接读 `build/libtapid_py.so`） | `N_WORK_SLABS=60`、`N_RECV_RING_DEPTH=15`、`N_TOKEN_BUFFER=15`、`MAX_PROGRAM_SECTIONS=4` |
| 运行时初始化日志 | 两张卡均为 `work pool set (60 local slabs + 30 active recv-ring slots of 60 capacity, 68 MB each)` |
| work-slab budget starvation | 日志 0 次匹配（旧配置下曾出现） |
| 结果文件 | `completed=true`，schema `tapid.qwen36.pp_benchmark.v1`，64/1024 各含 batch 2/4/8/15 |
| 基线哈希 | 结果文件记录值与 `pp_latency_throughput.json` 实际 SHA-256 一致 |
| 数值正确性 | 64 tok cosine 0.9999911 / rel-RMS 0.00423；1024 tok cosine 0.9998150 / rel-RMS 0.01923（与串行基线一致，仍贴近 0.02 阈值） |
| 新增单元测试 | `test_qwen36_pp_benchmark.py` 10/10 通过 |
| 该目录全量测试 | 41 passed, 1 failed |

## 6. 未解决 / 遗留

1. **`test_full_attention_uses_transformers_sigmoid_output_gate` 失败，与本次改动无关。**
   该测试断言源码含字面量 `attn_out *= SigmoidGate(gate_val)`；#141（`26a0e51` blocked full-head attention）把这行重写成了 `value *= SigmoidGate(gate);`。`SigmoidGate` 与门控数学都还在（`tests/qwen27b_ops/full_attn_prefill.cu:28,191`），坏掉的只是字符串匹配式的测试。属于 #141 遗留，未在本次修改。

2. **基线的 slab 容量没有构建期证据。** 旧结果文件早于 `build_capacity` 字段，未保留运行日志。设计文档写的是 9 local / 8 recv；`HEAD` 的 `SETFLAGS_pyshim` 却是 `TAPID_TEST_WORK_SLABS=4`。实测的成对完成（同时 2 个批次 = `floor(9/4)`）支持 9，但这属于**推断**而非构建验证。若基线要复用，应用新的 `build_capacity` 字段重跑一次自描述基线。

3. 每波只跑 1 次，batch=2/4/8 上 ±3~8% 的差异不足以与噪声区分；只有 batch=15 的下降在两种长度上一致且方向相同。
