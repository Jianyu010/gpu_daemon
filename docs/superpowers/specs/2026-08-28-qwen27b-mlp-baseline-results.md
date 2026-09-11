# Qwen27B 两层纯 MLP 旧队列基线

> 日期：2026-08-28 · 节点：`gpu_l20`（NVIDIA L20，sm_89） · TAPID：`b39bcf1`

## 结论

架构验收阶梯的前置条件已经成立：旧队列调度器能在单卡上跑通
`Node("qwen27b_mlp", 0) + Node("qwen27b_mlp", 1)`，使用 Qwen3.6-27B 的真实
layer 0 / layer 1 BF16 权重、F32 activation，无 attention、GDN 或 MoE。

- `passed`: `true`
- pipeline: `qwen27b_mlp(layer 0) -> qwen27b_mlp(layer 1)`
- TAPID 重复运行：2 次，输出 bitwise 一致
- Torch 参考：0 个超出 `atol=0.02, rtol=0.02` 的元素
- `max_abs`: `0.00034332275390625`
- `rel_rms`: `2.8843913144790186e-06`
- 单请求：`40.10 ms`、`39.19 ms`
- 夹具总耗时：`5.40 s`（含权重读取、Torch oracle、TAPID 初始化）

这一步只证明「今天的队列实现」可作为后续图调度器的 oracle。S2 之后真正的验收仍必须保存
旧队列输出，并要求图调度器对同一输入逐 bit 一致；本次与 Torch 的近似比较不能替代该 A/B。

## 复现

工作树：`/home/jylong/worktrees/gpu_daemon/substrate_refactor`

```bash
cd /home/jylong/worktrees/gpu_daemon/substrate_refactor
PATH=/usr/local/cuda/bin:$PATH make -j8 ARCH=sm_89 tapid-pyshim
TAPID_PY_LIB="$PWD/build/libtapid_py.so" PYTHONPATH="$PWD/python:$PWD" \
  /home/l00599021/env/hsliu/bin/python \
  tests/tools/qwen36_real_weights/qwen36_mlp_stack_gate.py \
  --checkpoint /models/Qwen3.6-27B --layers 0,1 --rows 4 --repeats 2 --gpu 0 \
  --report /home/jylong/substrate_refactor/acceptance/legacy-one-card.json
```

机器可读报告：`/home/jylong/substrate_refactor/acceptance/legacy-one-card.json`

## 基线测试说明

与 MLP pipeline 相关的 Python 测试和上述真实权重 gate 均通过。扩大到整个
`test_qwen36_prefill.py` 时为 `22 passed, 1 failed`；唯一失败是 FullAttention 的旧源码字符串
断言仍寻找 `attn_out *= SigmoidGate(gate_val)`，而当前基线在 #144 后使用
`value *= SigmoidGate(gate)`。该失败与本重构及纯 MLP 路径无关，保留为基线已知红项，不混入
substrate 阶段提交。

## 环境与输入固定点

- GPU：NVIDIA L20
- CUDA runtime：12.8
- PyTorch：2.9.1+cu128
- checkpoint index SHA-256：`a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b`
- fixture SHA-256：`d92301c3a94927dd7f773293dcd09be133262db54011bf1026d80fd0154701cc`
- 绑定权重：8 个（每层 RMSNorm scale、gate、up、down）
