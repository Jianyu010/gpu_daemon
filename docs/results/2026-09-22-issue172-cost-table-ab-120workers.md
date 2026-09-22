# GEMM 成本表 A/B — 120 workers（出货配置）

日期：2026-09-22 · 机器：gpu_node，1× L20X（132 SM，sm_89）· 基线：`stack/issue172-final`

## 结论

**不采用重测后的 `GemmTimesUs10` 数值。** 头文件保留 2026-09-18 的旧值。
重测数据本身有效，保留在 `2026-09-21-issue172-gemm-cost-table-remeasure.md`。

## 方法

两棵树，`diff -rq` 确认**只差 `models/sop/qwen3_6_27b_dense/qwen_tiling.cuh` 一个文件、
六行数值**，`kWorkersPerDevice` 均为 120。两个 `libtapid_py.so` 哈希不同
（NEW `5530fe40f3a1d0e3…` / OLD `e2713a6040d3f74e…`）。

一次 `gpu run --gpus 1`，4 / 32 / 64 / 1024 token，2 轮换序，每格 4 样本，
生产构建（`--profile-mode off`）。

## 结果

| tokens | OLD120 | NEW120 | Δ | spread |
|---:|---:|---:|---:|---:|
| 4 | 0.098690 | 0.098698 | +0.01% | 0.15–0.45% |
| 32 | 0.315019 | 0.321132 | **+1.94%** | 0.71–0.84% |
| 64 | 0.568388 | 0.685799 | **+20.66%** | 0.81–1.26% |
| 1024 | 4.755930 | 4.770052 | +0.30% | 1.21–1.65% |

64 token 的回归是 spread 的 16 倍。4 和 1024 在噪声内。

`correctness.rel_rms` 两臂逐位相同，确认这纯粹是 tiling 选择：

| tokens | rel_rms |
|---:|---|
| 4 | 0.003905662999636448 |
| 32 | 0.003859058477547916 |
| 64 | 0.0042287608123476525 |
| 1024 | 0.019233004852520413 |

## 64 token 的 aggregate profile：三个 op 翻决策，三个都输

| op | jobs OLD → NEW | peak CTA | body Δ |
|---|---:|---:|---:|
| `qwen27b_gdn_input_proj` | 24960 → 6192 | 120 → 120 | **+34.8%** |
| `qwen27b_out_proj_accum` | 7680 → 15360 | 120 → 120 | **+31.3%** |
| `qwen27b_qkv_proj` | 7168 → 1792 | 120 → 112 | **+35.5%** |

其余十个 op 的 `jobs_seen` 完全不变，body 变化 ≤0.1%（`qk_norm_rope` −24.9% 与
`gdn_conv_silu` −11.0% 的 `jobs_seen` 也没变，是小量级噪声，合计不足 wall 的 2%）。

**翻转方向不一致**：`gdn_input_proj` 和 `qkv_proj` 翻向 staged（jobs 变少），
`out_proj_accum` 翻向更薄（jobs 翻倍）。所以这不是"新的 staged 价太便宜"
这么简单——成本模型在两个方向上都排错了序。

## 为什么 80 上的 A/B 不作数

同一张表在 dev `a349311`（80 workers）上测过：

| tokens | 80 workers | 120 workers |
|---:|---:|---:|
| 32 | +17.99% | +1.94% |
| 64 | **−5.07%** | **+20.66%** |

64 token 从"新表赢 5%"翻成"新表输 21%"。原因是 `CostDrivenGemmTiling` 里
`waves = ceil(jobs / n_workers)`，**worker 数是成本模型的直接输入**，
六个 thin/staged 交叉点全部随之移位。一张为某个 worker 数测出来的表，
换个 worker 数就不成立。

## 两条结构缺陷（都在模型，不在数值）

1. `r128c128` 是 staged 128×128 的**单个 M 无关价格**。M < 128 时该 tile 填充行数，
   每单位有效工作的真实成本远高于满 tile 实测值。旧的 26007 之所以给出对的决策，
   是因为它偏大——偏大恰好补偿了模型不知道填充的事实。换成"更准"的 7145 就选错了。
2. 交叉点随 `kWorkersPerDevice` 移动（见上）。

在模型变成 M 相关之前，**孤立地更新这些数值是不安全的**。记在 issue #184。
