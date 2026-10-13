# 轨道 2：Qwen3.5-122B-A10B EP 原生 MoE 实现计划（issue #188）

> **Job:** `mc-ep` (GPU worktree `/data/ljy/worktrees/mc-ep`, branch `codex/issue188-ep`)
> **Base:** `vllm_qwen3-6-27B_dev` @ `53ec813` (merged #187 PR #192) + the rebased #188 commits
> **Spec:** `docs/superpowers/specs/2026-09-24-multicard-tp-ep-design.md`（§8 轨道 2）
> **Exit condition:** User steering on 2026-09-25 extends this work past the original G2.1 stop. Continue through G2.7 on the merged #187 base. Stage 3 (EP8 and TP×EP) still needs its own spec.

## 边界与依赖

- **不实现 mc-tp 所有物：** `parallel_strategies`、`ParallelPlan`、`LowerProgram`、variant registry、启动期池参数、在途配额/`feed_seq`、N 路 gather 表、python `Deployment`/`load_model`、`core_tp_*`/`core_pp_route`。
- 在共用前置合入前，**物理 pipeline 显式写 `core_ep_*` 节点**，只做单卡 `{dev0}` 部署（256 expert + shared 全本地，所有贡献走 self-lane）。
- ID 范围：BlockClass 80–95、FuncType 180–199（本 job 所有）。使用前 grep 双形态确认 free。

## 模型事实（已从 HF config 核实）

- hidden 3072；48 层 = 36 GDN + 12 FA（`full_attention_interval=4`）。
- FA：32 q / 2 kv，head_dim 256，`attn_output_gate=True`。
- GDN：16 k / 64 v head × 128，conv 宽 4；qkvz 宽度 20480。
- 256 expert，top-8，`moe_intermediate_size=1024`，`shared_expert_intermediate_size=1024`；vocab 248320，untied；BF16。
- checkpoint revision `dc4d348443bc740c68e2d77492492c11606384d5`，已下载 `/data/models/Qwen3.5-122B-A10B`（234 GB / 39 safetensors）。
- transformers 5.14.1 / huggingface_hub 1.30.0（gpu_node 已核实 `qwen3_5_moe` 支持）。
- 每个 expert 每层 18.9 MB；expert 合计 232 GB；全模型 244 GB。

## 步骤（按 spec §8 顺序）

### E1 — checkpoint 下载（先启动，不阻塞）
- 下载 `Qwen/Qwen3.5-122B-A10B` → `/data/models/Qwen3.5-122B-A10B`，revision `dc4d348...`，huggingface-cli `hf download`。记录 revision + config。
- **证据：** `hf download` "Downloaded" 日志 + `du -sh` ≈ 234G + config.json 逐项核对。
- 已在第一步完成（下载极快，session 内已落盘）。

### E2 — `TOKEN_COL_CAP` 17408→20480 + `MAX_BLOCK_CLASS` 64→128
- `include/core/shared/config.cuh:98`（TOKEN_COL_CAP）、`:179`（MAX_BLOCK_CLASS）。
- **Gate：** 27B 4 token prefill 输出与 base（8eccc54 + spec commit）bit-identical（`rel_rms` 与 `EXPECTED_REL_RMS` 逐位一致，`--expect-rel-rms strict`）。
- 先测 base 得到参照值，再改，再测。构建 `ARCH=sm_89`。
- **证据：** `prefill_core_profile.py --profile-mode off --expect-rel-rms strict` 的 rel_rms 值，改前改后一致。

### E3 — `ExpertWeightTable` + `bind_expert_weights`（C-EP1）
- 新增 `include/core/shared/` 或 `buffer_types.cuh` 里 `ExpertWeightEntry{u64 gate_up, u64 down, DType dtype}`、`ExpertWeightTable{ local_slot[64][257]; entry[4096]; }`（spec §8.5；+1 slot = shared、`0xFFFF`=非驻留）。
- host bind：`DeviceAgent::BindExpertWeightTable`（借用调用方设备指针，仿 `PublishDenseWeights`）。
- device：`d_config.expert_weights`；`ResolveExpertWeightBySegment`（layer, expert_id → gate_up/down 指针）。
- JobDecoder 按 expert segment 解析 `wt[0]/wt[1]`（gate_up + SwiGLU 复用 2 权重，down 复用 1 权重 + SELF 分支）。
- **单元测试：** host 侧 bind + device 解析的 `ut` 测试（不 boot daemon，仿 expert_ffn_test 风格）。
- **证据：** 新单测 "N passed"。

### E4 — 路由载体布局 + `router_topk` body
- 路由载体由 core 定义：payload 列后跟 R 个槽 `{expert_id u32, weight f32, payload_idx u8}`。Qwen3.5：R=10（8 routed + shared id 256 权重 σ(x·w_shared) + residual `EXPERT_SELF` 权重 1 payload 1）。
- `models/workerop/qwen3_5_122b_moe/router_topk.cu`：RMSNorm(h1) → router GEMM 3072→256 → fp32 softmax → top-8 → renorm → shared gate → 写载体（payload 2 列 = x_norm + h1？按 spec：payload 0 = x_norm，payload 1 = h1）。
- FuncType id 180+。`ut` 单测对照 torch 参考。
- **证据：** 单测 vs torch。

### E5 — C-EP2/C-EP3 + `moe_expert`
- **C-EP2：** `scheduler_daemons.cu:2944` 的 `fanout_outputs[i]->token_row_n = final_rows` 改为按目的地读 `sb.dest_rows[d]`（body 用 `ctx.set_dest_rows(d,n)` 写）。0 行目的地照常发布。Job `dest_rows`/ScoreBoard 扩展。
- **C-EP3 (core + model expert stages done):** At issue time, scan sorted `DestRoute.expert_id` values into (`expert_id, row_begin, row_end`) segments. `TileQuery` carries a segment view. Each decoded tile stays wholly inside one expert segment. `StageJobRect` carries the segment expert id; `PersistentCore` resolves the corresponding local `ExpertWeightTable` entry per job. The SELF id gets no expert-weight binding.
  - Keep completion lists bounded at `kListGroupCap` by assigning segment jobs to `min(segment_count, kListGroupCap)` list buckets (`segment_index % list_count`). A bucket can own jobs from multiple segments; its per-job rectangles remain disjoint.
  - Expert stages use a full barrier between stage groups, so the graph conservatively handles each bucket as covering the full row range. The 258-segment one-card case therefore needs 120 lists, with multiple segment jobs in some lists.
  - The issue path rejects a segmented stage whose job count exceeds `MAX_JOBS_PER_STAGE`; it never truncates segments.
- **`moe_expert`:** Qwen WorkerOP IDs 184/185 wrap the common GateUpSwiGLU/DownBody math. SELF skips gate-up without weight/output writes; down copies payload 1 (typed F32/BF16) and writes route weight 1. The expert output row is `[3072 contribution values | 1 route-weight scalar]`; C-EP4 combine applies the tail weight and emits hidden width only. Down preserves `DestRoute` and restamps `ContribCount.expected` from SOP source input 1 as `{expected,0}`; C-EP4 return must carry that expected value via `emit_row`.
  - Both stages use segment-aware 32x256 tiling (worker limits: 128 rows, 256 columns, 16384 elements). At 10240 rows over 258 segments, `floor((10240+31*258)/32)=569` row tiles. The 3073-wide output uses 13 column tiles, bounding down-stage jobs at `569*13=7397 < 10880`, including maximally imbalanced segment sizes.
- **证据：** GPU `moe_expert_test` 28/0 covers SELF no-write, routed common-body results, F32/BF16 residual copy with nontrivial stride (including F32 SELF Down), route/weight/count sidecars, worker-fit checks and the conservative job bound. The standard gate runner now includes `moe_expert`; selected run `scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --only moe_expert,wheel,movement` passed: moe_expert 28/0, wheel 23/0, movement 35/0, source contracts and Python unit checks. Follow-up coverage commit: `79857ab`.

### E6 — core_ep_dispatch / core_ep_return / core_ep_combine（C-EP4）
- Core owns BlockClass 82–84 and FuncType 162–169. Dispatch counts carrier slots by (destination, expert), prefixes each destination, then scatters compact carrier payloads with DestRoute, TokenId, and ContribCount sidecars. It publishes exact per-destination row counts for BulkByDevice fan-out.
- Return counts and compacts rows by the origin in DestRoute.dest, preserving the expected contribution count. Count/prefix are metadata-only; both scatter bodies read the retained SOP source block from TileCtx.input_block_[0], because the registered stage chain binds later `in_[0]` pointers to scratch slabs. This avoids copying large routed matrices through both slabs.
- Combine uses an EmitPerSequence window to accumulate payload × the carrier's trailing route weight, then emits the hidden payload and TokenId. Emit job rows cover the retained window cursor so later cohorts, whose route marks are offset from row zero, are scanned; the sink still publishes only the selected sequence's compact row count.
- TileCtx::emit_row_to separates source and destination row ids and supports local and peer payload/sidecar copies. router_topk stamps carrier shape metadata. LowerProgramInPlace inserts dispatch after marked router steps and return + combine after marked expert steps; plan-resolved masks come from the installed per-device plan. Same-step TP+EP marks are rejected until their placement contract is specified. The public entrypoint is tapid/ep.cuh.
- **G2.0 evidence:** GPU core_ep_test 13/0 now chains distinct scratch inputs/outputs while preserving the source DataBlock, and checks a selected cohort at nonzero row offset; it also covers local dispatch/return/combine and peer row + sidecar emission. parallel_strategies_test 48/0; workerop_test 5/0; moe_expert_test 28/0; runtime_shape_test 0 failures; graph_builder_test PASS. Fresh `scripts/run_gates.sh --arch sm_89 --gpus "4 5" --only sop,movement`: SOP 43/0, movement 35/0, all source-contract and Python checks PASS (loadavg 8.69). The 122B routed model has not yet run end to end.

### E7 — 4 层截断 fixture + HF FP32 golden
- fixture：`num_hidden_layers=4`，层 0–2 GDN、层 3 FA，只载 4 层权重。构造 FP32 meta model，按 safetensors index 逐张加载 BF16 权重并精确 widening。
- HF FP32 逐层 dump：`layer.N.{pre_norm_out, mixer_out, router_logits, router_topk_ids, router_topk_weights, expert_out, recombine_out, residual_out}`，另存 embedding、final norm 和精确 input IDs。
- **完成：** 使用 `gpu run --gpus 1` 在 NVIDIA L20X 捕获 4/32/64/1024 token；所有 4 个 safetensors 文件均通过 SHA-256、键/shape、数值有限性和 expert ID 范围验证。HF 版本 `5.14.1`、torch `2.13.0+cu130`、checkpoint revision `dc4d348443bc740c68e2d77492492c11606384d5`。逐层 dump 的语义和构造 token ID 在外部 manifest 中记录。
- **产物：** `/data/ljy/g2_1/qwen35-122b-4layer-reference-20260925/`（manifest + 4 个 safetensors；最大文件约 269 MiB），全部 git 外。

### E8 — 122B 模型装配 → G2.1
- loader（fixture + 全模型）；placement {dev0}（256 expert + shared id 256 全本地，`ExpertRouterMap` + `ExpertWeightTable`）。
- mixer SOP 复用 27B（换 122B dims，`has_dims`/`has_tail` 运行时维度；检查各 GDN/FA body 残留 27B 编译期常量）。
- 显式物理 pipeline builder（python）：每层 `mixer → moe_router → core_ep_dispatch → moe_expert → core_ep_return → core_ep_combine`。
- **G2.1：** 4/32/64/1024 token 逐层 dump + 最终 hidden 对 golden（strict 容差；EP combine 到达序累加，单卡 {dev0} 需逐次确定性——检查）。
- 1024 token × 10 贡献 = 10240 行 = kMaxTokens 顶格，勿超。

## 每步收尾顺序（唯一）
build（gpu_node `ARCH=sm_89 make -j32`）→ 该步测试 → 本地 commit（conventional-commit，body 写 WHY）→ 追 `## 进度记录` 一行并 commit → 打印 `<MARKER>_STEP <n> DONE <short sha> <evidence>`。

## 风险
- **27B bit-identical 回归：** 改 TOKEN_COL_CAP/MAX_BLOCK_CLASS 前先测 base 参照；若 gate 失败先查 base 是否也失败。
- **combine 非确定性：** EP 到达序累加 → 对 golden 用容差；{dev0} self-lane 路径校验逐次确定性。
- **mixer body 残留 27B 常量：** 逐 body 检查，必要时加运行时维度/新 122B 维常量。
- **kMaxTokens=10240 顶格：** gate token 集合止于 1024。
- **1024 token 单卡 slab 压力：** work slabs 需求在 {dev0} 下需满足 `SopWorkDemand` 校验。

## 27B vs 122B attention config diff（G2.1 排查记录）

逐项核对 Qwen3.6-27B（FA 复用其 body）与 Qwen3.5-122B-A10B 的 attention 相关字段，
结论是**所有决定数学的字段一致**，唯一差异是 head 数（body 运行时解码，不残留常量）：

| 字段 | 27B (Qwen3.6) | 122B (Qwen3.5-MoE) | 是否同 |
|---|---|---|---|
| num_attention_heads | 24 | 32 | 否（运行时 dims.nq）|
| num_key_value_heads | 4 | 2 | 否（运行时 dims.nkv）|
| GQA 组数 | 24/4=6 | 32/2=16 | 否（body `NQ/NKV`）|
| head_dim | 256 | 256 | 同 |
| hidden_size | 5120 | 3072 | 否（不参与 FA 数学）|
| rope_theta | 1e7 | 1e7 | 同 |
| partial_rotary_factor | 0.25 | 0.25 | 同 |
| rope_type | default | default | 同 |
| mrope_section / interleaved | [11,11,10] / true | [11,11,10] / true | 同（text-only 下 interleave 为 no-op）|
| attn_output_gate | true | true | 同 |
| 输出门函数 | sigmoid(gate) | sigmoid(gate) | 同（`output_gate_type=swish` 属 GDN 门控 norm，非 attention）|
| q_norm / k_norm | `(1+w)` RMSNorm, head_dim | `(1+w)` RMSNorm, head_dim | 同 |
| attention_bias | false | false | 同 |

无任何 config 差异能解释 FA 误差 → 错误不来自 body 数学或 loader 布局（两者都按上述
一致字段实现），而是来自 **reference 捕获侧**（见 2026-09-27 行）。

## G2.1 determinism decision（open，owner 裁决）

`core_ep_combine` 用 `atomicAdd` 按到达序累加每个 token 的贡献，而 dispatch
scatter 的 `atomicAdd(cursor)` 给同一 expert 段内的行以非确定次序分配 `dst_row`。
所以 ≥64 token 时 combine 的浮点求和次序每次运行都不同，`bitwise_stable` 为 False
（4/32 token 恰好稳定）。runner 目前把 `passed` 绑在 `bitwise_stable` 上——**本次
未改动该判据**。两个选项（供 owner 决定）：

1. **{dev0} self-lane 路径确定性有序累加。** 单卡全本地时，dispatch scatter 已按
   expert 段排序；把同一 token 内 10 个贡献的 combine 累加改成按 slot 序（routed
   slots 0..7、shared slot 8、residual slot 9）确定性归约，可让 self-lane 逐次
   位一致。成本：core_ep_combine / dispatch 加一段排序或有序归约，可能增加一次
   归约 pass 或共享内存排序；风险：只覆盖 {dev0}，EP≥2 或将来跨卡路径仍非确定，
   且改动 core 排序语义有回归面（movement/combine 测试需全绿）。
2. **容差式 repeat 检查。** runner 把 `bitwise_stable` 换成对两次 repeat 做
   `torch.isclose`（同 atol/rtol）的"repeat 稳定"，或仅记录 `bitwise_stable` 而不
   把它计入 `passed`。成本：runner 一处改动，几分钟；风险：把"确定"放宽成"容差内
   一致"，掩盖真正的逐次漂移，且 gate 语义不再逐位（与 27B 严格门的定位精神不一）。

G2.1 数值本身（rel_rms/max_abs）应独立于该判据；若"除 bitwise 稳定外全部通过"，
本计划明确记录该状态，不做判据变更。

## 进度记录

| 日期 | 步骤 | commit | 证据 |
|---|---|---|---|
| 2026-09-24 | E1 | — | checkpoint `dc4d348…` 已下载 `/data/models/Qwen3.5-122B-A10B`（234G/39 shard），config 逐项核实（hidden 3072/48L/256e/top8/moe_inter 1024/shared 1024/vocab 248320/BF16） |
| 2026-09-24 | E2 | 3755f6b | TOKEN_COL_CAP 20480 + MAX_BLOCK_CLASS 128；27B 4-token prefill `rel_rms=0.003905662999636448`（expected 相同，`rel_rms_relative_delta=0.0`，`--expect-rel-rms strict` correct=true） |
| 2026-09-24 | E3 | 1409e2c | ExpertWeightTable{local_slot[64][257]+entry[4096]}+`bind_expert_weights`(runtime/host/pyshim 链路)+`ResolveExpertWeightEntry`(device)+DeviceConfig.expert_weights；`expert_weights_test` "2 passed, 0 failed"。JobDecoder 按 segment 填 wt 推到 E5（需 C-EP3 分段视图） |
| 2026-09-24 | E4 | bf46884 | routed-carrier 布局（slot {expert_id,weight,payload_idx}、SHARED_EXPERT_ID=256、EXPERT_SELF=257）+ 122B contract 头 + `router_topk` body；`router_topk_test` "4 passed, 0 failed"（max_abs≈2e-8 vs torch 参考）。核实 HF 权重形状（router[256,3072]、experts.gate_up[256,2048,3072]、down[256,3072,1024]）、122B norm 用 `(1+w)` 由 loader 物化为 scale |
| 2026-09-25 | E4 boundary | 97f72ce | Routed-carrier ABI exposed through `tapid/routed_carrier.cuh`; model-authoring SDK boundary lint and core/model boundary pass; rebuilt pyshim, 7 ABI tests pass |
| 2026-09-25 | C-EP2 | 51dea86 | Per-destination 2-row and zero-row remote fan-out regression. `wheel` 23/0, `movement` 30/0; selected gate runner and all source/Python contracts pass. Expert-weight unit 2/0; router-topk unit 4/0. 27B G1.0 strict: `rel_rms=0.003905662999636448`, expected equal, relative delta 0, correct=true |
| 2026-09-25 | C-EP3 core | 246515c | Issuer builds 258 sorted row segments, buckets their jobs into 120 lists, and passes each decoded expert id to per-job `ExpertWeightTable` resolution. GPU movement E2E: 258-segment copy, 257 table-backed experts plus SELF path; selected gate runner PASS (`wheel` 23/0, `movement` 35/0, all source/Python checks). Host loadavg was 15.47, so timing-sensitive cases are less conclusive. |
| 2026-09-25 | E5 model | 4b70e1a | Registered Qwen routed gate-up/down stages with SELF handling, route-weight tail and DestRoute/ContribCount preservation. GPU `moe_expert_test` 22/0; 32x256 worker-fit tiling proves worst case 569x13=7397 jobs <10880. Fresh selected gates: `scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3" --only wheel,movement`: wheel 23/0, movement 35/0, source contracts and Python unit pass. Full 122B model assembly remains E8; C-EP4 return must forward the expected count. |
| 2026-09-25 | E5 gate follow-up | 79857ab | Added `moe_expert_test` to the standard gate table and covered F32 SELF Down residual/sidecar behavior. GPU test 28/0; selected standard gate run passed `moe_expert` 28/0, wheel 23/0, movement 35/0, source contracts and Python unit checks. |
| 2026-09-25 | E2 capacity follow-up | 2948383 | Uniform default tiling keeps 128x128 when it fits and selects 128x256 when the configured row/column maximum would exceed kMaxJobsPerStage; runtime-shape regression test passes. |
| 2026-09-25 | graph gate follow-up | e865307 | Graph-builder registry count now includes the six Qwen TP2/TP4 SOPs already linked into its target; fresh graph_builder_test build/run passes. |
| 2026-09-25 | E7 | c0a2a8f | HF FP32 four-layer fixture loaded only 71 selected tensors (10,811,662,592 params) from checkpoint revision `dc4d348…`; captured 35 tensors each for 4/32/64/1024 tokens on L20X. Hashes, shapes, finiteness and router ID ranges verified; artifacts at `/data/ljy/g2_1/qwen35-122b-4layer-reference-20260925/`. Python tests 5/0; check-only index/config validation passes. |
| 2026-09-25 | E6 | 6e4cf2f + follow-up | Added and registered EP dispatch/return/combine SOPs, plan lowering/masks, exact destination counts, route-aware local/peer emission, and weighted window accumulation. Review follow-up fixed scatter to read the retained source block across metadata-only count/prefix stages, and emit to scan the full retained window for offset cohorts. GPU core_ep_test 13/0; selected SOP 43/0 and movement 35/0; source contracts and Python checks PASS. Full 122B end-to-end remains E7/E8. |
| 2026-09-25 | E8 GDN metadata | d9f24b7 | Reused Qwen3.6 GDN metadata for Qwen3.5 nv=64 by reserving the six-bit zero code for 64; nv=1..63 remain byte-for-byte compatible. Host catalog test covers all round trips and invalid ranges (0 failures); Qwen3.5 dimension/capacity contract passes. |
| 2026-09-25 | E3 Python binding follow-up | 03cc8ad | Added append-only `TapidExpertWeightSpec` and `Session.bind_expert_weights()` for borrowed CUDA F32/BF16 matrices, with ID/device/dtype/key validation and keepalive. Pyshim rebuilt and exports the symbol; focused Python/source/ABI suite 28/28. |
| 2026-09-25 | E8 Qwen3.5 SOP registration | a2f997b | Added 7-stage GDN, 5-stage FA, router and final-norm SOP registrations, Qwen3.5 width/node/role contracts, and host registration tests; corrected GDN qkvz/scratch dimensions and pinned FA dependency. Forced `qwen35-model-contract-test` and `qwen35-sop-registration-test` both PASS. Qwen3.5 pyshim WorkerOP source integration and real-weight E2E remain open. |
| 2026-09-25 | E8 worker registration | 08136bf | Linked exactly the 11 Qwen3.6 mixer WorkerOP TUs (RmsNorm/GdnInputProj/ConvSiLU/ScanPrep/Scan/GateNorm/OutProjAccum/QkvProj/QkNormRope/FullAttnPrefill/FaOutProjAccum) into the `MODEL=qwen3_5_122b_moe` build — not the whole dense wildcard, which would also register the replaced `down_accum`/`attn_out_gate`/`dense_gemm`/example ops — and added the qwen3_6_27b_dense workerop dir to vpath. |
| 2026-09-25 | E8 router-map publish | 538d052 | `BindExpertWeights` now publishes the bound table's local expert set into this device's `ExpertRouterMap` column (only after a successful bind, while admission is quiesced). The map is layer-agnostic so a heterogeneous placement publishes nothing; shared expert 256 is skipped (no map slot, resolves via the `SHARED_EXPERT_ID` self-lane); other devices' columns are preserved and a failed bind mutates nothing. |
| 2026-09-25 | E8 load-model integrate | d98b8c5 | `Session.load_model` now binds every dense and expert bundle before installing the program+plan; a `LoadedModel` result carries a dense bundle and an expert bundle per logical device, and the legacy single-sequence / `{logical_id: sequence}` forms normalize into the same path. Unit tests cover bundle-to-device ordering and the bind-before-install contract. |
| 2026-09-25 | E8 loader + tests | 13a1ec7 | Added the four-layer `qwen3_5_122b_moe.loader` (HF→DenseWeight/ExpertWeightBinding with K-major GEMMs, `(1+w)` norms, router/shared-gate 1-D shapes, and the shared-expert pack) and rewrote its unit test to validate key/shape, GDN/FA layouts, the `(1+w)` scale, and dense/expert bundle keys with shape-only fixtures + minimal-rank tensors instead of multi-GB `torch.zeros`. `tests/ut/python` (minus real_weights) 169 passed, 8 skipped on hp-laptop (no transformers). Loader check-only against the real checkpoint: 44 dense tensors, 1028 expert pairs selected. |
| 2026-09-25 | E8 placement regression | f98ae05 | Extracted the router-map column computation into `ComputeExpertPlacement` in `buffer_types.cuh` (host, pure) and added `expert_placement_test` covering: consistent placement publishes the resident set, heterogeneous placement publishes nothing, shared expert 256 stays off routed slots, stale columns are fully reset before republish, and other devices' columns are preserved. Gate `5 passed, 0 failed` on gpu_node (no GPU needed). |
| 2026-09-25 | E8 G2.1 runner | fd02d48 | Added `python/tapid/bench/qwen35/qwen35_122b_g2_1.py`: loads the four-layer fixture via the loader, installs the EP-marked pipeline through `Session.load_model` on `{dev0}`, replays the HF FP32 `embed_out` at 4/32/64/1024 tokens, and gate-checks the final hidden vs golden `final_norm_out` (rel-rms/max-abs + repeat determinism). `--check-only` validates checkpoint/reference mapping and shape contract (71 raw tensors, 10,811,662,592 params, schema `tapid.qwen35_122b.4layer.reference_manifest.v1`). **Per-layer dump comparison and the live GPU golden pass remain: G2.1 is NOT yet complete.** |
| 2026-09-26 | G2.1 pool config + attempt | `0e904ee` + harness config `2cedde2` | Harness config committed as `2cedde2` (test-harness setting, not a scheduler fix): runner opens the session with `work_slabs=9` (full-gate config) and `Deployment(inflight_quota=1)`, so load-time I1 enforces `1*reserve_peak(4)+MAX_COMBINE_WINDOWS(2) <= 9`. Full Python suite under the DEFAULT `MODEL=qwen3_6_27b_dense` pyshim via gpu run: **257 passed / 0 failed** (`/data/ljy/issue188/pytest_default_full.log`, exit 0); Qwen35-MoE shim restored afterwards. ONE controlled G2.1 attempt (`--work-slabs 9`, 30s watchdog, 15m bound): **zero budget starves** (prior runs starved at pc=5 immediately); phase 1 8/8 fetches shape-complete (no numerical verdict emitted — G2.1 incomplete), phase 2 through layer-0/moe/4-tokens, then a NEW stall on the 32-token request — pc=5 combine window stuck in `WIN_EMIT` (`win gate ... inflight=2 nseq=1 emitted=1 free=8`), `work[0] B_STALED rows=4` consistent with a retained sink (cleanup ownership unproven), `work[12] B_READY rows=320` waiting; last watchdog record +180s, after which the coordinator stopped our own stalled process (SIGTERM to our Python PID 674922, ~3m34s elapsed — not an external scheduler or another user's job), `EXIT=143`. Not retried; no scheduler changes. Full evidence: [`specs/2026-09-26-issue188-g21-pool-config-and-window-stall.md`](../specs/2026-09-26-issue188-g21-pool-config-and-window-stall.md), log `/data/ljy/issue188/g2_1_gate_workslabs9.log`. PR #193 stays open; G2.1 remains the only open gate. |
| 2026-09-26 | G2.1 window-stall root-cause fix (TDD) | `012c4c3` (RED) + `1f50642` (GREEN) | **Hypothesis confirmed by source tracing** (SBW terminal cleanup, `scheduler_daemons.cu` ~3887): when the combine EMIT is the TERMINAL step its input is the retained window sink (work slab, `retained_sink=1`); the `cleaning_terminal_output` branch only released `sb->input` when POOL_TERMINAL or a landed reception block, never a retained sink — so `window_sink` stayed null, the #34 handshake never cleared `in_flight`, the window stayed `WIN_EMIT`, and the next request gated forever. **RED:** new `movement_e2e_test` T3.5 (per-seq EmitPerSequence combine as TERMINAL step + two sequential requests) reproduced the exact signature (`win gate inflight=2`, `work[0] B_STALED`, 2nd fetch timeout) — `36 passed, 2 failed`. **GREEN:** fix mirrors the non-terminal branch (scan `input_blocks[]` for `retained_sink` → `window_sink`, `B_FILLING`) — `38 passed, 0 failed`. Gates all green: moe_expert 28/0, core_ep 13/0, sop 43/0, wheel 23/0, movement 38/0 (`/data/ljy/issue188/movement_red.log`, `movement_green.log`, `gate_sweep.log`). |
| 2026-09-26 | G2.1 harness persist | `a45495e` | Runner prints phase-1 per-length verdicts (rel_rms/max_abs/max_rel/mismatches/bitwise_stable) the moment phase 1 finishes, and writes the report JSON to `--report-path` after phase 1 (partial) and phase 2 (final) so a later hang cannot hide an earlier result. |
| 2026-09-26 | G2.1 live verdicts (first ever) | — | **The window stall is GONE** — the gate ran end-to-end and emitted numerical verdicts for the first time. **It does NOT pass.** Phase 1 (final hidden vs golden, rel_rms): 4t 0.981 / 32t 0.824 / 64t 0.788 / 1024t 0.784, mismatches 12k/97k/194k/3.10M, `bitwise_stable` True@4,32 · False@64,1024. Phase 2 per-layer: **layer-0 mixer PASS** (rel_rms 0.0004, 0 mismatches) — GDN mixer is bit-accurate — but **layer-0 moe FAIL** (rel_rms 0.066, ~1 mismatched element per token, worst element always at column 0); errors compound through layers (layer-3 rel_rms ~0.53). Bodies pass in isolation (moe_expert 28/0, core_ep 13/0, router_topk 4/0), so the defect is in the EP **assembly** (carrier/route/weight flow), not a worker body. Two open threads: (a) the localized layer-0 moe error; (b) combine `atomicAdd` arrival-order non-determinism at ≥64 tokens (`bitwise_stable=False`, a flagged risk in §风险). G2.1 stays the only open gate; G2.2 NOT started. Report `/data/ljy/issue188/g2_1_report.json`, log `/data/ljy/issue188/g2_1_gate_fixed.log`. |
| 2026-09-27 | G2.1 column-0 localization | — | Per-stage prefix fetches + device debug of the MoE gate/down bodies proved the router carrier (payload 0/1, top-8 ids/weights, shared_g slot), dispatch/return expert routing (correct expert ids per segment), route-weight tails (e.g. expert19 w=0.0877 vs golden 0.0877), the SELF residual, and the down matrix are all correct. The only wrong thing: every expert (routed **and** shared) emits an output of the right magnitude but uncorrelated with the golden, which surfaces as the column-0 spike because the shared expert's `down_proj` first-output row is large. Evidence: `/data/ljy/issue188/g2_1_diag*.log`, `got_moe_4tok.pt` (rc = TAPID moe output, rms 0.0009, corr with golden recombine 0.028). |
| 2026-09-27 | G2.1 MoE root cause (gate/up packing) + fix (TDD) | `2a666d7` | **Root cause:** the loader packed each expert's gate/up as `linear_kmajor(cat(gate, up, 0))` = `[hidden, 2*intermediate]` (gate and up interleaved row by row). `ResolveSegmentJobWeights` derives `wt[1] = gate_up + inner_K*cols` elements and `GateUpSwiGLU` reads both matrices with `weight_stride == intermediate`, so the interleaved layout fed the GEMM the wrong up columns (and wrong gate rows for k≥1) — confirmed by reproducing the device's wrong expert output in torch with the interleaved read (expert62 out0 −0.001713 vs device −0.001706; expert10 0.006387 vs 0.006384). **RED:** `got_moe_4tok.pt` rc uncorrelated with golden. **Fix:** pack each expert as `cat(gate.t(), up.t(), dim=0)` = `[2*hidden, intermediate]` (two contiguous K-major blocks at a `hidden*intermediate` stride); loader unit test `test_pack_gate_up_contiguous_gate_then_up_blocks` asserts the block layout (19/0). **GREEN:** layer-0 moe prefix now `rel_rms 0.000429` (was 0.0667), max_abs 0.00063 (was 0.044) — at the mixer's 4e-4 level. Gates (MoE model): core_ep 13/0, moe_expert 28/0, router_topk 4/0, sop 12/0. Full G2.1 re-run below. |
| 2026-09-27 | G2.1 re-run after MoE fix | — | Full G2.1 (`--work-slabs 9`, 30s watchdog) with the gate/up fix. **MoE numerics now correct:** layer-0 moe rel_rms 0.0004 (was 0.066), 0 mismatches @ 4/32/64/1024; layers 0–2 mixer+moe ALL PASS. **Newly exposed, previously-masked layer-3 FA error:** the full-attention mixer fails rel_rms ~0.03 / max_abs ~0.04, worst again at column 0 (4t row2, 32t row27, 64t row50, 1024t row963); layer-3 moe inherits it. FA reuses the Qwen3.6 dense bodies with 122B dims (32q/2kv/256hd, gate_dim=q_dim), so this is a separate pre-existing 122B-dim FA numerical defect, not the MoE assembly. **bitwise_stable False @ 4/64/1024, True @ 32** (combine `atomicAdd` arrival order) — see the determinism decision section. Report `/data/ljy/issue188/g2_1_report_fix.json`, log `/data/ljy/issue188/g2_1_gate_fix2.log`. |
| 2026-09-27 | G2.1 FA root cause (reference RoPE) + fix (TDD) | `1a472a4` | **Stage-level localization (HF probes + torch reproduction) proved the FA error was NOT in TAPID.** The four-layer FP32 reference builds `Qwen3_5MoeTextModel` under `torch.device("meta")` then `to_empty`, which leaves the rotary emb's **non-persistent `inv_freq` buffer uninitialized** (it is config-derived, not in `state_dict`, so the weight-loading loop never restores it). The reference therefore ran every full-attention layer with an **identity RoPE** — captured `rope_cos` all-1.0 / `rope_sin` all-0.0 (angle 0 for every token) — while TAPID applies the correct positional RoPE. The position-dependent "error growing toward late rows" is exactly this mismatch. **RED:** torch FA forward with real RoPE vs the reference = rel_rms 0.027@4t (same signature as TAPID's 0.025); reference `rope_cos[0,3,:]==1.0` instead of `cos(3·freq)`. **Fix:** `_materialize_rotary_buffers()` recomputes `inv_freq`/`original_inv_freq` from the config after `to_empty`. Regression test asserts finite `1/theta**(2j/rotary_dim)` and a position-dependent cosine table (5/0 on gpu_node; skips on laptop w/o transformers). |
| 2026-09-27 | G2.1 re-run after FA fix | — | Reference re-captured (4/32/64/1024) with the fixed RoPE. **Layer-3 FA now PASSES**: mixer rel_rms 0.0078/0.0031/0.0036/0.0026 @ 4/32/64/1024, max_abs ≤0.011, 0 mismatches (was 0.025–0.030 / 0.04–0.047); layer-3 moe inherits cleanly. **All 4 layers mixer+moe PASS** (rel_rms 4e-4–8e-3, 0 mismatches). Phase-1 final hidden: rel_rms 0.0158/0.0063/0.0102/0.0092, max_abs 0.163/0.163/0.231/0.443 — the residual per-layer error (~0.002 abs) amplified by RMSNorm (÷rms ~0.027 × scale ~2.4, verified: perturb residual[3,1883]+0.00182 → final_norm diff 0.164) — **inherent BF16-weight × FP32-activation precision, not a bug**. bitwise_stable True@4,32 · False@64,1024 (unchanged; see decision). Report `/data/ljy/issue188/g2_1_report_fix3.json`, log `/data/ljy/issue188/g2_1_gate_fix3.log`. |
