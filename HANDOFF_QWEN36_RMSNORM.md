# gpu-daemon / Qwen3.6-27B RMSNorm 首个垂直切片交接

更新时间：2026-08-05 14:16:07 +08:00  
仓库：`C:\Users\Jiaxiang Geng\Desktop\gpu-daemon`  
分支：`main`  
基线 HEAD：`cf12896`  
状态：所有本轮改动尚未提交；工作树原本就含用户文件，禁止清理或重置。

## 1. 目标和范围

当前目标不是一次性跑通完整 Qwen3.6-27B，而是先完成一个可长期保留的
“真实 kernel 垂直切片”：

1. kernel 写成模型客户端自己的 CUDA translation unit，只依赖公开
   `tapid/*.cuh` SDK，不在 scheduler 中加入 Qwen 分支；
2. 首个 kernel 选择 RMSNorm；
3. 冻结客户端 op-id / BlockClass 范围；
4. 补齐 RMSNorm 必须使用的整行归约切分和 DenseWeight 权重路径；
5. 同一变更中提供 CPU oracle、注册检查和待 GPU 可用时执行的 correctness
   harness；
6. 本地无 GPU 时只声称本地真实完成的内容，把 CUDA 编译、GPU 数值和性能
   留成明确门禁。

固定模型为官方 `Qwen/Qwen3.6-27B`。官方配置/索引依据：

- https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/model.safetensors.index.json

已固定的文本模型指纹：`qwen3_5_text`、hidden size 5120、intermediate size
17408、64 层、head dim 256、RMSNorm epsilon `1e-6`、checkpoint BF16。
完整 attention 层为 3、7、11……63；q/k norm 是每头宽度 256，不能当成
宽度 5120 的普通 hidden RMSNorm。

## 2. 已经完成

### 2.1 客户端 ABI 和 profile

- `clients/qwen36/qwen36_ids.cuh`
  - WorkerOP 范围冻结为 64-95；RMSNorm=64，预留 DenseGemm=65。
  - BlockClass 范围冻结为 48-55。
  - input/post-attention/query/key/final norm node id 已固定。
- `clients/qwen36/qwen36_profile.cuh`
  - 固定 5120/17408/64/256/`1e-6`。
- `python/tapid/qwen36.py`
  - 验证完整模型指纹，而不是只按营销名称选择 adapter。
  - 映射官方 input/post-attention/q/k/final norm checkpoint key。
  - q/k norm 只允许 full-attention 层。

### 2.2 第一个真实 WorkerOP 和 SOP

- `clients/qwen36/rmsnorm_workerop.cu`
  - SDK-only 客户端 TU。
  - F32 warp-per-row RMSNorm。
  - descriptor：`{1 input, 1 weight, RowStripe, NormLike}`。
  - 主动拒绝空指针、零宽度、非整 warp thread layout、`K != N` 和 partial
    column job，避免静默算错。
- `clients/qwen36/rmsnorm_sops.cu`
  - 注册 input norm、post-attention norm、final norm。
  - 使用 `WeightSource::DenseWeight`、`DirectiveType::RowStripe1D`。
  - q/k id 和 weight role 仅预留，没有错误注册为 5120 宽度 SOP。

### 2.3 通用整行归约切分

- 新增 `DirectiveType::RowStripe1D`，保留已有枚举值不变。
- `DirectiveTileColDim/DirectiveTileColCount` 让归约 job 的 column tile 覆盖完整
  logical width；5120 宽度只有一个 column owner。
- tile count、decoder、stage scoreboard 均走 directive 参数。
- scheduler 实现中没有 `qwen` 型号分支。

主要文件：

- `include/buffer_types.cuh`
- `include/scheduler_daemons.cuh`
- `src/scheduler_daemons.cu`
- `tests/sop_test.cu`

### 2.4 NormLike descriptor

- `include/tapid/worker_op.cuh` 新增 `KernelDimRule::NormLike`。
- rows 保持输入 M；width 来自 `NormParams.vector_width`，为零才回退输入宽度。
- 不再错误读取 `KernelParams` union 的 GEMM 字段来推导 RMSNorm 宽度。
- `tests/workerop_test.cu` 有 5120 和 fallback rule-table 检查。

### 2.5 DenseWeight 第一版真实路径

已实现的路径是：

`adapter tensor key -> WeightRef -> host plan -> aligned device arena/table -> Job.wt[0]`

主要内容：

- 新增逻辑 role：input/post-attention/query/key/final norm。
- 新增 `(layer, role)` 直接索引 `DenseWeightTable`，final norm 使用 model-global
  layer slot。
- public `tapid/weights.cuh` 提供 host tensor set 和规划器。
- 校验 device mask、F32、rank/shape/nbytes、重复 WeightRef、容量和 256B 对齐。
- `DeviceAgent` 分配稳定的 `WeightPool`/descriptor table，并上传精确大小 arena。
- `DeviceConfig` 暴露稳定 device 指针。
- JobIssuer 按 SOP 的 `weight_role_id` 解析权重，校验 bounds/dtype/NormLike shape，
  然后盖章到 `Job.wt[0]`。
- `ModelManifest` 增加可选 `DenseWeightSet`，`TapidRuntime::load_model` 在 program
  发布前安装权重。

主要文件：

- `include/tapid/weights.cuh`
- `include/data_substrate.cuh`
- `include/device_agent.cuh`
- `src/device_agent.cu`
- `include/host_scheduler.cuh`
- `src/host_scheduler.cu`
- `include/tapid/runtime_api.cuh`
- `src/tapid/tapid_runtime.cu`
- `src/scheduler_daemons.cu`

DenseWeight 目前明确为冷加载第一版：已有运行态或已经进入过一次 dense device
安装后，拒绝第二次 dense load。host-only 校验失败可修正后重试；一旦可能发生
部分 device 修改，失败后必须重启 scheduler。这样没有把尚未实现的跨设备
weights+program 原子事务伪装成安全热重载。

### 2.6 Python 协议镜像与 ABI

- `StageDirective` 保持 20 字节。
- 原保留字节改名为 `weight_role_id`，没有扩大 wire payload。
- Python 镜像补齐 RowStripe1D、Qwen RMSNorm 和 WeightRole。
- public WorkerOP registry cap 提升并公开为 128；既有 FuncType 值保持不变。

### 2.7 参考和测试

- `scripts/qwen36/rmsnorm_reference.py`
  - NumPy F32 输入/输出，float64 mean-square 累加 oracle。
- `python/tests/test_qwen36_profile.py`
  - 模型指纹、tensor key、q/k 层约束、冻结 dump name、5120 oracle。
  - 已在本机 `torch 2.12.0+cpu` 对照
    `torch.nn.functional.rms_norm`，指定容差内通过。
- `tests/qwen36_client_test.cu`
  - CPU runtime gate：注册、descriptor、SOP 和 DenseWeight plan。
  - 构建仍需要 nvcc，但运行不启动 GPU。
- `tests/qwen36_rmsnorm_gpu_test.cu`
  - 待 GPU 使用；调用真实注册的 WorkerBody，对 `37 x 5120` F32 输入和 CPU
    double-accumulation oracle 做 atol/rtol 比较。
- `clients/qwen36/README.md`
  - 记录目标、命令和明确限制。
- `worklog.txt`
  - 按时间追加已经成功的动作和未完成边界。

## 3. 当前已经取得的证据

以下是 2026-08-05 本机真实执行结果：

| 门禁 | 结果 | 证据类别 |
|---|---:|---|
| `python python/tests/test_protocol_abi.py` | 6/6 PASS | CPU/Python |
| `python python/tests/test_qwen36_profile.py` | 7/7 PASS | CPU/NumPy/PyTorch |
| `python python/tests/test_qwen36_source_contracts.py` | 5/5 PASS | 源码架构契约 |
| SDK boundary lint + `clients/qwen36` | PASS | SDK include 边界 |
| Phase 5a Step 3 source contracts | PASS | 既有回归源码门禁 |
| Phase 5a Step 4 source contracts | PASS | 既有回归源码门禁 |
| Phase 5a Step 4.5 source contracts | PASS | 既有回归源码门禁 |
| `git diff --check` | PASS | whitespace；只有 LF/CRLF 提示 |

合计的新增本地 Python/source 检查为 18/18 PASS。

## 4. 正在做、尚未闭环

1. **CUDA 编译门禁未闭环。** 本机无 nvcc；Docker daemon 可用，但 Docker
   Hub、NVIDIA NGC 和 DaoCloud CUDA mirror 均在拉取阶段网络超时。因此当前
   不能声称任一新增 `.cu` 已编译。
2. **GLM-5.2 审查未闭环。** 本机 Claude Code 已真实显式调用
   `GLM-5.2 + effort=max`，JSON modelUsage 能确认实际模型；但此前长开发/审查
   请求多次回合耗尽或超时，没有形成可接受的补丁或审查正文。
3. **Makefile 构建图仍需由 nvcc 证明。** 已增加
   `qwen36-client-test`/`qwen36-rmsnorm-gpu-test` target 和 Docker 构建项，但
   当前只有静态审阅，没有成功 CUDA compile 证据。
4. **DenseWeight 跨设备事务仅做了冷加载约束。** 真正的原子 live reload 仍需
   weights/program prepare+commit/rollback 协议。
5. **尚未把 Qwen 客户端 TU 变成完整可加载的生产模型二进制。** 当前它进入测试
   target；没有 Qwen 64 层 layer-shape、manifest 构造器或 vLLM adapter。

## 5. 明确没有完成、不可对外宣称

- 没有 CUDA compile 成功证据。
- 没有 GPU RMSNorm 数值证据、吞吐或延迟数据。
- 没有 BF16 kernel；当前 kernel 和 DenseWeight slice 是 F32。
- 没有读取真实 safetensors tensor bytes；Python 目前只做 profile/index key 绑定。
- 没有 q/k norm 的 attention reshape/layout 实现。
- 没有 Dense GEMM、linear attention、full attention、KV cache、sampler 或完整 64 层图。
- 没有完整 Qwen3.6-27B 推理，更没有 vLLM 可用后端。
- 没有 Ray 集成。Ray 如果需要，应位于 vLLM 的多进程/多节点 placement/control
  plane，而不是侵入 RMSNorm TU 或通用 scheduler tiling。
- `WEIGHT_POOL_CAP_BYTES` 仍沿用现有工程的容量上限；它不代表 27B 全量权重已能
  装入或分片。

## 6. 下一步顺序

### P0：先把首个切片验收完整

1. GLM-5.2 做一次严格只读审查，优先找会导致编译失败、ABI 破坏或 GPU 错算的
   问题；有高置信问题才修改。
2. 获得 nvcc 后执行 compile-only：

   ```bash
   make qwen36-client-test qwen36-rmsnorm-gpu-test
   ```

3. 运行 CPU-only CUDA 注册/规划 binary：

   ```bash
   ./build/qwen36_client_test
   ```

4. 修复所有编译和注册问题，复跑 18/18、SDK lint、Phase 5a 回归和
   `git diff --check`。

### P1：有 GPU 后的数值门禁

1. 构建适合目标 GPU 的 architecture，例如 `ARCH=sm_80` 或按实际卡调整。
2. 运行：

   ```bash
   ./build/qwen36_rmsnorm_gpu_test
   ```

3. 保存 GPU 型号、driver/runtime、编译 arch、max_abs/max_rel 和完整 stdout。
4. 再补极端输入：零向量、大/小幅值、非 128 整行数、不同 row 数。
5. GPU correctness 通过前不做性能结论。

### P2：第二个真实 kernel 和模型接入

1. 决定 BF16 策略：native BF16 RMSNorm 或显式 adapter conversion；不能静默把
   官方 BF16 checkpoint 当 F32。
2. 实现 safetensors/vLLM adapter：tensor name/file format 留在 adapter，core 只收
   逻辑 WeightRef 和 host buffer。
3. 增加 Qwen layer-shape/manifest，使 input/post/final norm 真正进入 program。
4. 正确加入 q/k width=256 的 attention layout 后再注册 q/k norm SOP。
5. 第二个 kernel 做 descriptor-driven Dense GEMM，覆盖 router/QKV/O/MLP/lm_head
   的公共计算主体。
6. 然后再扩完整 attention、linear attention、KV cache 和 sampling。

### P3：vLLM / 分布式

1. 先做单机单卡 vLLM backend/adapter，明确 tensor、stream、lifetime 和 fallback
   边界。
2. 再做 tensor parallel / pipeline parallel；底层 TAPID 负责 kernel、buffer、通信
   和同步机制，上层 vLLM 负责 engine/request lifecycle。
3. 只有需要多节点或 vLLM 对应 executor 时才接 Ray；Ray 是部署和控制平面，不是
   RMSNorm 正确性的依赖。

## 7. 工作树保护要求

以下两个未跟踪文件属于用户，不能修改、删除、移动或纳入本任务清理：

- `doc/architecture/phase5_engine/phase5a/ARCHITECTURE_GRAPHS.md`
- `doc/architecture/phase5_engine/phase5a/ARCHITECTURE_GRAPHS.zh.md`

禁止执行 `git reset --hard`、`git clean`、`git checkout --` 或其他覆盖现有工作树的
操作。不要提交 commit，除非用户另行明确授权。成功动作只追加到 `worklog.txt`，
不要重写历史。

## 8. 交给 GLM-5.2 的执行协议

将本节连同整份文档交给 GLM-5.2。实际运行必须显式固定模型和 effort，例如：

```powershell
$task = Get-Content -Raw -Encoding UTF8 .\HANDOFF_QWEN36_RMSNORM.md
claude --model GLM-5.2 --effort max -p --output-format json `
  --max-turns 30 --no-session-persistence $task
```

GLM-5.2 的任务：

1. 先读本交接、`worklog.txt` 和当前 `git status/diff`，不要假定文档结论一定正确。
2. 以 code review 为第一优先级；重点检查下面九组问题：
   - 新增 C++/CUDA 是否能通过 nvcc：include、namespace、host/device qualifier、
     aggregate 初始化、RDC/device function pointer、Makefile link/dlink。
   - RMSNorm warp collective 是否在所有 lane 上安全：full mask、blockDim、n_warps、
     row 循环、stride、partial column、边界和数值误差。
   - RowStripe1D 是否贯穿 tile count、decoder、scoreboard expected/finished 和
     `ControlDispatch`，是否会产生零 job、重复 job 或 barrier 死锁。
   - DenseWeight slot/index/shape/dtype/bounds/align/device_mask 是否正确。
   - DenseWeight arena/table/pool 的 CUDA 错误处理、旧 arena 生命周期、部分设备
     失败、冷加载保护和 scheduler 初始化前置条件。
   - `StageDirective` 20B ABI、枚举既有值、registry cap 和 Python pack/unpack 是否
     向后兼容。
   - Qwen3.6 官方 profile/tensor key、full-attention 层和 q/k width=256 是否准确。
   - 新测试是否真的覆盖其名字声称的行为，是否存在“源码字符串测试通过但实现
     仍错误”的情况。
   - 是否有任何文档或代码把 F32 slice、compile-only、GPU test、完整 vLLM 后端
     混为一谈。
3. 发现 P0/P1 且证据充分的问题时可以直接修改；保持最小改动，不扩展到 Dense
   GEMM、完整 Qwen 或 Ray。
4. 能运行的门禁全部运行；不能运行的要记录准确阻塞，绝不能把静态检查写成编译
   成功，也不能把无 GPU 写成 GPU PASS。
5. 每个成功动作按时间追加到 `worklog.txt`；不得记录密钥。
6. 无论是否修改代码，都必须在仓库根目录生成 `GLM52_HANDOFF.md`。

`GLM52_HANDOFF.md` 必须包含以下固定章节：

1. **实际执行身份**：Claude Code 版本、显式 model、effort；只记录安全字段。
2. **读取的基线**：HEAD、`git status --short`、审查文件范围。
3. **审查发现**：按 P0/P1/P2/P3 排序，每条包含 `GLM-FINDING-xxx`、文件、精确
   行号、触发条件、影响、证据；没有发现也要写“无”，不能省略。
4. **GLM 做的修改**：按 `GLM-FIX-xxx` 列出精确文件和目的；若未修改明确写无。
5. **验证矩阵**：每个命令、exit code、PASS/FAIL/BLOCKED、关键输出摘要和证据
   类型（source/CPU/CUDA compile/GPU runtime）。
6. **CUDA/GPU 事实边界**：明确 nvcc 是否真实执行、GPU 是否真实执行。
7. **仍未解决的风险**：尤其是 DenseWeight 事务、BF16、真实 checkpoint、生产
   binary/vLLM 边界。
8. **给 Codex 的验收清单**：列出 Codex 下一轮必须逐项复查的文件、finding、fix
   和命令。
9. **最终工作树**：完整 `git status --short`、`git diff --stat`，以及“本轮由 GLM
   实际修改的文件”单独列表。

另外生成 `GLM52_REVIEW_PACKET.txt`，使用纯文本、每项一行，至少包含：

```text
BASELINE_HEAD=cf12896
MODEL=GLM-5.2
EFFORT=max
FILES_CHANGED_BY_GLM=<逗号分隔；无则 NONE>
P0_COUNT=<数字>
P1_COUNT=<数字>
CUDA_COMPILE=<PASS|FAIL|BLOCKED>
GPU_RUNTIME=<PASS|FAIL|BLOCKED>
CPU_SOURCE_GATES=<摘要>
HANDOFF=GLM52_HANDOFF.md
```

这两个 GLM 输出文件和它留下的工作树，就是下一轮交给 Codex 监督验收的输入。

## 9. Codex 对第一次 GLM-5.2 产出的验收

验收时间：2026-08-05 13:13:53 +08:00。

### 9.1 可以接受的部分

1. `GLM52_HANDOFF.md` 和 `GLM52_REVIEW_PACKET.txt` 均按合同生成，字段完整。
2. 文件时间戳、`git status` 和 diff stat 证明 GLM 没有改源码；只追加
   `worklog.txt` 并新增两个审查输出文件。
3. Codex 独立复跑以下门禁，结果与 GLM 一致：
   - protocol ABI 6/6；
   - Qwen profile/oracle 7/7；
   - Qwen source contracts 5/5；
   - SDK boundary lint（含 `clients/qwen36`）通过；
   - Phase 5a Step 3/4/4.5 source contracts 通过；
   - `git diff --check` 通过，仅 LF/CRLF 提示。
4. CUDA compile 和 GPU runtime 仍为 BLOCKED；GLM 没有把静态审查冒充编译或
   GPU 证据。

### 9.2 不接受或需要更正的 GLM 结论

1. **驳回 GLM-FINDING-P2-001。** `for (col = lane; col < N; col += 32)` 对任意
   正整数 N 都由 lane 0..31 恰好覆盖 `[0,N)` 一次；非 32 倍宽度不会漏列，也
   不会越界。Codex 已对宽度 1..257 做穷举 coverage 检查。当前无需加入
   `N % warpSize == 0` 限制；加入反而会无理由拒绝合法宽度。
2. **更正 slot 算术。** FinalNorm 的 role id 是 15，model-global layer slot 是 64，
   因而 slot=`64*32+15=2063`，不是 GLM 文档写的 2079。2079 是 global layer
   配 role 31 时的表中最大 slot。实现代码没有错，错的是 GLM 的说明。
3. **“未发现 P0/P1”不能作为最终结论。** 没有 nvcc/GPU 时只能说明静态审查未
   发现；Codex 继续审查后发现下列高优先级问题。
4. `GLM52_HANDOFF.md` 保留为原始审查证据，不直接修改；更正统一记录在本主
   handoff 和追加式 `worklog.txt` 中。

## 10. Codex 新发现的高优先级问题

### CODEX-P1-001：运行中的 persistent kernel 之后调用 `cudaMalloc`

位置：

- `src/host_scheduler.cu:195-205`：`LaunchAll()` 先启动 non-blocking stream 上的
  persistent kernels；
- `src/device_agent.cu:978`：之后的 DenseWeight install 调用同步 `cudaMalloc`。

触发：正常的 `Initialize -> LaunchAll -> TapidRuntime::load_model(dense_weights)`
路径。

风险：NVIDIA CUDA Programming Guide 把 device memory allocation 明确列为
implicit synchronization 操作。常驻 kernel 不结束时，传统 `cudaMalloc` 可能等待
已有 device work，导致第一次真实 DenseWeight load 卡死。当前没有 GPU，所以这
是由官方语义和调用顺序支持的高置信 P1，仍需 GPU watchdog 证实，不能写成已经
观察到的实机死锁。

官方依据：

- https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/03-advanced/advanced-host-programming.html#implicit-synchronization

### CODEX-P1-002：DenseWeight DMA 完成与 program 发布缺少明确顺序

位置：`src/device_agent.cu:989-1017`。

`DenseWeightHostTensor.data` 没有要求 pinned memory；`host_table`/`host_pool` 是
pageable 栈对象。当前使用未指定 stream 的 `cudaMemcpy`，随后立即进入
`set_program` 的 mapped host-command 路径。NVIDIA Runtime API 明确说明 pageable
H2D copy 可能在数据只进入 staging memory 后返回，最终 DMA 尚未完成。由于 daemon
运行在 `cudaStreamNonBlocking` stream，当前没有 event/stream dependency 明确保证
device 在 program 可执行前看见完整 arena/table/pool。

官方依据：

- https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/api-sync-behavior.html
- https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html

### CODEX-P1-003：冷加载保护可以被绕过

位置：

- `src/tapid/tapid_runtime.cu:56-62`；
- `include/tapid/runtime_api.cuh:212`。

当前 guard 只在“这一次 manifest 的 dense tensor 数量非零”时检查，而且状态保存在
某一个 `TapidRuntime` facade 对象里。因此：

1. dense model 成功或失败后，再传一个空 `DenseWeightSet` 的 manifest，会绕过
   guard 并发布另一个 program，继续看到旧/部分权重；
2. 针对同一 `HostScheduler` 新建另一个 `TapidRuntime`，其布尔值重新为 false，也
   可再次进入 dense install；
3. 保护不是 scheduler/device 生命周期事实，和文档声称的“重启 scheduler 才能
   重试”不完全一致。

### CODEX-P1-004：Qwen profile 并未验证它声称的完整指纹

位置：`python/tapid/qwen36.py:67-102`。

当前只验证 full-attention 层的位置，没有验证其余 48 层必须是
`linear_attention`；同时保存了 `torch_dtype` 却没有要求为 `bfloat16`。Codex 已
实际构造两份错误 config：`dtype=float32` 和第 0 层类型
`unsupported_attention`，两者都被 `Qwen36Profile.from_config()` 接受。这与模块
“固定 Qwen3.6-27B 完整指纹”的合同不一致。

### CODEX-P2-001：现有 GPU harness 只测 WorkerBody 微内核

`tests/qwen36_rmsnorm_gpu_test.cu` 绕过了 `TapidRuntime`、DenseWeight install、
RowStripe1D JobIssuer 和 scoreboard。它对 kernel 数值有价值，但即便通过，也不能
证明前述 loader/调度链路可用。后续 GPU 验收必须增加第二个 full-path watchdog
用例。

## 11. 下一轮长任务包（交给 GLM-5.2 实施）

本轮允许 GLM 做长任务并直接修改代码，但范围固定为“关闭第一个 RMSNorm 垂直
切片的本地设计缺口”，不要扩展到 Dense GEMM、完整 Qwen、vLLM 或 Ray。

### 11.1 必须完成的代码任务

1. **修复 profile 严格校验。**
   - 明确要求 `torch_dtype == "bfloat16"`；
   - 精确要求 64 项 layer pattern：`i % 4 == 3` 为 `full_attention`，其余为
     `linear_attention`；
   - 新增 wrong dtype、未知 layer type、错误 full/linear 位置测试；
   - 保持官方 outer/inner config 兼容。
2. **设计并实现 persistent-kernel-safe DenseWeight upload。**
   - 不得在 `LaunchAll` 后继续使用可能 device-wide implicit sync 的传统
     `cudaMalloc`；
   - 优先考虑在 daemon 启动前完成 allocation，或使用 CUDA 12.3 可用的 dedicated
     non-blocking upload stream + stream-ordered allocator；必须解释选择；
   - tensor bytes、descriptor table、WeightPool metadata 必须在同一明确顺序域中
     发布；在 `set_program` 前必须有可证明的 completion；
   - 每个 CUDA API 都检查 error；失败时不得把 host state 标为 Ready；
   - 不得使用 `cudaDeviceSynchronize()` 等会等待 persistent kernel 的全设备同步；
   - 正确处理新 arena 清理和旧 arena 生命周期。
3. **把 cold-load 状态移到 scheduler 生命周期。**
   - 同一 `HostScheduler` 上新建 facade 不能绕过；
   - dense install 一旦开始，后续空/非空 manifest 都不能用另一 program 复用旧或
     部分权重；
   - host validation 失败且尚未 device mutation 时仍可修正后重试；
   - device mutation 开始后的失败进入明确 Poisoned/RestartRequired 状态；
   - 并发 load 至少要原子拒绝，不能两个 facade 同时通过检查；
   - 不破坏现有不带 DenseWeight 的 Phase 5a runtime tests，除非有明确且记录的
     API 合同调整。
4. **补测试和源码合同。**
   - profile 新增负例必须 CPU 可执行；
   - 增加 source/host contract，证明传统 `cudaMalloc` 已离开 post-launch dense
     install 路径、存在 explicit upload completion、状态属于 HostScheduler；
   - 增加非 32 倍 width lane coverage 的 CPU/host 证明，防止重新引入 GLM 的错误
     guard；
   - 准备一个有 GPU 后运行的 full-path DenseWeight+TapidRuntime watchdog test，
     与 WorkerBody micro test 分开报告；
   - 测试名字和证据类别必须诚实。
5. **同步文档。**
   - 更新 `clients/qwen36/README.md` 和本 handoff 中已被修复/仍阻塞的边界；
   - 每个成功动作追加到 `worklog.txt`；
   - 不修改 `GLM52_HANDOFF.md`，它是第一次审查的原始证据。

### 11.2 本地验收要求

必须运行并记录：

```text
python python/tests/test_protocol_abi.py
python python/tests/test_qwen36_profile.py
python python/tests/test_qwen36_source_contracts.py
SDK boundary lint --extra-dropin-dir clients/qwen36
Phase 5a Step 3/4/4.5 source contracts
git diff --check
```

若能取得 nvcc，再执行：

```text
make qwen36-client-test qwen36-rmsnorm-gpu-test
./build/qwen36_client_test
```

本机无 GPU 时不得运行或声称 GPU PASS。CUDA 镜像拉取最多做两种来源、每次有界
超时；失败后记录 BLOCKED，不要反复消耗时间。

### 11.3 长任务输出合同

GLM 完成后必须新增：

- `GLM52_LONG_RUN_HANDOFF.md`
- `GLM52_LONG_RUN_PACKET.txt`

handoff 必须包含：

1. 实际 model/effort 和安全 modelUsage 证据；
2. 修改前 HEAD/status；
3. 对 CODEX-P1-001..004、CODEX-P2-001 的逐项处置；
4. 每个修改文件和关键行；
5. 所有命令、exit code、关键输出、证据类别；
6. 没有 nvcc/GPU 时的准确 BLOCKED 边界；
7. 仍未解决的风险；
8. 给 Codex 的逐项验收清单；
9. 本轮 GLM 实际修改文件列表和最终 status/diff stat。

packet 至少包含：

```text
BASELINE_HEAD=cf12896a6e9012d56fb660a9c97a5af95bc1f202
MODEL=GLM-5.2
EFFORT=max
TASK=QWEN36_RMSNORM_LONG_RUN_1
FILES_CHANGED_BY_GLM=<逗号分隔>
CODEX_P1_001=<FIXED|PARTIAL|BLOCKED>
CODEX_P1_002=<FIXED|PARTIAL|BLOCKED>
CODEX_P1_003=<FIXED|PARTIAL|BLOCKED>
CODEX_P1_004=<FIXED|PARTIAL|BLOCKED>
CODEX_P2_001=<PREPARED|BLOCKED>
CUDA_COMPILE=<PASS|FAIL|BLOCKED>
GPU_RUNTIME=BLOCKED
CPU_SOURCE_GATES=<摘要>
HANDOFF=GLM52_LONG_RUN_HANDOFF.md
```

### 11.4 工作树保护

- 禁止 `git reset --hard`、`git clean`、`git checkout --`、commit。
- 不得修改/删除两个用户架构图文件。
- 保留现有 Codex 和第一次 GLM 的所有未提交工作。
- 不输出任何 key/token/完整环境变量。

## 12. Codex 对长任务第 1 轮的验收与返工合同

验收时间：2026-08-05 13:40:17 +08:00。

### 12.1 执行事实

1. Claude Code 2.1.144 以显式 `model=GLM-5.2`、`effort=max`、
   `permission-mode=acceptEdits` 执行了约 875 秒；安全 JSON 的 `modelUsage`
   确认为 `GLM-5.2`。
2. 进程在第 81 轮返回 `error_max_turns`，所以本轮不是完整交付；没有生成合同要求的
   `GLM52_LONG_RUN_HANDOFF.md` 和 `GLM52_LONG_RUN_PACKET.txt`。
3. 它留下了 profile、DenseWeight 上传/状态、source contracts、GPU watchdog 和
   Makefile 改动。Codex 不因进程中止而回滚这些改动，而是逐项验收后继续返工。

### 12.2 已接受的部分

1. `python/tapid/qwen36.py` 已严格要求 BF16，并逐层验证 64 层
   `linear_attention/full_attention` 模式。
2. `python/tests/test_qwen36_profile.py` 新增 wrong dtype、未知层类型、错误位置负例，
   当前 11/11 通过。
3. 非 32 倍宽度的 lane coverage 测试固定了正确事实，没有加入错误的
   `N % warpSize == 0` guard。
4. dedicated non-blocking upload stream、`cudaMallocAsync`、同 stream 的 tensor/table/
   pool copy 和 completion event 是正确的总体方向，但当前错误路径尚未闭合，不能标记
   CODEX-P1-001/P1-002 已完成。

### 12.3 必须修复的问题

1. **P0 编译错误：** `src/host_scheduler.cu` 使用了不存在的
   `DenseLoadStateSnapshot`；仓库中只有这一处引用。必须改成真实声明的类型并增加能
   防止此类错误的合同/编译证据。
2. **P1 completion 错误被吞掉：** `HostScheduler::InstallDenseWeights` 对
   `cudaSetDevice` 和 `cudaEventSynchronize` 的返回值完全不检查，随后无条件把状态写成
   `Installed`。任一失败必须返回错误并进入 `Poisoned`，绝不能发布成功状态。
3. **P1 CUDA 清理错误未检查：** `DeviceAgent::InstallDenseWeights` 的多个
   `cudaFreeAsync` 返回值被忽略。该函数内每个 CUDA API 都要检查；清理失败时保留原始
   错误并追加 cleanup 失败信息，scheduler 仍必须 Poisoned。
4. **P1 并发空 manifest 仍可穿过：** CAS 只在非空 DenseWeight install 内发生；一个
   空 manifest 可与另一个 facade 的 dense load 并发进入 `set_program`。需要
   HostScheduler 生命周期的 model-load gate（原子 try-begin/end 或等价机制），在所有
   host-only 验证完成后、任何 device mutation/program publish 前获取；空/非空并发
   loser 都必须原子拒绝。无 DenseWeight 的既有顺序加载语义仍要保留。
5. **P1 program 发布失败状态不正确：** DenseWeight 已完成 device mutation 后，若
   `set_program` timeout/ack 失败，当前仍显示 `Installed`。此时必须标记
   `Poisoned/RestartRequired`；所有返回路径必须释放 model-load gate。
6. **P2 source contract 误报：** 当前测试在整个 `device_agent.cu` 搜索
   `cudaDeviceSynchronize()`，会把正常 shutdown 路径误判成 post-launch install；应只
   提取/检查 `DeviceAgent::InstallDenseWeights` 函数体。测试应验证语义，不应依赖无关
   注释或过窄空格格式。
7. **P2 watchdog 名不副实：** `qwen36_fullpath_watchdog_gpu_test.cu` 的注释声称
   feed/gather，实际只 load_model 和检查 cold-load；它还复用了通用
   `TestLinearLayer` id、只把权重放到 logical device 0、缺少 `<cstdlib>`，因此不能
   证明多设备路由后的真实 RMSNorm 数据路径。
8. `.PHONY` 和 Docker compile-only 清单没有纳入新的 full-path target；输出合同也未
   生成。

### 12.4 交给 GLM-5.2 的聚焦长任务（LONG_RUN_2）

只修复 12.3，不扩展到 GEMM、完整 64 层推理、vLLM 或 Ray。实现必须满足：

1. 修复未定义类型；为 scheduler 增加清晰的 model-load gate API/RAII 等价物，保证
   同一 scheduler 上多个 facade 的空/非空并发 load 只能有一个进入 device/program
   mutation。host-only 验证失败仍可重试；dense device mutation 后的任何失败都
   Poisoned；成功后 Installed；现有无 dense 单次测试不受影响。
2. 检查 DenseWeight upload 路径中的每个 CUDA 返回值，包括 per-device
   `cudaSetDevice`、`cudaEventSynchronize` 和 `cudaFreeAsync` cleanup。不得引入
   `cudaDeviceSynchronize` 到 install 路径。
3. source contracts 必须把断言范围收窄到真实函数体，并新增：未定义类型不会复发、
   completion 失败会 Poisoned、model-load gate 在 runtime 中成对 begin/end、
   set_program 失败后的 poison 路径。
4. 把 watchdog 变成真实数值 full path：使用独立冻结的 Qwen layer-shape id；为所有
   logical devices 复制所需权重；通过 `TapidRuntime::feed/gather` 跑一行宽度 5120 的
   RMSNorm pipeline；检查前 5120 项 against CPU float64 oracle，并检查 handle、
   gather 与 TokenId sidecar。若 body 和 terminal 都执行 RMSNorm，oracle 必须按实际
   两步计算。设备数不足 `N_DEVICES` 时诚实 SKIP，不能用重复 physical id 伪造多卡。
5. watchdog 继续覆盖：同一 facade 的空 follow-up 拒绝，以及新建 facade 也不能绕过
   Installed 状态。增加 `<cstdlib>`；将 target 加入 `.PHONY` 和 Docker
   compile-only 构建，不在无 GPU Docker 阶段运行它。
6. 运行 11.2 的全部本地门禁。当前机器无 nvcc/GPU 时 CUDA compile、GPU runtime
   继续写 BLOCKED，绝不能写 PASS。
7. 每个经验证成功的动作追加 `worklog.txt`；本轮必须生成
   `GLM52_LONG_RUN_HANDOFF.md` 和 `GLM52_LONG_RUN_PACKET.txt`，packet 中
   `TASK=QWEN36_RMSNORM_LONG_RUN_2`。明确列出本轮实际修改文件、逐命令 exit code、
   剩余风险和 Codex 验收清单。

### 12.5 保护规则

- 不得修改 `GLM52_HANDOFF.md`、`GLM52_REVIEW_PACKET.txt`，它们是第一轮证据。
- 不得修改/删除两个用户架构图文件。
- 禁止 reset、clean、checkout 覆盖、commit；保留整个现有工作树。
- 不输出任何密钥或完整环境变量。

## 13. LONG_RUN_2 最终验收与下一步

验收时间：2026-08-05 14:16:07 +08:00。

### 13.1 GLM-5.2 本轮实际结果

1. 第二轮仍显式使用 `GLM-5.2`、`effort=max`；安全 JSON 的 `modelUsage` 确认
   实际模型为 GLM-5.2。
2. 进程运行约 834 秒，在第 61 轮返回 `error_max_turns`。它修改了
   `include/host_scheduler.cuh`、`src/host_scheduler.cu`、
   `src/device_agent.cu`、`src/tapid/tapid_runtime.cu`，但没有修改 watchdog/
   source contracts/Dockerfile，也没有生成 `GLM52_LONG_RUN_HANDOFF.md` 或
   `GLM52_LONG_RUN_PACKET.txt`。因此 GLM 本轮仍不是完整交付。
3. Codex 验收发现该中止快照含新的 P0/P1：`HostScheduler` 类末尾的 `};` 被漏掉；
   空 DenseWeight manifest 仍未获取 mutex；无 DenseWeight 的 `set_program` 失败反而
   会无条件 Poison DenseWeight 状态。上述 GLM 状态机实现未被直接接受。

### 13.2 Codex 接管后完成的修复

1. **CODEX-P1-001/P1-002（本地设计关闭，待 GPU 证明）：**
   - DenseWeight arena 使用 dedicated `cudaStreamNonBlocking` 上的
     `cudaMallocAsync`，不在 post-`LaunchAll` install 中调用传统 `cudaMalloc`；
   - tensor bytes、descriptor table、WeightPool metadata 在同一 upload stream 排序；
   - program publish 前逐设备检查 `cudaSetDevice` 和 `cudaEventSynchronize`；
   - install 内所有 `cudaFreeAsync` cleanup 都检查返回值并保留 primary error；
   - install 函数体不调用 `cudaDeviceSynchronize`。shutdown 在 persistent kernel
     停止后的同步不属于该禁止范围。
2. **CODEX-P1-003（本地设计关闭，待并发 GPU/运行时证明）：**
   - `HostScheduler` 持有 persistent `DenseLoadState` 与 transient
     `model_load_in_progress_`；
   - 所有 manifest（空或非空）在 host-only 验证后通过 CAS 抢同一个 model-load
     gate，并持有到 `set_program` 结束；并发 loser fail-fast；
   - host validation 失败仍为 Idle、可修正重试；device mutation 后 CUDA 失败为
     Poisoned；dense 权重完成但 program publish 失败也 Poisoned；
   - program-only publish 失败只释放 transient gate，不错误 Poison DenseWeight；
   - Installed/Poisoned 状态属于 scheduler，新建 `TapidRuntime` facade 不能绕过。
3. **CODEX-P1-004：** Qwen profile 精确要求 BF16 和 64 层完整 attention pattern；
   wrong dtype、未知类型和错误位置均有 CPU 负例。
4. **CODEX-P2-001：** `tests/qwen36_fullpath_watchdog_gpu_test.cu` 现在是真实待 GPU
   数值 watchdog：
   - 冻结独立 layer-shape id `0x0102`；
   - InputNorm(layer 0) 与 FinalNorm(global) 两个权重复制到全部 3 个 logical devices；
   - 实际调用 `load_model -> feed -> gather`，对前 5120 项比较两次 RMSNorm 的
     float64 CPU oracle，并检查 TokenId；
   - 同时检查 same-facade 和 fresh-facade 的 program-only follow-up 都被拒绝；
   - 少于 `N_DEVICES=3` 张不同可见 GPU 时诚实 SKIP，不用重复 physical id 伪造多卡。
5. Makefile `.PHONY`、full-path build rule、Docker compile-only 清单和
   `clients/qwen36/README.md` 已同步。Docker build 阶段只编译 watchdog，不在无 GPU
   镜像构建时运行它。

### 13.3 最终本地验证矩阵

| 门禁 | 结果 | 证据类别 |
|---|---:|---|
| `python python/tests/test_protocol_abi.py` | 6/6 PASS | CPU/Python ABI |
| `python python/tests/test_qwen36_profile.py` | 11/11 PASS | CPU/profile/oracle |
| `python python/tests/test_qwen36_source_contracts.py` | 9/9 PASS | source contract |
| Python `py_compile`（Qwen/profile/contracts/protocol） | PASS | Python syntax |
| SDK boundary lint + `clients/qwen36` | PASS | source boundary |
| Phase 5a Step 3 source contracts | PASS | source contract |
| Phase 5a Step 4 source contracts | PASS | source contract |
| Phase 5a Step 4.5 source contracts | ALL PASS | source contract |
| `git diff --check` | PASS | whitespace；仅 LF/CRLF 提示 |
| nvcc CUDA compile | BLOCKED | 本机无 nvcc/clang/g++ |
| Docker CUDA compile | BLOCKED | CUDA base manifest 访问被 Docker Hub 连接中断 |
| GPU WorkerBody/full-path runtime | BLOCKED | 本机无 GPU |

四个 `.sh` 文件在 Windows 工作树是 CRLF；直接交给 WSL bash 会在
`set -o pipefail` 处失败。最终 PASS 是用 Git Bash 将每个脚本复制到 `mktemp`、仅对
临时副本执行 `dos2unix` 后运行所得；仓库脚本和用户文件没有被改写。

### 13.4 有 GPU 后的下一步（当前最高优先级）

在至少 3 张可见 GPU、CUDA 12.3+ 的 Linux 节点执行：

```bash
make ARCH=sm_90 qwen36-client-test \
  qwen36-rmsnorm-gpu-test \
  qwen36-fullpath-watchdog-gpu-test
./build/qwen36_client_test
./build/qwen36_rmsnorm_gpu_test
timeout 120s ./build/qwen36_fullpath_watchdog_gpu_test 0 1 2
```

验收顺序：先 nvcc compile；再 client registration；再 WorkerBody 数值；最后 full-path
watchdog。full-path 必须非超时退出、全部 W0-W7 PASS，且不得把 SKIP 当 PASS。若
`cudaMallocAsync`、event wait、daemon progress 或 oracle 任一失败，保留完整 stdout/
stderr、GPU 型号、driver/runtime 版本和 exit code，再定位；没有这些 GPU 证据前，
CODEX-P1-001/P1-002/P1-003 只能写“本地设计和 source contracts 已关闭”，不能写
“GPU 已验证”。

### 13.5 后续功能路线（GPU watchdog 通过之后）

1. BF16 activation/weight WorkerOP 与 BF16 DenseWeight loader。
2. safetensors/vLLM adapter 把官方 checkpoint tensor 变成已校验的 `WeightRef` bundle。
3. descriptor-driven Dense GEMM（QKV/o_proj/router/MLP/lm_head 的共享主体）。
4. 完整 64 层 topology、q/k head-dim reshape、attention/linear-attention、KV cache、
   sampler。
5. vLLM worker/executor 接口；只有进入多进程/多节点资源编排时再接 Ray。当前 RMSNorm
   TU 与 DenseWeight loader 本身不依赖 Ray。

### 13.6 工作树与保护状态

- HEAD 仍为 `cf12896a6e9012d56fb660a9c97a5af95bc1f202`，未 commit、未 reset/clean。
- 两个用户架构图仍为 untracked，未修改、未删除。
- `GLM52_HANDOFF.md`、`GLM52_REVIEW_PACKET.txt` 保留为第一次 GLM 原始证据。
- LONG_RUN_2 因 max-turns 未生成其约定的两个 GLM 输出；本节是 Codex 的真实验收和
  后续执行依据，不冒充 GLM 完成交付。

## 14. 2026-08-06 接手状态快照

更新时间：2026-08-06 10:57:07 +08:00。

### 14.1 一句话结论

Phase 5a 的基础设施和 Qwen3.6-27B 第一个 F32 RMSNorm 垂直切片已经完成本地开发及
CPU/source-contract 验收；CUDA 编译、真实 GPU 运行、BF16、完整 64 层模型和 vLLM
后端均未完成。当前不能把项目描述为“Qwen3.6-27B 已跑通”，也不能把 source PASS
写成 GPU PASS。

### 14.2 已完成并可接手复用的内容

1. Qwen3.6-27B profile 已冻结：hidden size 5120、intermediate size 17408、64 层、
   head dim 256、RMSNorm epsilon 1e-6、BF16 checkpoint 要求和精确 attention pattern。
2. Qwen 客户端 ABI 已冻结：WorkerOP 64-95、首个 RMSNorm op=64、BlockClass 48-55、
   RMSNorm slice shape id=0x0102；实现保持在公开 `tapid/*.cuh` SDK 边界内。
3. F32 RMSNorm WorkerOP 与 input/post-attention/final SOP 已实现；q/k norm 没有错误地按
   hidden width 注册，后续需要单独按 head dim 256 接入。
4. DenseWeight 第一条真实路径已实现：校验、slot/role 映射、多设备规划、异步 HBM
   upload、completion event、scheduler 生命周期的 cold-load/model-load gate 和失败
   Poison 语义均有源码契约覆盖。
5. GPU 测试入口已经准备：客户端注册测试、WorkerBody RMSNorm 数值测试，以及真实
   `load_model -> feed -> gather` 的三卡 full-path watchdog。它们只是待执行测试，不是
   已有 GPU 通过证据。
6. 第一次 GLM 的 `GLM52_HANDOFF.md` 与 `GLM52_REVIEW_PACKET.txt` 只作为历史只读审查
   证据；两次 GLM 长任务都因 max-turns 中止，最终本地收口由 Codex 完成，不能冒充
   GLM 已完成长任务交付。

### 14.3 2026-08-06 当前复核结果

| 检查 | 当前结果 | 结论边界 |
|---|---:|---|
| `python python/tests/test_protocol_abi.py` | 6/6 PASS | Python/ABI |
| `python python/tests/test_qwen36_profile.py` | 11/11 PASS | CPU/profile/oracle |
| `python python/tests/test_qwen36_source_contracts.py` | 9/9 PASS | source contract |
| `git diff --check` | PASS | 仅 LF/CRLF 提示，无 whitespace error |
| CUDA/nvcc compile | 未执行 | 本机无 CUDA 编译器 |
| GPU runtime | 未执行 | 本机无 GPU |

HEAD 仍为 `cf12896a6e9012d56fb660a9c97a5af95bc1f202`，工作树仍保留本任务的未提交修改；
没有 reset、clean 或 commit。两个用户架构图仍为 untracked，必须继续保持不改、不删。

### 14.4 下一步执行顺序

#### A. 当前仍无 GPU 时

1. 保持现有 F32 垂直切片稳定，不把尚未编译的 CUDA 源码宣称为可用 binary。
2. 若能取得 CUDA 12.3+ Linux 编译环境，可先做 compile-only；记录 nvcc 版本、完整命令、
   exit code 和首个真实编译错误。Docker 镜像仍拉取失败时，只记录 BLOCKED，不反复将
   网络失败写成代码失败。
3. 不建议在第一条 GPU watchdog 通过前同时铺开 BF16、Dense GEMM 和完整 64 层；否则
   loader、调度与 kernel 的错误会混在一起，失去当前垂直切片的定位价值。

#### B. 有至少 3 张可见 GPU 后（最高优先级）

严格执行 13.4 的三项 build 和三项 runtime 命令，顺序为：nvcc compile、client
registration、WorkerBody 数值、full-path watchdog。`SKIP`、超时或缺卡都不是 PASS。
验收材料至少保存 GPU 型号、driver/runtime/nvcc 版本、命令、stdout/stderr 和 exit code。

#### C. GPU watchdog 全部通过后

1. 实现并验证 BF16 activation/weight WorkerOP 与 BF16 DenseWeight loader；保留 F32
   路径作为调试 oracle。
2. 增加 safetensors checkpoint adapter，把官方 Qwen tensor 名称、shape、dtype、layer
   类型和 device placement 转成经过校验的 `WeightRef` bundle。
3. 实现 descriptor-driven Dense GEMM，先共享覆盖 QKV、o_proj、router、MLP 和 lm_head，
   再接 q/k head-dim reshape、attention/linear-attention、KV cache 与 sampler。
4. 组装完整 64 层 topology，并建立逐层 dump/oracle 和端到端精度门禁；在此之前不要
   宣称完整 Qwen3.6-27B 推理可用。
5. 最后接 vLLM worker/executor，让 vLLM 负责请求、batch 和 engine 生命周期，TAPID
   负责底层 kernel、buffer、调度与通信。只有进入多进程或多节点资源编排时再接 Ray；
   RMSNorm、DenseWeight loader 和单进程 vLLM adapter 本身不依赖 Ray。

### 14.5 下一位接手者/GLM-5.2 的工作规则

1. 阅读顺序：本节 -> 第 13 节 -> `worklog.txt` -> 当前 `git status/diff`；不得只看
   `GLM52_HANDOFF.md` 就沿用其中已被 Codex 驳回的结论。
2. 使用 GLM-5.2 时必须显式固定 model=`GLM-5.2`、effort=`max`，一次下发边界清晰的
   完整长任务，让进程结束、失败、超时或主动请求输入时再验收；不要频繁轮询执行状态。
3. 每个真正成功且有证据的动作继续按时间追加到 `worklog.txt`；BLOCKED/FAIL 必须单列，
   不得混入成功动作。
4. 禁止 reset/clean/checkout 覆盖、擅自 commit、修改两个用户架构图，或输出任何密钥。
