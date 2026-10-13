# [qwen27b] decode 设计方案 v2(响应 #190 评审,评审意见已逐条对码核实)

> 对应 issue #190。v1 见本 issue 前一条评论。本版吸收评审意见,且**评审断言逐条对到实际代码核实**,两处修正见 §1。设计稿,仍未写代码;**[验证]** = 动手前必须先证实/证伪的假设。
>
> **2026-09-28 更新**:v2 已实施完毕(kv_cache_mgr、decode_loop_daemon、算子 M==1 分支、pyshim/ABI、vLLM runner decode 模式),实施与设计的偏差见 §9;云端验证步骤见 `vllm_integration.md` decode 契约一节。

## 修订记录(v1 → v2)

| v1 决策 | 评审意见 | 核实结论与 v2 处置 |
|---|---|---|
| D1 状态池经 DenseWeight 通道绑定 | "DenseWeight 加载路径是静态的,KV cache 是动态增加的;应独立开 kv cache management 组件" | **方向采纳,论证修正**(§1.1):绑定通道本身并不阻止运行期写;改 mgr 的真正理由是语义错位 + 生命周期/审计/演进 |
| D2 单程序 M==1 分支 | "是最后一个 SOP 只算最后一个 token 吗?" | 澄清(§3.3):指整条程序的注意力/扫描算子按行数分支,与 head 无关;head 维持全 T 行 |
| D3 request_id 高位打包 pos | "确保 sequenceID 常驻一致;**decode 应 GPU 侧自闭环,GPU 自识别 EOS ← 很重要**" | **采纳自闭环,但加一条现实修正**(§1.2/§3.2):host 退出的是 decode 的*模型循环*;vLLM 引擎仍每 token 步进,runner 前段 GPU 内核必须预热或短路。pos 改由 daemon 盖章,高位打包**废弃** |
| D4 head SOP [T,2] | "为啥 lm_head 退役?decode 也要 lm_head 吧?" | 澄清(§3.5):退役的是 vLLM 侧重复拷贝;另按自闭环新增 embed 表入 TAPID |
| (未提) | "core 零改动前提已不成立;需 kv_cache_mgr:头指针 map(seq×layer)、appending、offloading、多 batch 正确性;我有没有说漏的" | §3.1 按规格设计;§1.3 补齐九项 |

---

## 0. 一句话方案(v2)

**core 新增 `kv_cache_mgr`(每 (sequence,layer) 头指针 map + append + EOS 释放/审计)+ 新增 decode-loop daemon(GPU 侧自闭环:自喂 token、自识别 EOS,host 不做逐步调度);64 层程序只编译一次,注意力/扫描算子按提交行数 M 分支(M==1 即 recurrent/decode 数学);sequenceID 即槽位、贯穿生成期;输出经 #189 head SOP 以 [T,2] 返回,token 流经 ResultStore 队列由 host 拉取。vLLM 侧只动 runner 与 e2e 脚本。**

分工:**core 两组件(kv_cache_mgr、decode daemon)与 pyshim 扩展属内核侧**;models/(算子体扩展、SOP 注册、装配)与 vLLM 侧( runner、e2e)属集成侧;探针共同验证。

---

## 1. 评审意见的核实结论(逐条对码)

### 1.1 "DenseWeight 加载路径是静态的,KV cache 是动态增加的" —— 结论采纳,论证修正

**核实**:绑定通道(HostWeightPoolDesc / WeightPoolDesc)确实是一次性静态绑定(`weights.cuh:45-70`);但它的本质是把设备指针交给 job(`worker_op.cuh:51,421` 的 `ctx.wt_[i]` = 普通设备内存基址),**绑定机制本身并不阻止算子在运行期写这块内存**——v1 的"池伪装权重"技术上可行。改用独立 `kv_cache_mgr` 的真正理由是:**语义错位**(append/生命周期/世代管理塞进权重通道,审计与演进都别扭)、以及评审要求的头指针 map/append/offload 本就需要自己的组件。结论不变,论证以本段为准。GDN 的 SSM/conv 态尺寸固定、原地覆盖、无 append——同样纳入 mgr 描述符表(同一 map、两种访问模式),不混用第三条通道。

### 1.2 "decode 应 GPU 侧自闭环,host 不做任何调度" —— 采纳,但需一条现实修正

**自闭环本身采纳**,且它反向简化了设计(pos 由 daemon 盖章、v1 的高位打包作废、runner 退化为"一次 prefill + 拉取流",见 §3.2/§3.4)。

**现实修正**:在 vLLM 集成语境下,"host 不做任何调度"只能对 *模型循环* 成立,对 *引擎步进* 不成立——vLLM 调度器每 token 调一次 `execute_model`,其前段对 decode 批仍会发射真实 GPU 内核(`vllm/v1/worker/gpu/model_runner.py:1465-1531`:`prepare_inputs`、`prepare_attn`、`build_slot_mappings_by_layer`、mamba `preprocess_state`)。GPU 自闭环消去的是 **submit/embed/逐步喂块** 这层 host 参与;引擎层的每步 GPU 准备必须另行处理:

- **首选:预热覆盖**(低侵入)——decode 形状元数据构建内核在 pre-arm 前跑一遍(M0 确认引擎 dummy warmup 是否已覆盖 decode 形状,未覆盖则 `_warm_tapid_kernels` 手工构造);
- **备选:decode 步短路** execute_model 前段——需确认调度器依赖的簿记(`add_requests/update_requests/free_states` 为 host 侧可保留;GPU 侧的 prepare_* 可跳),改动侵入 vLLM 内部,收益仅是省每步少量内核,非必要不做。

若要求引擎层也完全不参与(每步 0 内核),等于绕开 vLLM 调度器自建解码循环——那就不是"在 vLLM 里跑通 decode",与验收口径(与纯 vLLM 逐 token 对照)冲突,不取。

**评审其余各点(D2 语义澄清、sequenceID 常驻一致、EOS 由 GPU 自识别、lm_head 澄清)均与代码核实相符,全部采纳**;seq_id=槽位的稳定语义见 §3.4,EOS/上限双终止见 §3.2。

### 1.3 "看看我有没有说漏的" —— 补齐九项

评审列了:头指针 map(seq×layer)、appending method、offloading method(wheel 通知 CPU 清理)、多 batch 并发正确性。补齐如下,均已并入 §3.1:

1. **bounds 与审计**:len ≤ cap 断言;`Audit/Dump` API(上游 --state-audit 的教训:单层探针查不出跨层索引错,必须能逐 (seq,layer) 对账)。
2. **GDN 固定态纳入同一 mgr**:SSM(48×128×128 f32/层)与 conv 窗口(10240×3 f32/层)尺寸固定、无 append——同一张描述符表,access 模式为"整块覆盖"而非追加。
3. **设备侧可见性路径**:头指针表须 device 可读——以只读描述符表常驻 device memory,host 经现有控制面发布(与权重池描述符同款),指针一次发布、运行期不变。
4. **单写者与跨步顺序**:每 (seq,layer) 任一时刻至多一个 job 在写(程序链内层间串行、同层每次调用一个 job);下一步读前,上一步 terminal 已发布(terminal 语义 = 全链完成),跨步顺序由 daemon 的"收到 terminal 才喂下一步"保证。
5. **分配时清零**:AllocSequence 必须清零(尤其 GDN 态——FA 有 pos 掩码兜底,GDN 没有)。
6. **门资源竞争预算**:decode 步(1 行块)与 prefill 大块共抢 N_TOKEN_BUFFER=8 个终态输入块;prefill submit 路径本就阻塞等空闲块(io_interface 循环),无死锁,但峰值并发要限(槽位 8 = 并发序列 8)。
7. **dtype 策略**:FA KV bf16 存储(与纯 vLLM KV 语义一致、省一半),算子内 f32 计算;GDN SSM/conv f32(对齐 vLLM mamba f32)。
8. **生命周期**:alloc(prefill 准入)→ append/read(生成期)→ release(EOS 交付 host 后,host 发起,discard)。
9. **取消路径**(评审未列,vLLM 语义需要):stop string 命中等 host 侧提前终止 → host 调 release;daemon 每步前查描述符在位,不在位即停。release 只在步边界生效(daemon 步间检查),避免撕裂一步。

---

## 2. 现状盘点(v2 增补)

v1 的 §1 现状表仍然成立(内核无状态读写、FA 自包含、RoPE=行号、TokenId 随行、request_id 自由键、head 就绪、上游 b0de6ae 路线不可照搬等,证据 file:line 见 v1)。v2 调查新增:

| 事实 | 证据 |
|---|---|
| TokenId sidecar 已随结果回传主机:`MoveDataToHost(..., std::vector<TokenId> token_ids)` → `ResultStore::Put` | `src/core/host_side/io_interface.cu:408-455` |
| `ResultStore::FetchWithTokenIds` 与 `HostScheduler::FetchResultWithTokenIds` 已存在 | `io_interface.cu:55-71`、`host_scheduler` 同名转发 |
| pyshim C ABI 在树内,当前只暴露 `tapid_fetch`(不带 token ids) | `src/core/host_side/pyshim.cu:543` |
| 协作轮(coordination wheel)有现成注册面(CoordTrigger/RequestOp/GrantOp/CoordProtocol) | `include/tapid/coordination.cuh`、`README.md` 运行时所有权一节 |
| vLLM 骨架 embed 是设备张量且生成期不释放 → 可被"借设备内存"门零拷贝绑定 | `tapid_model_runner.py:232-261`(skeleton 载入);`include/tapid/weights.cuh:45-56`(WeightPoolDesc) |

---

## 3. 设计决策(v2,五个)

### 3.1 决策一:core 新增 `kv_cache_mgr`(状态语义的落点)

新增 `include/core/kv_cache/kv_cache_mgr.cuh` + `src/core/host_side/kv_cache_mgr.cu`(挂载点与文件名以内核侧评审为准)。

**数据结构**(草案,评审后定稿):

```cpp
// device 侧只读描述符表(常驻 device memory,host 经控制面发布一次)
struct KvRegionDesc {
    void*    base;            // 区域基址(HBM)
    uint32_t len;             // FA:已提交 token 数(头指针);GDN 固定态:恒 1
    uint32_t cap;             // FA: max_model_len;GDN: 1
    uint64_t stride_elems;    // FA: 每 token 2*4*256=2048;GDN: 整块元素数
    DType    dtype;           // FA: BF16;GDN: F32
    uint32_t gen;             // 世代号:Alloc 时 ++,release 时再 ++(防过期描述符)
};
// 表布局 [max_slots][MAX_LAYERS],seq_id == slot 下标(§3.4)

// device 侧 API(workerop 调用)
__device__ const KvRegionDesc* KvLookup(uint32_t slot, uint32_t layer);
__device__ void KvWriteRange(const KvRegionDesc&, uint32_t pos_abs,
                             const void* src, uint32_t n);   // 按绝对位写(逐 tile 行互斥)
__device__ void KvAdvance(const KvRegionDesc&, uint32_t n);    // 头指针推进(每 job 一次)

// host 侧(kv_cache_mgr)
Status Configure(max_slots, max_len, pool 布局);  // bind 阶段:从 arena 切池、发布描述符表
Status AllocSequence(uint64_t seq_id);            // 槽区域清零、gen++
Status ReleaseSequence(uint64_t seq_id);          // EOS 交付后 host 调用:直接回收(v1 不落盘)
Status DumpAudit(FILE*);                          // 逐 (seq,layer) len/校验和,供 --state-audit
```

**append 语义**(对应评审"worker 算完 kv 相关 workerop 调用 appending"):qk_norm_rope 逐 tile 把本 tile 行的 post-RoPE K/V `KvWriteRange` 到 `[slot][pos]`(行互斥,无竞争),该 job 最后由 `KvAdvance` 推进头指针——写与推进分离,头指针只在整 job 完成时前进,读侧(pos+1 掩码)不依赖 len,故 len 仅作簿记/审计/演进(动态增长)之基。

**多 batch 并发正确性**:不同 (seq,layer) → 不同描述符 → 无共享可写区;同一 (seq,layer) 的写由程序链串行化;跨步顺序由 daemon 的"terminal 后才喂下一步"保证(terminal = 全链完成,含全部 write 的可见性)。

> **2026-09-30 页化演进**:FA 段从每 slot 整段连续区改为**页池**(一页 = 16 token × 全部 FA 层的宽页),经 per-slot 页表 `KvCacheState::slot_pages[slot]` 间接寻址;GDN 固定态块保持连续。设备契约仍是 **TAPID 自有页表**(同一 DMA 逐行发布通道),填表人可插拔:独立模式用内置分配器(`TAPID_KV_SCRAMBLE=1` 可发乱序页验证跨页 gather),vLLM 模式由 runner 每步把 FA cache group 的 block id 经新增 `tapid_kv_set_pages` 写入同一张表——引擎拥有页分配决策,设备侧不知晓 vLLM 数据结构。发布顺序铁律:页行先于 region 行(cap/in_use);零页策略:仅对新归属页清零。设备侧改动收敛于 `KvFaTokenPtr` 取址 + qk_norm_rope 写行(KvStoreElem)与 full_attn M==1 读行两处;v0 池容量仍按最坏情况预留,不省显存。详见 `vllm_integration.md` "Paged KV" 一节。

**offload**:v1 直接回收(discard);wheel 通知 CPU 清理留演进(§9)。

**[验证]** 描述符表发布后 device 可读性与 gen 防过期(单元:alloc→write→release→alloc 后旧指针失效)。

### 3.2 决策二:decode GPU 侧自闭环(新增 decode-loop daemon)

新增 `src/core/device_side/daemon/decode_loop_daemon.cu`(scheduler_daemons 家族,常驻 CTA)。每 slot 维护 `{pos, remaining, active}`:

```
循环(每步):
  等待本 slot 的 terminal/head 输出(preifl 末行或上一步 [1,2])
  token = 该行 col1(f32→int)
  若 token ∈ eos_ids 或 remaining == 0:
      置 done;向结果队列写入终结标记(token 仍交付 host)          // GPU 自识别结束条件
  否则:
      从 embed 表 gather 该 token 行(bf16→F32)填入一个空闲终态输入块
      盖 TokenId{seq_id=slot, pos=len, seq_rows=1}、pc=程序入口
      按 #164 镜像规则发布 B_READY(mirror first, authoritative last)   // 与 io_interface FeedToken 同款,设备侧复刻
      remaining--
```

- **触发与顺序**:daemon 收到 terminal 才喂下一步(§3.1 顺序保证的来源)。
- **token 流**:每步结果经既有终态路径进 ResultStore;为防覆盖丢 token,ResultStore 按 request_id 改为**队列语义**(deque,Put 追加;`FetchWithTokenIds` 一次性排空并带 TokenId sidecar——主机链路已存在,`io_interface.cu:55-71`);pyshim 增加对应 C ABI(§4.3)。host 拉取即流控:GPU 自环推进不受 host 调度,host 慢只是队列变深(深度 ≤ max_new_tokens,每 token 4B,可忽略)。
- **生成配置**(eos_ids、max_new_tokens、开关)随 program payload 一起发布(set_program 阶段,program 级常量)。bench/N=0 时 daemon 不激活,现状不变。
- **wheel**:v1 用"host 拉取即知结束"替代 wheel 通知;wheel 化(CPU 被动收清理通知)留演进。
- **引擎层边界(§1.2 修正的落点)**:自闭环只接管模型循环。vLLM 引擎仍每 token 一步,runner 前段(`model_runner.py:1465-1531`)对 decode 批的 GPU 内核以**预热覆盖**兜底(首选),decode 步短路为备选;runner 的 sample_tokens 变为"从队列弹一个 token",调度器语义不变。

**[验证]** ①daemon 与 io_interface 复刻路径的状态机一致性(镜像先行、epoch、B_CLEANED);②N=1(纯 prefill)时 daemon 完全旁路;③EOS 与 max_new_tokens 双终止都可达;④release 后 daemon 步间退出(取消路径)。

**[review 1.5 更新:daemon CTA 退役,回边接管]** 上图的轮询循环不再是常驻 CTA:head 完成点(CleanupTail)自己闭合回边——`DecodeBackEdge(cleaning_output, terminal_input)`(decode_loop_daemon.cu)在终端清理缝上读产出 SOP(经 consumed input 的 pc + SopFor,zero 结构改动),SOP 声明 `OutputPcPolicy::DecodeBackEdge` 时:①逐 slot 记回合账本 turn_wm(EOS/budget/取消槽就地置 done,不喂);②把**正在清理的输入块原位重盖**成下一步 [M,1] token-id 块(entry_pc、#164 发布规则、request_id=slot id 走直取),替代旧的 claim B_CLEANED + 轮询喂——下一步自调度,零 host 往返、零额外块占用。quiesce 握手(review 1.4)迁移为 `DecodeSlotState.feeds/turn_wm` 设备侧账本 + `DecodeQuiesceSweep()`(JobIssuer 轮询循环与回边自身驱动,按 identity gen 边沿 bump,去重状态在 DecodeLoopCtl::reported_gen);arm 时宿主只写 done_gen 前缀 + 单独 8 字节 DMA 清账本。N_DAEMON_BLOCKS 7→6(少占一个 CTA/SM)。诚实边界:v0 单卡——回边只做输入块原位复用,不可复用(多卡 reception 块)时大声拒绝、链停止;每 slot 链独立步进(静止时无跨 slot 批合并);TP feed_seq 轨道盖发布时刻轨值,并发清理可能撞号(TP decode 本就未支持)。

### 3.3 决策三:单程序 + 算子 M==1 分支(澄清后维持)

同 v1 D2(修订记录表第二行已澄清:指注意力/扫描算子按行数分支,与 head 无关),要点重述:

- FA:qk_norm_rope 无条件把 post-RoPE K/V 写入 mgr(`KvWriteRange`,prefill pos=行号、decode pos=daemon 盖章);FullAttnPrefill M==1 时读 `[slot][0..pos]`(键数=pos+1,pos 来自 `TokenId.pos`,零填充被掩码天然屏蔽);M>1 维持 chunk 内因果。
- GDN scan:M==1 载入 S → 单步 → 整块写回;M>1 终态整块写回(固定态访问模式,无 append)。
- conv:M==1 读窗口 3 行(buf[(pos0+q)%3][c],q=-1..-3)参与卷积;**实现改为区域尾部 3 个奇偶缓冲 `buf[p % 3][c]`(buffer-major,共 30720 元素,总区域尺寸不变)**:decode 每步只把当前行写进 `buf[pos0 % 3]`;prefill(P0==0)末 `CONV_WIDTH-1` 行按各自 pos 写。无逐 token 搬移。竞争分析:decode 读 tap `src_row=-3` 恰与写缓冲重叠(`(P0-3)%3 == P0%3`),但每通道的唯一读者与唯一写者是同一线程(element (0,c) owner),程序序保证安全;P0>0 的 chunked prefill 会跨 CTA 竞争,**显式不支持**。
- **pos 统一读 `TokenId.pos`**(prefill:ingest 盖 row;decode:daemon 盖 len)——连 M>1 的现状路径也统一了(RoPEAngle(row) → RoPEAngle(pos),数值相同)。
- 所有新读写带 **KvLookup 空指针/未配置守卫**:未配置 mgr 的旧注册行为逐位不变,现有 st/ut 回归零影响。
- 新 SOP 注册 `qwen27b_gdn_state` / `qwen27b_fa_state`(同 op 同 stage,仅 stage 参数多打包 mgr 相关信息——见 §4.1 注)。

**[验证]** ①M==1 统一分支数值(零池 1 行 vs 预填池 1 行,对 torch 参考含状态往返);②1-token prefill 与 decode 走同一分支自洽;③写池 tile 行互斥(重复运行 + compute-sanitizer)。

### 3.4 决策四:sequenceID = 槽位,贯穿生成期(v1 打包方案废弃)

- `request_id == slot_id ∈ [0, max_slots)`,host 于 prefill 准入时从自由列表分配,生成全程稳定;释放仅发生在 EOS token 已交付 host 之后(host 拉取模型天然保证);mgr Alloc 清零防上一代残留。
- **常驻一致性由两点保证**:host 侧自由列表在 release 前不回收;device 侧 daemon 的 slot 状态与 mgr 描述符同源(都 keyed by slot)。
- v1 的 `(pos<<32)|slot` 编码**废弃**:pos 由 daemon 盖章进 TokenId.pos,不再需要元数据旁路。此为自闭环带来的简化。
- 一致性例外检查:同槽 prefill 结果与后续 decode token 在 ResultStore 同队列按序排空,无键冲突。

### 3.5 决策五:输出契约 [T,2] + embed 表入 TAPID

- fetch 契约 [T,2](col0=max logit,col1=token id,vocab 248320 < 2^24,f32 精确),prefill/decode 一致;runner 不再做 final norm、不走 sampler/AsyncOutput/postprocess(冻结危险区退役,bench 配方升级为真实 token)。
- **lm_head**:本体在 TAPID(role 22),decode 用它吐 token 继续自环;退役的是 vLLM 骨架的重复拷贝(暂留无害,后续清)。
- **embed 表入 TAPID**(daemon 自环需要):首选经 WeightPoolDesc "借调用方设备内存"门**零拷贝绑定 vLLM 的 embed 参数**(静态张量,恰合该门语义;vLLM 侧 enforce_eager + 参数不释放,指针稳定 **[验证]**);兜底为宿主上传(+2.4 GiB)。新增 `WeightRole::EmbedTable`(静态,仍走静态通道——它真是静态的)。

---

## 4. 修改文件清单(两侧分列)

### 4.1 TAPID 侧(基于 vllm_integration_head_sop 开新分支,如 `qwen27b_decode`)

**core(内核侧主导,评审规格)**:

| 文件 | 内容 |
|---|---|
| `include/core/kv_cache/kv_cache_mgr.cuh` + `src/core/host_side/kv_cache_mgr.cu`(新) | KvRegionDesc 表、Configure/Alloc/Release/Audit、设备描述符表发布、gen 防过期 |
| `src/core/device_side/daemon/decode_loop_daemon.cu`(新) | 自环状态机、embed gather、终态块投递(复刻 FeedToken 语义)、EOS/上限/取消 |
| `src/core/host_side/io_interface.cu` | ResultStore 按 request_id 队列化(Put 追加) |
| `src/core/host_side/pyshim.cu` | 新增 `tapid_kv_alloc/release/audit`、`tapid_fetch_with_token_ids`(主机链路已有,只差 C 面) |
| device 配置面(挂载点评审定) | daemon 与 mgr 的参数通道(生成配置、池布局) |

注:算子拿 mgr 的方式待评审定夺——倾向 stage 参数(与 DenseWeight 角色打包同槽位的"运行时角色",job 装配时解析为 KvRegionDesc 指针,而非权重指针);**不占** MAX_JOB_WEIGHTS 的权重语义。

**models/(集成侧主导)**:

| 文件 | 改动 |
|---|---|
| `model_spec.cuh` | `WeightRole::EmbedTable=26`;新 node kind 常量;mgr 相关常量 |
| `gdn_sop.cu` / `fa_sop.cu` | 新注册 `qwen27b_gdn_state` / `qwen27b_fa_state`(+bf16),旧注册不动 |
| `qk_norm_rope.cu` | K/V 经 `KvWriteRange` 写池;RoPE 位置改读 `TokenId.pos`;守卫 |
| `full_attn_prefill.cu` | M==1 分支:读池 [0..pos] 注意力 |
| `gdn_scan.cu` / `gdn_conv_silu.cu` | M==1 状态往返;M>1 写回 |
| `prefill.py` | `production_pipeline` state 变体;payload 增加生成配置段(eos_ids、max_new_tokens、开关) |
| `vllm_adapter.py` | embed 表绑定(首选 device borrow);mgr 池配置;`arena_nbytes` 并池 |
| `tests/st/real_weights/` | 新探针(§7) |
| `docs/vllm_integration.md` | decode 契约章节 |

### 4.2 vLLM 侧(集成侧,v2-e2e)

| 文件 | 改动 |
|---|---|
| `vllm/v1/worker/tapid_model_runner.py` | ①槽自由列表(容量=槽位数);②prefill 分支维持 computed==0 校验,提交 `req_id=slot`,**decode 步不再 submit**;③`sample_tokens` → `fetch_with_token_ids(slot)` 排空队列,每步返回 1 token(余量暂存 runner),EOS token 交付后调度器自然收尾;④收尾(EOS/stop/finish)→ `tapid_kv_release(slot)` + 槽回收;⑤骨架 final norm/lm_head 退役(暂缓亦可);⑥**[验证]** execute_model 前段对 decode 批的 GPU 准备工作是否可短路(见 §1.2,预热覆盖优先) |
| `run_tapid_vllm.py` | `--max-tokens >1`;e2e 对照模式 |

不改调度器、引擎、attention backend、模型文件。

### 4.3 接口契约汇总(v2)

```
submit(req_id=slot, hidden[rows,5120] F32, rows)      # 仅 prefill;req_id=槽位,生成期稳定
fetch_with_token_ids(req_id=slot) -> (payload, token_ids[...])  # 队列排空;decode 每 token 一条
tapid_kv_alloc(slot) / tapid_kv_release(slot) / tapid_kv_audit()
池(kv_cache_mgr 管,arena 内切):FA 每 (slot,layer) [max_len,2,4,256] bf16(动态 append)
                                   GDN 每 (slot,layer) SSM 48×128×128 f32 + conv 3×10240 f32(整块覆盖)
生成配置随 program 发布:eos_ids / max_new_tokens / daemon 开关
```

---

## 5. 内存预算(A100 80GB,slot=8,max_model_len=4096)

| 项 | 大小 | 说明 |
|---|---|---|
| TAPID 权重 arena | ~53 GiB | 现状 |
| embed 表 | **0**(借 vLLM 设备张量)/ 2.4 GiB(兜底上传) | 静态,§3.5 |
| FA KV 池(mgr) | 16×4096×8KiB×8 = **2 GiB**(bf16) | 动态 append;按需预留策略留演进 |
| GDN 态池(mgr) | 48×(3+0.12)MiB×8 ≈ **1.2 GiB** | f32 |
| token 队列 | ≤ 8×max_new_tokens×4B | 可忽略 |

vLLM 自身(弃用)KV/mamba 池照旧空置共存;decode 步 H2D/D2H 仅 token 级。

## 6. 验证计划(里程碑;每步可独立判定)

- **M0 假设验证(不写功能代码)**:①TokenId 传播探针(`token_in_[0][0].seq_id` == request_id,且随 hop 传递);②WeightPoolDesc 借 vLLM embed 指针探针;③fetch-with-token-ids 主机链路贯通性(现 ABI 缺口确认);④mgr/daemon 接口评审定稿(本方案 §3.1/3.2 草案)。
- **M1a mgr 单元(core test)**:alloc→write/append→read→release→复用,gen 防过期,多 (seq,layer) 并发写不互扰,Audit 对账。
- **M1b 单层探针(不接 vLLM)**:GDN/FA 状态往返与 append 对 torch 参考(预填池 k 步 vs `fused_recurrent`;FA 逐位),1-token prefill 自洽,写池竞争(compute-sanitizer)。
- **M1c daemon 单 seq 闭环(device-only)**:一个 prompt,device 自环 k 步,ResultStore 队列吐 token 对参考;EOS/上限/取消三路径。
- **M2 prefill 契约切换(vLLM,--max-tokens 1)**:门出 [T,2] 真实 token,与纯 vLLM argmax 对照(记 fork 率)。
- **M3 decode 闭环 + 验收**:多 prompt × N token 贪心,与 `run_vllm_baseline.py` 逐 token 对照(上游口径 60/60);含:槽复用(上一代清零)、EOS 提前终止、并发 8 序列。

## 7. 风险与未决问题

1. **decode 批的 vLLM runner 前段**:自环后 runner 每步仍会被调度器调 execute_model,其前段(input batch GPU 准备、attn 元数据构建,`model_runner.py:1465-1531`)对 decode 批会跑新内核(post-arm 危险)。**首选预热覆盖**(M0 确认引擎 dummy warmup 是否已覆盖 decode 形状,未覆盖则 `_warm_tapid_kernels` 手工构造);decode 步短路为备选(侵入 vLLM 内部,非必要不做)。详见 §1.2。
2. **daemon 与 io_interface 的状态机复刻**:镜像先行/epoch/B_CLEANED 语义设备侧复刻,是最细的 core 工作;以 M1c 专项验证。
3. **调度器 num_computed/簿记**:runner 跳过 `postprocess_num_computed_tokens` 后的连续 decode 步正确性,M3 首跑确认。
4. **门资源竞争**:8 终态块被 prefill 大块与 decode 步块共享;submit 路径阻塞等待保证无死锁,但 prefill 尾延迟可能被 decode 步拉长;必要时 decode 步让位策略(留观察)。
5. **槽位=8 = 并发序列上限**:超出排队;与 `_TAPID_MAX_REQS_PER_STEP=8` 对齐;文档明示。
6. **embed 借绑定的指针稳定性**:enforce_eager + 参数不释放应为稳;**[验证]** 后再弃兜底。
7. 若 M0 证伪 TokenId 传播:回退 = TileCtx/Job 增补元数据字段(2 行 core 改动,上游同款);其余设计不变。

## 8. 演进路线(非本期)

- KV 池改按需增长/分页 + wheel 主动通知 CPU 清理(评审提出的 offload 完整形态;多轮对话时再落盘 DRAM)。
- GDN 池借 vLLM mamba 池(省 1.2 GiB)。
- "只算末行" head 优化(#184 后);多卡 TP(池按卡切分)。

## 9. 实施记录(2026-09-28,与 v2 设计的偏差)

分支 `vllm_integration_head_sop`(gpu_daemon_923 工作仓),vLLM 侧 v2-e2e。

**已落地**(与 §3/§4 对应):kv_cache_mgr(描述符表 + KvLookup/KvStoreElem 设备侧 + host Configure/Alloc/Release/Audit + gen 防过期)、decode_loop_daemon(GPU 自环、ResultStore 队列、EOS/上限双终止、release 步间退出)、ResultStore 队列化 + pyshim 新 ABI(`tapid_fetch_with_token_ids` / `tapid_kv_configure/alloc/release/audit`)、四个算子 M==1 分支(qk_norm_rope 写 K/V + sidecar pos RoPE;gdn_scan SSM 往返;gdn_conv_silu 奇偶缓冲窗;full_attn_prefill split-K 解码注意力)、EmbedTable=26、`load_decode_tail_weights` + `configure_decode` + `decoder_program_payload(output_head=True)`、vLLM runner decode 模式(槽自由列表、req_id=slot、alloc-before-submit、decode 步不提交、`fetch_with_token_ids` 排空、finish→release)。

**与设计的偏差**:

1. **embed 表走宿主上传兜底,未做设备零拷贝借绑**(+2.4 GiB arena,§5 预算按兜底口径):vLLM 骨架 embed 是 torch 参数,经 DenseWeight v2 通道上传实现最短;借绑定留演进。
2. **conv 窗口改为 3 个奇偶缓冲**(§3.3 已同步):设计原文"载入前 3 行窗+写回最新 3 行"隐含逐 token 搬移,实现改为 `buf[p%3][c]` 原位覆盖,尺寸不变。
3. **生成配置不经 program payload**,走独立 `tapid_kv_configure`(max_slots/max_len/layer_kinds/eos/embed 绑定)——set_program 面向程序常量,eos 等生成配置属槽池配置,分开发布更清晰;daemon 仍在 arm 后激活。
4. **KvAdvance 暂未接**(FA len 簿记留空):读侧不依赖 len(pos 掩码),len 仅供审计/演进,与 §3.1 的"写与推进分离"一致。
5. **decode 预算取 `max_model_len - prompt_len` 而非请求真实 max_tokens**:runner 拿不到 SamplingParams;vLLM 先到自己的上限即 finish→release,多余设备 token 被丢弃。
6. **`TileCtx` 增补 `layer_idx`/`src_row_n`**(16B ABI 冻结,经 input_blocks[0] 携带):M==1 识别(`rows==1 && src_row_n==1`)与算子层号取值的落点。

**云端调试记录**:

1. (2026-09-28)编译两处修正:decode_loop_daemon.cu 的 `TryClaimCleanBlock` 改为对 `d_config.term_in` 逐块 `SubstrateTryClaimStatus(B_CLEANED→B_FILLING)`;pyshim `tapid_fetch_with_token_ids` 实参顺序对齐 `FetchResultWithTokenIds`(timeout 在最后)。
2. (2026-09-28)设备链路首验通过:prefill(slot 7,5 行)→ head SOP [T,2] → mailbox → runner 排空,首 token 落地(当时取的是第 0 行,见第 5 条)。
3. (2026-09-28)首跑 decode 步被误判为"新 prefill"(连续抢槽 6/5,触发 "prefilled twice")。根因在 vLLM 侧:runner 采样旁路跳过了 `postprocess_num_computed_tokens`,`req_states.num_computed_tokens.gpu` 停在 0,`prepare_pos_seq_lens` 算出 `seq_len = 0 + query_len`,而 `_prefill_batch` 恰用 `seq_lens - query_len` 做分类(fresh prefill 时两者相等,首个 prefill 侥幸正确)。修复:runner 覆写 `prepare_attn` 暂存真实步 InputBatch,分类改用其中的 `num_computed_tokens_np`(批序,scheduler→update_requests 刷新)+ "req 已持槽 ⇒ decode 行"的 runner 本地判据(不信任何 GPU 侧簿记)。注:forward context 的 metadata 是后端对象(FlashAttentionMetadata),既无 `seq_lens_cpu_upper_bound` 也不可信 `seq_lens`。
4. (2026-09-28)**post-arm 禁区新实证:首次执行的 Triton kernel 会挂死**。曾试图在 `_decode_sample_tokens` 里补调 `postprocess_num_computed_tokens` 保持 GPU 侧同步——该 kernel 此前从未跑过(warmup/bench 均旁路),post-arm 首次触发 JIT + `cuModuleLoadData`,module 级加载对 context 隐式同步,与常驻内核互锁,云端实测 JIT 警告后整进程卡死。已撤掉该调用(GPU 侧 computed 无人读);铁律重申:**arm 之前 warmup 没跑过的任何 host 侧操作(含 Triton JIT/模块加载),arm 之后一律不许引入**。
5. (2026-09-28)**首测输出"乱序"实为 runner 排空错位,设备侧全程正确**。首测 8 token `following of the is Paris.\n\n<think>` 疑似错乱,逐 token 核对:第 2–5 个恰是 prompt 逐位置 argmax("The capital"→of、"…of"→the、"…France"→is、全句→Paris)。根因:head SOP 终态 [T,2] 的 T 行是**逐位置 argmax**(prefill T=prompt 行数,decode T=1),runner `_tapid_fetch_tokens` 把 T 行全当生成 token 排空(#1 取第 0 行,#2–#5 从 pending 弹出)。daemon 的 `done_token` 取最后一行(=第 5 行 " Paris"),故设备真实自环链是 `Paris . \n\n <think>`——正确贪心续写,预填充头、daemon feed、decode 步进全部无误。修复:排空只取最后一行 `payload[(rows-1)*2+1]`,与 `NotifyDecodeLoopTerminal` 同一行。
6. (2026-09-28)**EOS 后卡 120s:async 预排的"幽灵步"等一个永不到来的 token**。EOS 后 daemon 置 done 停喂,mailbox 不再有条目;但本 fork async 调度用 placeholder 乐观预排 finish 后的一步(`async_scheduler.py` `num_output_placeholders`),该步的 `sample_tokens` 必须返回才能做 finish 对账,而 TAPID fetch 对"设备已停喂"不知情,按 chunk 重试直到 120s 超时——对账被堵死,表现为输出 EOS token 后整进程卡死(此前"简单问题刷 still waiting"即此 bug:简单问题很快出 EOS)。修复:runner 记录 `_tapid_done_slots`(排到 eos 即标记),幽灵步对 done 槽**秒回 eos 不等待**,调度器按 stale 输出丢弃;槽 release 时清标记。

**内存**(A100 80GB,slot=8,max_len=2048 实测口径):FA 池 16×2048×2048×2B×8 ≈ 1 GiB;GDN 池 48×817152×4B×8 ≈ 1.2 GiB;decode 尾巴权重(norm+lm_head+embed)≈ 4.9 GiB arena 增量。
