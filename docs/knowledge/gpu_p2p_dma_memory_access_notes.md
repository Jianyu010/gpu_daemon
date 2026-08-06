# GPU/NPU P2P、DMA 与远端内存访问机制笔记

本文总结 GPU SM 直接访问 host DRAM、`cudaMemcpyPeerAsync`、无 P2P fallback 以及 Ascend NPU 相关术语。核心结论是：**MMU/GMMU/UBMMU 负责地址翻译和访问授权；copy engine/DMA/MTE 负责批量搬运数据；SM 直接访问远端内存与 DMA copy 是两条不同的数据路径。**

## 1. SM 线程直接访问 Host DRAM 的机制

CUDA kernel 中的 SM 线程可以通过普通 load/store 指令访问某些 host memory。这个能力通常不是叫 GMM，而是和 **GPU MMU/GMMU**、UVA、mapped pinned memory、ATS/HMM 等机制有关。

典型 CUDA 暴露方式包括：

- `cudaHostAllocMapped` / `cudaHostRegisterMapped`：把 page-locked host memory 映射进 device address space。
- UVA（Unified Virtual Addressing）：在支持统一虚拟地址的 64-bit 进程中，host/device/peer pointer 可以处在统一地址空间内。
- 新硬件上的 pageable memory access / ATS / host page table access：GPU 可以通过 host page table 或类似机制访问 host-side pageable/managed memory。

硬件路径可以理解为：

```text
SM load/store
  -> GPU memory pipeline
  -> GPU MMU/GMMU 翻译虚拟地址
  -> PCIe / NVLink / C2C 等互连
  -> host DRAM
```

这不是 copy engine 预先搬运整块数据，而是 kernel 发起的按需访存。好处是省掉显式 copy；代价是离散访问延迟高、带宽一般低于本地 HBM，并且需要应用侧处理 host/device 之间的同步与可见性。

## 2. `cudaMemcpyPeerAsync` 的 DMA 在哪里

`cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream)` 是 host API：CPU/driver 发起并排队 copy 操作，但正常情况下数据不是由 CPU 核心逐字节拷贝，而是由 GPU 侧的 **copy engine / DMA engine** 执行。

当 GPU0 与 GPU1 支持 P2P 时，数据路径通常是：

```text
host enqueue command
  -> GPU copy engine(s)
  -> GPU0 HBM
  -> NVLink / NVSwitch / PCIe P2P
  -> GPU1 HBM
```

CUDA 文档只把它抽象为 peer memory transfer，并说明 P2P 可用时不需要经 host staging。具体是源 GPU 的 copy engine push、目标 GPU pull、还是 fabric/driver 选择的组合，不应作为稳定软件假设。工程上应认为：

- **host 负责发起和同步命令**；
- **GPU/fabric copy hardware 负责搬运字节**；
- **source/target copy engine 归属不是 CUDA API 合约**。

## 3. 无 P2P 时的 Host Bounce Fallback

如果超老设备或拓扑不支持 GPU-GPU P2P，仍然可以通过 host DRAM 中转：

```text
GPU0 HBM -> pinned host staging buffer -> GPU1 HBM
```

这通常仍然使用 DMA/copy engine：

- GPU0 copy engine：从 GPU0 HBM DMA 到 pinned host memory。
- GPU1 copy engine：从 pinned host memory DMA 到 GPU1 HBM。
- 如果用户给的是 pageable host memory，CUDA runtime/driver 可能额外使用 pinned bounce buffer，并发生 CPU 参与的 pageable-to-pinned 拷贝。

因此这里的“DMA”主要仍是 GPU 设备侧 DMA，而不是传统意义上由 CPU 或主板上的独立 host DMA engine 做完整搬运。host/IOMMU/root complex 参与地址翻译、路由和一致性边界，但不等于 CPU 核心在搬运主体数据。

## 4. P2P 直接访问 GPU HBM 是什么启用的

GPU P2P direct access 需要三层条件同时满足：

- **硬件拓扑可达**：GPU 之间通过 NVLink、NVSwitch、或允许 P2P routing 的 PCIe 拓扑连接。
- **driver/runtime 映射与授权**：例如 CUDA 中 `cudaDeviceCanAccessPeer()` 检测能力，`cudaDeviceEnablePeerAccess()` 启用访问。
- **请求方 GPU 的 GMMU page table 映射**：GPU A 的虚拟地址空间中有条目指向 GPU B 的 HBM 区域，并带有访问权限和 fabric routing 信息。

启用后，GPU A 的 kernel 可以直接 dereference GPU B 上 `cudaMalloc` 得到的 pointer：

```text
GPU A SM load/store
  -> GPU A GMMU
  -> peer/fabric mapping
  -> NVLink/NVSwitch/PCIe P2P
  -> GPU B HBM
```

这和 `cudaMemcpyPeerAsync` 的 copy engine 搬运不同。前者由 SM 指令直接发起，适合小粒度控制结构、状态位、少量 metadata 或特定算法中的远端访问；后者由 copy engine 搬整块数据，适合大块连续数据迁移。

需要注意，P2P direct access 不自动等价于 CPU 风格的全局强一致内存。跨 GPU 读写仍需要 CUDA stream/event、system-scope atomic/fence 或框架提供的同步语义来保证顺序和可见性。

## 5. Ascend NPU 对应术语

Ascend 公开文档中的常见术语和 NVIDIA CUDA 术语不完全一一对应：

- **GM / Global Memory**：设备侧主内存，类似 GPU HBM/GDDR 的角色。
- **UB / Unified Buffer**：AI Core 内部 local memory，主要服务 vector 计算。
- **DMA / MTE**：Ascend C 文档中 DMA 负责 GM 与 local memory、local memory 不同层级之间的数据搬运；MTE2 常用于 GM -> local buffer，MTE3 常用于 UB/local -> GM。
- **UBMMU / Unified Bus MMU**：出现在 Huawei Unified Bus 相关材料中，更像是远端内存映射和 load/store 访问的地址翻译单元，而不是 kernel 内部 GM<->UB 的 MTE 搬运单元。

因此在 Ascend 语境下也应保持同样区分：

```text
UBMMU / MMU 类机制 = 远端或统一地址空间的地址翻译与权限
DMA / MTE 类机制 = 批量或流水化数据搬运
AI Core load/store / DataCopy = 具体 kernel 路径上的访问或搬运表达
```

公开材料对 Ascend 多 NPU 间 device memory P2P、host bounce fallback、以及具体 DMA engine 归属的细节披露不如 CUDA 体系完整。工程设计里应避免假设“Ascend 的某个 DMA/MTE 与 NVIDIA copy engine 完全等价”，而应按 CANN/AscendCL/HCCL 提供的 API 能力和目标硬件拓扑逐项验证。

## 6. 对本项目设计的含义

对于 host-free GPU cooperation 机制，建议把数据路径分成三类处理：

- **远端小粒度控制访问**：优先考虑 P2P direct access、mapped/pinned control buffer、NVSHMEM symmetric memory 或对应 NPU 通信语义；关注 memory ordering。
- **大块权重/激活迁移**：优先使用 copy engine/DMA 路径，例如 `cudaMemcpyPeerAsync`、GPUDirect RDMA、HCCL/通信库 bulk transfer。
- **兼容 fallback**：当 P2P 不可用时允许 host staging，但把它视为性能退化路径，并尽量使用 pinned host buffer 降低 pageable bounce 开销。

最容易混淆的点是：**能直接访问远端地址**和**能高效搬运大块数据**不是同一个能力。前者依赖 GMMU/peer mapping/一致性语义，后者依赖 copy engine/DMA/fabric 带宽。

## References

- NVIDIA CUDA C++ Programming Guide, Mapped Memory: https://docs.nvidia.com/cuda/cuda-c-programming-guide/#mapped-memory
- NVIDIA CUDA Runtime API, Unified Addressing: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__UNIFIED.html
- NVIDIA CUDA Programming Guide, Multi-GPU P2P: https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html
- NVIDIA CUDA Runtime API, Device Attributes: https://docs.nvidia.com/cuda/archive/12.6.3/cuda-runtime-api/group__CUDART__DEVICE.html
- Huawei Ascend C terminology: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_00013.html
- Huawei Unified Bus overview: https://01.me/en/2023/09/towards-compute-native-networking/
