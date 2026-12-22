# vLLM vs KsanaLLM · 架构级客观对比（源码学习笔记）

> **边界与署名声明**：本篇为基于公开文档与源码结构阅读整理的**客观架构权衡对比**，不包含任何未实测的私有集群对比跑分。  
> 特别提醒：**腾讯 KsanaLLM 官方发布说明中的“v0.6.0 跨机通讯量降低 98.3%”属于上游项目自身特性，并非本仓库或个人改动成果。**

| 维度 | vLLM (PagedAttention / V1) | KsanaLLM (Tencent PCG) | 工程权衡要点 |
| :--- | :--- | :--- | :--- |
| **KV Cache 管理** | Block-based PagedAttention（默认 `block_size=16`），以 block hash 表实现 Automatic Prefix Caching (APC) | Block-based 树状前缀缓存（`PrefixCachedBlock`），支持引用计数与异步 Swap In/Out | 树状结构在多分支共享系统前缀时淘汰与命中清晰；Hash 表在动态重组块时实现简洁 |
| **调度策略** | Continuous Batching + **Chunked Prefill**（控制长 Prompt 对 Decode ITL 抖动）+ Preemption（Recompute / Swap） | `ContinuousBatchingStrategy` + **Split-Fuse**（长 Prefill 切片混批）+ 分布式 DP barrier 协同 | 核心思想一致：均以每步 Token 预算平衡 Prefill 算力与 Decode 尾延迟（ITL P99） |
| **PD 分离与通信** | 通过 Connector（如 NIXL / LMCache / Mooncake）解耦 Prefill 与 Decode 池 | 原生支持 Prefill-Decode 解耦与多机 PP multi-batch（官方 v0.6.0 披露大幅降低跨机通讯量） | 单卡场景下（如本仓库 A100 80GB）无跨机网卡瓶颈，不强行伪造多机 PD 分离数据 |
| **多硬件适配** | 插件式 Backend（CUDA / ROCm / `vllm-metax` / `vllm-ascend` 等） | 覆盖 NVIDIA GPU（A10/A100/L20/L40/H20）与华为昇腾 NPU（如 910B2C） | 兼容层可缩短迁移周期，但底层算子（Warp/UB/通信）仍需针对硬件特性单独调优 |

## 与本仓库实验的衔接
- 在 `serving_bench/` 中，本仓库通过 **A100 80GB 上的 vLLM** 量化了并发 `1–32` 的 `TTFT/TPOT/ITL/Goodput` 以及 **APC** 冷热拐点；
- 在 `engine/include/kv_cache.hpp` 中，用 80 行清晰 C++ 复现了最小 **Paged-block 池分配与水位统计**，便于面试现场手绘说明 Block Table 与抢占触发条件。
