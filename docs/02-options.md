# 02 · 方案对比与选型（`ai-infra-repro-lab`）

> 前置依据：[01-problem-definition.md](./01-problem-definition.md)。  
> 原则：在 **`2026-12-30`** 死线内，同时最大化 **工程完整性（抗面试官连环追问）**、**跨平台可调试性（Mac M5 / C500 / A100 / Ascend 310B）** 与 **实测数据可信度**。

---

## 方案对比总览

| 维度 | **方案 A：分层完整工程（推荐 ✅）** | **方案 B：最小散装基准脚本** | **方案 C：重型框架 Fork / 从零造 Serving 集群** |
| :--- | :--- | :--- | :--- |
| **工程定位** | 可运行 Mini AI Infra 套件（Kernel + 双后端 LLaMA2 推理引擎 + Serving 评测框架 + 100 术语封口） | 独立单文件 `.cu` / `.py` 微基准合集（即初版 `d0ca959` 状态） | Fork vLLM/CUTLASS 并从零实现分布式 EPD + FA3 + MoE EP |
| **对应简历覆盖度** | **100%**（沐曦双后端、洽太 vLLM/APC、AscendC 全链、Triton、FA2、2026 VLM） | ~55%（缺完整 LLaMA2 Layer/KV Cache、缺 Triton/FA2、缺 AclNN Runner） | 理论上 120%，但实际大概率烂尾至 30% |
| **开发与真机调试周期** | **1–2 天开发 + 1.5 小时云卡跑完**（稳过 12.30） | 0.5 天（快但薄） | 3–8 周（**必然错过 12.30**） |
| **可调试性** | **高**（纯接口解耦、CPU ref 逐层对拍、统一退出码与日志） | 中（脚本各自为政，异常零统一） | **极低**（多依赖/黑盒宏模板/构建动辄 30 分钟） |
| **面试抗追问强度** | **极强**（架构设计、API、异常降级、Roofline、源码全闭环） | 弱（易被质疑“只写了 demo / 没端到端”） | 高风险（没跑通的部分被问必崩） |
| **硬件成本** | **¥10–¥30**（C500 现有额度 + 1 次 A100 80GB） | ¥10–¥20 | 数百至数千元（需多卡/H100/IB 网卡） |

---

## 方案 A：分层模块化完整工程（Backend 抽象 + 双后端微引擎 + 全算子阶梯 + Serving Harness + 100 术语封口）✅ 推荐

### 核心实现方式
1. **统一契约层（Contracts）**：
   - C++ 公共头 `engine/include/backend.hpp`（`IBackend` 纯虚接口：`add/rmsnorm/rope/matmul/embedding/swiglu/softmax_attn/argmax/copy`）、`tensor.hpp`（`TensorDesc`/`Shape`/`DType`/`Status` 错误码）、`model_config.hpp`（`LLaMA2` / `Qwen` 架构参数）、`kv_cache.hpp`（定长 & 分块 KV Cache 池管理与水位统计）。
   - 数据与术语契约：JSON Schema / Pydantic-free 轻量校验器，约束 `env.json`、`summary.csv`（兼容 `My_CUDA_Journey` 12 列）、`summary_extended.csv`、`serving/*.json` 与 **`terms-100.json`**。
2. **三硬件后端插件（Plugins / Backends）**：
   - `cpu_backend`（C++17，Mac M5 / Linux 通用，**永远作为数值黄金参考 Golden Ref**）；
   - `gpu_backend`（`backend_compat.hpp` 兼容层隔离 **NVIDIA CUDA `cuBLAS`** 与 **MetaX MXMACA `mcBLAS`**，支持开关 `USE_GPU_ARGMAX`、`USE_TOKEN_BUF_REUSE`、`USE_DECODE_CACHE` 消融对比！）；
   - `ascendc_softplus`（完整 CANN 结构：`op_host/` + `op_kernel/` + `op_runner/aclnn_runner.cpp` + `CMakeLists.txt` + Python Tiling/稳定性单测）。
3. **算子实验层（Kernel Lab — 覆盖面试高频手撕与 2026 主线）**：
   - **CUDA C++**：`RMSNorm`（V0→V3）、`QK-Norm+RoPE`（Unfused vs Fused）、`HGEMM`（V0→V4 WMMA vs `cuBLAS`）、**`FlashAttention-2 Forward`**（Naive MHA → Online Softmax → Tiled Shared-Mem FA2 vs PyTorch SDPA）；
   - **Triton 对照层（Python）**：`Triton RMSNorm` + `Triton RoPE` + `Triton Softmax`（同 shape 同卡直接对比手写 CUDA C++ 与 PyTorch eager）；
   - **AscendC 净室算子**：`Softplus`（3 阶段流水线 + Double Buffer + 32B 对齐 + `DataCopyPad` 尾块 + AclNN 调用）。
4. **Serving & 2026 VLM 评测层（Serving Harness）**：
   - 统一 CLI、超时/重试/进程组清理、`--load-format dummy|auto` 隔离标记；
   - `Qwen2.5-7B` 并发 1–32、`TTFT/TPOT/ITL/Goodput`、非污染 APC 前缀命中率拐点、`block_size=16` 对齐验证；
   - `Qwen3-VL-8B` 纯文本 vs 单图 vs 4 图 vs 高分辨率 `896×896` 视觉 Token 膨胀与 ViT/Prefill/Decode 分解（NVTX 标点供 `nsys` 抓帧）；
   - 客观附带 1 份源码级 **`vLLM` vs `KsanaLLM` 架构对照文档**（明确标注对比版本与引用边界，**不挪用官方 `98.3%`**）。
5. **可观测性、异常降级与 100 术语封口层**：
   - `scripts/00..05` 统一退出码 + 失败留日志 + `ncu` 权限降级；
   - 自动生成 `roofline_measured.png` + `hgemm_ladder.png` + `rmsnorm_vs_triton.png` + `fa2_compare.png` + `argmax_ablation.png` + `vllm_concurrency.png` + `vllm_apc_ttft.png` + `vlm_breakdown.png`；
   - `scripts/check_terms_contract.py` 强校验 100 专业词 JSON 与真实代码路径绑定。

### 优点
- 每一层都**真实可跑、可测、可对拍**（Mac M5 跑通 CPU 多层 LLaMA2 + Tiling + 契约测试，上云只需一次 C500 + 一次 A100）。
- 面试官问“手写 CUDA vs Triton”“GPU Argmax 省哪”“为什么用 Double Buffer”“怎么处理非对齐/溢出/OOM”“为什么不虚标 98.3%”，仓库里全都有**源码行 + 异常路径 + 文档边界**直接撑住。
- 严格保留原有 `My_CUDA_Journey` 12 列 CSV 兼容，无缝对接主页和 `grape.mobi`。

### 缺点与风险
- 相比方案 B 代码量增加约 1 倍（预计总代码 ~6,000 行级），第一次上 A100/C500 时需认真跑完编测并预留 1 轮热修时间。
- 受限于单卡 A100 `sm_80` 与无 Ascend 310B 板卡，部分前沿词（TMA/NVFP4/RDMA/DeepEP）只能做到契约文档 `reference_only` 边界说明，不能产实测数据。

---

## 方案 B：最小散装基准脚本（保留初版 `d0ca959` 形态）

### 核心实现方式
- 维持当前状态：3 个独立 `.cu` 文件 + `touch_logits_kernel` 占位 micro-bench + 3 个独立 Python serving 脚本，不引入 `IBackend`、多层 LLaMA2 Decoder、KV Cache、Triton、FlashAttention-2、AclNN Runner 和异常/边界契约。

### 优点
- 改动最少，当天就能直接上云卡跑出第一批数。

### 缺点（为何不选）
- **扛不住资深面试官连环追问**：
  - “你写的 C++ LLaMA2 双后端推理框架里，Transformer Layer 和 KV Cache 在哪？” → 答不上来。
  - “简历写了 Triton，你仓库里一个 Triton 算子都没有？” → 穿帮。
  - “没有 Attention/Softmax，算子含金量停留在 Elementwise/Reduce + 基础 HGEMM。” → 区分度不足。
  - “如果输入 `hidden_dim` 不是 8 的倍数、或者 `vllm serve` 启动 OOM 了怎么处理？” → 缺乏系统性工程答辩底盘。

---

## 方案 C：重型工业级框架重写 / Fork（vLLM + CUTLASS + FA3 + Mooncake + DeepEP）

### 核心实现方式
- Fork `vllm` / `cutlass`，尝试实现 Hopper TMA/Warp-Specialized GEMM、FA3、FP8 Grouped GEMM、多机 RDMA EPD 分离与 Mooncake KV 池化。

### 优点
- 若完成度高，属于顶尖开源贡献者级别。

### 缺点（为何不选）
- **绝对错过 `2026-12-30` 死线**：编译周期长、模板报错黑盒深、依赖 H100/H800 多卡 IB 集群（候选人当前仅有单卡 A100 80GB + 模力方舟 C500）。
- **信噪比低**：面试官容易认为你在堆别人开源仓代码而非自己写的核心逻辑。

---

## 明确结论

**推荐采纳：方案 A（分层模块化完整工程）**。  
后续如确认，我将严格按照 [03-system-skeleton.md](./03-system-skeleton.md) 分两阶段补齐代码：
- **Phase 1（P0 核心闭环）**：契约与公共头 → 双后端真实 mini LLaMA2 Decoder（含 KV Cache、消融开关）→ `C500/CUDA` 兼容宏与全算子接入 → `AscendC` `aclnn_runner.cpp` + CMake → `05_plot_and_report.py` 补 `roofline_measured.png` & Argmax 表 → 子目录 README。
- **Phase 2（P1 高区分度算子）**：`FlashAttention-2 Forward`（Online Softmax 分块）+ `Triton` 对照算子（`RMSNorm` / `RoPE`）+ `vLLM vs KsanaLLM` 客观源码对比文档。
