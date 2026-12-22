# AI Infra 100 专业术语封口清单（Single Source of Truth）

> **自动渲染产物**：请修改 `docs/research/terms-100.json` 后运行 `python3 scripts/check_terms_contract.py --render-md`，勿手改本表。
> **版本 / 日期**：`1.0.0` · `2026-12-22`  
> **来源诚实说明**：整合自既有核验清单 ai-tech-blog/docs/research/terms-100.md（基于 NVIDIA/vLLM/SGLang/DeepSeek/Modal GPU Glossary 与公开 X/GitHub/Reddit 检索交叉核对）及 2026-12-22 实时 search_web 核验的 2025-2026 前沿算子与国产芯片词（因 X 登录墙限制，未虚构逐帖抓取数量）。

## 统计汇总（合计 = 100）

| 维度 | 分布 |
| :--- | :--- |
| **Level** | `core`: **52** · `intermediate`: **24** · `frontier`: **24** |
| **Scope** | `implemented`: **58** · `planned_p0`: **0** · `planned_p1`: **1** · `reference_only`: **41** |
| **Source** | `ai_tech_blog_terms_100`: **75** · `web_search_2026`: **15** · `official_vendor_docs`: **10** |

| Category | 数量 |
| :--- | ---: |
| Attention & Model Internals | 13 |
| CUDA / Triton / Kernel Eng | 14 |
| Compiler & Runtime | 7 |
| Distributed & Comm | 10 |
| Domestic NPU / GPU Stacks | 10 |
| GPU Architecture & Execution | 12 |
| LLM & VLM Serving | 16 |
| Profiling, Bench & SLO | 9 |
| Quantization & Numerics | 9 |
| **合计** | **100** |

## 封口明细（`T-001`–`T-100`）

| ID | Term | 中文 | Category | Level | Scope | Lab 映射 | 一句话释义 | 面试追问锚点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| T-001 | **SM (Streaming Multiprocessor)** | 流式多处理器 | GPU Architecture & Execution | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | GPU 内独立调度 Warp、包含计算单元、寄存器文件与共享内存的核心执行单元。 | A100 有多少个 SM，Block 数小于 SM 数会怎样？ |
| T-002 | **Warp** | 线程束 | GPU Architecture & Execution | `core` | `implemented` | `kernels/rmsnorm/rmsnorm_bench.cu` | NVIDIA GPU 的基本硬件调度单位，由 32 个以 SIMT 方式同步推进的线程组成。 | 为何 RMSNorm/RoPE 常用 32 线程整数倍作为 Block 大小？ |
| T-003 | **SIMT** | 单指令多线程 | GPU Architecture & Execution | `core` | `implemented` | `kernels/rmsnorm/rmsnorm_bench.cu` | 同一 Warp 线程共享指令发射并在各自寄存器上并行执行的模型。 | SIMT 与 CPU SIMD 在分支处理上的本质区别？ |
| T-004 | **Tensor Core** | 张量核心 | GPU Architecture & Execution | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | 面向低精度矩阵乘累加（MMA）的专用硬件单元，决定现代 GPU 算力上限。 | 为何 HGEMM V4 WMMA 远超 V3 FP32/CUDA Core 标量乘加？ |
| T-005 | **HBM** | 高带宽显存 | GPU Architecture & Execution | `core` | `implemented` | `kernels/common/roofline.py` | 2.5D 堆叠在 GPU 旁的高带宽显存，A100 SXM4 标称 2039 GB/s、C550 标称 1800 GB/s。 | 手算 batch=1 7B FP16 Decode 的物理吞吐上限？ |
| T-006 | **Shared Memory (SRAM)** | 片上共享内存 | GPU Architecture & Execution | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | SM 内显式管理的低延迟片上存储，用于线程块内数据复用与 Tile 驻留。 | V1 SMEM Tiling 相比 V0 Naive 减少了多少倍 Global 读？ |
| T-007 | **Register File** | 寄存器文件 | GPU Architecture & Execution | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | SM 最快的私有存储，按线程分配，过度占用会直接压低活跃 Warp 数。 | V2 4×4 寄存器分块如何权衡数据复用与寄存器溢出？ |
| T-008 | **L2 Cache** | 二级缓存 | GPU Architecture & Execution | `intermediate` | `implemented` | `scripts/05_plot_and_report.py` | 跨全部 SM 共享的片上缓存，可显著放大重复权重/小 shape 的有效带宽。 | 为何小 shape 实测 GB/s 有时会超过标称 HBM 带宽？ |
| T-009 | **Roofline Model** | 屋顶线模型 | GPU Architecture & Execution | `core` | `implemented` | `kernels/common/roofline.py` | 以算术强度为横轴、吞吐上限为纵轴判断算子是访存受限还是算力受限。 | 现场报出 A100 与 MetaX C550 的 FP16 Ridge Point。 |
| T-010 | **Arithmetic Intensity** | 算术强度 | GPU Architecture & Execution | `core` | `implemented` | `kernels/common/roofline.py` | FLOPs 与显存访问 Bytes 之比，用来与硬件岭点对比定位瓶颈。 | 为什么 RMSNorm 永远处于 Roofline 斜坡左侧？ |
| T-011 | **Occupancy** | 占用率 | GPU Architecture & Execution | `core` | `implemented` | `scripts/02_profile_cuda.sh` | SM 活跃 Warp 数与硬件上限之比，受寄存器、共享内存和 Block 大小制约。 | Occupancy 100% 一定最快吗？举一个反例。 |
| T-012 | **Shared Memory Bank Conflict** | 共享内存 Bank 冲突 | GPU Architecture & Execution | `intermediate` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | 同一 Warp 多线程访问同一 Bank 不同地址引发串行化的微架构瓶颈。 | 为什么给 SMEM 内维加 `+1` 或 `+8` padding 能缓解冲突？ |
| T-013 | **Warp Divergence** | 线程束分化 | CUDA / Triton / Kernel Eng | `core` | `implemented` | `kernels/rmsnorm/rmsnorm_bench.cu` | 同一 Warp 内条件分支导致硬件按路径串行执行并关闭非活跃线程。 | 尾块对齐分支在 warp 内部如何避免严重分化？ |
| T-014 | **Coalesced Memory Access** | 合并显存访问 | CUDA / Triton / Kernel Eng | `core` | `implemented` | `kernels/rope_qknorm/rope_qknorm_bench.cu` | Warp 连续线程访问连续对齐全局内存地址，合并为最少 32B/128B 事务。 | 为什么 lane t 读取 (t, t+32, t+64, t+96) 是 100% 合并访存？ |
| T-015 | **Memory Tiling** | 内存分块 | CUDA / Triton / Kernel Eng | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | 将大张量切分为适配 SRAM/寄存器的子块，最大化时间与空间局部性。 | BM=64, BN=64, BK=16 下每字节 HBM 读支撑多少 FLOPs？ |
| T-016 | **Kernel Fusion** | 算子融合 | CUDA / Triton / Kernel Eng | `core` | `implemented` | `kernels/rope_qknorm/rope_qknorm_bench.cu` | 将连续访存密集算子合并为单一 Kernel，省去中间结果 HBM 写回与启动开销。 | QK-Norm+RoPE 融合相对 4 次 launch 省掉了哪段流量？ |
| T-017 | **Double Buffering** | 双缓冲流水线 | CUDA / Triton / Kernel Eng | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | 使用两套片上缓冲区乒乓切换，让下一块数据搬运与当前块计算重叠。 | 为何 Double Buffer 理论加速比严格 ≤ 2.0×？ |
| T-018 | **Register Spilling** | 寄存器溢出 | CUDA / Triton / Kernel Eng | `intermediate` | `implemented` | `scripts/02_profile_cuda.sh` | 寄存器需求超限导致变量溢写 Local Memory（L1/HBM），性能断崖下降。 | 用 `nvcc --ptxas-options=-v` 或 `ncu` 怎么查 spill？ |
| T-019 | **PTX** | 并行线程执行中间码 | CUDA / Triton / Kernel Eng | `intermediate` | `reference_only` | — | NVIDIA 跨架构虚拟指令集，由驱动 JIT 编译为对应 SM 机器码。 | `-arch=sm_80` 与 `-gencode compute_80,sm_80` 差异？ |
| T-020 | **SASS** | GPU 原生机器汇编 | CUDA / Triton / Kernel Eng | `frontier` | `reference_only` | — | 面向特定架构的真实二进制指令，用于微架构级依赖与 Bank 排查。 | 何时需要用 `cuobjdump -sass` 而非只看 PTX？ |
| T-021 | **cp.async** | 异步全局到共享拷贝 | CUDA / Triton / Kernel Eng | `intermediate` | `planned_p1` | `kernels/hgemm/hgemm_bench.cu` | Ampere 引入的绕过寄存器从 GMEM 异步直搬 SMEM 指令，用于掩盖访存延迟。 | `V4 WMMA` 离 `cuBLAS` 剩余差距有多少来自缺 `cp.async`？ |
| T-022 | **TMA (Tensor Memory Accelerator)** | 张量内存加速器 | CUDA / Triton / Kernel Eng | `frontier` | `reference_only` | — | Hopper+ 硬件异步多维 DMA 引擎（A100 `sm_80` 不支持，故仅作边界参考）。 | TMA 相比 Ampere `cp.async` 省掉了什么地址计算开销？ |
| T-023 | **Warp Specialization** | 线程束特化 | CUDA / Triton / Kernel Eng | `frontier` | `reference_only` | — | 同一 CTA 内将 Warp 拆分为 Producer 搬运与 Consumer 计算角色以解耦流水。 | 它与普通 Double Buffering 在同步粒度上的差别？ |
| T-024 | **Persistent Kernel** | 持久化核函数 | CUDA / Triton / Kernel Eng | `intermediate` | `reference_only` | — | 仅启动与 SM 数匹配的常驻 Block 循环领取 Tile，减少 Launch 开销。 | 为何小矩阵或 FlashDecoding 场景常倾向 Persistent Kernel？ |
| T-025 | **Warp Shuffle** | 线程束洗牌原语 | CUDA / Triton / Kernel Eng | `core` | `implemented` | `kernels/rmsnorm/rmsnorm_bench.cu` | 不经 Shared Memory 直接在 Warp 寄存器间交换数据，高效完成归约与广播。 | 相比 SMEM 归约，`__shfl_down_sync` 省去了哪些指令？ |
| T-026 | **Swizzling** | 共享内存地址交错 | CUDA / Triton / Kernel Eng | `frontier` | `reference_only` | — | 对 SMEM 行列地址做 XOR 置换，无 padding 浪费地系统消除 Bank 冲突。 | XOR Swizzling 相比 `+8` padding 的显存与吞吐优势？ |
| T-027 | **AscendC** | 昇腾原生算子编程语言 | Domestic NPU / GPU Stacks | `core` | `implemented` | `kernels/ascendc_softplus/op_kernel/softplus_custom.cpp` | 华为 CANN 面向昇腾 AI Core 的 C/C++ 自定义算子开发语言与工具链。 | AscendC 的 SIMD 向量编程模型与 CUDA SIMT 有何区别？ |
| T-028 | **TPipe / TQue** | 任务流水线与缓冲队列 | Domestic NPU / GPU Stacks | `core` | `implemented` | `kernels/ascendc_softplus/op_kernel/softplus_custom.cpp` | AscendC 中协调 CopyIn / Compute / CopyOut 三阶段与双缓冲同步的核心抽象。 | `TQue<VECIN, 2>` 中 `AllocTensor/EnQue/DeQue/FreeTensor` 生命周期？ |
| T-029 | **DataCopyPad** | 非对齐填充搬运原语 | Domestic NPU / GPU Stacks | `intermediate` | `implemented` | `kernels/ascendc_softplus/op_kernel/softplus_custom.cpp` | AscendC 用于处理非 32B 整数倍尾块搬运并防止越界覆写的 DMA 接口。 | 为何 Tail Block 不能直接用普通 `DataCopy` 写回 GM？ |
| T-030 | **AclNN** | 昇腾算子调用接口 | Domestic NPU / GPU Stacks | `core` | `implemented` | `kernels/ascendc_softplus/op_runner/aclnn_runner.cpp` | CANN 两阶段高性能单算子下发接口（GetWorkspaceSize + Execute）。 | AclNN 为什么要拆成 workspace 查询和异步执行两步？ |
| T-031 | **Unified Buffer (UB)** | 昇腾片上统一缓冲区 | Domestic NPU / GPU Stacks | `core` | `implemented` | `kernels/ascendc_softplus/op_host/softplus_custom.cpp` | 昇腾 Vector Core 的片上高速 SRAM（典型 ~192KB 级），决定最大 `tileLength`。 | 启用 Double Buffer 后 `tileLength` 为何要减半以上？ |
| T-032 | **32B Alignment** | 32 字节地址对齐约束 | Domestic NPU / GPU Stacks | `core` | `implemented` | `kernels/ascendc_softplus/tests/test_softplus_tiling_and_ref.py` | 昇腾 DMA 搬运硬性要求的对齐粒度（FP16=16 元素，FP32=8 元素）。 | 如果输入共 1000003 个 FP16 元素，前核与尾核怎么切？ |
| T-033 | **Tail Block Handling** | 尾块边界处理 | Domestic NPU / GPU Stacks | `core` | `implemented` | `kernels/ascendc_softplus/op_host/softplus_custom.cpp` | 针对不能被核数或 Tile 整除的剩余元素做安全分片、防越界与负载均衡。 | 当元素总数小于 32B 时为何只启用 1 个 AI Core？ |
| T-034 | **MXMACA** | 沐曦通用计算架构 | Domestic NPU / GPU Stacks | `core` | `implemented` | `scripts/04_run_metax_c550.sh` | 沐曦曦云 C550 对应的异构计算平台与软件栈（类 CUDA 编程生态）。 | C550 在 1.8 TB/s 带宽下的软件栈迁移坑点有哪些？ |
| T-035 | **mcBLAS** | 沐曦高性能 BLAS 库 | Domestic NPU / GPU Stacks | `core` | `implemented` | `engine/include/backend_compat.hpp` | MXMACA 对标 NVIDIA `cuBLAS` 的矩阵乘与线性代数库。 | 对比手写 MatMul 时为什么必须与 `mcBLAS`/`cuBLAS` 对拍？ |
| T-036 | **CUDA Compatibility Layer** | 类 CUDA 兼容层 | Domestic NPU / GPU Stacks | `intermediate` | `implemented` | `engine/include/backend_compat.hpp` | 通过宏/头文件映射或源码转译让国产 GPU 复用标准 CUDA 算子与框架的机制。 | 兼容层能抹平硬件 Warp 宽度、SRAM 和异步指令差异吗？ |
| T-037 | **FlashAttention-2** | IO 感知分块注意力 v2 | Attention & Model Internals | `core` | `implemented` | `kernels/flash_attn/flash_attn_fwd_bench.cu` | 在片上 SRAM 分块计算注意力并避免将 O(N²) 矩阵落盘 HBM 的经典算法。 | FA2 相比 FA1 把外循环/内循环顺序互换解决了什么？ |
| T-038 | **Online Softmax** | 在线 Softmax | Attention & Model Internals | `core` | `implemented` | `kernels/flash_attn/flash_attn_fwd_bench.cu` | 流式遍历 KV 分块时动态更新局部最大值 m 和指数和 l 并重缩放输出。 | 手写 Online Softmax 遇到新块 `m_new > m_old` 的修正公式？ |
| T-039 | **FlashMLA** | MLA 潜空间解码注意力核 | Attention & Model Internals | `frontier` | `reference_only` | — | DeepSeek 开源的高吞吐 paged MLA Decode 内核，主打长上下文带宽极限。 | FlashMLA 为什么适合 Decode 访存受限阶段？ |
| T-040 | **GQA (Grouped-Query Attention)** | 分组查询注意力 | Attention & Model Internals | `core` | `implemented` | `kernels/rope_qknorm/rope_qknorm_bench.cu` | 多个 Q 头共享一组 KV 头，大幅压缩 KV Cache 显存与 Decode 带宽占用。 | Qwen3-8B (32Q/8KV) 相比 LLaMA2-7B (32Q/32KV) KV 省多少倍？ |
| T-041 | **MLA (Multi-head Latent Attention)** | 多头潜在注意力 | Attention & Model Internals | `frontier` | `reference_only` | — | 将 KV 联合投影到低秩潜空间缓存并做矩阵吸收，进一步压低长上下文显存。 | MLA 与 GQA 在 KV Cache 计算吸收上的核心差异？ |
| T-042 | **RoPE** | 旋转位置编码 | Attention & Model Internals | `core` | `implemented` | `kernels/rope_qknorm/rope_qknorm_bench.cu` | 对 Q/K 施加复平面角度旋转以编码相对位置信息，友好支持 KV 缓存复用。 | LLaMA 交错配对与 GPT-NeoX/Qwen `rotate_half` 排布区别？ |
| T-043 | **QK-Norm** | Query/Key 归一化 | Attention & Model Internals | `intermediate` | `implemented` | `kernels/rope_qknorm/rope_qknorm_bench.cu` | Qwen3 等现代架构在 RoPE 前对每头 Q/K 做 RMSNorm 以稳定注意力训练与外推。 | 为什么 QK-Norm 天然适合和 RoPE 融合成单次 Kernel？ |
| T-044 | **Gated DeltaNet** | 门控 DeltaNet 线性注意力 | Attention & Model Internals | `frontier` | `reference_only` | — | Qwen3.5 等混合架构采用的亚二次方状态空间线性注意力层。 | 混合线性注意力模型给 vLLM KV Cache 管理器带来了什么新挑战？ |
| T-045 | **SwiGLU** | 门控激活前馈层 | Attention & Model Internals | `core` | `implemented` | `engine/src/transformer_engine.cpp` | 以 `silu(gate(x)) * up(x)` 替代传统两层 FFN，主流模型常见三矩阵结构。 | 为何 LLaMA2-7B FFN 的中间维度是 `11008` 而非 `4×4096`？ |
| T-046 | **RMSNorm** | 均方根归一化 | Attention & Model Internals | `core` | `implemented` | `kernels/rmsnorm/rmsnorm_bench.cu` | 去掉减均值仅按均方根缩放的层归一化，经典 Memory-bound 算子。 | FP16 输入下为何平方求和必须用 FP32 累加？ |
| T-047 | **MoE (Mixture-of-Experts)** | 混合专家架构 | Attention & Model Internals | `intermediate` | `reference_only` | — | 按 Router 动态激活稀疏子专家，解耦总参数量与单 Token FLOPs。 | MoE 推理中显存与 All-to-All 通信瓶颈如何互相制衡？ |
| T-048 | **Grouped GEMM** | 分组矩阵乘法 | Attention & Model Internals | `frontier` | `reference_only` | — | 单次 Launch 内并行执行多组不等 M 维矩阵乘，MoE 专家算力核心。 | 为何直接对每个专家串行调用 cuBLAS 会浪费严重？ |
| T-049 | **Top-k / Top-p Sampling** | Top-k 与核采样 | Attention & Model Internals | `core` | `implemented` | `engine/src/gpu_backend.cu` | 解码阶段截断低概率词表候选的采样算子，涉及排序/归约与 Argmax 特例。 | 为何把 Argmax 留在 GPU 端能消除每步 128KB D2H 同步？ |
| T-050 | **KV Cache** | 键值缓存 | LLM & VLM Serving | `core` | `implemented` | `engine/include/kv_cache.hpp` | 缓存历史 Token 的 Key/Value 张量，用显存换取避免自回归重复算力。 | 手推 7B/8B GQA 在 BF16 下每 Token 占多少 KB KV Cache？ |
| T-051 | **PagedAttention** | 分页注意力 | LLM & VLM Serving | `core` | `implemented` | `serving_bench/bench_prefix_cache.py` | 借鉴 OS 分页将 KV Cache 切为非连续物理块，消除碎片并支持零拷贝共享。 | `block_size=16` vs `32` 在碎片率与访存效率间如何权衡？ |
| T-052 | **RadixAttention / Prefix Caching** | 前缀缓存（基数树 / APC） | LLM & VLM Serving | `intermediate` | `implemented` | `serving_bench/bench_prefix_cache.py` | 以块哈希或基数树跨请求自动复用共同前缀 KV Cache，显著降低 TTFT。 | APC 实验里为什么必须给每轮加 salt 防止跨轮缓存污染？ |
| T-053 | **Continuous Batching** | 连续批处理 | LLM & VLM Serving | `core` | `implemented` | `serving_bench/bench_offline_and_api.py` | 每个 Decode 步动态增删请求，避免静态 Batching 木桶空转。 | 并发从 1 升到 32 时为何吞吐大涨但单请求 TPOT 变慢？ |
| T-054 | **Chunked Prefill** | 分块预填充 | LLM & VLM Serving | `intermediate` | `implemented` | `docs/serving_vllm_vs_ksanallm.md` | 把长 Prompt 拆块与短 Decode 混批执行，平滑计算尖峰并压低 ITL 抖动。 | Chunked Prefill 如何解决长 prompt 对在线 Decode 的队头阻塞？ |
| T-055 | **PD Disaggregation** | Prefill 与 Decode 分离 | LLM & VLM Serving | `frontier` | `implemented` | `docs/serving_vllm_vs_ksanallm.md` | 将算力密集 Prefill 与带宽密集 Decode 拆至独立实例池并经高速网传 KV。 | 在单卡 A100 环境下为什么不硬测多机 PD 分离？ |
| T-056 | **EPD Disaggregation** | VLM 编码-预填充-解码分离 | LLM & VLM Serving | `frontier` | `implemented` | `serving_bench/bench_vlm_breakdown.py` | 多模态服务中进一步将 ViT Encoder 与 LLM Prefill/Decode 解耦伸缩。 | 多图请求中 ViT 占比多高时才值得上 EPD 分离？ |
| T-057 | **ViT Encoder Bottleneck** | 视觉编码器瓶颈 | LLM & VLM Serving | `intermediate` | `implemented` | `serving_bench/bench_vlm_breakdown.py` | 大图/多图引发巨量视觉 Token 和 ViT 算力争抢，拖垮同机 LLM Decode。 | 从 `1×448` 变 `4×448` / `1×896`，`prompt_tokens` 如何变化？ |
| T-058 | **Mooncake** | KVCache 中心化分离平台 | LLM & VLM Serving | `frontier` | `reference_only` | — | 将闲置 CPU/DRAM/SSD/NIC 池化为全局 KV 存储以服务超长上下文的平台。 | Mooncake 与单机 PagedAttention Prefix Cache 的层次差异？ |
| T-059 | **NIXL** | NVIDIA KV 传输库 | LLM & VLM Serving | `frontier` | `reference_only` | — | 面向 PD/EPD 分离的点对点零拷贝 KV 传输库（支持 RDMA/NVLink/NVMe）。 | 为何分离推理瓶颈会从 HBM 转移到跨节点 NIC 带宽？ |
| T-060 | **Speculative Decoding** | 投机解码 | LLM & VLM Serving | `intermediate` | `reference_only` | — | 小模型起草多步由大模型单次并行验证，将带宽受限转化为算力并行。 | 大并发 Compute-bound 场景下投机解码为何可能反而变慢？ |
| T-061 | **EAGLE** | 特征级树状投机解码 | LLM & VLM Serving | `frontier` | `reference_only` | — | 基于高层隐状态的轻量草稿头树状验证方法，接受率显著高于小词表模型。 | EAGLE 为何比独立草稿模型更省显存且接受率更高？ |
| T-062 | **MTP (Multi-Token Prediction)** | 多 Token 预测头 | LLM & VLM Serving | `frontier` | `reference_only` | — | 预训练原生附加未来多位置预测头，推理期可直接充当草稿校验器。 | MTP 如何改变 Decode 算术强度？ |
| T-063 | **Preemption & Swap/Recompute** | 抢占与换出/重算 | LLM & VLM Serving | `intermediate` | `implemented` | `docs/serving_vllm_vs_ksanallm.md` | KV 池满时驱逐低优请求并采用 Swap-to-CPU 或 Recompute 防 OOM。 | PCIe 带宽低或前缀短时为何重算通常比 Swap 更快？ |
| T-064 | **KV Cache Offloading** | KV 缓存分级卸载 | LLM & VLM Serving | `intermediate` | `reference_only` | — | 将冷会话 KV 异步下沉到 Host DRAM 或 NVMe 以扩展有效并发与上下文。 | 何时 Host->Device PCIe 恢复耗时小于重算 Prefill？ |
| T-065 | **FlashInfer** | FlashInfer 推理注意力库 | LLM & VLM Serving | `frontier` | `reference_only` | — | 面向 Serving 变长分页注意力与采样的 JIT Kernel 库。 | vLLM / SGLang 集成 FlashInfer 主要收益在哪些场景？ |
| T-066 | **BF16** | 脑浮点 16 位格式 | Quantization & Numerics | `core` | `implemented` | `configs/serving_qwen25_7b.json` | 保留 FP32 8 位指数域与 7 位尾数，兼具大动态范围与半精度带宽优势。 | 为什么现代 Serving 普遍偏好 BF16 而非 FP16？ |
| T-067 | **FP32 Accumulation** | FP32 高精度累加 | Quantization & Numerics | `core` | `implemented` | `kernels/hgemm/hgemm_bench.cu` | 低精度乘加时用 FP32 存累加器以防舍入失真和溢出（如 WMMA/cuBLAS）。 | 如果 HGEMM 累加器全用 FP16，在 K=4096 时会出现什么现象？ |
| T-068 | **FP8 (E4M3 / E5M2)** | FP8 八位浮点格式 | Quantization & Numerics | `intermediate` | `reference_only` | — | Hopper/Blackwell 原生 8-bit 浮点（A100 `sm_80` 无原生 FP8 Tensor Core）。 | 为何权重与前向激活常用 E4M3 而梯度偏 E5M2？ |
| T-069 | **NVFP4** | NVIDIA 4 位浮点格式 | Quantization & Numerics | `frontier` | `reference_only` | — | Blackwell 原生双层缩放 FP4（16 元素共享 E4M3 缩放 + 全局 FP32 缩放）。 | NVFP4 相比普通 INT4 分组量化的硬件解码优势？ |
| T-070 | **MXFP4** | 微缩放 4 位浮点格式 | Quantization & Numerics | `frontier` | `reference_only` | — | OCP 标准共享指数块缩放 FP4，以极低元数据换取高数值稳定性。 | MXFP4 与 NVFP4 在块大小与 Scale 表示上的区别？ |
| T-071 | **AWQ** | 激活感知权重量化 | Quantization & Numerics | `core` | `reference_only` | — | 识别并缩放保护约 1% 显著权重通道的 W4A16 量化方法。 | 为何 AWQ 仅需少量校准数据且对 Decode 加速明显？ |
| T-072 | **GPTQ** | GPTQ 二阶近似量化 | Quantization & Numerics | `core` | `reference_only` | — | 用近似 Hessian 信息逐列量化并补偿误差的 PTQ 算法。 | W4A16 在小 Batch 和超大 Batch 下哪一个加速更大？ |
| T-073 | **KV Cache Quantization** | KV 缓存量化 | Quantization & Numerics | `core` | `reference_only` | — | 将 KV 张量压缩到 FP8/INT8/INT4 存储，直接倍增可支撑上下文与并发。 | KV 量化对精度最敏感的是 K 还是 V？ |
| T-074 | **Per-Group Scaling** | 分组缩放量化 | Quantization & Numerics | `intermediate` | `reference_only` | — | 每 64/128 个元素共享独立 Scale，抑制离群值拉偏整体动态范围。 | `group_size=128` 相比 `per-tensor` 多出多少显存元数据？ |
| T-075 | **Tensor Parallelism (TP)** | 张量并行 | Distributed & Comm | `core` | `reference_only` | — | 将单层权重沿行列切分到高速互联多卡，每层需两次 AllReduce 同步。 | 为何 TP 一般限制在单机 NVLink 域内而非跨机以太网？ |
| T-076 | **Pipeline Parallelism (PP)** | 流水线并行 | Distributed & Comm | `core` | `reference_only` | — | 按 Transformer 层切分至多卡多机，通信量低但需 micro-batch 压气泡。 | PP 推理与 TP 推理在单请求延迟 vs 吞吐上的取舍？ |
| T-077 | **Expert Parallelism (EP)** | 专家并行 | Distributed & Comm | `frontier` | `reference_only` | — | 将 MoE 专家分散多卡，按路由触发不均衡 All-to-All Dispatch/Combine。 | 负载不均导致 Straggler 时有哪些路由负载均衡策略？ |
| T-078 | **Context Parallelism (CP)** | 上下文并行 / Ring Attention | Distributed & Comm | `frontier` | `reference_only` | — | 沿序列维把超长上下文切多卡并环形流水传 KV 块，突破单卡显存墙。 | Ring Attention 如何重叠 KV 通信与本地 Attention 计算？ |
| T-079 | **AllReduce** | 全归约集合通信 | Distributed & Comm | `core` | `reference_only` | — | 归约所有进程张量并广播回全员，TP 与 DP 的基础原语。 | Ring AllReduce 与 Tree AllReduce 在小消息/大消息下谁快？ |
| T-080 | **All-to-All** | 全对全集合通信 | Distributed & Comm | `intermediate` | `reference_only` | — | 每个 Rank 给所有其他 Rank 发各自不同的分片，MoE 路由核心瓶颈。 | All-to-All 为什么对尾延迟和网络拥塞极其敏感？ |
| T-081 | **DeepEP** | DeepSeek 专家并行通信库 | Distributed & Comm | `frontier` | `reference_only` | — | 面向 MoE 的高吞吐/低延迟 NVLink+RDMA All-to-All 分发与汇聚库。 | DeepEP 为什么拆分训练高吞吐核与推理低延迟核？ |
| T-082 | **NVLink / NVSwitch** | 节点内高速互联总线 | Distributed & Comm | `core` | `reference_only` | — | NVIDIA GPU 间 Scale-Up 专用直连与交换芯片，带宽数倍于 PCIe。 | A100 NVLink (600 GB/s 双向) 相对 PCIe Gen4 (64 GB/s) 的差距？ |
| T-083 | **RDMA / GPUDirect RDMA** | 远程显存直通网络 | Distributed & Comm | `intermediate` | `reference_only` | — | 绕过 CPU 与内核协议栈，让网卡直接读写远端 GPU HBM 显存。 | RoCEv2 与 InfiniBand 在部署成本和拥塞控制上的权衡？ |
| T-084 | **NCCL** | NVIDIA 集合通信库 | Distributed & Comm | `core` | `reference_only` | — | 拓扑感知的多 GPU 集合通信运行时，支持 Ring/Tree/NVLS 协议。 | 多卡排查 NCCL Hang 首先要查哪些环境变量与日志？ |
| T-085 | **CUDA Graph** | CUDA 图捕获与重放 | Compiler & Runtime | `core` | `reference_only` | — | 录制成 DAG 后一次发射，消除 Decode 阶段数百个小 Kernel 的 CPU Launch 气泡。 | 为什么动态 Shape 会迫使 vLLM 维护多个 CUDA Graph bucket？ |
| T-086 | **torch.compile / TorchInductor** | PyTorch 图编译与代码生成 | Compiler & Runtime | `intermediate` | `reference_only` | — | 通过 TorchDynamo 捕图并由 Inductor 自动融合生成 Triton/C++ Kernel。 | Graph Break 会带来什么性能后果？ |
| T-087 | **Triton DSL** | Triton 块级 GPU 编程语言 | Compiler & Runtime | `core` | `implemented` | `kernels/triton_ops/bench_triton_vs_cuda.py` | 面向 Tile 编程的 Python DSL，显著降低融合 Kernel 开发门槛。 | 同为 RMSNorm，手写 CUDA C++ 相比 Triton 优势在哪？ |
| T-088 | **TileLang** | 跨硬件 Tile 级 DSL | Compiler & Runtime | `frontier` | `reference_only` | — | 基于 TVM 生态的 Pythonic 算子 DSL，支持 CUDA/ROCm/Metal/Ascend。 | TileLang 相比 Triton 多暴露了哪些底层存储与流水控制权？ |
| T-089 | **CuTe / CUTLASS** | CuTe 代数布局与 GEMM 模板库 | Compiler & Runtime | `frontier` | `reference_only` | — | NVIDIA 开源的高性能矩阵乘库，以代数 Layout 抽象线程与张量映射。 | 为何手写 WMMA 很难追平 CUTLASS 模板生成的 95%+ cuBLAS？ |
| T-090 | **MLIR** | 多级中间表示编译器框架 | Compiler & Runtime | `frontier` | `reference_only` | — | 支持自定义 Dialect 与渐进式 Lowering 的通用底座（驱动 Triton/XLA）。 | Dialect 分层相比单一 IR 解决的核心痛点？ |
| T-091 | **DeepGEMM** | 轻量低精度矩阵乘库 | Compiler & Runtime | `frontier` | `reference_only` | — | DeepSeek 开源的精简 FP8/FP4 GEMM 库，以极少代码逼近硬件极限。 | JIT 编译特化 shape 在 DeepGEMM 里省去了什么开销？ |
| T-092 | **TTFT** | 首字延迟 | Profiling, Bench & SLO | `core` | `implemented` | `serving_bench/bench_offline_and_api.py` | 请求到达至收到首 Token 的耗时，主要由排队、前缀命中与 Prefill 决定。 | TTFT 突然飙升，如何区分是排队积压还是 Prefill 慢？ |
| T-093 | **TPOT** | 平均每输出 Token 耗时 | Profiling, Bench & SLO | `core` | `implemented` | `serving_bench/bench_offline_and_api.py` | 扣除首字后每输出 Token 平均耗时，决定流式生成体感速度。 | 为何用 SSE 逐 chunk 计时而非只算 `e2e / out_len`？ |
| T-094 | **ITL (Inter-Token Latency)** | 词间延迟分布 | Profiling, Bench & SLO | `intermediate` | `implemented` | `serving_bench/bench_offline_and_api.py` | 相邻输出 Token 的真实到达间隔（看 P95/P99），比均值更能暴露卡顿。 | 均值 TPOT 正常但 ITL P99 突然 200ms 常见原因是什么？ |
| T-095 | **Goodput** | SLA 有效吞吐量 | Profiling, Bench & SLO | `intermediate` | `implemented` | `serving_bench/bench_offline_and_api.py` | 仅计入同时满足 TTFT 与 TPOT SLO 阈值的请求吞吐，防离线刷峰值误导。 | 吞吐最高点与 Goodput 最高点为什么通常不重合？ |
| T-096 | **P99 Tail Latency** | P99 尾延迟 | Profiling, Bench & SLO | `core` | `implemented` | `serving_bench/bench_offline_and_api.py` | 99% 请求的延迟上限，高并发长短混跑下受排队和抢占剧烈放大。 | 为什么单轮并发测出来的 P99 要标清样本数 `num_requests`？ |
| T-097 | **MFU / MBU** | 模型算力 / 带宽利用率 | Profiling, Bench & SLO | `core` | `implemented` | `scripts/05_plot_and_report.py` | 实测算力或显存流量占硬件标称峰值比例，刻画 Prefill 与 Decode 效率。 | 同一模型在相同 GPU 上为何 MBU 可以 70% 但 MFU 不到 5%？ |
| T-098 | **Nsight Compute / Nsight Systems** | NVIDIA 内核与系统剖析器 | Profiling, Bench & SLO | `core` | `implemented` | `scripts/02_profile_cuda.sh` | `nsys` 抓全局时间线与同步气泡，`ncu` 下钻单核 Roofline 与 Warp Stall。 | 遇到云容器 `ERR_NVGPUCTRPERM` 怎么优雅降级取证？ |
| T-099 | **Cold Start Latency** | 冷启动延迟 | Profiling, Bench & SLO | `intermediate` | `implemented` | `serving_bench/bench_prefix_cache.py` | 包含首次请求未命中前缀缓存与实例初始化/预热的冷启动延迟。 | 为何压测脚本必须在正式计时前做 warmup 且区分 cold #1？ |
| T-100 | **Reproducibility Harness** | 可复现评测基准脚手架 | Profiling, Bench & SLO | `core` | `implemented` | `ENVIRONMENT.md` | 固化环境指纹、模型 SHA、`dummy`/`auto` 标记、采样与原始日志的工程底座。 | 为什么不带环境指纹与 dtype 的加速比毫无面试说服力？ |
