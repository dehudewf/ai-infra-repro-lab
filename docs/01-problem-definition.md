# 01 · 调研与问题定义（`ai-infra-repro-lab`）

> 状态：`DRAFT_FOR_SIGN_OFF` — 依据 [handoff_ai_infra_resume.md](file:///Users/xiaohuiwei/.gemini/antigravity/brain/de4acda5-6b6f-4973-9d87-4925adecda79/handoff_ai_infra_resume.md) 及其 3 份配套文档编制。  
> 约束：**在本文件及 `02-options.md`、`03-system-skeleton.md` 获确认前，不继续大改实现代码**。  
> 投递死线：**`2026-12-30`**（当前 `2026-12-22`，剩余 8 天）。

---

## 1. 上游事实与需求基线（来自交接文档，零编造）

### 1.1 候选人目标岗位与履历缺口
| 经历 / 项目（交接文档已核实） | 真实内容 | 当前核心短板 | 本项目如何正面承接（Clean-room 独立复现） |
| :--- | :--- | :--- | :--- |
| **沐曦集成电路（上海）** · `2026.03–06` | C++ + MetaX C550 轻量级 LLaMA/LLaMA2 推理框架（CPU/GPU 双后端）；`Add/RMSNorm/MatMul/Embedding/RoPE` GPU 路径；Profiling 后落地 GPU Argmax、Input Token Buffer 复用、SentencePiece 解码缓存 | **缺真实性能数字**；工作代码留存公司虚拟机不可带出 | 重建 **真正双后端 C++ LLaMA2 Decoder 推理框架**（含 KV Cache、多层前向、逐层误差对齐、GPU Argmax/Buffer 复用/解码缓存开关），并在 **模力方舟 C550 SSH** 上拿真实数据 |
| **上海洽太信息科技** · `2026.01–02` | vLLM 部署 `Qwen2.5-7B`，offline + OpenAI API Serving，`batch 1~32`，Prefix Caching 验证，对比 vLLM 与 KsanaLLM | **缺显卡型号、精度、压测数字**；原简历偏“读源码笔记” | 构建 **可复现 Serving 评测套件**（`Qwen2.5-7B` 回归 + 并发 1–32 + 非污染 APC 拐点 + vLLM vs KsanaLLM 源码级结构对比笔记），并在 **A100 80GB** 上拿真实日志 |
| **AscendC `Softplus` 算子** · `2026.01–04` | Atlas 200I DK A2（Ascend 310B）；Host 注册/推导/tiling + Kernel `CopyIn/Compute/CopyOut` + Double Buffer + AclNN + Python 精度校验 | **缺 dtype、UB/32B 对齐值、误差、耗时/带宽**；单算子复杂度偏入门 | 补齐 **完整 AscendC 工程**（Host + Kernel + AclNN Runner 调用侧 + CMake/说明 + CPU 数学参考与 32B/Tail/溢出全量边界测试）；无真板时如实标 `Pending Hardware` |
| **2025–2026 市场新要求**（交接指南） | 面试官要求高含金量代表算子（`HGEMM` / `FlashAttention-2` / `Triton` 对照）与 **2025–2026 现代模型 VLM Infra**（`Qwen3-8B` / `Qwen3-VL-8B` / `Qwen3.5-9B`） | 当前无 Triton kernel、无 Attention/Softmax、无现代 VLM 多图拆解 | 新增 **`HGEMM` 阶梯（vs `cuBLAS`）**、**`Qwen3` 融合 `QK-Norm+RoPE`**、**`FlashAttention-2`（Online Softmax 分块）**、**`Triton` 对照算子**、`Qwen3-VL-8B` 多图 ViT/Prefill/Decode 拆解 |
| **华东师大** · `2025.06–09` | 传统医学多模态融合算法（MRI/X光/超声），AUC-ROC `0.92`，SCI 二区 Under Review | 与 VLM 系统 Infra 不同，不可混为一谈 | **明确划出边界**：本仓库不强行塞入医学图像代码，仅在顶层文档注明其属于算法研究线 |

### 1.2 已核验的硬件物理天花板（仅作 Roofline 合理性校验）
- **NVIDIA A100 80GB（云卡可用）**：`SXM4` HBM2e `2039 GB/s` / `PCIe` `1935 GB/s`，dense FP16/BF16 Tensor Core `312 TFLOPS`（FP32 `19.5 TFLOPS`），岭点 `~153.0 FLOP/B`（SXM4）。
- **MetaX C550（模力方舟 SSH 可用）**：OAM 450W（XCORE 1.0），64GB HBM2e，标称 `1.6–1.8 TB/s`；FP16/BF16 `~277–280 TFLOPS`，FP32 矢量/矩阵 `~15/36 TFLOPS`，INT8 `~400–560 TOPS`，MetaXLink 8 卡 `896 GB/s`，岭点 `155.6 FLOP/B`（按 `280 / 1.8`）。
- **Ascend 310B / Atlas 200I DK A2（当前无板卡）**：FP16 `4 TFLOPS`（增强 `10 TFLOPS`），LPDDR4X `25.6–51.2 GB/s`；Double Buffer 理论加速严格 `≤ 2.0×`（社区常见 `1.18×–1.43×`）。
- **Apple M5（本机开发机）**：24GB 统一内存，`torch 2.8.0 (mps=True)`，有 `clang++`/`git`/`gh`，**无 `nvcc`/`nvidia-smi`/`cmake`**——仅做本地开发、CPU/参考实现验证与报告生成。

### 1.3 外部调研口径与 X 100 个专业名词封口要求
- **诚实说明来源限制**：X（Twitter）存在登录墙与反爬限制，无法全量实时抓取 100 条 X 帖子。本次调研综合交叉核验了：
  1. 既有已核验仓库研究 `ai-tech-blog/docs/research/terms-100.md`（来源：NVIDIA / vLLM / SGLang / DeepSeek / Modal GPU Glossary / `search_web` 交叉核对 `50 X + 30 GitHub + 20 Reddit`）；
  2. 2026-12-22 实时 `search_web` 补充的 2025–2026 前沿算子与国产芯片词（`DeepGEMM`、`FlashMLA`、`DeepEP`、`TileLang`、`CuTe DSL`、`Gated DeltaNet`、`EPD`、`Mooncake`、`NIXL`、`MXMACA`、`mcBLAS`、`AscendC`、`TPipe/TQue`、`DataCopyPad`、`AclNN`）。
- **“封口”定义**：不是堆一张空词表，而是把 **100 个去重专业词** 固化为机器可校验的 **`docs/research/terms-100.json`**（单一事实源）→ 自动生成 `docs/research/terms-100.md`，由 **`scripts/check_terms_contract.py`** 强校验：精确数量 `= 100`、零重复、枚举合法、**每个 `implemented` / `planned` 词必须映射到仓库内的真实代码或文档路径**，每个 `reference_only` 词必须显式标注“未在本仓库实现的原因与适用边界”，以及每条附带 **面试追问锚点（`interview_hook`）**。

---

## 2. 现有初版仓库审计（为何必须先补设计再补代码）

当前 `ai-infra-repro-lab`（commit `d0ca959`，35 文件 / 3485 行）存在 6 个结构性不足，若不升级，面对面试官连环追问会有明显破绽：

1. **`cpp_infer_micro` 太单薄**：CPU 端只有 6 个独立函数，**没有** Transformer Layer、KV Cache、权重加载/生成循环；GPU 端只有 `gpu_argmax_reuse.cu`（含占位 `touch_logits_kernel`），**不是真正的 CPU/GPU 双后端 LLaMA2 推理引擎**。
2. **缺关键算子覆盖**：有 `RMSNorm` / `QK-Norm+RoPE` / `HGEMM`，但**缺 `FlashAttention-2`（Online Softmax）与 `Triton` 对照实现**（简历技能栏写了 `Triton`）。
3. **AscendC 缺调用侧闭环**：有 `op_host/`、`op_kernel/` 与 Python 单元测试，但缺 `AclNN` Runner 示例、`CMakeLists.txt` 和逐行设计说明。
4. **C550 端覆盖不全**：`scripts/04_run_metax_c550.sh` 目前只试编 `rmsnorm`，未接入 `rope_qknorm`、`hgemm`（`mcBLAS` 适配）和双后端微引擎。
5. **观测与报告链未闭环**：`llama_micro_bench` 指标未写入 CSV/REPORT，`05_plot_and_report.py` 缺 **`roofline_measured.png`** 真实落点图，缺统一错误码与异常处理矩阵。
6. **文档与契约缺失**：缺 `01/02/03` 架构文档、缺 `100` 术语封口校验、缺各子目录 README 导读。

---

## 3. 核心目标、验收标准与非目标

### 核心目标
打造一个 **经得起资深 AI Infra 面试官连环批判的、相对完整的 Clean-room 工程仓库**，做到：
- **纵向贯通**：从底层算子（CUDA / Triton / MetaX C550 / AscendC）→ **C++ 双后端 LLaMA2 推理微引擎（含 KV Cache 与多层前向）** → **vLLM Serving & APC & Qwen3-VL-8B VLM 拆解** → **Profiling / Roofline / 自动报告** → **100 专业词封口契约**。
- **横向可审计**：每一条简历描述、每一张表、每一个数字都能 1 跳定位到源码、配置、原始 log、`env.json` 和理论 Roofline 上限。
- **诚实可证伪**：无公司私有代码、无伪造数据、无混用 `dummy` 与真权重、无虚标 `Ascend 310B` 板端成绩。

### 验收标准（Definition of Done）
1. `docs/01`, `02`, `03` + `docs/research/terms-100.{json,md}` 齐全且通过 `scripts/check_terms_contract.py`（精确 100 词、零悬空路径）。
2. 双后端 C++ 推理引擎能在 **Mac M5（CPU）** 跑通端到端多层 Transformer + KV Cache + Greedy/Argmax Decode + SentencePiece-style 缓存测试，且能在 **A100 / C550** 编译 GPU 后端并校验 **CPU vs GPU logits 误差 `< 1e-3`（FP16）/ `< 1e-5`（FP32）**。
3. 算子套件包含 **`RMSNorm`、`QK-Norm+RoPE`、`HGEMM`（vs `cuBLAS`/`mcBLAS`）、`FlashAttention-2`（Online Softmax vs SDPA）、`Triton` 对照算子、AscendC `Softplus`（含 AclNN Runner）**，全部覆盖正常 shape、非对齐尾块、极端数值边界测试。
4. Serving 套件支持 `dummy`（0 GB 秒跑）和 `--real-weights`（ModelScope 无卡预下载）双模式，自动防跨用例前缀缓存污染，完整捕获 `TTFT P50/P95/P99`、`TPOT/ITL`、`Goodput`、`peak_mem` 与 VLM 视觉 Token 膨胀。
5. **在 `2026-12-30` 之前**完成 C550 + A100 至少 1 轮完整真机实测并回填 `grape.mobi` 与 1 页 PDF 简历。

### 明确非目标（守住 8 天死线）
- **不做**多机 RDMA/NCCL/DeepEP 万卡通信集群（单卡 A100 无法验证，只在 `terms-100` 标注 `reference_only` 边界）。
- **不做** Hopper `sm_90` TMA / Blackwell `sm_100` NVFP4 硬件指令实测（A100 为 `sm_80`，严禁写跑不了的假 benchmark）。
- **不从零重写** vLLM / SGLang 调度器或完整训练框架。
- **不包含**华东师大医学图像项目代码或任何公司内部虚拟机文件。

---

## 4. 风险清单与对策

| 风险 | 影响 | 缓解设计（写入 `03-system-skeleton.md`） |
| :--- | :--- | :--- |
| **真机首次编译报错（CUDA/MXMACA 差异）** | 烧云卡机时 | 抽象 `backend_compat.hpp` 隔离 `cuda*` / `mc*` / `cublas` / `mcblas` 宏；提供 CPU 独立单测先验 |
| **云容器禁 `ncu`（`ERR_NVGPUCTRPERM`）** | 拿不到硬件计数器 | 自动探测并优雅降级到 `nsys` + `cudaEvent` + PyTorch Profiler，显式记录状态不中断流程 |
| **A100 运行 `Qwen3-VL-8B` OOM / 版本冲突** | Serving 阶段失败 | 显式释放前序 `vllm serve` 进程（`trap cleanup EXIT`）、配置 `max_model_len` 上限、报错时保留 `vllm_server.log` |
| **战线拉太长赶不上 12.30** | 无真数据交卷 | 严格分 **P0（端到端核心闭环）** → **P1（Triton + FA2 加分项）**，每阶段独立可运行 |
| **`terms-100` 沦为空话堆砌** | 面试官问“你真用过？” | 强字段 `scope` + `lab_path` + `interview_hook`，诚实区分 `implemented` 与 `reference_only` |
