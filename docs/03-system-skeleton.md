# 03 · 系统骨架与完整架构设计（基于方案 A）

> 前置依据：[01-problem-definition.md](./01-problem-definition.md)、[02-options.md](./02-options.md)。  
> 本文件定义：**模块职责、目标目录树、全部 API 契约、核心数据结构、异常处理与降级矩阵、全量边界条件、架构/时序图、与 100 专业词的封口关系**。

---

## 1. 整体分层架构图

```mermaid
flowchart TB
  subgraph Docs["Layer 0 · 设计、契约与术语封口 (docs/ & contracts/)"]
    D1["01 问题定义 / 02 方案对比 / 03 系统骨架"]
    T100["terms-100.json -> terms-100.md\n(check_terms_contract.py)"]
    CFG["configs/*.json (Shapes / Serving / C550 / A100)"]
  end

  subgraph Core["Layer 1 · 核心契约与数据层 (core/ & kernels/common/)"]
    ST["Status / ErrorCode / TensorDesc / DType"]
    RF["roofline.py (A100 / 4090 / 5090 / L20 / C550 / 910B2 / 310B)"]
    CSV["summary.csv (12-col My_CUDA_Journey 兼容)\n+ summary_extended.csv + env_*.json"]
  end

  subgraph Compute["Layer 2 · 多后端算子与微引擎层"]
    ENG["engine/ (C++17 LLaMA2 Decoder + KV Cache\n+ IBackend: CPU Golden / CUDA / MXMACA)"]
    CU["kernels/cuda/ (RMSNorm, QK-Norm+RoPE,\nHGEMM V0-V5, FlashAttention-2 Fwd)"]
    TR["kernels/triton/ (RMSNorm, RoPE, Softmax vs CUDA)"]
    AS["kernels/ascendc_softplus/ (Host + Kernel +\nAclNN Runner + Tiling/Ref Unit Tests)"]
  end

  subgraph Serve["Layer 3 · LLM / VLM Serving 评测层 (serving_bench/)"]
    VLLM["bench_offline_and_api.py (1..32, Goodput)"]
    APC["bench_prefix_cache.py (Cold/Warm, Salt 防污染)"]
    VLM["bench_vlm_breakdown.py (Qwen3-VL-8B, NVTX)"]
    ARCH["docs/serving_vllm_vs_ksanallm.md"]
  end

  subgraph Obs["Layer 4 · 观测、校验与自动报告 (scripts/)"]
    S0["00_collect_env.py (ncu ERR_NVGPUCTRPERM 探测)"]
    S1["01_run_cuda_bench.sh / 04_run_metax_c550.sh"]
    S2["02_profile_cuda.sh (ncu -> nsys 自动降级)"]
    S5["05_plot_and_report.py (Roofline校验 + 出图 + REPORT.md)"]
  end

  Docs --> Core
  Core --> Compute
  Core --> Serve
  Compute --> Obs
  Serve --> Obs
  Obs -->|"真实日志回填"| CSV
```

---

## 2. 模块拆分与职责（8 大模块）

| # | 模块 | 目录 / 文件 | 核心职责 | 运行平台 |
| :--- | :--- | :--- | :--- | :--- |
| M1 | **设计文档与 100 术语封口** | `docs/`、`scripts/check_terms_contract.py` | 固化调研、方案、架构；校验 100 术语 JSON↔MD 与真实代码路径绑定 | 任意（Mac/Linux） |
| M2 | **公共契约与 Roofline** | `engine/include/status.hpp`、`tensor.hpp`、`backend_compat.hpp`、`kernels/common/{cuda_utils.cuh,roofline.py}` | 统一错误码、Tensor 元数据、CUDA/MACA 编译宏、硬件物理天花板、CSV/JSON Schema | 全平台 |
| M3 | **CUDA C++ 算子阶梯** | `kernels/{rmsnorm,rope_qknorm,hgemm,flash_attn}/` | `RMSNorm`、`QK-Norm+RoPE`、`HGEMM`（vs `cuBLAS`/`mcBLAS`）、`FlashAttention-2 Forward`（Online Softmax vs SDPA），每项含逐级优化与 Golden 校验 | A100 / 4090 / 部分 C550 |
| M4 | **Triton 对照算子** | `kernels/triton_ops/` | Python Triton 实现 `RMSNorm` / `RoPE` / `Softmax`，与同卡手写 CUDA C++ 及 PyTorch eager 做横向对比 | A100 / 4090（Linux CUDA） |
| M5 | **AscendC `Softplus` 算子** | `kernels/ascendc_softplus/` | 完整 Host 注册/推导/tiling、Kernel 3 阶段流水线双缓冲、`DataCopyPad` 尾块、`op_runner/aclnn_runner.cpp` + CMake + CPU 模拟单测 | 310B 板端（`Pending Hardware`）；单测在 Mac/Linux |
| M6 | **C++ 双后端 LLaMA2 推理引擎** | `engine/`（升级自初版 `cpp_infer_micro/`） | **真正的 mini LLaMA2 Decoder**（Embedding → N 层 Transformer：RMSNorm → QKV → RoPE → Causal MHA + KV Cache → O-Proj → RMSNorm → SwiGLU FFN → Final RMSNorm → LM Head → Argmax），CPU/GPU 双后端接口完全一致；支持 **3 项消融开关**（`--gpu-argmax`、`--reuse-token-buf`、`--decode-cache`）与权重格式（确定性伪权重校验 / 可选真实 `.bin` 权重） | CPU: Mac/Linux；GPU: A100/C550 |
| M7 | **Serving & VLM 评测套件** | `serving_bench/` | `Qwen2.5-7B` 并发 1–32、`TTFT/TPOT/ITL/Goodput`、非污染 APC、`Qwen3-VL-8B` 多图分解（NVTX）+ `dummy`/`real` 严格隔离 | A100 80GB |
| M8 | **观测、测试与报告管线** | `scripts/00..05`、`tests/`、`results/` | 环境指纹、权限自检降级、异常捕获、Roofline 超限告警、全自动出图与 `REPORT.md` 生成 | Mac（单测/报告）+ C550/A100（压测） |

---

## 3. 目标目录树（标明保留 / 升级 / 新增）

```text
ai-infra-repro-lab/
├── README.md                                  # [升级] 30s 面试导航 + 简历映射 + 实测总览
├── ENVIRONMENT.md                             # [保留] 环境指纹与审计铁律
├── LICENSE / .gitignore                       # [保留]
├── docs/
│   ├── 01-problem-definition.md               # [新增·本轮] 调研与问题定义
│   ├── 02-options.md                          # [新增·本轮] 3 方案对比与选型
│   ├── 03-system-skeleton.md                  # [新增·本轮] 架构/API/数据结构/异常/边界
│   ├── serving_vllm_vs_ksanallm.md            # [待补·P1] 客观源码对比（带 commit，零抄 98.3%）
│   └── research/
│       ├── terms-100.json                     # [新增·本轮] 100 术语单一事实源（封口 JSON）
│       └── terms-100.md                       # [新增·本轮] 由脚本自动渲染的 100 术语表
├── configs/                                   # [保留+扩展] shapes/serving/c550/a100
├── engine/                                    # [升级自 cpp_infer_micro/] 真实双后端 LLaMA2 微引擎
│   ├── CMakeLists.txt
│   ├── README.md
│   ├── include/
│   │   ├── status.hpp                         # ErrorCode + Result/CHECK 宏
│   │   ├── tensor.hpp                         # DType / Shape / TensorView / Alignment check
│   │   ├── model_config.hpp                   # TransformerConfig / AblationFlags
│   │   ├── kv_cache.hpp                       # Contiguous + Paged-block-style KV 池 & 水位统计
│   │   ├── backend.hpp                        # IBackend 纯虚双后端接口
│   │   └── backend_compat.hpp                 # CUDA / MetaX MXMACA 条件编译适配
│   ├── src/
│   │   ├── cpu_backend.cpp                    # Golden FP32 参考实现（全部算子 + SwiGLU + MHA）
│   │   ├── gpu_backend.cu                     # GPU 实现（Add/RMSNorm/RoPE/MatVec/MatMul/Attn/Argmax）
│   │   ├── transformer_engine.cpp             # N 层 Decoder 前向 + KV Cache + Generate 循环 + 消融计时
│   │   └── main.cpp                           # CLI 入口（--backend cpu|gpu|verify, --layers, --seq, 消融开关）
│   └── tests/
│       └── test_engine_cpu.cpp                # CPU 边界/KV 溢界/数值对齐单元测试
├── kernels/
│   ├── common/{cuda_utils.cuh, roofline.py}   # [保留+扩展]
│   ├── rmsnorm/{rmsnorm_bench.cu, README.md}  # [保留+补 README]
│   ├── rope_qknorm/{rope_qknorm_bench.cu, README.md}
│   ├── hgemm/{hgemm_bench.cu, README.md}
│   ├── flash_attn/                            # [新增·P1] Online Softmax -> Tiled FA2 Fwd vs SDPA
│   │   ├── flash_attn_fwd_bench.cu
│   │   ├── verify_sdpa.py
│   │   └── README.md
│   ├── triton_ops/                            # [新增·P1] Triton vs CUDA C++ 同卡对比
│   │   ├── bench_triton_vs_cuda.py
│   │   └── README.md
│   └── ascendc_softplus/                      # [保留+补 Runner/CMake/README]
│       ├── CMakeLists.txt
│       ├── op_host/{softplus_tiling.h, softplus_custom.cpp}
│       ├── op_kernel/softplus_custom.cpp
│       ├── op_runner/aclnn_runner.cpp         # [待补·P0] AclNN 两阶段调用样例
│       ├── tests/test_softplus_tiling_and_ref.py
│       └── README.md                          # [待补·P0] UB 公式 / 32B / Double Buffer 时序
├── serving_bench/                             # [保留+补 Goodput/ITL/README]
│   ├── bench_offline_and_api.py
│   ├── bench_prefix_cache.py
│   ├── bench_vlm_breakdown.py
│   └── README.md
├── scripts/
│   ├── check_terms_contract.py                # [新增·本轮] 100 术语封口校验 + 生成 MD
│   ├── 00_collect_env.py                      # [保留+扩展]
│   ├── 01_run_cuda_bench.sh                   # [升级] 加入 engine + fa2 + triton + CSV
│   ├── 02_profile_cuda.sh                     # [保留] ncu -> nsys 自动降级
│   ├── 03_run_vllm_bench.sh                   # [保留+增强] trap 清理 + retries
│   ├── 04_run_metax_c550.sh                   # [升级] 接入 rmsnorm + rope + engine GPU
│   ├── 05_plot_and_report.py                  # [升级] 增加 roofline_measured.png + Argmax 消融图
│   └── run_all_a100.sh                        # [保留]
├── benchmarks/                                # summary.csv + summary_extended.csv + env_*.json + raw/
├── results/                                   # REPORT.md + figs/*.png（仅放真实实测）
└── tests/
    └── test_local_mac.py                      # [升级] 全量 Mac CPU 自测（含 engine + terms + report）
```

---

## 4. 核心 API 契约

### 4.1 C++ 统一错误码与 `IBackend`（`engine/include/`）
```cpp
enum class ErrorCode : int {
    OK = 0,
    INVALID_ARGUMENT = 1,   // shape <= 0, head_dim odd, token_id out of range
    MISALIGNED_ADDR  = 2,   // vectorized load/store alignment violation
    OOM_DEVICE       = 3,   // KV Cache pool exhausted or cudaMalloc failure
    NUMERICAL_NAN    = 4,   // NaN/Inf detected during verification
    VERIFY_MISMATCH  = 5,   // CPU vs GPU max_abs/rel error exceeds tolerance
    UNSUPPORTED_OP   = 6,   // hardware/compiler lacks required feature (e.g., WMMA < sm_70)
    BACKEND_RUNTIME  = 7    // CUDA / MXMACA / cuBLAS / mcBLAS API failure
};

class IBackend {
public:
    virtual ~IBackend() = default;
    virtual const char* name() const noexcept = 0;
    virtual Status add(const TensorView& a, const TensorView& b, TensorView& out) = 0;
    virtual Status rmsnorm(const TensorView& x, const TensorView& w, float eps, TensorView& out) = 0;
    virtual Status rope_inplace(TensorView& qk, int num_heads, int head_dim, int pos) = 0;
    virtual Status matmul(const TensorView& a, const TensorView& b, TensorView& out) = 0; // [M,K]@[K,N]
    virtual Status embedding(const TensorView& table, int token_id, TensorView& out) = 0;
    virtual Status swiglu(const TensorView& gate, const TensorView& up, TensorView& out) = 0;
    virtual Status attention_decode(const TensorView& q, const KVCacheView& kv, int pos,
                                    int num_q_heads, int num_kv_heads, int head_dim, TensorView& out) = 0;
    virtual Status argmax(const TensorView& logits, int& out_token, bool reuse_buf) = 0;
    virtual Status sync() = 0;
};
```

### 4.2 Engine CLI 契约（`llama_engine`）
```text
llama_engine --backend <cpu|gpu|verify>
             --layers <1..32> --hidden <int> --ffn <int>
             --n-heads <int> --n-kv-heads <int> --vocab <int> --max-seq <int>
             --prompt-len <int> --gen-steps <int> --warmup <int>
             [--gpu-argmax 0|1] [--reuse-token-buf 0|1] [--decode-cache 0|1]
             [--tol-abs 1e-3] [--tol-rel 1e-2]
             [--summary-csv <path>] [--ext-csv <path>]
```
- `--backend verify`：同一批确定性权重同时跑 CPU 与 GPU 后端，逐层校验 `hidden`、`logits` 与每步生成的 `token_id`，任一超阈返回退出码 `5`（`VERIFY_MISMATCH`）。

### 4.3 Python 评测与契约校验 CLI
- `python3 scripts/check_terms_contract.py [--render-md]`: 返回 `0` 当且仅当 `len(terms)==100`、零重复、枚举合法、所有非 `reference_only` 的 `lab_path` 均真实存在或已在 `03-system-skeleton.md` 登记为计划文件。
- `serving_bench/bench_offline_and_api.py`：新增 `sla_ttft_ms` / `sla_tpot_ms` 可选参数以输出真实 **`goodput_req_s`**（同时满足 TTFT 与 TPOT SLO 的请求吞吐，而非只看峰值 tok/s）与 **`itl_p95_ms / itl_p99_ms`**！
- `scripts/05_plot_and_report.py`：所有图表严格读取 `benchmarks/` 真实文件，若空则标 `Pending Hardware`；任何数值超过硬件 Roofline `1.05×` 自动打印 `[SANITY WARN]`。

### 4.4 统一退出码规范（全部 Shell/Python/C++ 脚本一致）
| Exit Code | 含义 | 触发场景 |
| :---: | :--- | :--- |
| `0` | 成功（或优雅跳过并标记 `Pending Hardware`） | 正常完成 / 本机无 CUDA 或 310B |
| `1` | 参数/配置/依赖错误 | JSON 缺字段、`head_dim` 非偶数、缺必要文件 |
| `2` | 内存/对齐错误 | KV Cache 满、未对齐地址访问 |
| `4` | 数值异常 | 检测到 `NaN` / `Inf` |
| `5` | 精度对拍失败 | CPU vs GPU / Kernel vs cuBLAS 超阈值 |
| `10` | 服务启动/健康检查超时 | `vllm serve` 未在超时内返回 `/health` 200 |

---

## 5. 关键数据结构（Data Contracts）

```text
TensorDesc        : { ptr, shape[4], ndim, dtype (FP32|FP16|BF16|INT32), device (CPU|GPU), stride[4] }
TransformerConfig : { vocab_size, hidden_dim, intermediate_size, num_layers, num_q_heads,
                      num_kv_heads, head_dim, max_seq_len, rms_eps, rope_theta }
AblationFlags     : { gpu_argmax: bool, reuse_token_buf: bool, decode_cache: bool }
KVCachePool       : { num_layers, block_size, max_blocks, used_blocks, k_pool, v_pool,
                      alloc_block(), free_seq(), utilization() }
SummaryRow12Col   : date,day,kernel,gpu,cuda,driver,dtype,input_shape,baseline,current,timing_method,notes
SummaryExtRow     : date,gpu,cuda,kernel,dtype,input_shape,ms,gbps,tflops,pct_sol,max_abs_err,max_rel_err,speedup,notes
ServingRecord     : { mode, model, dtype, load_format (dummy|auto), gpu_name, concurrency,
                      prompt_len, output_len, output_tok_s, req_s, goodput_req_s,
                      ttft_p50_ms, ttft_p95_ms, ttft_p99_ms, tpot_mean_ms, itl_p99_ms, peak_mem_mb }
TermRecord        : { id, term, zh_name, category, level (core|intermediate|frontier),
                      source_origin, scope (implemented|planned_p0|planned_p1|reference_only),
                      lab_path, brief, interview_hook }
```

---

## 6. 异常处理与降级覆盖矩阵

| 异常类别 | 具体场景 | 检测方式 | 处理与降级策略 |
| :--- | :--- | :--- | :--- |
| **硬件/工具缺失** | Mac 无 `nvcc` / 无 Ascend 310B 板 / C550 无 `mxcc` | `00_collect_env.py` + `command -v` | 不伪造数据，记录 `UNAVAILABLE` / `Pending Hardware` 并继续跑 CPU 可行部分 |
| **容器权限受限** | 云卡 `ncu` 报 `ERR_NVGPUCTRPERM` | 1-launch probe 捕获 stderr | 保存 `probe.log`，自动降级到 `nsys` + `cudaEvent` + PyTorch Profiler |
| **OOM / 资源泄漏** | `vllm serve` 未退出导致 VLM 阶段 OOM；`cudaMalloc` 失败 | `CUDA_CHECK`、`trap cleanup EXIT` | 先 `kill -TERM` 等待释放显存并 `sleep 3` 再启动下阶段；日志全量落盘 |
| **对齐与编译差异** | `hidden_dim=3075` 非 4/8/16 对齐；CUDA vs MACA 头文件差异 | 运行期 `((uintptr_t)ptr & 15) == 0` 守卫 + `backend_compat.hpp` | 自动切标量安全路径，绝不触发 `cudaErrorMisalignedAddress` |
| **数值稳定性** | FP16 `exp(x)` 当 `x > 11.09` 溢出、`NaN/Inf`、除零 | `std::isfinite` / `torch.isfinite` 校验 + Softplus 分段钳制 | FP16 `thresh=10.0`、FP32 `thresh=20.0`；RMSNorm `eps=1e-6` + FP32 累加 |
| **服务超时 / 挂死** | `vllm serve` 模型加载超 180s 或请求挂起 | `/health` 轮询 + `kill -0 $SERVER_PID` + HTTP timeout | 立即打印 `vllm_server.log` 末 40 行，返回 Exit `10` 并触发 `trap` 清理 |
| **缓存污染** | APC 实验相邻重叠率复用上轮前缀 | 每轮注入唯一 `run_nonce` + ratio salt | 确保每个 `overlap_ratio` 的第 1 条严格为 Cold Start |
| **虚假超限数据** | L2 命中导致测出 > 峰值 HBM 带宽或笔误 | `05_plot_and_report.py` Roofline 自动核验 | 超 `1.05×` 标称峰值即打 `[SANITY WARN]` 强制人工复查 |

---

## 7. 边界条件全量测试表

| 模块 | 边界用例 | 期望行为 |
| :--- | :--- | :--- |
| **`RMSNorm`** | `rows=1`、`hidden_dim=3075`（奇数尾块）、全零输入 `x=0` | 不崩溃、不越界、`eps` 防除零、与 FP32 ref 误差达标 |
| **`QK-Norm+RoPE`** | `num_q_heads=32, num_kv_heads=8`（GQA）vs `32/32`（MHA）；`pos=0` 与 `pos=max_seq-1` | `pos=0` 时 RoPE 为恒等映射；`head_dim != 128` 时优雅走通用路径或报 Exit `1` |
| **`HGEMM`** | `M/N/K` 为 `256`（CPU 双重校验）、`512×4096×4096`、`1024×11008×4096`、非 64 倍数 shape | 小 shape 交叉核验 `cuBLAS vs CPU FP32`；非 64 倍数跳过 V2–V4 并打印提示；`>2048^3` 跳过 V0 避免超时 |
| **`FlashAttention-2`** | `seq_len=1`、`seq_len` 非 tile 倍数（如 `137`）、Causal Mask 上三角屏蔽、极值 logits 抗溢出 | Online Softmax 动态重缩放无 `NaN`，与 PyTorch SDPA 对齐误差达标 |
| **`Engine` + KV Cache** | `seq_len == max_seq_len`（满池）、`pos=0` 首步、`num_kv_heads < num_q_heads`（GQA）、`prompt_len=1`、`token_id >= vocab_size` | 满池返回 `OOM_DEVICE`（不越界写）；越界 `token_id` 返回 `INVALID_ARGUMENT` |
| **`AscendC Softplus`** | `N = 1, 7, 16, 31, 32, 1023, 1000003`；`x ∈ [-100, +100]`（FP16/FP32） | 32B 对齐、尾块覆盖之和严格 `== N`、UB 用量 `<= 80%`、无 `Inf/NaN` |
| **`vLLM APC`** | `overlap_ratio = 0%`、非 `block_size=16` 对齐前缀、`cold #1` vs `warm #2..N` | `0%` 不应出现虚高加速；非整块尾部按实际向下取整对齐；明示 `load_format` |
| **`Qwen3-VL-8B`** | `0` 图纯文本 vs `1×448` vs `4×448` vs `1×896` | 显式记录 `prompt_tokens` 视觉膨胀量与 `peak_torch_mem_mb` |

---

## 8. 端到端压测与验证时序图

```mermaid
sequenceDiagram
  actor U as 工程师 / CI
  participant Env as 00_collect_env.py
  participant Contract as check_terms_contract.py
  participant Eng as engine + kernels
  participant Srv as serving_bench (vLLM)
  participant Prof as 02_profile_cuda.sh
  participant Rep as 05_plot_and_report.py

  U->>Contract: 校验 100 术语 JSON↔MD 与路径映射
  Contract-->>U: Exit 0 (100/100 Sealed)
  U->>Env: 探测 GPU/SDK/ncu 权限 -> env_<tag>.json
  U->>Eng: 编译 & 跑 verify (CPU vs GPU) + 多 Shape 压测
  Eng-->>Rep: summary.csv + summary_extended.csv + raw_logs/
  U->>Prof: 探测 ncu 权限
  alt 权限 OK
    Prof-->>Rep: .ncu-rep (Roofline) + .nsys-rep
  else ERR_NVGPUCTRPERM
    Prof-->>Rep: 降级记录 probe.log + .nsys-rep
  end
  U->>Srv: 启动 vLLM (dummy/real) -> Sweep + Salt APC -> trap kill -> VLM Breakdown
  Srv-->>Rep: serving/*.json + vllm_server.log
  Rep->>Rep: Roofline 物理上限核验 + 出图 + 生成 REPORT.md
  Rep-->>U: 可审计结果包（未测项严格标 Pending Hardware）
```

---

## 9. 分期落地顺序（待拍板方案 A 后执行）

1. **已完成（本轮）**：`docs/01`、`docs/02`、`docs/03`、`docs/research/terms-100.{json,md}`、`scripts/check_terms_contract.py`。
2. **P0 实施（本地 1 轮完成 + Mac 自测）**：重构 `engine/`（真双后端多层 LLaMA2 + KV Cache + 消融开关）、补齐 `ascendc_softplus/op_runner/aclnn_runner.cpp` + CMake + README、升级 `04_run_metax_c550.sh` / `01_run_cuda_bench.sh` / `05_plot_and_report.py`（补 `roofline_measured.png` 与 Argmax 表）、补各子目录 README。
3. **P1 实施（紧随 P0，同日可完）**：新增 `kernels/flash_attn/`（Online Softmax + Tiled FA2 Fwd vs SDPA）+ `kernels/triton_ops/`（Triton RMSNorm/RoPE/Softmax vs CUDA C++）+ `docs/serving_vllm_vs_ksanallm.md`。
4. **真机收口（12.23–12.26）**：C550 SSH 跑 `04_run_metax_c550.sh` → A100 80GB 跑 `run_all_a100.sh` → 回填 `REPORT.md`、`grape.mobi`、GitHub 置顶、`resume_final_1page.pdf`。
