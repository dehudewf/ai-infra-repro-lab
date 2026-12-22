# GPU Runbook · 各硬件实操手册（Mac M5 / MetaX C550 / NVIDIA A100 / Ascend 310B）

> 严格区分 **`[Mac 本地]`** 与 **`[远端 Linux]`** 命令，所有远端脚本均仅依赖标准 Linux + bash。  
> 遵守 **零虚假数据** 原则；未实测设备严格保持 `Pending Hardware`。

---

## 0. `[Mac 本地]` 开发、单测与出图（¥0）

```bash
cd /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab
python3 tests/test_local_mac.py
python3 scripts/check_terms_contract.py
```
- **局限**：Mac M5 无 CUDA / `ncu` / `nsys` / vLLM GPU，不可把 Mac CPU 耗时写进简历 GPU 指标。

---

## 1. 模力方舟 · MetaX C550（Linux SSH）

> 说明：远端脚本 `04_run_metax_c550.sh` 会自动探测 `/opt/maca/env.sh`、`mxcc / htcc / cucc / nvcc`、`g++ / clang++`、`mx-smi` 与 `vllm_metax`。若原生 C550 镜像 `warpSize != 32`，`rmsnorm_c550` / `rope_qknorm_c550` 会诚实退出 `6`，而 **`llama_engine_c550`（纯共享内存树归约，不硬假设 warp=32）** 仍可运行对拍与 Argmax 消融。

**`[Mac 本地]` 上传代码**（推荐 `git clone` 以保留 `git_commit`；用 `rsync` 时 `env_*.json` 中 `git_commit` 为 `UNAVAILABLE` 属正常）：
```bash
rsync -avz --exclude '.git' --exclude 'build' \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/ \
  <C550_HOST>:~/ai-infra-repro-lab/
```

**`[C550 Linux]` 运行与自检**：
```bash
cd ~/ai-infra-repro-lab
chmod +x scripts/*.sh
bash scripts/04_run_metax_c550.sh
ls -la benchmarks/ benchmarks/metax_raw/
cat benchmarks/env_metax_c550.json
```

**`[Mac 本地]` 拉回日志**：
```bash
rsync -avz <C550_HOST>:~/ai-infra-repro-lab/benchmarks/ \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/benchmarks/
```

---

## 2. NVIDIA A100 80GB（Linux 云卡一键全套）

### 2.1 镜像与零浪费权重策略
- 选预装 **CUDA 12.x + PyTorch + vLLM** 的 Linux 镜像。
- **方案 A（推荐首轮 · 0 GB 下载）**：默认 `--load-format dummy`，直接测显存、KV 池、调度、`TTFT/TPOT/ITL/Goodput`、APC（报告明确标记 `load_format=dummy`，不测回答质量）。
- **方案 B（真权重 · 无卡预下载省 GPU 钱）**：在 **无卡 Linux 模式** 下运行：
  ```bash
  cd ~/ai-infra-repro-lab
  chmod +x scripts/*.sh
  pip install -U modelscope
  bash scripts/03_run_vllm_bench.sh --download-only --model-dir /root/autodl-tmp/models
  ```

### 2.2 上传与一键执行

**`[Mac 本地]` 上传代码**：
```bash
rsync -avz --exclude '.git' --exclude 'build' \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/ \
  <A100_HOST>:~/ai-infra-repro-lab/
```

**`[A100 Linux]` 一键运行（约 35–60 分钟）**：
```bash
cd ~/ai-infra-repro-lab
chmod +x scripts/*.sh

# 方案 A（0 GB dummy，默认）：
bash scripts/run_all_a100.sh

# 方案 B（已预下真权重）：
# bash scripts/run_all_a100.sh --real-weights --model-dir /root/autodl-tmp/models
```

**`[A100 Linux]` 释放实例前检查产物是否齐全**：
```bash
ls -la benchmarks/ benchmarks/cuda_raw/ benchmarks/nsys/ benchmarks/serving/ results/ results/figs/
wc -l benchmarks/summary.csv benchmarks/summary_extended.csv
cat results/REPORT.md | head -n 60
```

**`[Mac 本地]` 拉回数据**：
```bash
rsync -avz <A100_HOST>:~/ai-infra-repro-lab/{benchmarks,results}/ \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/
```

### 2.3 预期输出文件（面试可审计证据包）

| 路径 | 产生脚本 | 核心字段 / 用途 |
| :--- | :--- | :--- |
| `benchmarks/env_<tag>.json` | `00_collect_env.py` | OS、GPU、Driver、CUDA/PyTorch/vLLM、`ncu_permission` |
| `benchmarks/summary.csv` | `01_run_cuda_bench.sh` | 兼容 `My_CUDA_Journey` 12 列格式 |
| `benchmarks/summary_extended.csv` | `01` / `04` / `triton` / `llama_engine` | `ms, gbps, tflops, max_abs_err, max_rel_err, speedup, notes` |
| `benchmarks/cuda_raw/*.log` | `01_run_cuda_bench.sh` | 完整编译与实测终端输出 |
| `benchmarks/metax_raw/*.log` | `04_run_metax_c550.sh` | `mx-smi`、工具探测、C550 对拍与 `vllm_metax` 版本 |
| `benchmarks/ncu/*.log` & `*.ncu-rep` | `02_profile_cuda.sh` | 若容器禁计数器则仅留 `probe.log` 并自动降级 |
| `benchmarks/nsys/llama_engine_argmax_stats.txt` | `02_profile_cuda.sh` | GPU Argmax + Buffer 复用 API/Kernel/Memcpy 耗时统计 |
| `benchmarks/serving/qwen25_7b_sweep.json` | `03_run_vllm_bench.sh` | `conc 1–32`, `goodput_req_s`, `TTFT P50/P95/P99`, `TPOT`, `ITL P99`, `failed_requests` |
| `benchmarks/serving/qwen25_7b_apc.json` | `03_run_vllm_bench.sh` | `overlap 0/50/80/90%`, `cold_ttft_ms`, `warm_ttft_median_ms`, `prompt_tokens_actual`, `block_aligned` |
| `benchmarks/serving/qwen3_vl_8b_breakdown.json` | `03_run_vllm_bench.sh` | `prompt_tokens` 视觉膨胀、`prefill+ViT` 占比、`peak_torch_mem_mb` |
| `results/REPORT.md` & `results/figs/*.png` | `05_plot_and_report.py` | 自动 Roofline 检验 + 报告与图表 |

### 2.4 分步排障速查
| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| `ncu` 报 `ERR_NVGPUCTRPERM` | 云容器禁硬件计数器 | 自动保留 `probe.log` 并继续 `nsys` |
| `vllm serve` 超时退出 `10` | 版本/显存/模型加载失败 | 查 `benchmarks/serving/vllm_server.log`；只需先跑 LLM 可加 `--skip-vlm` |
| 旧版 vLLM 对 `prompt: list[int]` 或 `stream_options` 报 HTTP 400 | vLLM 版本过旧 | 升级镜像或贴 `vllm_server.log` 调整请求载荷 |
| `Triton` 提示跳过 | 未装 `triton` | `pip install triton` |
| `REPORT.md` 报 `[SANITY WARN]` | 小 shape L2 命中超 HBM 标称峰值 | 正常物理现象；对外报告优先引用大 shape（如 `2048×4096`、`4096³`） |

---

## 3. 华为昇腾 Atlas 200I DK A2（Ascend 310B Linux）

当前无物理板卡保持 **`Pending Hardware`**。本仓库 `kernels/ascendc_softplus/` 存放的是可独立审阅的净室源码（`op_host/`、`op_kernel/`、`op_runner/aclnn_runner.cpp`）；板端完整编译需嵌入 CANN `msopgen` 自定义算子工程：

```bash
# [Ascend 310B Linux]
npu-smi info
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "$ASCEND_HOME_PATH/set_env.sh"

# 1) 用 msopgen 生成 softplus_custom 工程模板，将 op_host/ 与 op_kernel/ 覆盖进去
# 2) 构建并安装自定义算子包（生成 libcust_opapi.so 与 aclnnop/aclnn_softplus_custom.h）
#    bash build.sh && ./build_out/custom_opp_*.run
# 3) 编译并运行 AclNN 调用样例（链接刚安装的自定义算子库），用 msprof 采集耗时与带宽
cmake -S kernels/ascendc_softplus -B build_ascend -DASCENDC_RUNNER_BUILD=ON
cmake --build build_ascend
msprof --output=benchmarks/ascend_raw ./build_ascend/aclnn_runner
```
- **物理核验红线**：Ascend 310B LPDDR4X 总带宽 `25.6–51.2 GB/s`；`Double Buffer (BUFFER_NUM=2)` 相对单缓冲加速比严格 `≤ 2.0×`。

---

## 4. `[Mac 本地]` 拉回后生成最终报告与公开前脱敏检查

```bash
cd /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab
python3 scripts/05_plot_and_report.py --benchmarks-dir benchmarks --out-dir results
python3 scripts/check_terms_contract.py --render-md
```
> **切 Public 前隐私检查**：核对 `benchmarks/env_*.json` 与 `benchmarks/serving/vllm_server.log` 无公网/内网 IP、SSH 地址、Token 或任何公司内部标识（`.ncu-rep`/`.nsys-rep` 已在 `.gitignore` 中排除）。
