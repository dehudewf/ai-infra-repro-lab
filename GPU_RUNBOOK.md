# GPU Runbook · 各硬件实操手册（Mac M5 / MetaX C500 / NVIDIA A100 / Ascend 310B）

> 本手册专门说明**每一种硬件怎么连、怎么传代码、怎么避坑省钱、怎么一键跑完、怎么拉回日志并出图**。  
> 全部脚本遵守 **零虚假数据** 原则；任何未运行的设备保持 `Pending Hardware`。

---

## 0. 本机 Mac M5（开发、单测与出图，¥0）

```bash
cd /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab
python3 tests/test_local_mac.py
python3 scripts/check_terms_contract.py
```
- **覆盖**：全部 JSON 配置、Python/Bash 语法、Roofline 数学、`engine/` C++17 CPU 多层 LLaMA2 + KV Cache 边界测试、AscendC 36 组 Tiling/32B/防溢出测试、100 专业词封口校验、报告生成器干跑。
- **局限**：无 NVIDIA CUDA / `ncu` / `nsys` / vLLM GPU 后端，**不可**把 Mac CPU 耗时当 GPU 指标写进简历。

---

## 1. 模力方舟 · MetaX C500（SSH 远程执行）

> 目标：拿到**真实国产 GPU C500** 上的 `RMSNorm` / `QK-Norm+RoPE` / `llama_engine` 验证与 Argmax 消融数据，直接呼应沐曦实习和 `MX-26-10014` 证书。

```bash
# 1) 从本地 Mac 同步代码到 C500（替换 <C500_HOST> 为你的 SSH 地址，如 root@xxx -p 2222）
rsync -avz --exclude '.git' --exclude 'build' \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/ \
  <C500_HOST>:~/ai-infra-repro-lab/

# 2) 登录 C500 一键探测 + 编译 + 压测
ssh <C500_HOST>
cd ~/ai-infra-repro-lab
bash scripts/04_run_metax_c500.sh

# 3) 确认 SKU（PCIe 240 TFLOPS vs OAM 280 TFLOPS）并把日志拉回 Mac
mx-smi | head -n 40
# 本地 Mac 执行：
rsync -avz <C500_HOST>:~/ai-infra-repro-lab/benchmarks/ \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/benchmarks/
```

**常见问题与排障**：
- 若 `mxcc` / `htcc` 提示找不到头文件路径：先检查 `echo $MACA_PATH` 并确认 `source /opt/maca/env.sh`（路径以模力方舟镜像为准）。
- 若镜像只有 Python API 无编译器：脚本会记录 `env_metax_c500.json` 与 `PyTorch/vLLM-metax` 版本并优雅退出，不报假数。

---

## 2. NVIDIA A100 80GB（云卡一键全套 · 推荐 AutoDL / 同类镜像）

> 目标：一次开机拿齐 **CUDA 算子阶梯（RMSNorm / QK-Norm+RoPE / HGEMM / FlashAttention-2）+ Triton 对照 + Dual-Backend `llama_engine` 对拍与 Argmax 消融 + `nsys`/`ncu` + `vLLM` `Qwen2.5-7B` 并发/Goodput/APC + `Qwen3-VL-8B` 多图分解**。

### 2.1 选择镜像与省钱铁律
- 选择预装 **CUDA 12.x + PyTorch + vLLM** 的镜像（避免花 15 分钟重装依赖）。
- **权重下载省钱方案（二选一）**：
  - **方案 1（最快 · 0 GB 下载 · 推荐首轮）**：直接用默认 **`--load-format dummy`**！系统显存、KV 池、调度、TTFT/TPOT/ITL/Goodput、APC 命中率与真实权重一致（报告会诚实标记 `load_format=dummy`，不用于回答质量评测）。
  - **方案 2（真权重 · 零 GPU 计费下载）**：先在 **无卡模式**（约 ¥0.1/h）下用 ModelScope 预拉权重到**数据盘** `/root/autodl-tmp/models`，下完再切 A100 80GB 开机：
    ```bash
    # 无卡模式下执行：
    pip install -U modelscope
    bash scripts/03_run_vllm_bench.sh --download-only --model-dir /root/autodl-tmp/models
    ```

### 2.2 一键运行命令
```bash
# 1) 从 Mac 同步代码（或在 A100 上 git clone 你的仓库）
rsync -avz --exclude '.git' --exclude 'build' \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/ \
  <A100_HOST>:~/ai-infra-repro-lab/

# 2) 登录 A100 跑全套（方案 1：dummy 0 GB，约 35–55 分钟）
ssh <A100_HOST> "cd ~/ai-infra-repro-lab && bash scripts/run_all_a100.sh"

# 如已无卡预下真权重（方案 2），改为：
ssh <A100_HOST> "cd ~/ai-infra-repro-lab && bash scripts/run_all_a100.sh --real-weights --model-dir /root/autodl-tmp/models"

# 3) 拉回全部原始日志、报告与图表到本地 Mac（大文件 .ncu-rep/.nsys-rep 已在 .gitignore 中排除入库）
rsync -avz <A100_HOST>:~/ai-infra-repro-lab/{benchmarks,results}/ \
  /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab/
```

### 2.3 分步排障速查
| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| `ncu` 报 `ERR_NVGPUCTRPERM` | 云容器默认禁用硬件计数器 | `02_profile_cuda.sh` 会自动降级保留 `probe.log` 并继续抓 `nsys`，无需手动干预 |
| `vllm serve` 启动超时 / 报缺依赖 | 镜像 vLLM 版本过旧（不支持 `Qwen3-VL-8B`） | 查 `benchmarks/serving/vllm_server.log`；若只需先出 `Qwen2.5-7B` 可加 `--skip-vlm` 单独跑 |
| `Triton` 提示 `triton unavailable` | 未装 `triton` | `pip install triton` 或让脚本自动跳过 |
| 某 `hgemm` / `rmsnorm` `GB/s` > 峰值 | L2 Cache 命中（小 shape 正常） | `05_plot_and_report.py` 会自动打 `[SANITY WARN]`，对外展示优先引用大 shape（如 `2048×4096`、`4096³`） |
| 跑 `llama_engine` 报 `VERIFY_MISMATCH` | CPU/GPU FP32 误差超过 `1e-4` | 把终端打印的 `max_abs_logits` 发回排查 |

### 2.4 预估机时与费用
- **环境检查 + CUDA/Triton/FA2/Engine 编测**：~10–15 min
- **`ncu` + `nsys` 抓帧**：~5–10 min
- **`vLLM` Qwen2.5-7B 并发/APC + Qwen3-VL-8B 分解**：~20–35 min（`dummy` 模式）
- **总计**：约 **35–60 分钟**（关机/释放实例前务必确认 `rsync` 拉回本地！）。

---

## 3. 华为昇腾 Atlas 200I DK A2（Ascend 310B，有板卡时执行）

当前无板卡环境标记为 **`Pending Hardware`**。未来借到板卡后：
```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "$ASCEND_HOME_PATH/set_env.sh"
# 按 CANN msopgen 工程打包 op_host/ 与 op_kernel/ 后编译运行 op_runner/aclnn_runner.cpp
cmake -S kernels/ascendc_softplus -B build_ascend -DASCENDC_RUNNER_BUILD=ON
cmake --build build_ascend
msprof --output=benchmarks/ascend_raw ./build_ascend/aclnn_runner
```
- **核验红线**：Ascend 310B LPDDR4X 总带宽为 `25.6–51.2 GB/s`，`Double Buffer (BUFFER_NUM=2)` 相对单缓冲加速比严格 `≤ 2.0×`。

---

## 4. 数据拉回后本地一键出报告 & 联动博客

```bash
cd /Users/xiaohuiwei/.gemini/antigravity/scratch/ai-infra-repro-lab
python3 scripts/05_plot_and_report.py --benchmarks-dir benchmarks --out-dir results
python3 scripts/check_terms_contract.py --render-md
```
生成的 `results/REPORT.md` 与 `results/figs/*.png` 可直接嵌入 `README.md` 与 `grape.mobi`（`ai-tech-blog`），并将 `ai-infra-repro-lab` 切换为 **Public + Pin**。

> **Public 前隐私检查**：提交前检查 `benchmarks/env_*.json` 与 `benchmarks/serving/vllm_server.log` 不含云机公网/内网 IP、SSH 地址、Token 或任何公司内部信息。
