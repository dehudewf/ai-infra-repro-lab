# MetaX C550 Profiling & Negative-Control Report (`benchmarks_c550_v2/`)

> **阅读路线（完整闭环）**：① 硬件与同卡校验（严格隔离 `Mars X203` / `RTX 5090` / `Ascend 910B2C`）→ ② 冷热 L2 对照（量化片上 L2 缓存偏移）→ ③ HGEMM 负例对照（`v2_nopad` / `v2_pad1` / `v3_uint4`）→ ④ `FlashAttn2` `wave64` 修复与 `v1_pad8` 反例 → ⑤ 三级 Argmax + Pinned Async 消融 → ⑥ `mcTracer` + `Triton 3.6.0` + `torch.profiler` 证据与边界。
>
> **数据完整性声明**：旧基线目录 `benchmarks_c550/` 与 `results/c550/REPORT.md` 原样保留；本次新数据独立存放在 `benchmarks_c550_v2/`。文中每个数字均直接来自实测日志，未执行项（`8×MetaXLink`、`vLLM-metax` 压测、硬件级 SM stall/bank-conflict 计数器）如实标为 `Pending Hardware` / `Tool Unavailable`。

---

## 1. 硬件与同卡校验（100% 匹配 12/23 `MetaX C550` 基线）

| 字段 | 12/23 基线 (`benchmarks_c550/env_metax_c550.json`) | 12/26 补测 (`benchmarks_c550_v2/env_metax_c550_v2.json`) | 结论 |
| :--- | :--- | :--- | :---: |
| 架构 / 内核 | `x86_64` / `5.15.0-119-generic` | `x86_64` / `5.15.0-119-generic` | 一致 |
| 卡型 / 显存 / 功耗 | `MetaX C550` / `65536 MiB` / `450W` | `MetaX C550` / `65536 MiB` / `450W` | 一致 |
| 驱动 / MACA / BIOS | `MX-SMI 2.3.4`, `KMD 3.100.1`, `MACA 3.9.0.31`, `BIOS 1.38.5.0` | `MX-SMI 2.3.4`, `KMD 3.100.1`, `MACA 3.9.0.31`, `BIOS 1.38.5.0` | 一致 |
| Profiler 工具 | 旧脚本误查小写 `mctracer`（报缺失） | 实机发现驼峰 **`/opt/maca/bin/mcTracer`** (`3.9.0.31-38e0075`) | 已修脚本 |
| Conda Python 栈 | 未探测 `torch`/`triton` | `torch 2.10.0+metax3.9.0.8`、`triton 3.6.0`、`vllm_metax 0.30.0+gfa7ea7.d20261121`（补 `libmpi.so.40` 后可用） | 已补齐 |

- **误分配隔离说明**：补测期间曾先连到一台 `aarch64` / `HPCC 3.8.2.5` 的 `Mars X203`，已主动中止丢弃且**未混入任何 CSV 或结论**。

---

## 2. 冷 vs 热 L2 对照（验证 L2 缓存干扰幅度）

测试方法：在每次重复的 `cudaEvent` **窗口外**用 `128 MB` `cudaMemsetAsync` 刷洗 L2（`--flush-l2 1`），对比不刷洗（`--flush-l2 0`）。

| 算子 | Dtype | Shape | 热 L2 (ms / GB/s) | 冷 L2 (ms / GB/s) | 变化 |
| :--- | :--- | :--- | ---: | ---: | :---: |
| `RMSNorm v3_vec_warp` | FP16 | `2048×4096` | `0.0462` / `725.9` | `0.0500` / `671.9` | **`-7.4%`**（L2 有可观命中） |
| `RMSNorm v3_vec_warp` | FP32 | `2048×4096` | `0.0814` / `824.7` | `0.0843` / `795.9` | `-3.5%` |
| `RMSNorm v3_vec_warp` | FP16 | `2048×8192` | `0.0833` / `806.0` | `0.0865` / `776.4` | `-3.7%` |
| `RMSNorm v3_vec_warp` | FP32 | `2048×8192` | `0.1519` / `884.1` | `0.1537` / `873.4` | `-1.2%`（基本穿透 L2） |
| `QK-Norm+RoPE` (`v0→v1`) | FP16 | `s=1, q32/kv8, d128` | 热 `0.0195→0.0044` (`4.45×`)* | `0.0154→0.0071` (**`2.17×`**) | 冷 L2 削弱 launch-bound 增益 |
| `QK-Norm+RoPE` (`v0→v1`) | FP16 | `s=2048, q32/kv8, d128` | 热 `0.2254→0.1177` (`1.92×`)* | `0.2291→0.1244` (**`1.84×`**, `345.7 GB/s`) | 稳定 memory-bound |

> `*` 热 L2 `QK-Norm+RoPE` 数据引用自同卡 `results/c550/REPORT.md` 基线。

---

## 3. HGEMM 负例对照（`v2_nopad` / `v2_pad1` / `v3_uint4` vs 保留版本）

| 版本 | `4096³` (ms / TFLOPS) | `512×4096×4096` (ms / TFLOPS) | 误差 (`max_abs`) | 结论 |
| :--- | ---: | ---: | ---: | :--- |
| `v0_naive` | `SKIPPED (work>2048³)` | `21.4667` / `0.80` | `1.56e-02` | 基线 |
| `v1_smem_tile` | `56.1553` / `2.45` | `7.1120` / `2.42` | `1.56e-02` | 32×32 SMEM tile |
| `v2_nopad` (`+0` 负例) | `20.7063` / `6.64` | `2.7569` / `6.23` | `1.56e-02` | **去 padding 慢 `4.2%` (`4096³`) / `4.0%` (`512×4096²`)** |
| `v2_pad1` (`+1` 对照) | `19.8727` / `6.92` | `2.6459` / `6.49` | `1.56e-02` | 与 `+8` 几乎持平（未触发 16B 失配惩罚） |
| `v2_reg_block_2d` (`+8`) | **`19.8687`** / **`6.92`** | **`2.6480`** / **`6.49`** | `1.56e-02` | 兼顾 bank 错开与 16B 对齐 |
| `v3_double_buf_vec` (`uint2`) | **`13.3704`** / **`10.28`** | **`1.7676`** / **`9.72`** | `1.56e-02` | **最优手写 FP32-vec 路径** |
| `v3_uint4` (`16B` 反例) | `13.4567` / `10.21` | `1.7722` / `9.69` | `1.56e-02` | **盲目拓宽向量无收益（略慢 `0.6%`）** |
| `v4_wmma_tc` | `skipped (warp=64)` | `skipped (warp=64)` | — | `require_warp32` 安全跳过 |
| `v5_cublas_tc` (`mcBLAS`) | **`0.5069`** / **`271.11`** | **`0.1042`** / **`164.93`** | `0.00e+00` | `96.8%` 标称 `280 TFLOPS` |

---

## 4. `FlashAttn2` `wave64` 修复与 `v1_pad8` 反例（`bh=16, d=128`）

**前置 bug 复盘**：`attn_v0_naive_2pass_f16` 与 `attn_v1_tiled_online_f16` 曾硬编码 `32` lane，在 `-DENGINE_WAVE64` 下会用 64-lane `0xffffffffffffffffULL` 跨行 shuffle 混算两行 `q_idx`。统一改为 `kWave` + `PER_LANE = HEAD_DIM / kWave` 后首次真机编译即过，全 4 形状 `max_abs = 1.22e-04`。

| `seq_len` (L2) | `v0_naive_2pass` (ms / TFLOPS) | `v1_tiled_online` (+0, ms / 提速) | `v1_pad8` (+8 反例, ms / 提速) | `pad8` vs `+0` |
| :--- | ---: | ---: | ---: | :---: |
| `137` (热) | `0.3638` / `0.21` | **`0.2006`** / **`1.81×`** | `0.2049` / `1.78×` | `-2.1%` |
| `512` (热) | `2.0830` / `0.52` | **`1.8005`** / **`1.16×`** | `1.9133` / `1.09×` | `-6.3%` |
| `1024` (热) | `7.2197` / `0.59` | **`6.3677`** / **`1.13×`** | `6.8772` / `1.05×` | **`-8.0%`** |
| `1024` (冷 L2) | `7.1937` / `0.60` | **`6.4288`** / **`1.12×`** | `6.9070` / `1.04×` | **`-7.4%`** |
| `2048` (热) | `26.1868` / `0.66` | **`24.0459`** / **`1.09×`** | `26.0539` / `1.01×` | **`-8.4%`**（几乎吃光收益） |

- **结论**：非 Tensor-Core 教学核下，在 `wave64` 上盲加 SMEM `+8` padding 反而膨胀共享内存步长与 occupancy 压力，使 `s=2048` 加速比从 `1.09×` 跌回 `1.01×`。

---

## 5. 双后端微引擎三级 Argmax + Pinned Async 消融

验证配置：`layers=2, hidden=128, q/kv=4/2, prompt=8, gen=8`，CPU vs GPU `max_abs_logits = 4.172e-07`, `tokens_match = YES`。  
消融配置：`vocab=32000, steps=256, tok_match=YES`（独立于 verify host-mirror 路径）：

| 档位 | 实现 | ms/step | vs `naive` | vs `pageable_opt` |
| :--- | :--- | ---: | :---: | :---: |
| Tier-1 `naive` | 每步 `malloc/free` + `128KB` logits D2H + CPU argmax | `0.1122` | `1.00×` | — |
| Tier-2 `pageable_opt` | 常驻复用 + GPU argmax + `4B` D2H（pageable） | `0.0857` | `1.31×` | `1.00×` |
| Tier-3 `opt_pinned_async` | `cudaHostAlloc` + `cudaMemcpyAsync` | **`0.0818`** | **`1.37×`** | **`1.05×`** |

---

## 6. `mcTracer`、`Triton 3.6.0` 与 `torch.profiler` 证据

### 6.1 `mcTracer -t api,stream`（`3.9.0.31-38e0075`，5 份 Chrome Trace）

| 文件 (`benchmarks_c550_v2/mctracer/`) | 大小 | Events | 分类统计 (`Launch` / Stream `0` / 空) |
| :--- | ---: | ---: | :--- |
| `rmsnorm_cold-2167.json` | `148 KB` | `384` | `Launch=125`, `0=63`, `''=190` |
| `rope_s1-2192.json` | `112 KB` | `254` | `Launch=100`, `0=55`, `''=93` |
| `hgemm_4096-2217.json` | `474 KB` | `970` | `Launch=422`, `0=211`, `''=331` |
| `fa2_s1024-2274.json` | `57 KB` | `136` | `Launch=42`, `0=21`, `''=67` |
| `llama_engine-2299.json` | `3.9 MB` | `10,405` | `Launch=5069`, `0=2382`, `2=194` |

### 6.2 `Triton 3.6.0` vs PyTorch Eager（`2048×4096 FP16`, `torch 2.10.0+metax3.9.0.8`）

| 算子 | PyTorch (ms) | Triton (ms) | 等效带宽 (GB/s) | 加速比 | `max_abs` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `triton_rmsnorm` | `0.3498` | **`0.0300`** | **`1120.2`** | **`11.68×`** | `3.91e-03` |
| `triton_softmax` | `0.0399` | **`0.0303`** | **`1108.1`** | **`1.32×`** | `1.91e-06` |

### 6.3 `torch.profiler`（`benchmarks_c550_v2/torch_profiler/c550_torch_trace.json`, `32 KB`）

- `c550_hgemm_2048x4096x4096` 实测调用 **`mcblas__Mck_hgemm_nn_128x128x128_8m1n8k_256t_4stage_...`**（`325.120 us`, `Self CUDA 63.76%`）；
- `c550_rmsnorm_ref` 拆解出 `aten::pow` (`51.456 us`) + `aten::copy_` (`50.176 us`) + `aten::mean` (`37.888 us`) + `aten::mul` (`34.304 us`) + `aten::add` (`3.584 us`)，直观解释了为何融合 Triton `RMSNorm` 达 `11.68×`。

---

## 7. 边界与诚实限制

- **`mcTracer` 能力边界**：`mcTracer -t api,stream` 提供 Host API 与 GPU Stream 时间线（Chrome Trace），**不含**类似 NVIDIA `ncu` 的硬件级 SM warp stall / bank-conflict 计数器。
- **未测项**：`8×MetaXLink / NCCL` 多卡通信与 `vLLM-metax` 并发压测仍为 `Pending Hardware`（本容器已检出 `vllm_metax 0.30.0+gfa7ea7.d20261121`，待后续需要时再拉权重/dummy 压测）。
