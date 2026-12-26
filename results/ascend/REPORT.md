# Ascend 910B2C Benchmark & `msprof` Report (`SoftplusCustom` vs `torch_npu`)

> **阅读路线（完整闭环）**：① 硬件与边界声明 → ② CANN 9.2.1 上板故障复盘（`st=161001` 到成功编出 `.o`）→ ③ 官方 `torch_npu` 反常慢的 `msprof` 破案 → ④ 自研 `SoftplusCustom` 全形状实测与双缓冲 `b1→b2` 流水重叠证据 → ⑤ `naive_exp` 溢出负例与精度口径澄清 → ⑥ `16M` 热 L2 疑点与 `64M/128M` 冷 L2 真实 HBM 墙收敛。
>
> **硬件诚实边界**：全部新数据实测于 **Huawei Ascend 910B2C**（`64 GB HBM2e`、`L2 = 192 MB`、`cube_core_num = 24`、`vector_core_num = 48`、`CANN 9.2.1`、`npu-smi 26.0.rc1`、`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`、`Linux x86_64`）。  
> 这**不是**代码最初设计的边缘开发板 **`Ascend 310B`（Atlas 200I DK A2，LPDDR4X `25.6–51.2 GB/s`）**——`Ascend 310B` 实体板上板性能仍保持 **`Pending Hardware`**。旧基线目录 `benchmarks_ascend/` 原样保留，本次新数据独立存放在 `benchmarks_ascend_v2/`。

---

## 1. 上板踩坑与修复（从 `st=161001` 到真机运行成功）

在拿到任何算子性能数据之前，我们在 `910B2C`（`CANN 9.2.1`）上依次定位并修掉了 5 个真实工程问题：

1. **SoC 错配导致 `st=161001`**：最初 `op_host/softplus_custom.cpp` 只写了 `AddConfig("ascend310b")`，在 `910B2C` 上缺 `ascend910b` binary，6 个 shape 调用 `aclnnSoftplusCustomGetWorkspaceSize` 全部返回 `st=161001`（历史日志保留在 `benchmarks_ascend/ascend_raw/step3_install_and_msprof.log`）。修复：增加 `#ifndef SOFTPLUS_ONLY_310B` 双 SoC 注册。
2. **`msopgen` 生成错误构建目标**：`CANN 9.2.1` 下 `msopgen -c ai_core-ascend910b` 生成的 `CMakePresets.json` 竟将 `ASCEND_COMPUTE_UNIT` 错写为 `"ascend910"`，导致找不到 `aic-ascend910-ops-info.ini`。修复：在 [scripts/06_profile_ascend_910b.sh](../../scripts/06_profile_ascend_910b.sh) 自动修正为 `"ascend910b"`。
3. **Host/Device 宏与模板语法**：`msopgen` 的 `build.sh` 不传 `ASCENDC_HOST_BUILD`/`ASCENDC_DEVICE_BUILD`，且 `bisheng` 严格检查依赖模板成员（需 `inQueueX.template AllocTensor<T>()` 等），同时旧版 `GET_TILING_DATA` 未匹配 `REGISTER_TILING_DEFAULT`。修复：脚本注入宏、复制 `softplus_tiling.h` 至 `op_kernel/`，Device 侧直接按 32B POD 读取 8 个 `uint32_t` tiling 字段。
4. **Runner 头文件与跨平台 FP16**：`aclnn_runner.cpp` 头文件从 `"aclnnop/aclnn_softplus_custom.h"` 改为 `"aclnn_softplus_custom.h"`，并把 ARM 专用 `__fp16` 替换为跨平台 IEEE-754 `f32_to_f16_bits` / `f16_bits_to_f32`（`x86_64` GCC 12.3.1 通过）。
5. **`torch_npu.profiler` API 差异**：`CANN 9.2.1` 环境下 `profile` 对象无 `.key_averages()`。修复：改用 `schedule(wait=0, warmup=1, active=1)` + `prof.step()`，直接解析 `ASCEND_PROFILER_OUTPUT/{op_statistic,kernel_details,operator_details}.csv`。

> **过渡提示**：排障结束后，`SoftplusCustom` 的 `safe_b1`（单缓冲）、`safe_b2`（双缓冲）、`naive_exp`（无夹紧负例）三个变体均已在 `910B2C` 上完成编译打包安装并拿到 `msprof` 证据。接下来我们先破案之前发现的「官方 `torch_npu` `FP16` 为何反比 `FP32` 慢」这一反常现象，再展开自研算子全形状与双缓冲验证。

---

## 2. 破案：为什么官方 `torch_npu` `16M FP16` 反而比 `FP32` 慢？

在早先基线中，官方 `torch_npu.nn.functional.softplus`（`16M`）出现反直觉现象：字节数减半的 `FP16`（`0.280491 ms / 239.26 GB/s`）居然略慢于 `FP32`（`0.273002 ms / 491.64 GB/s`）。直觉猜测可能是“内部插了独立 `Cast` 算子”，于是我们用 `msprof PipeUtilization` 和 `torch_npu.profiler` 直接取证：

| 官方算子（`16M`, `48` AIV 核） | `torch_npu.profiler` 耗时 (us) | `msprof` 中位耗时 (us, `n=15`) | `aiv_vec` (us / 占比) | `aiv_scalar` 占比 | `MTE2` / `MTE3` 占比 | 是否出现独立 `Cast` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `SoftplusV2`（FP16） | `279.331` | `279.311` | `240.646` (**`86.7%`**) | `25.5%` | `6.6%` / `7.5%` | **否**（`op_statistic.csv` 100% 单算子） |
| `SoftplusV2`（FP32） | `271.191` | `270.910` | `232.695` (**`86.4%`**) | `25.6%` | `7.7%` / `8.5%` | **否**（`op_statistic.csv` 100% 单算子） |

- **根因结论（推翻“多一次 Cast kernel”猜测）**：没有独立 `Cast` 算子；官方融合核 `SoftplusV2` 的 **`MTE2`/`MTE3` 仅占 `6.6%–8.5%`**，而 **`aiv_vec_ratio` 高达 `86.4%–86.7%`**。它是严重的 **Vector/Scalar 计算受限** 而非 HBM 带宽受限；FP16 反而比 FP32 多出约 `8 us` 向量耗时（`240.6` vs `232.7 us`），所以等效带宽直接腰斩。

> **过渡提示**：既然官方 `SoftplusV2` 是因为 Vector 耗时过高（`~233–241 us`）卡住了吞吐，那我们用无分支 `Mins → Exp → Adds(1) → Ln → Max` 编写的自研 `SoftplusCustom` 能否把计算压下来，并靠 Double Buffer 进一步重叠 DMA？下面先看全 6 形状实测表，再用 `16M` `msprof` 流水指标验证。

---

## 3. 自研 `SoftplusCustom` 全 6 形状实测（`1024..16M + 100003` 尾块，`aclrtEvent`）

### 3.1 FP16（`safe_b1` / `safe_b2` / `naive_exp` vs 官方基线）

| `n` | `torch_npu` (ms / GB/s) | `safe_b1` 单缓冲 (ms / GB/s*) | `safe_b2` 双缓冲 (ms / GB/s*) | `naive_exp` 负例 (ms / `nonfinite`) | `safe_b2` 加速 (`vs b1` / `vs torch_npu`) |
| ---: | ---: | ---: | ---: | ---: | :---: |
| `1,024` | `0.003621` / `1.13` | `0.007853` / `0.52` | `0.008760` / `0.47` | `0.007100` / **`1`** | `0.90×` / `0.41×`（launch-bound） |
| `16,384` | `0.005083` / `12.89` | `0.008804` / `7.44` | `0.009097` / `7.20` | `0.008776` / **`1`** | `0.97×` / `0.56×`（小张量调度） |
| `100,003`（尾块） | `0.005099` / `78.46` | `0.009177` / `43.59` | `0.009022` / `44.34` | `0.009392` / **`1`** | `1.02×` / `0.57×`（`DataCopyPad` 安全通过） |
| `1,048,576` (`1M`) | `0.020045` / `209.25` | `0.009794` / `428.27` | **`0.009727`** / `431.22` | `0.009776` / **`1`** | `1.01×` / **`2.06×`** |
| `4,194,304` (`4M`) | `0.071846` / `233.52` | `0.014126` / `1187.68` | **`0.013178`** / `1273.12` | `0.012720` / **`1`** | `1.07×` / **`5.45×`** |
| **`16,777,216` (`16M`)** | `0.280491` / `239.26` | `0.032594` / `2058.95*` | **`0.027420`** / `2447.41*` | `0.026428` / **`1`** | **`1.19×` / `10.23×`** |

### 3.2 FP32（`safe_b1` / `safe_b2` / `naive_exp` vs 官方基线）

| `n` | `torch_npu` (ms / GB/s) | `safe_b1` 单缓冲 (ms / GB/s*) | `safe_b2` 双缓冲 (ms / GB/s*) | `naive_exp` 负例 (ms / `nonfinite`) | `safe_b2` 加速 (`vs b1` / `vs torch_npu`) |
| ---: | ---: | ---: | ---: | ---: | :---: |
| `1,024` | `0.005041` / `1.63` | `0.008369` / `0.98` | `0.007974` / `1.03` | `0.008448` / **`1`** | `1.05×` / `0.63×`（launch-bound） |
| `16,384` | `0.004914` / `26.67` | `0.008888` / `14.75` | `0.008063` / `16.26` | `0.008908` / **`1`** | `1.10×` / `0.61×`（小张量调度） |
| `100,003`（尾块） | `0.007252` / `110.32` | `0.009111` / `87.80` | `0.008352` / `95.78` | `0.009544` / **`1`** | `1.09×` / `0.87×`（`DataCopyPad` 安全通过） |
| `1,048,576` (`1M`) | `0.019444` / `431.42` | `0.010972` / `764.53` | **`0.009796`** / `856.35` | `0.010576` / **`1`** | `1.12×` / **`1.98×`** |
| `4,194,304` (`4M`) | `0.069745` / `481.10` | `0.017840` / `1880.85*` | **`0.014653`** / `2289.90*` | `0.013644` / **`1`** | `1.22×` / **`4.76×`** |
| **`16,777,216` (`16M`)** | `0.273002` / `491.64` | `0.048250` / `2781.74*` | **`0.035280`** / `3804.31*` | `0.032456` / **`1`** | **`1.37×` / `7.74×`** |

> `*` **L2 预警**：表内 `16M` 的 `2058–3804 GB/s` 明显高于 `910B2C` 标称 HBM2e 带宽！因为 `16M` FP16（`64 MB` R+W）与 FP32（`128 MB` R+W）均落入 **`192 MB` 片上 L2 Cache** 内，**不可当作真实 HBM 带宽引用**——真实 HBM 墙见第 6 节 `128M` 冷 L2 实测。  
> **数值口径澄清**：`safe_b1`/`safe_b2` 全形状 `nonfinite=0`；FP32 `max_abs_err=4.925e-07`, `max_rel_err=1.194e-03`。FP16 `max_abs_err=4.036e-03`（优于官方 `7.812e-03`），但 `max_rel_err=1.000e+00` 系测试起点 `x=-10.0` 处 `softplus(-10)=4.54e-5` 在 FP16 下溢至 `0.0` 所致（非算子 bug）。而负例 `naive_exp`（去掉 `Mins`/`Max` 夹紧）虽然快 `~4–7 us`，但全部 6 个形状均因极值 `15/20/50/100` 触发 **`nonfinite=1`（`Inf/NaN` 溢出）**。  
> **小形状坦白**：`n ≤ 100,003` 时 `aclnn_runner` 每步重调 `GetWorkspaceSize` + 启动开销约 `~8 us`，因此小形状反而慢于框架内置快路径（`0.004–0.005 ms`）；工程收益从 `1M` 以上开始显著拉开。

---

## 4. `16M` `msprof` 硬件流水线铁证（`Double Buffer` 到底把什么重叠掉了？）

| 变体（`16M`, `48` AIV 核） | Dtype | `msprof` 中位 (us) | `aiv_vec` (us / 占比) | `aiv_scalar` 占比 | `MTE2` / `MTE3` 占比 | `kernel` 提速 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `torch_npu` `SoftplusV2` | FP16 | `279.311` (`n=15`) | `240.646` (`86.7%`) | `25.5%` | `6.6%` / `7.5%` | 基线 |
| `safe_b1`（`BUFFER_NUM=1`） | FP16 | `29.361` (`n=120`) | `18.300` (**`66.8%`**) | `18.8%` | `19.8%` / `21.3%` | `9.51×` |
| `safe_b2`（`BUFFER_NUM=2`） | FP16 | **`24.501`** (`n=120`) | `19.599` (**`85.3%`**) | `31.5%` | `30.6%` / `35.4%` | **`11.40×`（`1.20× vs b1`）** |
| `naive_exp`（溢出负例） | FP16 | `20.541` (`n=7`) | `14.613` (`77.3%`) | `43.7%` | `42.4%` / `43.6%` | 无效（`nonfinite=1`） |
| `torch_npu` `SoftplusV2` | FP32 | `270.910` (`n=15`) | `232.695` (`86.4%`) | `25.6%` | `7.7%` / `8.5%` | 基线 |
| `safe_b1`（`BUFFER_NUM=1`） | FP32 | `45.282` (`n=120`) | `24.367` (**`59.4%`**) | `19.4%` | `29.1%` / `31.9%` | `5.98×` |
| `safe_b2`（`BUFFER_NUM=2`） | FP32 | **`32.241`** (`n=120`) | `26.994` (**`88.1%`**) | `39.5%` | `48.2%` / `54.4%` | **`8.40×`（`1.40× vs b1`）** |
| `naive_exp`（溢出负例） | FP32 | `24.861` (`n=7`) | `17.182` (`76.4%`) | `60.8%` | `67.6%` / `73.5%` | 无效（`nonfinite=1`） |

**`Memory` / `MemoryUB` 佐证（`16M FP16`）**：
- `aiv_ub_read_bw`：`148.422`（`b1`）→ **`171.097 GB/s`**（`b2`）
- `aiv_ub_write_bw`：`143.460`（`b1`）→ **`157.915 GB/s`**（`b2`）
- `aiv_ub_read_bw_vector`：`32.802`（`b1`）→ **`41.682 GB/s`**（`b2`）
- `aiv_main_mem_read_bw` 仅 `0.353–0.461 GB/s`，再次佐证 `16M` 落在片上缓存/核内热区而非冷 HBM。

> **过渡提示**：看到这里，一个严谨的 AI Infra 面试官一定会追问——*“你 `16M` 报的 `2447/3804 GB/s` 明显在 `192 MB` L2 里，那把张量放大到远超 L2 并做冷 L2 刷盘，真实 HBM 带宽是多少？Double Buffer 的 `1.40×` 还能保持吗？”* 下一节直接用 `64M/128M` 冷 L2 实测回答。

---

## 5. `64M` / `128M` 冷 L2 实测：L2 假象消失，真实 HBM 墙现形

测试方法：在每次计时 `aclrtRecordEvent` / `torch.npu.Event` **窗口外**执行 `256 MB` `MemsetAsync` / `zero_()` 清刷 L2，并把总读写量拉到 `256 MB`–`1024 MB`（全部大于 `192 MB` L2）。*(注：本节为 Event 冷 L2 实测；`msprof` 细项占比取自第 4 节已拉回的 `16M` 数据。)*

| Op / Variant | Dtype | `n` | 总读写量 | 耗时 (ms) | 等效带宽 (GB/s) | 结论与对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `torch_npu` `SoftplusV2` | FP16 | `67,108,864` (`64M`) | `256 MB` | `1.111164` | `241.58` | 与 `16M` (`239.26`) 几乎无变化 → 实锤计算受限 |
| `SoftplusCustom` `safe_b1` | FP16 | `67,108,864` (`64M`) | `256 MB` | `0.208993` | `1284.42` | 接近 L2 边界 |
| `SoftplusCustom` `safe_b2` | FP16 | `67,108,864` (`64M`) | `256 MB` | **`0.180577`** | **`1486.54`** | **`1.16×` vs `b1`**, **`6.15×` vs `torch_npu`** |
| `torch_npu` `SoftplusV2` | FP16 | `134,217,728` (`128M`) | `512 MB` | `2.218148` | `242.04` | 仍慢于 `128M FP32` (`2.174 ms`) |
| `SoftplusCustom` `safe_b1` | FP16 | `134,217,728` (`128M`) | `512 MB` | `0.430476` | `1247.16` | 收敛至真实 HBM 墙 |
| `SoftplusCustom` `safe_b2` | FP16 | `134,217,728` (`128M`) | `512 MB` | **`0.429748`** | **`1249.27`** | **`1.00×` vs `b1`**, **`5.16×` vs `torch_npu`** |
| `torch_npu` `SoftplusV2` | FP32 | `67,108,864` (`64M`) | `512 MB` | `1.091518` | `491.86` | 恒定计算受限 |
| `SoftplusCustom` `safe_b1` | FP32 | `67,108,864` (`64M`) | `512 MB` | `0.428244` | `1253.66` | 真实 HBM 墙 |
| `SoftplusCustom` `safe_b2` | FP32 | `67,108,864` (`64M`) | `512 MB` | **`0.428668`** | **`1252.42`** | **`1.00×` vs `b1`**, **`2.55×` vs `torch_npu`** |
| `torch_npu` `SoftplusV2` | FP32 | `134,217,728` (`128M`) | `1024 MB` | `2.174168` | `493.86` | 恒定计算受限 |
| `SoftplusCustom` `safe_b1` | FP32 | `134,217,728` (`128M`) | `1024 MB` | `0.847761` | `1266.56` | 真实 HBM 墙 |
| `SoftplusCustom` `safe_b2` | FP32 | `134,217,728` (`128M`) | `1024 MB` | **`0.850724`** | **`1262.15`** | **`1.00×` vs `b1`**, **`2.56×` vs `torch_npu`** |

**最终工程洞察（L2 内 `1.40×` vs HBM 饱和 `1.00×`）**：
- 在 `L2` 驻留区间（`16M`），搬运延迟短、计算与搬运可交叉掩盖，**Double Buffer 把 `aiv_vec_ratio` 从 `59.4%` 拉到 `88.1%`（FP32 `1.40×` / FP16 `1.20×`）**；
- 在真 HBM 受限区间（`128M` 冷 L2），`~1247–1267 GB/s` 的物理 HBM 带宽已经完全打满，单/双缓冲都贴在同一堵带宽墙上（`b2/b1 ≈ 1.00×`）；
- 反观官方 `SoftplusV2` 从 `16M` 到 `128M`（跨 `8×` 数据量）带宽死死停在 `242 / 494 GB/s`，用冷热对比再次印证它是计算受限而非访存受限。

---

## 6. 证据文件索引（GitHub 精简保留，不含 ~94 MB 原始二进制 `msprof_*` 目录）

- 事件计时 CSV：`benchmarks_ascend_v2/run_{safe_b1,safe_b2,naive_exp}_{fp16,fp32}.csv`、`softplus_custom_cold_large.csv`、`torch_npu_cold_large.csv`
- `msprof` 摘要与提取表：`benchmarks_ascend_v2/op_summary_{safe_b1,safe_b2,naive_exp}_{fp16,fp16_mem,fp16_memub,fp32}.txt`、`op_summary_torch_npu_16m.txt`
- `torch_npu.profiler` 摘要：`benchmarks_ascend_v2/torch_npu_profiler_16m.txt`
- 历史失败与旧基线（原样未删）：`benchmarks_ascend/ascend_raw/step3_install_and_msprof.log`、`torch_npu_softplus.csv`
