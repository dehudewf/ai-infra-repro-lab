# 优化过程与负优化/故障复盘台账（Optimization Journey & Bad Examples）

> **设计原则**：工程可信度不只来自最终加速比，更来自**“假设 → 测量/Profiler → 出现反常或负优化 → 定位根因 → 修复 → 复验”**的完整闭环。本文档严格区分 **已实测真实记录** 与 **已接好脚本但 `Pending Hardware` 待上卡实测** 的对照实验，绝不编造任何未测数字。

---

## 一、已实测的 10 个真实坑与反面教材（可直接在 `benchmarks*` 日志中核验）

| # | 所属项目 | 真实反常 / 负优化现象 | 证据来源 | 根因定位 | 处理 / 复验动作 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | CUDA (`RTX 5090`) | `rmsnorm_v3_vec_warp` `2048×4096 FP32` 测出 **`4463.5 GB/s`**（标称 HBM `1792 GB/s` 的 **249%**） | `results/REPORT.md`（19 条 `[SANITY WARN]`） | 热循环连续重复同一块 Tensor，命中 **L2 Cache** 而非 HBM | `cuda_utils.cuh` 新增 `time_kernel_ms_ex`（128MB 冷 L2 清刷，排除 memset 计时），待上卡补跑冷/热双口径 |
| 2 | CUDA (`RTX 5090`) | **`hgemm_v1_smem_tile` 比 `v0_naive` 更慢**：`512×4096×4096` 为 `6.29` vs `7.55 TFLOPS`；`2048³` 为 `6.53` vs `7.65 TFLOPS` | `results/REPORT.md` | `32×32` = `1024` 线程/block 压榨 occupancy + 每步双 `__syncthreads()` 同步风暴，且寄存器复用度仍为 1 | 升级 `v2_reg_block_2d`（`256` 线程 + `4×4` 寄存器块）后飙至 `31.08 / 37.22 TFLOPS`；保留 `v1` 作为负优化对照 |
| 3 | C550 & 5090 | **`256³` 小矩阵 `v2` 输给 `v1`**：C550 上 `0.0473 ms (0.71T)` vs `0.0234 ms (1.43T)` | `results/c550/REPORT.md` | `BM=BN=64` 在 `256³` 仅 `4×4=16` 个 Block，wave 量化填不满计算单元且寄存器压力高 | 记录为 shape-aware tile 选择依据：小矩阵保留较小 tile 或直接走 vendor BLAS |
| 4 | C550 & 5090 | **奇数尾块 `128×3075` 下 `rmsnorm_v3` 略慢于 `v2`**：C550 FP16 `0.0145` vs `0.0142 ms` | `results/c550/REPORT.md` | `3075` 非 `4/8` 整数倍，触发 `v3` 安全回退标量路径并多一层对齐分支判定 | 证明防御式回退必要且真实量化了分支代价 |
| 5 | MetaX C550 | `cu-bridge` 宏污染：`using namespace nvcuda;` 编译报错 `expected namespace name`；`xcore1002` 拒绝 `__shared__ alignas(16) ...` | `kernels/hgemm/hgemm_bench.cu` 适配记录 | 适配头 `#define nvcuda mxmaca` 改写命名空间；前端语法差异 | 宏隔离 `ENGINE_WAVE64` + `warpSize==32` 守卫跳过 `wmma`；`kWave=64` 用 `0xffffffffffffffffULL` 防止高 32 lane 静默丢失 |
| 6 | MetaX C550 | 微引擎 `verify` 模式 GPU `decode=1.21 ms/tok` **比 CPU `0.24 ms/tok` 慢 5×** | `benchmarks_c550/metax_raw/c550_probe_20261223_090454.log` | `layers=2, hidden=128` 过小且每层 mirror host pointer 引入 D2H/H2D 开销 | 拆出纯 GPU 常驻 Argmax 消融（`0.1034 → 0.0780 ms/step`, `1.33×`）单独评估性能 |
| 7 | vLLM (`RTX 5090`) | `conc=16` 时 `ITL p95=10.97 ms`，但 **`ITL p99` 突跳 10× 到 `108.74 ms`**；`conc=32` 违约 `37.5%` | `benchmarks/serving/qwen25_7b_sweep.json` | 极度右偏长尾：新请求 `512 tok` Prefill 混批阻塞 Decode step | 已接入 `--ablate-chunked-prefill`（`512` / `2048` / `off`）+ `--mixed-lengths` + `torch.profiler` trace 待上卡复验 |
| 8 | vLLM (`RTX 5090`) | `Qwen3-VL-8B` 脚本测得 **`peak_torch_mem_mb = 0.0`** | `benchmarks/serving/qwen3_vl_8b_breakdown.json` | vLLM V1 `EngineCore` 在独立子进程，主进程 `torch.cuda.max_memory_allocated()` 盲区 | 改从服务端启动日志提取真实占用 **`28.43 GiB`** |
| 9 | vLLM (`RTX 5090`) | `APC overlap=0.0` 单次出现 **`145.48 ms` 毛刺**（其余 7 次 ~`138 ms`） | `benchmarks/serving/qwen25_7b_apc.json` | Python GC / 调度 / 频点抖动 | 指标统一取 8 次中位数（median）而非均值 |
| 10 | Ascend `910B2C` | ① 旧版全形状报 **`GetWorkspaceSize st=161001`**，随后 CANN 9.2.1 又踩 `msopgen` 错写 `ascend910`、缺 `template` 关键字、`__fp16` 与 `.key_averages()`；② 官方 `torch_npu` `16M FP16` **`0.280 ms` 慢于 `FP32` `0.273 ms`** | `benchmarks_ascend/ascend_raw/` & **`benchmarks_ascend_v2/`** | ① 补 `AddConfig("ascend910b")` + `CMakePresets.json` 修复 + POD 读 tiling + IEEE-754 `fp16` 转换；② `msprof` 实锤 `SoftplusV2` **无独立 `Cast`，而是 `86.7%` Vector 受限**（`240.6` vs `232.7 us`，`MTE2/3 = 6.6–8.5%`） | **已真机闭环**：`safe_b1→b2` `16M` L2 内 `1.20×`（FP16）/ `1.40×`（FP32），`aiv_vec_ratio 59.4%→88.1%`；`naive_exp` 实锤 `nonfinite=1` |
| 11 | Ascend `910B2C` | **`16M` 热 L2 假带宽 `2447` / `3804 GB/s`** vs **`128M` 冷 L2 真实 HBM `1249` / `1262 GB/s`** | `benchmarks_ascend_v2/softplus_custom_cold_large.csv` | `16M` 读写 `64–128 MB < 192 MB L2`，热循环命中片上 L2 且掩盖了真 HBM 墙 | `128M`（`256 MB` 清 L2）实测 `b1`/`b2` 均收敛到 **`1247–1267 GB/s`**（`b2/b1=1.00×`），证明 Double Buffer 收益取决于 L2 vs HBM 边界 |
| 12 | MetaX `C550` | **`HGEMM v2_nopad`（去 padding）比 `v2_reg_block_2d` 慢 `4.2%`**（`20.7063` vs `19.8687 ms`, `4096³`） | `benchmarks_c550_v2/c550_delta_prof.log` | 共享内存无 padding 引发 bank conflict（`512×4096²` 同样慢 `4.0%`） | **已真机复验**：保留 `+8` padding 兼顾 bank 错开与 16B 对齐 |
| 13 | MetaX `C550` | **`HGEMM v3_uint4`（盲扩 16B 载入）无提升反慢 `0.6%`**（`13.4567` vs `uint2` `13.3704 ms`） | `benchmarks_c550_v2/c550_delta_prof.log` | 盲目加宽向量载入受限于寄存器压力/SMEM 写回节奏而非单纯 GMEM 事务数 | 保留 `v3_double_buf_vec` (`uint2`) 作为最优手写 FP32-vec 路径 |
| 14 | MetaX `C550` | **`FlashAttn2 v1_pad8` 反慢 `8.0%`**（`s=1024`: `6.8772` vs `+0` `6.3677 ms`；`s=2048`: `26.0539` vs `24.0459 ms`） | `benchmarks_c550_v2/flash_attn_c550.csv` | 先修复 `v0`/`v1` 硬编码 `32`-lane 在 `wave64` 下的跨行 shuffle 缺陷；随后实测 `+8` padding 反而膨胀 SMEM 步长与 occupancy 压力 | 保留 `+0` padding `v1_tiled_online`（`max_abs=1.22e-04`），记录 `v1_pad8` 为真机负优化反例 |

---

## 二、已本地就绪、待上卡补齐真实数据的对照实验（`Pending Hardware`）

| 实验项 | 对应脚本 / 开关 | 预期验证内容 | 当前状态 |
| :--- | :--- | :--- | :---: |
| RMSNorm 冷 vs 热 L2 双口径 | `02_profile_cuda.sh` (`--flush-l2 0\|1`) | 把 `4463.5 GB/s` 还原回真实 HBM 带宽并对比 L2 Hit 差异 | `Pending Hardware (5090)` |
| HGEMM padding `+0` vs `+1` vs `+8` | `hgemm_bench --only-ver v2_nopad,v2_pad1,v2_reg_block_2d` | 量化 Shared Memory bank conflict 与 16B 对齐收益 | `Pending Hardware (5090/C550)` |
| HGEMM `v3_uint2` (8B) vs `v3_uint4` (16B) | `hgemm_bench --only-ver v3_double_buf_vec,v3_uint4` | 量化全局向量访存宽度提升 | `Pending Hardware (5090)` |
| FlashAttn2 SMEM `+0` vs `+8` padding | `flash_attn_fwd_bench --include-pad8 --flush-l2 1` | 核验在线 Softmax 分块下 bank conflict 影响 | `Pending Hardware (5090)` |
| Argmax 3 档 (`naive`/`opt`/`opt_pinned_async`) | `02_profile_cuda.sh` (`nsys` + NVTX) | 抓出 `cudaMalloc/Free` 同步气泡与 `128KB→4B`、`pageable→pinned` 收益 | `Pending Hardware (5090)` |
| `torch.profiler` Chrome Trace | `02_profile_cuda.sh`（无特权 100% 可跑） | 导出可打开的 GPU Kernel 耗时 JSON（哪怕 `ncu` 报 `ERR_NVGPUCTRPERM`） | `Pending Hardware (5090)` |
| vLLM Chunked Prefill 3 档消融 (`512`/`2048`/`off`) | `03_run_vllm_bench.sh --ablate-chunked-prefill` | 实测 `ITL P99` 与总吞吐的 Trade-off + 混合长短突发 | `Pending Hardware (5090)` |
| vLLM APC 1-token 偏移失效反例 + `/metrics` | `03_run_vllm_bench.sh --test-unaligned --scrape-metrics` | 实证首 token 变动导致 block hash 全 Miss | `Pending Hardware (5090)` |
| vLLM `n=16` (×3) vs `n=128` P99 方差 | `03_run_vllm_bench.sh --compare-sample-size` | 用数据证明小样本 P99 剧烈抖动 | `Pending Hardware (5090)` |
| VLM `CUDA Graph` vs `enforce_eager` + ViT Trace | `03_run_vllm_bench.sh --compare-eager --enable-torch-profiler` | 拆解 CPU dispatch 开销与 ViT/Prefill 阶段 | `Pending Hardware (5090)` |
| AscendC `st=161001` 复现→修复 + `b1 vs b2` + `naive_exp` + `64M/128M` 冷 L2 | `06_profile_ascend_910b.sh` + `aclnn_runner --large-only --flush-l2` | 上板闭环单/双缓冲 `msprof` 流水、FP16 溢出及 L2→HBM 拐点 | **✅ 已完成 (`910B2C`，见 `results/ascend/REPORT.md`)** |
| Ascend 官方 `torch_npu` `16M FP16` 异常破案 | `06_profile_ascend_910b.sh` (`msprof` + `torch_npu.profiler`) | 实锤无独立 `Cast`，而是 `aiv_vec_ratio=86.7%` 严重计算受限 | **✅ 已完成 (`910B2C`，见 `results/ascend/REPORT.md`)** |
| MetaX C550 `mcTracer` / 冷 L2 / 负例 / `FlashAttn2` / `opt_pinned_async` | `04_run_metax_c550.sh`（驼峰 `mcTracer -t api,stream`） | 5 份 Chrome trace + 冷 L2 + `v2_nopad`/`v2_pad1`/`v3_uint4` + `fa2 pad8` + `Triton` | **✅ 已完成 (`C550`，见 `results/c550/PROFILING_REPORT.md`)** |

---

## 三、本地 Mac CPU 已复现的反例（¥0 即刻可证）
- **AscendC `naive_exp` FP16 数值爆炸**：运行 `python3 kernels/ascendc_softplus/tests/test_softplus_tiling_and_ref.py`，未夹紧 `exp(x)` 在 `[-100..100]` 的 12 个极值点上必然触发 FP16 `Inf/NaN` 溢出；夹紧 `thresh=10.0f` 后全部有限（`max_abs=1.10e-03`）。
- **边界拒绝（fail-closed）**：`total_elems=0`、`-1`、`2^32`（`int64→uint32` 溢出）、`dtype_bytes=3`、`core_num=0`、`ub_size_bytes=64` 全部返回 `usedCoreNum=0, tileLength=0`。
