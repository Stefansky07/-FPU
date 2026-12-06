# Neon 算子优化笔记

这篇笔记记录了我在 FPU（Fused Private Update）算子上做的一轮完整性能优化过程。目标很明确：**在单卡 A100/A800-80GB 上，把 Qwen3-14B（14.77B 参数）的联邦学习隐私预处理算子压榨到接近硬件上限**。下面从背景、流水线拆解、原项目基线、两轮优化实践、实测数据，到最后踩过的几个具体的坑，按时间线和思路整理一遍。

---

## 一、联邦学习与隐私保护背景

联邦学习（Federated Learning）的基本设定是「数据不动，模型动」：多个客户端各自在本地数据上训练模型，只把本地产生的参数更新（梯度或参数差值 $\Delta$）上传给聚合服务器，服务器做加权平均后再下发新一轮全局权重。

不过，早期的梯度反演研究已经说明，只传明文梯度并不安全——攻击者仍然有可能从梯度里恢复出局部训练样本。因此在对隐私要求较高的场景里，通常会把两道防护叠加起来用：

- **差分隐私（DP-SGD）**：先把每个客户端的更新向量按 L2 范数裁剪到固定上界 $C$（控制敏感度），再叠加上与 $C$ 成比例的高斯噪声，从数学上限制单个样本或单个客户端对聚合结果的可区分度。
- **同态加密（CKKS）**：在密文状态下直接做浮点向量的加法聚合，避免聚合服务器或中间链路看到明文更新。CKKS 是基于 SIMD 槽位（slot）批量加密的方案，常见参数下每个密文可以打包 `slot_capacity = 4096` 个浮点数。

当模型规模还停留在 ResNet18（千万级参数）时，这套预处理逻辑用普通 PyTorch 写几行代码就能跑得很快。但一旦模型放大到 **14B 级大语言模型**，单次参数更新在 BF16 下就有 **29.5 GB**，FP32 下接近 **60 GB**，预处理这一步本身就会变成显存与带宽的双重瓶颈。

---

## 二、预处理流水线与算子化思路

客户端本地训练结束后，模型更新进入 CKKS 加密前，需要顺序经过六个步骤：

$$\text{展平 } \Delta \;\rightarrow\; \text{L2 范数裁剪} \;\rightarrow\; \text{乘客户端权重 } w_i \;\rightarrow\; \text{加 DP 高斯噪声} \;\rightarrow\; \text{可选对称量化} \;\rightarrow\; \text{按 CKKS 槽位打包补零}$$

如果按步骤直接用 PyTorch 算子拼接，每一步都在做流水线式的读写：

1. **展平**：`torch.cat` 把 `state_dict` 里的几百个张量拷成一维连续向量（1 读 + 1 写）；
2. **L2 裁剪**：先扫描一遍算 $\|\Delta\|_2$（1 读），再乘裁剪系数 `clip_scale = min(1, C / (norm + eps))`（1 读 + 1 写）；
3. **客户端加权**：每个元素再乘一次权重 $w_i$（1 读 + 1 写）；
4. **加 DP 噪声**：先在显存里分配一张和模型一样大的随机噪声张量并写入（1 写），再读出来与梯度相加（2 读 + 1 写）；
5. **对称量化**：扫描一遍求全局 `abs_max`（1 读），再做缩放、取整、截断和反量化（1 读 + 1 写）；
6. **CKKS 槽位打包补零**：分配按 `slot_capacity` 对齐的输出缓冲、清零尾部空槽并拷贝数据（1 读 + 1 写）。

整个流程里几乎全是 **Memory-Bound（访存受限）** 的操作。对 14.8B 参数来说，朴素实现会把几十 GB 数据在 HBM 里反复搬运十来趟，同时还要在显存里同时挂着原始梯度、中间结果和全尺寸噪声张量，单卡 80 GB 显存根本装不下。

![朴素 PyTorch 分步实现与 FPU 融合算子架构对比](./images/fig1_pipeline_comparison.png)

把这条流水线写成 Triton 融合算子的核心思路很简单，可以归结为三件事：

- **用一个式子写清量化前的主核变换**：设 $x$ 是展平后的客户端更新，$C$ 是裁剪阈值，$w$ 是客户端权重，$\lambda$ 是 `noise_multiplier`。按 Triton v2 的动态裁剪实现，量化前的结果可以一次写成：

$$y = \underbrace{w \min\!\left(1, \frac{C}{\|x\|_2 + 10^{-8}}\right)}_{\alpha}\,x + \lambda C\,z$$

  其中 $z$ 是标准高斯噪声采样。这里保留了两个实现里容易写错的细节：范数分母带 $10^{-8}$，而且权重 $w$ 只乘客户端更新，DP 噪声标准差始终是 $\lambda C$。裁剪系数与权重在核内合为单一标量 `combined_scale`（即 $\alpha$），之后对 $y$ 做可选量化、按顺序写入槽位并在尾部补零即可。
- **无噪声时，整数码里的裁剪与加权系数可以约掉**：以 INT8 动态量化为例，设 $M = \max_j |x_j|$。关闭噪声后 $y = \alpha x$，量化尺度为 $s = |\alpha| M / 127$，代入即得：

$$q_j = \operatorname{round}\!\left(\frac{\alpha x_j}{s}\right) = \operatorname{sgn}(\alpha)\,\operatorname{round}\!\left(\frac{127 x_j}{M}\right)$$

  当权重为正时，裁剪和加权只改变反量化尺度 $s$，整数码本身不变——这也解释了内核为什么能在计算 L2 范数时顺手统计原始 $M$（分组量化时换成组内最大值），从而省去对缩放结果的整遍扫描。需要注意的是，这一化简仅在动态量化激活（即 $|\alpha|M > 10^{-8}$）且无噪声、非固定尺度时成立；并且它属于实数算术等价式，在 FP32 下恰好落在舍入中点附近的值可能存在 1-LSB 差异。
- **把逐元素阶段塞进单趟遍历并用计算换显存**：L2 范数是全局归约，无法和裁剪合到同一趟；但 L2 算完后，缩放、核内无状态 Philox-4x32 噪声采样、量化、槽位写出与尾部补零全部融进同一个 kernel，输入只读一遍、输出只写一遍，整张噪声张量的显存分配与 HBM 读写直接归零。

---

## 三、原项目的思路与基线情况

在动手做这轮优化之前，原仓库（[triton_kernel.py](https://github.com/Stefansky07/-FPU/blob/main/fpu/triton_kernel.py) 在 commit `056c7bc` 的版本）已经完成了一版结构比较清晰的工程实现：

- **三种后端分层**：纯 PyTorch 参考实现 `_ref`、分阶段多 kernel 的 `_triton`，以及面向吞吐的单核融合版 `_triton_v2`。
- **数值稳定的两趟/多趟 L2 归约**：避免 `atomic_add` 带来的非确定性与浮点累加误差，每个 block 先算局部平方和，再树形归约。
- **无噪声量化统计折叠**：在不开 DP 噪声时，顺手把原始 `abs_max` 折叠进 L2 归约的同一趟扫描里（`l2_abs_max`），省去一次遍历。
- **大规模场景的初步探索**：已经引入了物理 `int8` 输出（相对 FP32 省 4 倍空间）、基于 `tl.randn(seed, offsets)` 的无状态噪声、分块调度、`stream_to_cpu` 流式导出，以及固定 scale（`fixed_clip_scale` + `fixed_quant_scale`）条件下的 CUDA Graph。

这套架构在百万到十亿级 FP32 合成测试上是跑得通的，但把目标换成 **单卡 A100/A800-80GB 上的 Qwen3-14B（14.77B BF16 参数）** 后，原实现立刻暴露出几道硬瓶颈：

1. **显存直接 OOM**：原版 `fused_private_update_triton_v2` 入口强制写了 `if flat.dtype != torch.float32: flat = flat.float()`。Qwen3-14B 的 BF16 参数本身占 29.5 GB，强转 FP32 会瞬间再分配一块 **59.1 GB** 显存，还没开始算就已经超过单卡 80 GB 显存上限。
2. **Host-Device 同步频繁，动态路径无法录 CUDA Graph**：L2 归约和 `abs_max` 统计每次都会调用 `.item()` 把标量拉回 CPU 计算 `clip_scale` / `quant_scale`，不仅打断 GPU 流水线，还导致原版 CUDA Graph 只能在固定 scale 模式下使用。
3. **3B–14B 规模下归约开销失控**：原版 `L2_BLOCK_SIZE = 1024`，14.8B 参数会启动 **1,445 万个 CTA**，仅 `partial_sums` 就要动态分配 **57.8 MB** 并触发三级树形归约，而且分配时用了 `torch.zeros` 多做了一次全缓冲区清零。
4. **开启 DP 噪声 + 量化时存在严重性能断层**：
   - 全局动态量化必须多跑一趟 `transformed_abs_max`，整张 14.8B 张量被多读一遍，昂贵的核内 RNG 也被完整算两遍；
   - 在架构首轮改完 BF16 和 4x super-tile 后，我们在 A800 上实测 3 趟全局基线（`S4`）需要 **166.57 ms**（其中 `quant_stat` 一趟就吃掉 75.55 ms），即便切到在线分组量化（`S1`），单核里的 `tl.randn4x` 依然耗时 **88.01 ms**（总耗时 **104.01 ms**），有效带宽只有 711.6 GB/s，远未触及硬件上限。

---

## 四、本次优化思路与最终实测数据

围绕「单卡 A100/A800 跑满 Qwen3-14B」这个目标，优化分两轮推进：第一轮先解显存、同步和访存趟数问题，把纯访存路径顶到带宽墙；第二轮上真实 A800 做实机 profiling，把 DP 噪声的算力与寄存器瓶颈逐个拆掉。

### 第一轮：架构与显存带宽层优化

1. **原生 BF16 / FP16 输入零拷贝直读**
   - 归约核与融合主核直接加载 `bfloat16` / `float16`（[triton_kernel.py](https://github.com/Stefansky07/-FPU/blob/main/fpu/triton_kernel.py)），在寄存器内通过 `.to(tl.float32)` 完成高精度裁剪、加噪和量化。
   - 输入侧带宽直接减半（59.1 GB → 29.5 GB），14.8B 模型的总显存占用降到 **44.3 GB（物理 INT8）** 与 **36.9 GB（物理 INT4）**，在 80 GB 单卡上留出超过 35 GB 余量。

2. **Persistent Grid-Stride 归约 + FP64 累加 + Device-Side Scales**
   - 归约改用固定最多 1024 个 CTA 的持久循环（满块循环外提、无分支无 mask，加载挂 `eviction_policy="evict_first"` 减少 L2 缓存污染）。每个向量通道先在 FP32 寄存器累加（循环内无 barrier），循环结束前归约成 `float64` 写入仅 8 KB 的 `partial_sums`，彻底规避 14B+ 规模下 FP32 平方和的精度漂移。
   - 引入可复用的轻量工作区 [`FPUWorkspace`](https://github.com/Stefansky07/-FPU/blob/main/fpu/triton_kernel.py#L93-L113)（约 12 KB），第二趟归约直接把 `[l2_norm, clip_scale, quant_abs_max, quant_scale, quant_inv_scale, quant_active]` 写进设备侧 `stats_buf`。下游融合主核直接从显存读取标量，全程 **0 次 `.item()` 同步**，让**动态 L2 裁剪 + 动态量化全流程**都可以完整录制为单个 CUDA Graph。

3. **在线单趟分组量化（`quant_group_size = 4096`）与物理 INT4 位打包**
   - 融合主核按 4096 元素（4 × 1024 sub-block）切分为 super-tile，恰好对齐 CKKS 默认的 `slot_capacity = 4096`。
   - 开启 `quant_group_size=4096` 时，单个 CTA 把这 4096 个加噪后的元素全部留在寄存器里，直接求块内 `abs_max` 并写出 1 个 `float32` scale（元数据开销不到 0.1%），**彻底消灭 DP + 量化场景下的第二趟全量读取与重复 RNG**，同时也比全局单一 scale 拥有更好的量化保真度。
   - 扩展物理输出支持 `quant_bits = 4`（在核内通过 2D reshape 与位拼接把两个 signed int4 打包进 1 字节 `uint8`，输出压缩到 **7.38 GB**，相对 BF16 压缩 4 倍，相对 FP32 压缩 8 倍）以及 `quant_bits = 16`。

4. **双缓冲异步流式导出**
   - 把 [`fused_private_update_triton_v2_stream_to_cpu`](https://github.com/Stefansky07/-FPU/blob/main/fpu/triton_kernel.py#L1986-L2311) 从原先的「逐块同步分配 → 阻塞拷贝 → 同步落盘」重构为 `Compute Stream || Pinned D2H Copy Stream || 后台线程池落盘` 的三级双缓冲流水线。

![FPU 全动态 CUDA Graph 执行数据流图](./images/fig2_cuda_graph_architecture.png)

### 第二轮：数据分析与进一步优化

第一轮优化上线到真实 A800-SXM4-80GB 后，立刻拿到了非常清晰的分化信号：

- **无噪声路径（`S3`）直接逼近带宽墙**：L2 归约 16.81 ms（1,761 GB/s，**86.4% 峰值**），融合打包 27.15 ms（1,636 GB/s），端到端 **43.72 ms**，有效 HBM 带宽 **1,692.4 GB/s（83.0% 硬件峰值）**。
- **DP 噪声路径（`S1` / `S5`）却慢了一大截**：单趟融合打包从 27 ms 暴涨到 **87.48 ms**，甚至比 PyTorch 原生 `torch.normal_`（写 59.2 GB FP32 耗时 63 ms）还要慢。

上实机抓编译元数据与微基准测试后，问题水落石出：

1. **寄存器溢出（`spills=8`）**：Triton 默认 `tl.randn4x` 搭配 `num_stages=3` 编译出了 `regs=57, spills=8`，每迭代都在往 local memory 溢出读写。
2. **软件超越函数拖慢 SFU**：`tl.randn4x` 内部的 Box-Muller 调用了高精度软件 `log`/`sin`/`cos` 多项式，而不是 GPU 硬件 SFU 近似指令。
3. **持久循环带来的寄存器与调度负担**：当核内计算密度上升（DP RNG 开启）后，持久 `while` 循环反而拉高了活跃寄存器数，压低了 SM 占用率。

针对这三点，我们把 [`_randn4x_for_tile`](https://github.com/Stefansky07/-FPU/blob/main/fpu/triton_kernel.py#L161-L195) 和主核做了四项精确改造（全部在 256M 元素微基准上逐项消融验证过）：

- **改用 `tl.randint4x` + 硬件 SFU Box-Muller**（`libdevice.fast_logf`、`tl.sqrt`、`libdevice.fast_sinf`、`libdevice.fast_cosf`）+ `num_stages=1`，寄存器溢出归零（`spills=0`），14.8B 折算耗时从 **99.8 ms → 52.2 ms**；
- **IEEE 23-bit 尾数 bitcast 映射均匀分布**：用 `((r >> 9) | 0x3F800000).bitcast(fp32)` 替代 `uint32 -> float32` 类型转换和乘法，寄存器进一步降到 `regs=56, spills=0`，耗时从 **52.2 ms → 48.9 ms**；
- **融合主核切回非持久 1-CTA-per-4096-tile + `num_warps=4, num_stages=1`**：去掉循环状态，交给硬件 GigaThread 调度器打满 108 个 SM，标准 **Philox-4x32-10** 耗时压到 **41.59 ms**（单趟 14.77B BF16→INT8 含加噪+分组量化，比 `torch.normal_` 单独生成随机数的 63 ms 还快 **1.5x**）；
- **开放 `rng_rounds` 参数**：默认保持密码学标准的 `rng_rounds=10`（Philox-4x32-10），同时支持通过 BigCrush 统计测试的 `rng_rounds=7`（Philox-4x32-7），满足极致吞吐实验需求。

### 最终实测数据（真实 Qwen3-14B BF16 权重 · 单卡 A800-80GB）

- **测试平台**：`NVIDIA A800-SXM4-80GB`（SM 8.0 / 108 SMs / HBM2e 1593 MHz ≈ **2,039 GB/s** 理论峰值，单卡算力与 HBM 带宽同 A100-SXM4-80GB 一致）
- **软件环境**：PyTorch `2.7.0+cu126` / Triton `3.3.0` / Driver `580.126.09`
- **输入数据**：真实 Qwen3-14B BF16 权重（`14,768,307,200` 参数，输入 `29.54 GB`，`slot_capacity=4096`，`3,605,544` bundles；8 次 warmup + 30 次 CUDA Event 计时）

| 场景 | 第一轮（`tl.randn4x`） | **最终版（硬件 SFU + 零溢出）** | 相对首轮提速 | CV | 输出大小 | HBM 总流量 | 有效 HBM 带宽 | Roofline | 吞吐（B params/s） | 峰值显存 |
|------|----------------------|-------------------------------|-------------|-----|---------|-----------|--------------|----------|-------------------|---------|
| **S3 无噪声折叠 INT8**（动态 L2 + Graph） | 43.72 ms | **43.30 ms** | — | 0.04% | 14.77 GB | 73.84 GB | **1,705.4 GB/s** | **83.6%** | **341.09** | 44.30 GB |
| **S1 DP+INT8（Philox-r10 + Group4096 + 动态 L2）** | 104.01 ms | **57.52 ms** | **1.81x** | 0.21% | 14.77 GB | 73.86 GB | **1,284.0 GB/s** | **63.0%** | **256.74** | 44.32 GB |
| **S2 DP+INT4 打包（Philox-r10 + Group4096 + 动态 L2）** | 103.10 ms | **56.87 ms** | **1.81x** | 0.13% | **7.38 GB** | 66.47 GB | **1,168.9 GB/s** | **57.3%** | **259.70** | **36.94 GB** |
| **S7 DP+INT8（Philox-r7 + Group4096 + 动态 L2）** | — | **51.37 ms** | **2.02x** | 0.19% | 14.77 GB | 73.86 GB | **1,437.7 GB/s** | **70.5%** | **287.49** | 44.32 GB |
| **S4 DP+INT8 全局三趟基线**（动态 L2 + AbsMax） | 166.57 ms | **90.19 ms** | **1.85x** | 0.07% | 14.77 GB | 103.38 GB | 1,146.3 GB/s | 56.2% | 163.75 | 44.30 GB |
| **S5 Pack-Only DP+INT8**（Philox-r10 单趟上限） | 87.48 ms | **41.59 ms** | **2.10x** | 0.36% | 14.77 GB | 44.32 GB | 1,065.7 GB/s | 52.3% | **355.11** | 44.32 GB |
| **S6 Pack-Only DP+INT4**（Philox-r10 单趟上限） | 86.65 ms | **40.39 ms** | **2.15x** | 0.24% | **7.38 GB** | 36.94 GB | 914.4 GB/s | 44.8% | **365.62** | **36.94 GB** |
| **S8 Pack-Only DP+INT4**（Philox-r7 单趟上限） | — | **34.33 ms** | **2.52x** | 0.97% | **7.38 GB** | 36.94 GB | 1,075.8 GB/s | 52.8% | **430.16** | **36.94 GB** |

![Qwen3-14B A800-80GB 端到端耗时对比](./images/fig3_latency_comparison.png)

![Qwen3-14B 实测有效 HBM 带宽与硬件 Roofline 占比](./images/fig4_hbm_bandwidth.png)

另外有一个容易被忽略的细节：把 `S1`（57.52 ms = L2 16.54 ms + Pack 41.71 ms）拆开看，L2 归约已经跑在 **86.4% 硬件带宽峰值**，而 DP Pack 阶段的 41.7 ms 实际上已经从显存墙切换到了 **Philox-4x32-10 的 INT32 乘加 + SFU 算力墙**（微基准测得纯 Philox-r10 不做 Box-Muller 也要 ~38 ms）。在不更换标准 PRNG 算法的前提下，单算子本身已经非常接近 A100/A800 的物理天花板。

---

## 五、优化过程中踩到的坑与解决手段

实际把代码推上 A800 实机跑通的过程并不算一帆风顺，下面把踩到的几个代表性问题和对应的处理方式记下来，方便后续维护和复盘：

### 1. `NOISE_SEED: tl.constexpr` 引发的隐性重编译
原版 `_abs_max_transform_partial_kernel` 和 `_stateless_noise_kernel` 把随机种子声明成了 `tl.constexpr`。在跑固定 seed 的单次 benchmark 时完全看不出来，但在真实联邦学习里每轮训练都会换一个新的 `noise_seed`，结果每轮都会触发完整的 Triton JIT 重新编译并持续撑大编译缓存。
- **解决**：统一把 `noise_seed` 改为运行期标量参数，只编译一次即可服务任意轮次的随机种子。

### 2. 超大模型（14.8B > $2^{32}$）下的 Philox 32-bit 偏移回绕
Triton 的 Philox 计数器内部按 32-bit 整数接收 `offset`。Qwen3-14B 有 147.7 亿参数，远超 `int32` 上限（21.47 亿）和 `uint32` 上限（42.95 亿），直接把全局 `int64` 偏移传给 `tl.randn` 会发生高位截断，导致不同参数区段生成完全相同的 DP 噪声，破坏差分隐私假设。
- **解决**：按 4096 元素的 super-tile 编号 `tile_id` 在 bit 21 处切分（每 $2^{21} \times 4096 = 85.9$ 亿元素为一段）：高位 `hi = tile_id >> 21` 通过质数乘法异或混入 64-bit `eff_seed`，低位 `lo_base = ((tile_id & 0x1FFFFF) << 10)` 严格落在正 `int32` 区间 `[0, 2^31 - 1]` 内，并在 [validate.py](https://github.com/Stefansky07/-FPU/blob/main/fpu/validate.py) 里专门加了跨 $2^{33}$ 边界的偏移去重校验。

### 3. 热路径 64-bit 除模指令与多余 `safe_offsets`
原版融合核在写回时为未来的非线性布局预留了 `offsets // slot_capacity` 与 `offsets % slot_capacity`。当 `offsets` 是 `int64` 时，GPU 上没有原生 64-bit 整数除法指令，编译器会展开成几十条软件模拟指令，显著推高寄存器压力；而 `safe_offsets = tl.minimum(offsets, num_params - 1)` 又会干扰编译器对连续访存的向量化分析。
- **解决**：在线性布局下直接用偏移寻址，并将满块路径与边界尾部路径拆开——99.999% 的内部块走无 mask 128-bit 向量加载与写回，只有末尾 1–2 个块走带 mask 的边界分支。

### 4. `tl.randn4x` 暗藏 8 寄存器溢出 + 内联 PTX 触发 LLVM 断言崩溃
第一轮写完 `tl.randn4x` 后，从代码层面看已经减少了 4 倍 Philox 调用，但实测耗时仍有 87 ms。直到在 A800 上打印编译产物元数据，才看到 `spills=8`；随后尝试用 `tl.inline_asm_elementwise` 手写 `lg2.approx.f32` 时，在 Triton 3.3 的 LLVM 后端上还直接触发了 `SelectionDAGBuilder` 的类型断言崩溃。
- **解决**：放弃手写内联 PTX，改用 Triton 原生支持的 `tl.extra.cuda.libdevice.fast_logf` / `fast_sinf` / `fast_cosf` + `tl.sqrt`，配合 23-bit 尾数 bitcast、非持久网格和 `num_warps=4, num_stages=1`，顺利实现 **0 寄存器溢出（`regs=56, spills=0`）**，同时在 [validate.py](https://github.com/Stefansky07/-FPU/blob/main/fpu/validate.py) 里对 100 万样本做了均值、方差与有限性统计检验（确认无 `NaN`/`inf`，严格服从 $\mathcal{N}(0, 1)$）。

### 5. Python 浮点字面量在 Triton 里的 `fp64` 隐式提升
写 `tl.maximum(u1, 1e-37)` 时，Python 浮点常量默认按 `fp64` 参与类型推导，结果把 `u1` 整条向量提升成了 `fp64`，紧接着传给只接受 `fp32` 的 `libdevice.fast_logf` 直接编译失败。
- **解决**：在核内对常量显式使用 `tl.full((), ..., dtype=tl.float32)`，并确保 bitcast 后的 `u0, u2` 严格落在 `[2^-24, 1 - 2^-24]` 的正区间内，既不需要额外 `maximum` 保护，也全程停留在 `fp32`。

### 6. `libdevice.round` 与 PyTorch `torch.round` 的舍入规则不一致
原版核内用的是 `libdevice.round`（半数远离零舍入，且需要多条指令），而 PyTorch 的 `torch.round` 是 IEEE 银行家舍入（round-half-to-even），导致量化边界上偶尔出现 1-LSB 差异。
- **解决**：换用 `libdevice.rint`（直接对应单条 PTX 硬件指令 `cvt.rni`），既减少了指令数，又让所有量化测试相对 PyTorch 参考实现达到 `0.00e+00` 逐比特对齐。

### 7. 几个隐蔽的工程边界坑
- **`torch.device("cuda")` vs `cuda:0`**：外部传入 `FPUWorkspace(torch.device("cuda"))` 时，`device.index` 为 `None`，和张量实际的 `cuda:0` 比较会报错；改为用已分配张量的 `self.stats_buf.device` 做归一化。
- **分块模式下 `group_scales` 跨块覆写**：当 `chunk_size` 小于 4096（例如 `chunk_size = quant_group_size = 1024`）时，边界 super-tile 会覆盖到不属于当前 chunk 的兄弟子块，如果不加范围保护就会把相邻 chunk 已经写好的 `group_scales` 覆写回 `1.0`；在边界分支对每个子组加上 `(grp_start >= chunk_start) & (grp_start < chunk_end)` 保护后，分块与不分块输出完全一致。
- **无噪声模式 `noise_bytes` 误报**：原版在 `noise_multiplier == 0` 时借用 `flat` 作为占位指针，统计 `noise_bytes` 时只判断了 `use_stateless_noise`，导致无噪声场景被误报占用了整张 `flat` 的显存；已补上 `not use_noise` 判断归零。

---

## 六、小结

回顾整轮优化，核心收获其实很清晰：**面对 14B 级大模型的访存密集型算子，先算清楚显存账与 HBM 趟数，再上真实卡看编译后的寄存器溢出与算力/带宽归属，比盲目猜参数有效得多**。

目前单卡 A800/A100 上，Qwen3-14B 的无噪声路径已经做到 **43.30 ms（1,705 GB/s，83.6% 理论峰值）**，带完整动态 L2 裁剪、标准 Philox-4x32-10 差分隐私噪声与在线分组量化的生产路径做到 **57.52 ms（INT8）/ 56.87 ms（INT4，仅 36.9 GB 峰值显存）**，并且全部支持动态 CUDA Graph 与逐比特正确性校验。如果后续要在完整联邦训练系统里继续压低端到端开销，下一步最有价值的切入点已经不在单算子内部，而在**免 `torch.cat` 的多张量 `state_dict` 直读**，以及**与反向传播按层/按桶异步流水线重叠**。
