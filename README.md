<div align="center">

# FPU (Fused Private Update)

**基于 Triton 加速的大模型隐私保护联邦学习融合更新算子（DP-SGD + 在线量化 + CKKS 槽位打包）**

[![Version](https://img.shields.io/badge/version-0.2.0-brightgreen.svg)](./fpu/__init__.py)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/triton-2.0%2B-76B900.svg)](https://triton-lang.org/)
[![License: Research](https://img.shields.io/badge/license-research%20only-lightgrey.svg)](#许可证)

[架构与优化原理](#架构与处理流程) · [快速上手](#快速上手) · [Qwen3-14B 性能数据](#性能数据qwen3-14b-真实权重--单卡-a800-sxm4-80gb) · [API 文档](#api-文档) · [与 hefl-runtime 集成](#与-hefl-runtime-集成) · [深度优化笔记](./docs/neon_operator_optimization_notes/neon_operator_optimization_notes.md)

</div>

---

## 概述

在隐私保护联邦学习（DP-SGD + CKKS 同态加密）中，每个客户端的模型更新在进入加密与安全聚合之前，需要顺序完成一系列访存密集型预处理：

$$
\text{展平 } \Delta \;\rightarrow\; \text{L2 范数裁剪} \;\rightarrow\; w_i\!\cdot\!\Delta \;\rightarrow\; +\;\mathcal{N}(0,\,\sigma^2) \;\rightarrow\; \text{对称量化} \;\rightarrow\; \text{CKKS 槽位打包补零}
$$

朴素 PyTorch 实现中，每一步都是独立的 kernel 启动与 HBM 读写，对 14B 级大语言模型（单次更新 BF16 达 29.5 GB、FP32 近 60 GB）不仅反复搬运上百 GB 显存数据，还会因中间拷贝与噪声张量导致单卡 80 GB 显存直接 OOM。

**FPU v0.2.0** 将上述流水线深度融合为 **Persistent Grid-Stride 归约 + 4x Super-Tile（4096 元素）Triton 融合主核**，实现：

- **原生 BF16 / FP16 零拷贝直读**：消除 `float32` 拷贝，单卡 80 GB 显存处理 **Qwen3-14B（14.77B BF16 参数）** 峰值显存仅 **36.9 GB（INT4）– 44.3 GB（INT8）**；
- **零 CPU-GPU 同步 & 全动态 CUDA Graph**：通过设备侧工作区 `FPUWorkspace`（~12 KB）传递动态裁剪/量化尺度，无噪声路径端到端 **43.30 ms（1,705.4 GB/s，83.6% HBM 峰值）**；
- **硬件 SFU 无状态 DP 噪声 + 单趟在线分组量化**：核内 64-bit 无碰撞 Philox-4x32 + 硬件 SFU Box-Muller 零显存零溢出（`regs=56, spills=0`），动态 L2 + DP + INT8/INT4 端到端低至 **57.52 ms / 56.87 ms**（Philox-r7 达 **51.37 ms**）。

---

## 架构与处理流程

![朴素 PyTorch 分步实现与 FPU 融合算子架构对比](./docs/neon_operator_optimization_notes/images/fig1_pipeline_comparison.png)

v0.2.0 在 GPU 端完成全部动态统计与打包，彻底消除主机端 `.item()` 同步，支持将**动态 L2 裁剪 + 动态量化 + 无状态加噪 + 槽位打包**完整录制为单个 CUDA Graph：

![FPU 全动态 CUDA Graph 执行数据流图](./docs/neon_operator_optimization_notes/images/fig2_cuda_graph_architecture.png)

---

## 核心特性

| 特性 | 说明 |
|------|------|
| **原生 BF16 / FP16 零拷贝直读** | 归约与融合主核直接加载 `bf16`/`fp16` 并在寄存器内转 `fp32` 计算，输入带宽减半、免去 59 GB 中间拷贝 |
| **Persistent FP64 L2 归约** | 固定 grid-stride 持久归约 + `float64` 累加，避免 14B+ 规模精度漂移与千万级 CTA 调度开销，单趟达 **1,761 GB/s（86.4% 峰值）** |
| **Device-Side Scales + 动态 CUDA Graph** | `FPUWorkspace`（~12 KB）在设备端直传 `clip_scale` / `quant_scale`，全程 0 次 `.item()` 同步，动态路径可直接录制 CUDA Graph |
| **核内 64-bit 无状态 DP 噪声** | 无碰撞 Philox-4x32（支持 `rng_rounds ∈ [7, 10]`）+ IEEE 23-bit 尾数 bitcast + 硬件 SFU Box-Muller，零噪声显存、`regs=56, spills=0` |
| **在线单趟分组量化** | `quant_group_size ∈ {1024, 2048, 4096}` 对齐 CKKS `slot_capacity=4096`，寄存器内一次完成加噪与分组 `abs_max` 量化，消除第二趟全量扫描 |
| **物理 INT4 / INT8 / INT16 输出** | 支持反量化 `float32` 槽位及物理 `int4`（2 vals/byte `uint8`，8x 压缩 vs FP32）、`int8`、`int16` 输出，配套 `unpack_int4_slots` / `dequantize_group_slots` |
| **三级异步流式导出** | `fused_private_update_triton_v2_stream_to_cpu` 采用 `Compute Stream \|\| Pinned D2H Copy \|\| 后台落盘` 双缓冲重叠流水线 |
| **多后端与 `hefl-runtime` 集成** | 提供 PyTorch 参考实现（CPU 回退）、多 kernel 调试版、融合 v2 生产版，直接对接 [`hefl-runtime`](https://github.com/Stefansky07/hefl-runtime) 的 `FPURunner` 与 `SimHEBackend` |

---

## 安装

```bash
# 前置要求：CUDA GPU（推荐 Ampere 及以上）、Python >= 3.8、PyTorch >= 2.0
pip install torch

# Triton（Linux）
pip install triton
# Triton（Windows）
pip install triton-windows

# 克隆并以可编辑模式安装 FPU
git clone https://github.com/Stefansky07/FPU.git
cd FPU
pip install -e .
```

---

## 快速上手

### 1. 推荐生产路径（`v0.2.0`：BF16 + 在线分组量化 + 无状态 DP + `FPUWorkspace`）

```python
import torch
from fpu import (
    FPUWorkspace,
    FusedUpdateConfig,
    dequantize_group_slots,
    fused_private_update_triton_v2,
)

device = torch.device("cuda")
flat_bf16 = torch.randn(16_777_216, device=device, dtype=torch.bfloat16)

config = FusedUpdateConfig(
    clip_norm=1.0,
    noise_multiplier=0.1,
    quant_bits=8,                    # 可选 4（物理打包 uint8）/ 8（int8）/ 16（int16）/ 0（不量化）
    quant_group_size=4096,           # 在线单趟分组量化，对齐 CKKS slot_capacity
    physical_quantized_output=True,  # 输出物理整型槽位
    stateless_noise=True,            # 核内 Philox-4x32 + 硬件 SFU Box-Muller（零噪声显存）
    rng_rounds=10,                   # 10 = 标准密码学级；7 = BigCrush 验证高速路径
    client_weight=0.25,
    noise_seed=2026,
)

ws = FPUWorkspace(device)
slot_capacity = 4096
bundle_count = (flat_bf16.numel() + slot_capacity - 1) // slot_capacity

output = fused_private_update_triton_v2(
    flat_bf16,
    config,
    bundle_count=bundle_count,
    slot_capacity=slot_capacity,
    measure_time=True,
    workspace=ws,
)

# 按需在 GPU 上反量化回 float32 [bundles, slot_capacity]
dequant_slots = dequantize_group_slots(
    output.packed_slots,
    output.metadata["group_scales"],
    group_size=4096,
    quant_bits=8,
)

print(f"物理输出:   {tuple(output.packed_slots.shape)} ({output.packed_slots.dtype})")
print(f"槽位利用率: {output.utilization:.1%}")
print(f"总耗时:     {output.metadata['total_ms']:.3f} ms | 有效带宽: {output.metadata['effective_hbm_gbps']:.1f} GB/s")
```

### 2. `state_dict` 直接调用与 CPU 参考回退

```python
import torch
from fpu import FusedUpdateConfig, fused_private_update_ref, fused_private_update_triton, _HAS_TRITON

state_dict = {
    "layer1.weight": torch.randn(64, 32),
    "layer1.bias":   torch.randn(64),
    "layer2.weight": torch.randn(10, 64),
    "layer2.bias":   torch.randn(10),
}
config = FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.1, quant_bits=8, noise_seed=42)
num_params = sum(t.numel() for t in state_dict.values())
slot_capacity = 4096
bundle_count = (num_params + slot_capacity - 1) // slot_capacity

if torch.cuda.is_available() and _HAS_TRITON:
    state_dict = {k: v.cuda() for k, v in state_dict.items()}
    output = fused_private_update_triton(state_dict, config, bundle_count, slot_capacity, measure_time=True)
else:
    output = fused_private_update_ref(state_dict, config, bundle_count, slot_capacity, measure_time=True)

print(f"输出形状: {tuple(output.packed_slots.shape)} | L2 范数: {output.metadata['l2_norm']:.4f}")
```

---

## 性能数据（Qwen3-14B 真实权重 · 单卡 A800-SXM4-80GB）

- **测试平台**：`NVIDIA A800-SXM4-80GB`（SM 8.0 / 108 SMs / HBM2e 1593 MHz ≈ **2,039 GB/s** 理论峰值，单卡算力与显存带宽同 A100-SXM4-80GB 一致）
- **软件栈**：PyTorch `2.7.0+cu126` / Triton `3.3.0` / CUDA Driver `580.126.09`
- **模型数据**：真实 **Qwen3-14B** BF16 权重（`14,768,307,200` 参数，输入 `29.54 GB`，`slot_capacity=4096`，`3,605,544` bundles；8 次 warmup + 30 次 CUDA Event 计时）

| 场景 | 架构首轮（`tl.randn4x`） | **最终优化（硬件 SFU + 零溢出）** | 相对首轮提速 | CV | 输出体积 | 总 HBM 流量 | 有效 HBM 带宽 | Roofline 利用率 | 吞吐（B params/s） | 峰值显存 |
|------|------------------------|----------------------------------|-------------|-----|---------|------------|--------------|----------------|-------------------|---------|
| **S3 无噪声折叠 INT8**（动态 L2 + Graph） | 43.72 ms | **43.30 ms** | — | 0.04% | 14.77 GB | 73.84 GB | **1,705.4 GB/s** | **83.6%** | **341.09** | 44.30 GB |
| **S1 DP+INT8（Philox-r10 + Group4096 + 动态 L2 + Graph）** | 104.01 ms | **57.52 ms** | **1.81x** | 0.21% | 14.77 GB | 73.86 GB | **1,284.0 GB/s** | **63.0%** | **256.74** | 44.32 GB |
| **S2 DP+INT4 打包（Philox-r10 + Group4096 + 动态 L2 + Graph）** | 103.10 ms | **56.87 ms** | **1.81x** | 0.13% | **7.38 GB** | 66.47 GB | **1,168.9 GB/s** | **57.3%** | **259.70** | **36.94 GB** |
| **S7 DP+INT8（Philox-r7 + Group4096 + 动态 L2 + Graph）** | — | **51.37 ms** | **2.02x** | 0.19% | 14.77 GB | 73.86 GB | **1,437.7 GB/s** | **70.5%** | **287.49** | 44.32 GB |
| **S4 DP+INT8 全局三趟基线**（动态 L2 + AbsMax + Graph） | 166.57 ms | **90.19 ms** | **1.85x** | 0.07% | 14.77 GB | 103.38 GB | 1,146.3 GB/s | 56.2% | 163.75 | 44.30 GB |
| **S5 Pack-Only DP+INT8**（固定 Clip + Philox-r10 + Group4096） | 87.48 ms | **41.59 ms** | **2.10x** | 0.36% | 14.77 GB | 44.32 GB | 1,065.7 GB/s | 52.3% | **355.11** | 44.32 GB |
| **S6 Pack-Only DP+INT4**（固定 Clip + Philox-r10 + Group4096） | 86.65 ms | **40.39 ms** | **2.15x** | 0.24% | **7.38 GB** | 36.94 GB | 914.4 GB/s | 44.8% | **365.62** | **36.94 GB** |
| **S8 Pack-Only DP+INT4**（固定 Clip + Philox-r7 + Group4096） | — | **34.33 ms** | **2.52x** | 0.97% | **7.38 GB** | 36.94 GB | 1,075.8 GB/s | 52.8% | **430.16** | **36.94 GB** |

![Qwen3-14B A800-80GB 端到端耗时对比](./docs/neon_operator_optimization_notes/images/fig3_latency_comparison.png)

![Qwen3-14B 实测有效 HBM 带宽与硬件 Roofline 占比](./docs/neon_operator_optimization_notes/images/fig4_hbm_bandwidth.png)

> **关键结论**：
> - 相比 3 趟全局量化基线（首轮 `166.57 ms`），`S1`（Philox-r10 + 在线分组量化 + 全动态 CUDA Graph）降至 **57.52 ms（2.90x 提速）**，`S7`（Philox-r7）降至 **51.37 ms（3.24x 提速）**；
> - `S5` 单趟 14.77B BF16→INT8 含加噪与分组量化耗时 **41.59 ms**，比 PyTorch 原生 `torch.normal_` 单独生成随机数的 63 ms 还快 **1.5x**；
> - 全套正确性验证（`python -m fpu.validate`，含 BF16/FP16 原生输入、物理 INT4/INT16、在线分组量化、全动态 CUDA Graph、跨 $2^{33}$ 边界 64-bit RNG 及 1M 样本 $\mathcal{N}(0,1)$ 统计校验）**100% 通过**。
> - 完整两轮优化复盘、profiling 过程与工程踩坑记录详见：[**Neon 算子优化笔记**](./docs/neon_operator_optimization_notes/neon_operator_optimization_notes.md)。

---

## API 文档

### 公共导出接口（`fpu`）

```python
from fpu import (
    FusedUpdateConfig,                            # 算子配置
    FusedUpdateOutput,                            # 输出容器（packed_slots, utilization, metadata）
    FPUWorkspace,                                 # 可复用设备侧工作区（~12 KB，支持动态 CUDA Graph）
    fused_private_update_ref,                     # PyTorch 参考实现（CPU / GPU）
    fused_private_update_triton,                  # 多 kernel Triton（GPU，逐阶段分析）
    fused_private_update_triton_v2,               # 融合单核 Triton v2（GPU，推荐生产路径）
    fused_private_update_triton_v2_stream_to_cpu, # 双缓冲异步流式导出（超大模型分块落盘）
    unpack_int4_slots,                            # 物理 INT4（uint8）解包为 int8
    dequantize_group_slots,                       # 在线分组量化槽位（INT4/INT8/INT16）反量化为 float32
    _HAS_TRITON,                                  # Triton 可用性标志
)
```

### 后端对比

| 后端 | Kernel 启动次数 | 输入要求 | 适用场景 |
|------|----------------|----------|---------|
| `fused_private_update_ref` | 0（纯 PyTorch） | `state_dict` | 正确性基线、无 GPU/Triton 的 CPU 回退 |
| `fused_private_update_triton` | 5（norm + clip + noise + quant + pack） | `state_dict` | 逐阶段耗时拆解与调试 |
| `fused_private_update_triton_v2` | 1–3（持久 L2 归约 2 次 + 融合主核 1 次） | 预展平 CUDA 张量（`bf16`/`fp16`/`fp32`） | **大模型单卡极限吞吐、动态 CUDA Graph、论文评测推荐** |
| `fused_private_update_triton_v2_stream_to_cpu` | 分块异步流式调度 | 预展平 CUDA 张量 + `chunk_size` | 显存受限或需将量化槽位流式落盘的超大模型场景 |

### `FusedUpdateConfig` — 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `clip_norm` | `float` | `1.0` | L2 裁剪阈值 $C$ |
| `noise_multiplier` | `float` | `0.0` | DP 噪声缩放系数（$\sigma = \texttt{noise\_multiplier} \times C$，`0` 表示关闭） |
| `quant_bits` | `int` | `0` | 量化位宽（`0` 关闭；物理输出支持 `4`、`8`、`16`） |
| `physical_quantized_output` | `bool` | `False` | 输出物理整型槽位（`int4` packed `uint8` / `int8` / `int16`），否则输出反量化 `float32` 槽位 |
| `quant_group_size` | `int\|None` | `None` | 在线单趟分组量化粒度（`1024`/`2048`/`4096`），寄存器内直接求 `abs_max`，开启 DP 时免去第二趟全量统计与重复 RNG |
| `stateless_noise` | `bool` | `False` | 核内无状态 Philox-4x32 + 硬件 SFU Box-Muller 生成 DP 噪声（零噪声显存，64-bit 无碰撞） |
| `rng_rounds` | `int` | `10` | Philox-4x32 轮数（`[7, 10]`；`10` 为标准密码学级，`7` 为 BigCrush 验证高速路径） |
| `client_weight` | `float` | `1.0` | 客户端重要性权重 $w_i$ |
| `ckks_scale` | `float` | $2^{40}$ | CKKS 编码尺度（仅记录于元数据） |
| `noise_seed` | `int\|None` | `None` | 噪声随机种子（`stateless_noise=True` 且开启 DP 时必填） |
| `fixed_clip_scale` | `float\|None` | `None` | 跳过 L2 归约直接使用固定裁剪尺度（单趟 Pack-Only 场景） |
| `fixed_quant_scale` | `float\|None` | `None` | 跳过量化统计直接使用固定量化尺度 |
| `chunk_size` | `int\|None` | `None` | 分块调度 / 流式导出的单块槽位数（配合 `quant_group_size` 时需为其整数倍） |
| `chunk_quant_scale` | `bool` | `False` | 分块模式下按 chunk 独立计算量化尺度（需设置 `chunk_size`，与 `quant_group_size`/`fixed_quant_scale` 互斥） |
| `pack_block_size` | `int` | `1024` | 融合打包 kernel 的基础块大小（2 的幂，范围 `[1, 8192]`） |

### `FusedUpdateOutput` — 输出结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `packed_slots` | `Tensor` | `[bundles, slot_capacity]`（物理 INT4 时为 `[bundles, slot_capacity // 2]` `uint8`） |
| `bundle_count` | `int` | CKKS 密文束（bundle）数量 |
| `slot_capacity` | `int` | 单个密文束槽位容量（默认 `4096`） |
| `num_params` | `int` | 有效模型参数总数 |
| `utilization` | `float` | 有效参数占槽位总数的比例（`num_params / total_slots`） |
| `metadata` | `dict` | 包含 `l2_norm`、`clip_scale`、`noise_std`、`group_scales`、`output_format`、`hbm_bytes`、`effective_hbm_gbps` 及各阶段耗时 |

---

## 验证与基准测试

```bash
# 1. 离线语法检查（无需 GPU）
python test_syntax.py

# 2. 全套正确性验证（数值精度、BF16/FP16、INT4/INT16、在线分组量化、全动态 CUDA Graph、64-bit RNG）
python -m fpu.validate

# 3. 端到端集成示例（含独立 v0.2.0 与 hefl-runtime 联调）
python example_integration.py

# 4. Qwen3-14B 单卡 A100/A800 全 8 场景极限吞吐基准（合成 14.8B BF16 参数）
python benchmark_qwen3_14b_a100.py --validate-first --warmup 8 --iterations 30

# 5. 使用本地真实 Qwen3-14B safetensors 权重目录运行基准
python benchmark_qwen3_14b_a100.py --real-weights /path/to/Qwen3-14B --warmup 8 --iterations 30

# 6. 自定义单场景基准（示例：14.8B BF16 -> 物理 INT8 + DP + Group4096 + 动态 CUDA Graph）
python run_benchmark.py --mode benchmark --synthetic-params 14800000000 \
  --input-dtype bf16 --backend triton_v2 --clip-norm 1.0 --noise-multiplier 0.1 \
  --quant-bits 8 --physical-quant-output --quant-group-size 4096 \
  --stateless-noise --noise-seed 2026 --reuse-buffers --cuda-graph \
  --warmup 8 --iterations 30 --output results/

# 7. 参数网格扫描（输出 JSON + CSV）
python run_sweep.py --output results/
```

---

## 与 `hefl-runtime` 集成

FPU v0.2.0 通过 [`hefl-runtime`](https://github.com/Stefansky07/hefl-runtime) 中的 `hefl/fpu_adapter.py` 无缝接入联邦学习安全聚合框架，支持 5 种内置 FPU 基线策略（`fpu_fixed_template_runtime`、`fpu_int8_group4096`、`fpu_dp_int8_group4096`、`fpu_int4_group4096`、`fpu_dp_int4_group4096`），并在无 GPU 环境下自动回退至 PyTorch 实现。

```python
import torch
from hefl.fpu_adapter import FPURunner, FPURuntimeConfig
from hefl.layout import HeuristicLayoutPlanner
from hefl.sim_he import SimHEBackend
from hefl.types import CryptoParams

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
crypto = CryptoParams(
    scheme="CKKS",
    poly_modulus_degree=8192,
    slots=4096,
    coeff_mod_bit_sizes=(60, 40, 40, 60),
)
planner = HeuristicLayoutPlanner(crypto)
layout = planner.plan(
    state_dicts[0],
    strategy="fpu_dp_int8_group4096",
    template_policy="bucketed_fixed",
)

fpu_cfg = FPURuntimeConfig(
    enabled=True,
    backend="auto",
    input_dtype="bfloat16" if device.type == "cuda" else "float32",
    clip_norm=1.0,
    noise_multiplier=0.1,
    quant_bits=8,
    quant_group_size=4096,
    physical_quantized_output=True,
    stateless_noise=True,
    rng_rounds=10,
    use_cuda_graph=(device.type == "cuda"),
)
runner = FPURunner(fpu_cfg, device=device)
backend = SimHEBackend(crypto=crypto, quant_bits=8, clip_norm=1.0, add_noise=True, seed=2026)

result = backend.aggregate_updates_fpu(
    raw_updates=state_dicts,
    client_weights=weights,
    layout=layout,
    reference=state_dicts[0],
    fpu_runner=runner,
)
```

完整可运行示例参见 [`example_integration.py`](./example_integration.py)。

---

## 项目结构

```text
FPU/
├── fpu/
│   ├── __init__.py                             # 公共 API（含 FPUWorkspace, unpack_int4_slots, dequantize_group_slots 等）
│   ├── types.py                                # FusedUpdateConfig, FusedUpdateOutput, KernelMetrics
│   ├── torch_ref.py                            # PyTorch 参考实现（CPU/GPU 正确性基线）
│   ├── triton_kernel.py                        # Triton GPU kernel（持久归约 + 4x 融合主核 + 三级异步流式导出）
│   ├── validate.py                             # 全套正确性与统计验证套件
│   └── benchmark.py                            # 性能基准工具（含动态 CUDA Graph 与 HBM Roofline 统计）
├── docs/
│   └── neon_operator_optimization_notes/       # 两轮深度优化技术笔记与架构/性能图表
│       ├── neon_operator_optimization_notes.md
│       └── images/
├── configs/
│   └── benchmark.json                          # 基准测试预设配置
├── results/                                    # 基准测试输出目录
├── benchmark_qwen3_14b_a100.py                 # Qwen3-14B 单卡 A100/A800 8 场景极限吞吐基准
├── run_benchmark.py                            # 基准测试 CLI 入口
├── run_sweep.py                                # 参数扫描脚本
├── example_integration.py                      # 独立运行与 hefl-runtime 集成示例
├── test_syntax.py                              # 离线语法校验脚本
├── IMPLEMENTATION_SUMMARY.md                   # 初始架构实现摘要
├── setup.py
├── requirements.txt
└── README.md
```

---

## 参考文献

- Abadi et al., [*Deep Learning with Differential Privacy*](https://arxiv.org/abs/1607.00133)（DP-SGD）
- Cheon et al., [*Homomorphic Encryption for Approximate Arithmetic*](https://eprint.iacr.org/2016/421)（CKKS 方案）
- Tillet et al., [*Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*](https://triton-lang.org/)
- Salmon et al., [*Parallel Random Numbers: As Easy as 1, 2, 3*](https://doi.org/10.1145/2063384.2063405)（Philox-4x32）

## 许可证

仅限科研用途。
