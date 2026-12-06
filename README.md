<div align="center">

# FPU-Kernel

**融合隐私更新算子 — 基于 Triton 加速的 DP-SGD + CKKS 槽位打包融合核**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/triton-2.0%2B-76B900.svg)](https://triton-lang.org/)
[![License: Research](https://img.shields.io/badge/license-research%20only-lightgrey.svg)](#许可证)

</div>

---

## 概述

在隐私保护联邦学习中，每个客户端的模型更新在同态加密前需要经过一系列处理：

$$
\text{展平} \;\rightarrow\; \text{L2 裁剪} \;\rightarrow\; w_i\!\cdot\!\Delta \;\rightarrow\; +\;\mathcal{N}(0,\,\sigma^2) \;\rightarrow\; \text{量化} \;\rightarrow\; \text{CKKS 槽位打包}
$$

朴素实现中，每一步都是独立的 CUDA kernel 启动，导致全局内存被反复读写。
**FPU-Kernel** 将这些操作融合为**单次 Triton kernel 调度**（L2 范数归约除外），
将内存带宽开销降低约 2-3 倍，kernel 启动开销降低约 5 倍。

### 处理流程

```
                         ┌─── 主机端 ──┐
                         │ clip_scale  │
                         │ = min(1,    │
   state_dict ──展平────│  C/‖Δ‖₂)   │
         │               └─────┬──────┘
         ▼                     │
  ┌──────────────┐    ┌───────▼────────────────────────────────┐
  │  Triton      │    │     融合 Triton Kernel（单次启动）      │
  │  L2 范数     │    │                                        │
  │  （两趟      │───▶│  x = Δ × clip_scale × client_weight   │
  │   归约）     │    │  x = x + noise × σ        （若启用 DP）│
  └──────────────┘    │  x = deq(clamp(round(x/s))) （若量化） │
                      │  packed[bundle, slot] = x              │
                      └────────────────────────────────────────┘
                                       │
                                       ▼
                              packed_slots [B, N]
                              → CKKS 加密 → ...
```

## 特性

| 特性 | 说明 |
|------|------|
| **DP-SGD 裁剪** | 可配置阈值的 L2 范数裁剪 |
| **高斯噪声注入** | 校准噪声：$\sigma = \texttt{noise\_multiplier} \times C$ |
| **对称量化** | 可选 int8/int16 量化-反量化，适配 HE 槽位效率 |
| **CKKS 槽位打包** | 基于 LayoutPlan 的 `[bundles, slot_capacity]` 缓冲区填充 |
| **客户端加权** | 面向异构联邦学习的逐客户端重要性权重 |
| **两趟 L2 范数** | 数值稳定的 block 归约 → 树形归约（无 atomic_add） |
| **三种后端** | PyTorch 参考实现 / 多 kernel Triton / 融合单 kernel Triton |

## 安装

```bash
# 前置要求：CUDA GPU、PyTorch >= 2.0
pip install torch

# Triton（Linux）
pip install triton
# Triton（Windows）
pip install triton-windows

# 安装 FPU-Kernel（可编辑模式）
cd fused_private_update
pip install -e .
```

## 快速上手

```python
import torch
from fpu import FusedUpdateConfig, fused_private_update_triton

state_dict = {
    "layer1.weight": torch.randn(64, 32, device="cuda"),
    "layer1.bias":   torch.randn(64, device="cuda"),
    "layer2.weight": torch.randn(10, 64, device="cuda"),
    "layer2.bias":   torch.randn(10, device="cuda"),
}

config = FusedUpdateConfig(
    clip_norm=1.0,
    noise_multiplier=0.1,
    quant_bits=0,            # 0 = 不量化，8 = int8
    client_weight=1.0,
    noise_seed=42,           # 固定种子保证可复现
)

num_params = sum(t.numel() for t in state_dict.values())
slot_capacity = 4096         # CKKS poly_modulus_degree / 2
bundle_count = (num_params + slot_capacity - 1) // slot_capacity

output = fused_private_update_triton(
    state_dict, config, bundle_count, slot_capacity,
    device=torch.device("cuda"),
    measure_time=True,
)

print(f"输出形状:    {output.packed_slots.shape}")   # [bundles, 4096]
print(f"槽位利用率:  {output.utilization:.1%}")
print(f"L2 范数:     {output.metadata['l2_norm']:.4f}")
```

## API 文档

### `FusedUpdateConfig` — 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `clip_norm` | `float` | `1.0` | L2 裁剪阈值 $C$ |
| `noise_multiplier` | `float` | `0.0` | DP 噪声缩放系数（0 = 关闭） |
| `quant_bits` | `int` | `0` | 量化位宽（0 = 关闭，物理输出支持 `4`、`8`、`16`） |
| `physical_quantized_output` | `bool` | `False` | 输出物理整型槽位（`int4` packed `uint8` / `int8` / `int16`），否则输出反量化 `float32` CKKS 槽位 |
| `quant_group_size` | `int\|None` | `None` | 在线单趟分组量化粒度（`1024`/`2048`/`4096`），寄存器内直接求 `abs_max`，开启 DP 噪声时省掉第二趟全量统计与重复 RNG |
| `stateless_noise` | `bool` | `False` | 核内无状态 Philox-4x32 + 硬件 SFU Box-Muller 生成 DP 噪声（零噪声显存，支持 14B–100B+ 64-bit 无碰撞） |
| `rng_rounds` | `int` | `10` | 无状态 Philox-4x32 轮数（`10` 为标准密码学级，`7` 为通过 BigCrush 的高速路径） |
| `client_weight` | `float` | `1.0` | 客户端重要性权重 $w_i$ |
| `ckks_scale` | `float` | $2^{40}$ | CKKS 编码尺度（仅元数据） |
| `noise_seed` | `int\|None` | `None` | 噪声随机种子（`stateless_noise=True` 且开启 DP 时必填） |
| `fixed_clip_scale` | `float\|None` | `None` | 跳过 L2 归约直接使用固定裁剪尺度（单趟 Pack-Only 场景） |
| `fixed_quant_scale` | `float\|None` | `None` | 跳过量化统计直接使用固定量化尺度 |
| `chunk_size` | `int\|None` | `None` | 分块调度 / 流式导出的单块槽位数 |

### 三种后端

```python
from fpu import fused_private_update_ref              # PyTorch 参考实现（CPU/GPU）
from fpu import fused_private_update_triton           # 多 kernel Triton（GPU）
from fpu import fused_private_update_triton_v2        # 融合单 kernel Triton（GPU，支持 BF16/FP16 原生输入）
from fpu import FPUWorkspace, unpack_int4_slots       # 零分配工作区 & 物理 INT4 解包
```

| 后端 | kernel 启动次数 | 适用场景 |
|------|----------------|---------|
| `_ref` | 0（纯 PyTorch 算子） | 正确性基线、CPU 回退 |
| `_triton` | 5（norm + clip + noise + quant + pack） | 逐阶段性能分析与调试 |
| `_triton_v2` | 1–3（持久 L2 归约 2 次 + 融合主核 1 次；支持全动态 CUDA Graph） | **大模型单卡极限吞吐，论文报告推荐** |

`_triton_v2` 支持原生 `bfloat16` / `float16` / `float32` 展平张量输入，免去额外 FP32 拷贝：

```python
import torch
from fpu import FusedUpdateConfig, FPUWorkspace, fused_private_update_triton_v2

flat_bf16 = torch.randn(14_800_000_000, device="cuda", dtype=torch.bfloat16)
config = FusedUpdateConfig(
    clip_norm=1.0,
    noise_multiplier=0.1,
    quant_bits=8,
    physical_quantized_output=True,
    stateless_noise=True,
    noise_seed=2026,
    quant_group_size=4096,
)
ws = FPUWorkspace(flat_bf16.device)
bundle_count = (flat_bf16.numel() + 4095) // 4096
output = fused_private_update_triton_v2(flat_bf16, config, bundle_count, 4096, workspace=ws)
```

### `FusedUpdateOutput` — 输出结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `packed_slots` | `Tensor` | `[bundles, slot_capacity]`（或物理 INT4 时为 `[bundles, slot_capacity // 2]` `uint8`） |
| `utilization` | `float` | 有效参数占槽位总数的比例 |
| `metadata` | `dict` | 包含 `l2_norm`、`clip_scale`、`noise_std`、`group_scales`、`hbm_bytes`、`effective_hbm_gbps` 及各阶段耗时 |

---

## 更新说明（v0.2.0 — A100/A800 大模型极限单卡吞吐优化）

针对 **Qwen3-14B（~14.77B BF16 参数）单卡 A100/A800-80GB** 极限吞吐完成两轮深度优化：

1. **原生 BF16 / FP16 输入零拷贝直读**：归约与融合主核直接加载 `bf16`/`fp16` 并在寄存器内转 `fp32`，消除原 `flat.float()` 的 59.2 GB 拷贝与额外整趟读写，单卡 80 GB 显存下 14.8B 模型仅占 **36.9–44.3 GB** 峰值显存。
2. **持久 Grid-Stride 归约 + FP64 累加 + Device-Side Scales（零 CPU-GPU 同步）**：新增可复用工作区 `FPUWorkspace`（~12 KB），L2 与 `abs_max` 统计在 GPU 端直接写入设备侧 scale 缓冲区，消除所有中途 `.item()` 同步，**动态 L2 裁剪 + 动态量化全流程支持直接录制为单个 CUDA Graph**；14.8B L2 归约实测达 **1,761 GB/s（86.4% 硬件峰值）**。
3. **4x Super-Tile（4096 元素）融合主核与指令级压榨**：
   - 核内无状态 DP 噪声升级为 **64-bit 无碰撞 Philox-4x32 + IEEE 23-bit 尾数 bitcast + 硬件 SFU Box-Muller**（`fast_logf` / `sqrt` / `fast_sinf` / `fast_cosf`），配合非持久 1-CTA-per-4096-tile 与 `num_warps=4, num_stages=1` 实现 **0 寄存器溢出（`regs=56, spills=0`）**，相对 Triton 默认 `tl.randn4x` 提速 **2.1x**，比 PyTorch 原生 `torch.normal_`（63 ms）还快 **1.5x**；
   - 移除热路径 64-bit 除模指令与多余 `safe_offsets`，满块走无 mask 128-bit 向量读写，改用硬件单指令 `libdevice.rint`（与 `torch.round` 逐比特对齐，误差 `0.00e+00`），并加入 `USE_NOISE: tl.constexpr` 编译期裁剪与 `@triton.autotune`。
4. **单趟在线分组量化（`quant_group_size ∈ {1024, 2048, 4096}`）**：开启 DP 噪声时直接在寄存器内完成每 4096 槽位（对齐 CKKS bundle）的动态量化与 scale 写出，彻底消除全局 `transformed_abs_max` 第二趟全量读入和重复 RNG。
5. **物理 INT4 位打包（8x 压缩 vs FP32）与物理 INT16**：单核内直接将两个 signed int4 打包入 1 字节 `uint8`，配套提供 `unpack_int4_slots` / `dequantize_group_slots`。
6. **双缓冲异步流式导出与 Bug 修复**：`fused_private_update_triton_v2_stream_to_cpu` 重构为 `Compute Stream || Pinned D2H Copy Stream || 后台线程池落盘` 三级重叠；修复了 `NOISE_SEED: tl.constexpr` 导致每次换 seed 重编译、无噪声时 `noise_bytes` 误报、以及超大模型（> $2^{32}$）Philox offset 潜在回绕问题。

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

> 关键结论：
> - 全套正确性验证（`python -m fpu.validate`，含 BF16/FP16 原生输入、物理 INT4/INT16、在线分组量化、全动态 CUDA Graph、64-bit 跨 $2^{33}$ 边界 RNG 及 1M 样本 $\mathcal{N}(0,1)$ 统计校验）**100% 通过**。
> - 相比 3 趟全局量化基线（首轮 166.57 ms），最终 `S1`（Philox-r10 + 在线分组量化 + 全动态 CUDA Graph）降至 **57.52 ms（2.90x 提速）**，`S7`（Philox-r7）降至 **51.37 ms（3.24x 提速）**。

---

## 验证与基准测试

```bash
# 正确性验证：全套数值、BF16/FP16、INT4/INT16、在线分组量化与全动态 CUDA Graph 校验
python -m fpu.validate

# Qwen3-14B 单卡 A100/A800 全 8 场景极限吞吐基准（合成 14.8B BF16 参数）
python benchmark_qwen3_14b_a100.py --validate-first --warmup 8 --iterations 30

# 使用本地真实 Qwen3-14B safetensors 权重目录运行基准
python benchmark_qwen3_14b_a100.py --real-weights /path/to/Qwen3-14B --warmup 8 --iterations 30

# 自定义单场景运行（示例：14.8B BF16 -> 物理 INT8 + DP + Group4096 + 动态 CUDA Graph）
python run_benchmark.py --mode benchmark --synthetic-params 14800000000 \
  --input-dtype bf16 --backend triton_v2 --clip-norm 1.0 --noise-multiplier 0.1 \
  --quant-bits 8 --physical-quant-output --quant-group-size 4096 \
  --stateless-noise --noise-seed 2026 --reuse-buffers --cuda-graph \
  --warmup 8 --iterations 30 --output results/
```

## 与 hefl_runtime 集成

```python
from hefl.types import CryptoParams
from hefl.layout import HeuristicLayoutPlanner
from fpu import FusedUpdateConfig, fused_private_update_triton

crypto = CryptoParams(slots=4096)
planner = HeuristicLayoutPlanner(crypto)
layout = planner.plan(state_dict, strategy="layer_order")

config = FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.1)
output = fused_private_update_triton(
    state_dict, config, layout.bundle_count, layout.slot_capacity
)
# output.packed_slots → 送入 CKKS 加密流程
```

## 项目结构

```
fused_private_update/
├── fpu/
│   ├── __init__.py               # 公共 API（含 FPUWorkspace, unpack_int4_slots 等）
│   ├── types.py                  # FusedUpdateConfig, FusedUpdateOutput, KernelMetrics
│   ├── torch_ref.py              # PyTorch 参考实现
│   ├── triton_kernel.py          # Triton GPU kernel（持久归约 + 4x 融合主核 + 异步流式）
│   ├── validate.py               # 正确性验证套件
│   └── benchmark.py              # 性能基准工具（含动态 CUDA Graph 与 HBM Roofline 统计）
├── configs/
│   └── benchmark.json            # 基准测试预设配置
├── results/                      # 基准测试输出目录
├── benchmark_qwen3_14b_a100.py   # Qwen3-14B 单卡 A100/A800 8 场景极限吞吐基准
├── run_benchmark.py              # 基准测试 CLI 入口
├── run_sweep.py                  # 参数扫描脚本
├── example_integration.py        # 使用示例
├── test_syntax.py                # 离线语法校验脚本
├── setup.py
├── requirements.txt
└── README.md
```

## 参考文献

- Abadi et al., [*Deep Learning with Differential Privacy*](https://arxiv.org/abs/1607.00133)（DP-SGD）
- Cheon et al., [*Homomorphic Encryption for Approximate Arithmetic*](https://eprint.iacr.org/2016/421)（CKKS 方案）
- Tillet et al., [*Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*](https://triton-lang.org/)
- Salmon et al., [*Parallel Random Numbers: As Easy as 1, 2, 3*](https://doi.org/10.1145/2063384.2063405)（Philox-4x32）

## 许可证

仅限科研用途。
