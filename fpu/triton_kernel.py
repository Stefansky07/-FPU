"""
Triton implementation of the fused private update operator.

High-throughput GPU architecture targeting A100/H100 LLM-scale updates (e.g. Qwen3-14B):
1. Native FP16/BF16/FP32 input loads (zero FP32 upcast copy, 2x lower input bandwidth)
2. Persistent grid-stride L2 norm & abs-max reductions with FP64 final accumulation
3. Device-side scale buffer (zero CPU-GPU syncs -> full dynamic-scale CUDA Graph capture)
4. 4x super-tile fused kernel (4096 elems/tile) with:
   - tl.randn4x stateless Philox RNG (4x fewer Philox rounds, 64-bit collision-free >100B params)
   - Zero 64-bit div/mod on linear layouts, unmasked interior fast path, hardware rint rounding
   - Online single-pass per-group dynamic quantization (1024/2048/4096) eliminating Pass 2
   - Physical INT4 (bit-packed uint8), INT8, INT16, and float32 CKKS slot outputs
   - @triton.autotune over warp/block configs for peak HBM bandwidth
5. Async double-buffered Compute / D2H / DiskWrite streaming pipeline
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from .types import (
    FusedUpdateConfig,
    FusedUpdateOutput,
    KernelMetrics,
    validate_fused_update_args,
)


L2_BLOCK_SIZE = 1024
MAX_REDUCE_BLOCK_SIZE = 65536
STAT_BLOCK_SIZE = 1024

# Persistent reduction & 4x super-tile geometry tuned for A100/H100 HBM saturation
REDUCE_NUM_CTAS = 1024
RANDN4X_SUB_BLOCK = 1024
RANDN4X_SUPER_TILE = 4 * RANDN4X_SUB_BLOCK  # 4096 elements (exact match to CKKS slot_capacity=4096)
_SEED_HI_MULT = 2654435761  # 0x9E3779B1 (Knuth golden ratio prime, safe positive int64)

_DEVICE_SM_CACHE: Dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _DEVICE_SM_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _DEVICE_SM_CACHE[idx] = sm
    return sm


def _is_stream_capturing() -> bool:
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _size_bucket(n_elements: int) -> int:
    if n_elements < 1_000_000:
        return 0
    if n_elements < 100_000_000:
        return 1
    return 2


def _dtype_id(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    return 0


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class FPUWorkspace:
    """Reusable tiny GPU workspace (~12 KB) for zero-allocation, CUDA-Graph-safe v2 runs.

    Holds persistent reduction partial buffers and the 6-float device-side stats vector:
        stats_buf[0] = l2_norm
        stats_buf[1] = clip_scale
        stats_buf[2] = quant_abs_max
        stats_buf[3] = quant_scale
        stats_buf[4] = quant_inv_scale
        stats_buf[5] = quant_active (1.0 when abs_max > 1e-8 or fixed scale, else 0.0)
    """

    def __init__(self, device: torch.device, max_ctas: int = REDUCE_NUM_CTAS) -> None:
        if max_ctas <= 0 or (max_ctas & (max_ctas - 1)):
            raise ValueError(f"max_ctas must be a positive power of two, got {max_ctas}")
        dev = torch.device(device)
        self.max_ctas = max_ctas
        self.partial_sums = torch.empty(max_ctas, dtype=torch.float64, device=dev)
        self.partial_max = torch.empty(max_ctas, dtype=torch.float32, device=dev)
        self.stats_buf = torch.empty(6, dtype=torch.float32, device=dev)
        self.device = self.stats_buf.device


def unpack_int4_slots(packed: torch.Tensor) -> torch.Tensor:
    """Unpack bit-packed physical INT4 slots ([..., N//2] uint8) -> signed int8 [..., N].

    Each byte stores two signed 4-bit two's-complement integers in [-8, 7]:
        low nibble  (bits 0..3): element 2*k
        high nibble (bits 4..7): element 2*k + 1
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"unpack_int4_slots expects uint8 tensor, got {packed.dtype}")
    lo = (packed & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = ((packed >> 4) & 0x0F).to(torch.int8)
    hi = torch.where(hi >= 8, hi - 16, hi)
    out_shape = list(packed.shape[:-1]) + [packed.shape[-1] * 2]
    return torch.stack((lo, hi), dim=-1).reshape(*out_shape)


def dequantize_group_slots(
    packed: torch.Tensor,
    group_scales: torch.Tensor,
    group_size: int,
    quant_bits: int = 8,
) -> torch.Tensor:
    """Dequantize physical INT4/INT8/INT16 per-group quantized slots back to float32."""
    if quant_bits == 4 and packed.dtype == torch.uint8:
        q = unpack_int4_slots(packed).float()
    else:
        q = packed.float()
    flat = q.reshape(-1)
    n = flat.numel()
    scales_flat = group_scales.reshape(-1).to(device=flat.device, dtype=torch.float32)
    num_groups = (n + group_size - 1) // group_size
    if scales_flat.numel() < num_groups:
        raise ValueError(
            f"group_scales has {scales_flat.numel()} entries but {num_groups} are required"
        )
    expanded = scales_flat[:num_groups].repeat_interleave(group_size)[:n]
    return (flat * expanded).reshape(q.shape)


# ============================================================================
# Triton Device Helpers
# ============================================================================

@triton.jit
def _randn4x_for_tile(tile_id, noise_seed, sub_offs, N_ROUNDS: tl.constexpr = 10):
    """64-bit collision-free Philox-4x32 normal generator for a 4096-element super-tile.

    Splits tile_id at bit 21 (2^21 * 4096 = 8.59B elements per seed slice) so the
    Philox counter offset stays strictly in positive int32 [0, 2^31 - 1] even for
    14.8B-100B+ parameter models. Uses IEEE mantissa bitcast + hardware SFU Box-Muller
    (fast_logf / sqrt / fast_sinf / fast_cosf) to achieve zero register spills and
    >2x higher throughput than Triton's default tl.randn4x on A100/A800.
    """
    hi = tile_id >> 21
    lo_base = ((tile_id & 0x1FFFFF) << 10).to(tl.int32)
    seed_i64 = noise_seed + tl.zeros((), dtype=tl.int64)
    eff_seed = seed_i64 ^ (hi * 2654435761)
    r0, r1, r2, r3 = tl.randint4x(eff_seed, lo_base + sub_offs, n_rounds=N_ROUNDS)

    # Map uint32 -> uniform in [2^-24, 1 - 2^-24] for log inputs (strictly > 0, never inf/NaN)
    # and [0, 1) for angle inputs via zero-conversion 23-bit IEEE mantissa bitcast.
    u0 = ((r0.to(tl.uint32) >> 9) | 0x3F800000).to(tl.float32, bitcast=True) - 0.99999994
    u1 = ((r1.to(tl.uint32) >> 9) | 0x3F800000).to(tl.float32, bitcast=True) - 1.0
    u2 = ((r2.to(tl.uint32) >> 9) | 0x3F800000).to(tl.float32, bitcast=True) - 0.99999994
    u3 = ((r3.to(tl.uint32) >> 9) | 0x3F800000).to(tl.float32, bitcast=True) - 1.0

    neg_two = tl.full((), -2.0, dtype=tl.float32)
    two_pi = tl.full((), 6.2831853, dtype=tl.float32)

    ra = tl.sqrt(neg_two * tl.extra.cuda.libdevice.fast_logf(u0))
    ta = u1 * two_pi
    n0 = ra * tl.extra.cuda.libdevice.fast_cosf(ta)
    n1 = ra * tl.extra.cuda.libdevice.fast_sinf(ta)

    rb = tl.sqrt(neg_two * tl.extra.cuda.libdevice.fast_logf(u2))
    tb = u3 * two_pi
    n2 = rb * tl.extra.cuda.libdevice.fast_cosf(tb)
    n3 = rb * tl.extra.cuda.libdevice.fast_sinf(tb)
    return n0, n1, n2, n3


@triton.jit
def _quant_apply_f32(x, inv_scale, scale, active, qmin, qmax):
    scaled = x * inv_scale
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(scaled), qmin), qmax)
    deq = q * scale
    return tl.where(active > 0.0, deq, x)


@triton.jit
def _quant_apply_int(x, inv_scale, active, qmin, qmax):
    scaled = x * inv_scale
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(scaled), qmin), qmax)
    return tl.where(active > 0.0, q, 0.0)


@triton.jit
def _pack_int4_sub(q_i32, SUB_BLOCK: tl.constexpr):
    nib = q_i32 & 0x0F
    q2d = tl.reshape(nib, (SUB_BLOCK // 2, 2))
    col = tl.arange(0, 2)[None, :]
    packed = tl.sum(tl.where(col == 0, q2d, q2d << 4), axis=1)
    return packed.to(tl.uint8)


@triton.jit
def _store_sub_full(
    packed_ptr,
    dst_base,
    sub_idx: tl.constexpr,
    sub_offs,
    half_offs,
    x,
    inv_scale,
    scale,
    active,
    qmin,
    qmax,
    USE_QUANT: tl.constexpr,
    OUT_MODE: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
):
    if OUT_MODE == 0:
        out_val = _quant_apply_f32(x, inv_scale, scale, active, qmin, qmax) if USE_QUANT else x
        tl.store(packed_ptr + dst_base + sub_idx * SUB_BLOCK + sub_offs, out_val)
    elif OUT_MODE == 1:
        q = _quant_apply_int(x, inv_scale, active, qmin, qmax).to(tl.int8)
        tl.store(packed_ptr + dst_base + sub_idx * SUB_BLOCK + sub_offs, q)
    elif OUT_MODE == 2:
        q = _quant_apply_int(x, inv_scale, active, qmin, qmax).to(tl.int16)
        tl.store(packed_ptr + dst_base + sub_idx * SUB_BLOCK + sub_offs, q)
    else:
        q_i32 = _quant_apply_int(x, inv_scale, active, qmin, qmax).to(tl.int32)
        p_u8 = _pack_int4_sub(q_i32, SUB_BLOCK=SUB_BLOCK)
        tl.store(packed_ptr + (dst_base >> 1) + sub_idx * (SUB_BLOCK // 2) + half_offs, p_u8)


@triton.jit
def _store_sub_masked(
    packed_ptr,
    dst_base,
    tile_start,
    chunk_start_64,
    chunk_end_64,
    sub_idx: tl.constexpr,
    sub_offs,
    half_offs,
    x,
    param_mask,
    in_chunk,
    inv_scale,
    scale,
    active,
    qmin,
    qmax,
    USE_QUANT: tl.constexpr,
    OUT_MODE: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
):
    if OUT_MODE == 0:
        out_val = _quant_apply_f32(x, inv_scale, scale, active, qmin, qmax) if USE_QUANT else x
        out_val = tl.where(param_mask, out_val, 0.0)
        tl.store(packed_ptr + dst_base + sub_idx * SUB_BLOCK + sub_offs, out_val, mask=in_chunk)
    elif OUT_MODE == 1:
        q = _quant_apply_int(x, inv_scale, active, qmin, qmax)
        q = tl.where(param_mask, q, 0.0).to(tl.int8)
        tl.store(packed_ptr + dst_base + sub_idx * SUB_BLOCK + sub_offs, q, mask=in_chunk)
    elif OUT_MODE == 2:
        q = _quant_apply_int(x, inv_scale, active, qmin, qmax)
        q = tl.where(param_mask, q, 0.0).to(tl.int16)
        tl.store(packed_ptr + dst_base + sub_idx * SUB_BLOCK + sub_offs, q, mask=in_chunk)
    else:
        q = _quant_apply_int(x, inv_scale, active, qmin, qmax)
        q_i32 = tl.where(param_mask, q, 0.0).to(tl.int32)
        p_u8 = _pack_int4_sub(q_i32, SUB_BLOCK=SUB_BLOCK)
        half_sub_start = (tile_start + sub_idx * SUB_BLOCK) >> 1
        half_g = half_sub_start + half_offs.to(tl.int64)
        half_in_chunk = (half_g >= (chunk_start_64 >> 1)) & (half_g < (chunk_end_64 >> 1))
        tl.store(
            packed_ptr + (dst_base >> 1) + sub_idx * (SUB_BLOCK // 2) + half_offs,
            p_u8,
            mask=half_in_chunk,
        )


# ============================================================================
# Persistent Grid-Stride Reduction Kernels (FP16/BF16/FP32 -> FP64 accumulate)
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8),
    ],
    key=["n_bucket", "dtype_id"],
)
@triton.jit
def _l2_norm_persistent_partial_kernel(
    x_ptr,
    partial_sums_ptr,
    n_elements,
    n_bucket,
    dtype_id,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent grid-stride L2 partial sum kernel with unmasked interior fast path.

    Loads FP16/BF16/FP32 directly without intermediate copy, accumulates in FP32
    vector lanes (zero barriers inside loop), and reduces each CTA to FP64 once.
    """
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n64 = n_elements + tl.zeros((), dtype=tl.int64)
    local_offs = tl.arange(0, BLOCK_SIZE)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    full_tiles = n64 // BLOCK_SIZE
    tile_idx = pid

    while tile_idx < full_tiles:
        tile_start = tile_idx * BLOCK_SIZE
        x = tl.load(x_ptr + tile_start + local_offs, eviction_policy="evict_first").to(tl.float32)
        acc += x * x
        tile_idx += num_progs

    if tile_idx == full_tiles:
        tile_start = full_tiles * BLOCK_SIZE
        rem = (n64 - tile_start).to(tl.int32)
        if rem > 0:
            mask = local_offs < rem
            x = tl.load(
                x_ptr + tile_start + local_offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += x * x

    block_sum = tl.sum(acc.to(tl.float64), axis=0)
    tl.store(partial_sums_ptr + pid, block_sum)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8),
    ],
    key=["n_bucket", "dtype_id"],
)
@triton.jit
def _l2_norm_abs_max_persistent_partial_kernel(
    x_ptr,
    partial_sums_ptr,
    partial_max_ptr,
    n_elements,
    n_bucket,
    dtype_id,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent grid-stride L2 + raw abs-max kernel (folds no-noise quant stat)."""
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n64 = n_elements + tl.zeros((), dtype=tl.int64)
    local_offs = tl.arange(0, BLOCK_SIZE)

    acc_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_max = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    full_tiles = n64 // BLOCK_SIZE
    tile_idx = pid

    while tile_idx < full_tiles:
        tile_start = tile_idx * BLOCK_SIZE
        x = tl.load(x_ptr + tile_start + local_offs, eviction_policy="evict_first").to(tl.float32)
        acc_sum += x * x
        acc_max = tl.maximum(acc_max, tl.abs(x))
        tile_idx += num_progs

    if tile_idx == full_tiles:
        tile_start = full_tiles * BLOCK_SIZE
        rem = (n64 - tile_start).to(tl.int32)
        if rem > 0:
            mask = local_offs < rem
            x = tl.load(
                x_ptr + tile_start + local_offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc_sum += x * x
            acc_max = tl.maximum(acc_max, tl.abs(x))

    tl.store(partial_sums_ptr + pid, tl.sum(acc_sum.to(tl.float64), axis=0))
    tl.store(partial_max_ptr + pid, tl.max(acc_max, axis=0))


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8),
    ],
    key=["n_bucket", "dtype_id", "OUT_DTYPE_ID"],
)
@triton.jit
def _sub_cast_and_partial_l2_persistent_kernel(
    local_ptr,
    global_ptr,
    out_ptr,
    partial_sums_ptr,
    partial_max_ptr,
    n_elements,
    n_bucket,
    dtype_id,
    OUT_DTYPE_ID: tl.constexpr,  # 0=fp32, 1=bf16, 2=fp16 (matches _dtype_id)
    BLOCK_SIZE: tl.constexpr,
):
    """Upstream fused update generator: out = cast(local - global, out_dtype) + partial L2 / abs_max.

    Accumulates squares using the exact post-cast value written to `out_ptr`, guaranteeing
    bit-exact L2 norm agreement with scanning `out_ptr` while eliminating Pass-1 input read
    (saves 29.54 GB HBM read on Qwen3-14B BF16 even when DP noise is enabled).
    """
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n64 = n_elements + tl.zeros((), dtype=tl.int64)
    local_offs = tl.arange(0, BLOCK_SIZE)

    acc_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_max = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    full_tiles = n64 // BLOCK_SIZE
    tile_idx = pid

    while tile_idx < full_tiles:
        tile_start = tile_idx * BLOCK_SIZE
        loc = tl.load(local_ptr + tile_start + local_offs, eviction_policy="evict_first").to(tl.float32)
        glb = tl.load(global_ptr + tile_start + local_offs, eviction_policy="evict_first").to(tl.float32)
        diff = loc - glb
        if OUT_DTYPE_ID == 1:
            diff_out = diff.to(tl.bfloat16)
        elif OUT_DTYPE_ID == 2:
            diff_out = diff.to(tl.float16)
        else:
            diff_out = diff
        tl.store(out_ptr + tile_start + local_offs, diff_out, eviction_policy="evict_first")
        x = diff_out.to(tl.float32)
        acc_sum += x * x
        acc_max = tl.maximum(acc_max, tl.abs(x))
        tile_idx += num_progs

    if tile_idx == full_tiles:
        tile_start = full_tiles * BLOCK_SIZE
        rem = (n64 - tile_start).to(tl.int32)
        if rem > 0:
            mask = local_offs < rem
            loc = tl.load(
                local_ptr + tile_start + local_offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            glb = tl.load(
                global_ptr + tile_start + local_offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            diff = loc - glb
            if OUT_DTYPE_ID == 1:
                diff_out = diff.to(tl.bfloat16)
            elif OUT_DTYPE_ID == 2:
                diff_out = diff.to(tl.float16)
            else:
                diff_out = diff
            tl.store(out_ptr + tile_start + local_offs, diff_out, mask=mask, eviction_policy="evict_first")
            x = tl.where(mask, diff_out.to(tl.float32), 0.0)
            acc_sum += x * x
            acc_max = tl.maximum(acc_max, tl.abs(x))

    tl.store(partial_sums_ptr + pid, tl.sum(acc_sum.to(tl.float64), axis=0))
    tl.store(partial_max_ptr + pid, tl.max(acc_max, axis=0))


@triton.jit
def _l2_stats_finalize_kernel(
    partial_sums_ptr,
    partial_max_ptr,
    stats_ptr,
    num_blocks,
    clip_norm,
    client_weight,
    qmax_val,
    COMPUTE_RAW_MAX: tl.constexpr,
    FOLD_QUANT_SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-CTA final reduction writing l2_norm, clip_scale, and optional folded quant scale
    directly into device-side stats_ptr[0..5] with zero CPU-GPU synchronization.
    """
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_blocks

    p_sum = tl.load(partial_sums_ptr + offs, mask=mask, other=0.0)
    total_sum_sq = tl.sum(p_sum, axis=0)
    l2_norm = tl.sqrt(total_sum_sq.to(tl.float32))
    clip_scale = tl.minimum(1.0, clip_norm / (l2_norm + 1e-8))

    tl.store(stats_ptr + 0, l2_norm)
    tl.store(stats_ptr + 1, clip_scale)

    if COMPUTE_RAW_MAX:
        p_max = tl.load(partial_max_ptr + offs, mask=mask, other=0.0)
        raw_abs_max = tl.max(p_max, axis=0)
        if FOLD_QUANT_SCALE:
            quant_abs_max = raw_abs_max * tl.abs(clip_scale * client_weight)
            has_range = quant_abs_max > 1e-8
            safe_abs_max = tl.where(has_range, quant_abs_max, 1.0)
            quant_scale = tl.where(has_range, quant_abs_max / qmax_val, 1.0)
            quant_inv_scale = tl.where(has_range, qmax_val / safe_abs_max, 1.0)
            quant_active = tl.where(has_range, 1.0, 0.0)
            tl.store(stats_ptr + 2, quant_abs_max)
            tl.store(stats_ptr + 3, quant_scale)
            tl.store(stats_ptr + 4, quant_inv_scale)
            tl.store(stats_ptr + 5, quant_active)
        else:
            tl.store(stats_ptr + 2, raw_abs_max)
            tl.store(stats_ptr + 3, 1.0)
            tl.store(stats_ptr + 4, 1.0)
            tl.store(stats_ptr + 5, 0.0)
    else:
        tl.store(stats_ptr + 2, 0.0)
        tl.store(stats_ptr + 3, 1.0)
        tl.store(stats_ptr + 4, 1.0)
        tl.store(stats_ptr + 5, 0.0)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["n_bucket", "dtype_id", "USE_NOISE", "USE_STATELESS_NOISE", "RNG_ROUNDS"],
)
@triton.jit
def _abs_max_transform_4x_partial_kernel(
    x_ptr,
    noise_ptr,
    stats_ptr,
    partial_max_ptr,
    base_offset,
    n_elements,
    total_params,
    clip_scale_arg,
    client_weight,
    noise_std,
    noise_seed,
    n_bucket,
    dtype_id,
    USE_DEVICE_CLIP: tl.constexpr,
    USE_NOISE: tl.constexpr,
    USE_STATELESS_NOISE: tl.constexpr,
    RNG_ROUNDS: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
):
    """Persistent 4x super-tile abs-max kernel matching _fused_update_4x_kernel's exact RNG."""
    SUPER_TILE: tl.constexpr = 4 * SUB_BLOCK
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)

    base_64 = base_offset + tl.zeros((), dtype=tl.int64)
    n64 = n_elements + tl.zeros((), dtype=tl.int64)
    total_64 = total_params + tl.zeros((), dtype=tl.int64)
    end_64 = tl.minimum(base_64 + n64, total_64)

    clip_scale = tl.load(stats_ptr + 1) if USE_DEVICE_CLIP else clip_scale_arg
    combined_scale = clip_scale * client_weight

    sub_offs = tl.arange(0, SUB_BLOCK)
    acc_max = tl.zeros((SUB_BLOCK,), dtype=tl.float32)

    first_tile = base_64 // SUPER_TILE
    last_tile = (end_64 + SUPER_TILE - 1) // SUPER_TILE
    total_tiles = last_tile - first_tile

    local_idx = pid
    while local_idx < total_tiles:
        tile_id = first_tile + local_idx
        tile_start = tile_id * SUPER_TILE
        is_full = (tile_start >= base_64) & (tile_start + SUPER_TILE <= end_64)

        if is_full:
            x0 = tl.load(x_ptr + tile_start + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            x1 = tl.load(x_ptr + tile_start + SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            x2 = tl.load(x_ptr + tile_start + 2 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            x3 = tl.load(x_ptr + tile_start + 3 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            if USE_NOISE:
                if USE_STATELESS_NOISE:
                    n0, n1, n2, n3 = _randn4x_for_tile(tile_id, noise_seed, sub_offs, N_ROUNDS=RNG_ROUNDS)
                else:
                    n0 = tl.load(noise_ptr + tile_start + sub_offs, eviction_policy="evict_first").to(tl.float32)
                    n1 = tl.load(noise_ptr + tile_start + SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32)
                    n2 = tl.load(noise_ptr + tile_start + 2 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32)
                    n3 = tl.load(noise_ptr + tile_start + 3 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32)
                x0 = x0 + n0 * noise_std
                x1 = x1 + n1 * noise_std
                x2 = x2 + n2 * noise_std
                x3 = x3 + n3 * noise_std
            m01 = tl.maximum(tl.abs(x0), tl.abs(x1))
            m23 = tl.maximum(tl.abs(x2), tl.abs(x3))
            acc_max = tl.maximum(acc_max, tl.maximum(m01, m23))
        else:
            if USE_NOISE and USE_STATELESS_NOISE:
                n0, n1, n2, n3 = _randn4x_for_tile(tile_id, noise_seed, sub_offs, N_ROUNDS=RNG_ROUNDS)
            else:
                n0 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)
                n1 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)
                n2 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)
                n3 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)

            # Sub-block 0
            g0 = tile_start + sub_offs.to(tl.int64)
            m0 = (g0 >= base_64) & (g0 < end_64)
            x0 = tl.load(x_ptr + tile_start + sub_offs, mask=m0, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
            if USE_NOISE:
                if not USE_STATELESS_NOISE:
                    n0 = tl.load(noise_ptr + tile_start + sub_offs, mask=m0, other=0.0, eviction_policy="evict_first").to(tl.float32)
                x0 = x0 + tl.where(m0, n0, 0.0) * noise_std
            acc_max = tl.maximum(acc_max, tl.abs(x0))

            # Sub-block 1
            s1 = tile_start + SUB_BLOCK
            g1 = s1 + sub_offs.to(tl.int64)
            m1 = (g1 >= base_64) & (g1 < end_64)
            x1 = tl.load(x_ptr + s1 + sub_offs, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
            if USE_NOISE:
                if not USE_STATELESS_NOISE:
                    n1 = tl.load(noise_ptr + s1 + sub_offs, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32)
                x1 = x1 + tl.where(m1, n1, 0.0) * noise_std
            acc_max = tl.maximum(acc_max, tl.abs(x1))

            # Sub-block 2
            s2 = tile_start + 2 * SUB_BLOCK
            g2 = s2 + sub_offs.to(tl.int64)
            m2 = (g2 >= base_64) & (g2 < end_64)
            x2 = tl.load(x_ptr + s2 + sub_offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
            if USE_NOISE:
                if not USE_STATELESS_NOISE:
                    n2 = tl.load(noise_ptr + s2 + sub_offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
                x2 = x2 + tl.where(m2, n2, 0.0) * noise_std
            acc_max = tl.maximum(acc_max, tl.abs(x2))

            # Sub-block 3
            s3 = tile_start + 3 * SUB_BLOCK
            g3 = s3 + sub_offs.to(tl.int64)
            m3 = (g3 >= base_64) & (g3 < end_64)
            x3 = tl.load(x_ptr + s3 + sub_offs, mask=m3, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
            if USE_NOISE:
                if not USE_STATELESS_NOISE:
                    n3 = tl.load(noise_ptr + s3 + sub_offs, mask=m3, other=0.0, eviction_policy="evict_first").to(tl.float32)
                x3 = x3 + tl.where(m3, n3, 0.0) * noise_std
            acc_max = tl.maximum(acc_max, tl.abs(x3))

        local_idx += num_progs

    tl.store(partial_max_ptr + pid, tl.max(acc_max, axis=0))


@triton.jit
def _quant_stats_finalize_kernel(
    partial_max_ptr,
    stats_ptr,
    num_blocks,
    qmax_val,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-CTA final max reduction writing quant stats directly to stats_ptr[2..5]."""
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_blocks

    p_max = tl.load(partial_max_ptr + offs, mask=mask, other=0.0)
    quant_abs_max = tl.max(p_max, axis=0)
    has_range = quant_abs_max > 1e-8
    safe_abs_max = tl.where(has_range, quant_abs_max, 1.0)
    quant_scale = tl.where(has_range, quant_abs_max / qmax_val, 1.0)
    quant_inv_scale = tl.where(has_range, qmax_val / safe_abs_max, 1.0)
    quant_active = tl.where(has_range, 1.0, 0.0)

    tl.store(stats_ptr + 2, quant_abs_max)
    tl.store(stats_ptr + 3, quant_scale)
    tl.store(stats_ptr + 4, quant_inv_scale)
    tl.store(stats_ptr + 5, quant_active)


# ============================================================================
# Stateless Noise Materialization (Reference / Validation Helper)
# ============================================================================

@triton.jit
def _stateless_noise_4x_kernel(
    noise_ptr,
    n_elements,
    seed,
    base_offset,
    RNG_ROUNDS: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
):
    """Materialize the exact 64-bit-safe Philox-4x32 normal stream used by v2 kernels."""
    SUPER_TILE: tl.constexpr = 4 * SUB_BLOCK
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)

    base_64 = base_offset + tl.zeros((), dtype=tl.int64)
    n64 = n_elements + tl.zeros((), dtype=tl.int64)
    end_64 = base_64 + n64

    first_tile = base_64 // SUPER_TILE
    last_tile = (end_64 + SUPER_TILE - 1) // SUPER_TILE
    total_tiles = last_tile - first_tile

    sub_offs = tl.arange(0, SUB_BLOCK)
    local_idx = pid
    while local_idx < total_tiles:
        tile_id = first_tile + local_idx
        tile_start = tile_id * SUPER_TILE
        n0, n1, n2, n3 = _randn4x_for_tile(tile_id, seed, sub_offs, N_ROUNDS=RNG_ROUNDS)

        is_full = (tile_start >= base_64) & (tile_start + SUPER_TILE <= end_64)
        dst_base = tile_start - base_64
        if is_full:
            tl.store(noise_ptr + dst_base + sub_offs, n0)
            tl.store(noise_ptr + dst_base + SUB_BLOCK + sub_offs, n1)
            tl.store(noise_ptr + dst_base + 2 * SUB_BLOCK + sub_offs, n2)
            tl.store(noise_ptr + dst_base + 3 * SUB_BLOCK + sub_offs, n3)
        else:
            g0 = tile_start + sub_offs.to(tl.int64)
            m0 = (g0 >= base_64) & (g0 < end_64)
            tl.store(noise_ptr + dst_base + sub_offs, n0, mask=m0)

            s1 = tile_start + SUB_BLOCK
            g1 = s1 + sub_offs.to(tl.int64)
            m1 = (g1 >= base_64) & (g1 < end_64)
            tl.store(noise_ptr + dst_base + SUB_BLOCK + sub_offs, n1, mask=m1)

            s2 = tile_start + 2 * SUB_BLOCK
            g2 = s2 + sub_offs.to(tl.int64)
            m2 = (g2 >= base_64) & (g2 < end_64)
            tl.store(noise_ptr + dst_base + 2 * SUB_BLOCK + sub_offs, n2, mask=m2)

            s3 = tile_start + 3 * SUB_BLOCK
            g3 = s3 + sub_offs.to(tl.int64)
            m3 = (g3 >= base_64) & (g3 < end_64)
            tl.store(noise_ptr + dst_base + 3 * SUB_BLOCK + sub_offs, n3, mask=m3)

        local_idx += num_progs


# ============================================================================
# Stage-by-Stage Kernels (for legacy `triton` backend & standalone unit tests)
# ============================================================================

@triton.jit
def _scale_and_clip_kernel(
    x_ptr,
    out_ptr,
    clip_scale,
    client_weight,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Apply pre-computed clipping scale and client weight: out = x * clip_scale * client_weight."""
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out = x * (clip_scale * client_weight)
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def _add_noise_kernel(
    x_ptr,
    noise_ptr,
    out_ptr,
    n_elements,
    noise_std,
    BLOCK_SIZE: tl.constexpr,
):
    """Add pre-generated Gaussian noise to gradient: out = x + noise * noise_std."""
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    noise = tl.load(noise_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offsets, x + noise * noise_std, mask=mask)


@triton.jit
def _quantize_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    scale,
    qmin,
    qmax,
    BLOCK_SIZE: tl.constexpr,
):
    """Symmetric quantization + dequantization using hardware rint (round-half-to-even)."""
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scaled = x * inv_scale
    quantized = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(scaled), qmin), qmax)
    tl.store(out_ptr + offsets, quantized * scale, mask=mask)


@triton.jit
def _pack_to_slots_kernel(
    flat_ptr,
    packed_ptr,
    num_params,
    slot_capacity,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Pack flat gradient into linear slot buffers."""
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    valid = (offsets < n_elements) & (offsets < num_params)

    x = tl.load(flat_ptr + offsets, mask=valid, other=0.0)
    tl.store(packed_ptr + offsets, x, mask=valid)


# ============================================================================
# Ultimate High-Throughput Fused 4x Super-Tile Kernel (A100/H100 Roofline)
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=[
        "n_bucket",
        "dtype_id",
        "OUT_MODE",
        "USE_NOISE",
        "USE_STATELESS_NOISE",
        "USE_QUANT",
        "QUANT_GROUP_SIZE",
        "RNG_ROUNDS",
    ],
)
@triton.jit
def _fused_update_4x_kernel(
    # Pointers
    flat_ptr,
    noise_ptr,
    packed_ptr,
    stats_ptr,
    group_scales_ptr,
    # Scalars
    clip_scale_arg,
    client_weight,
    noise_std,
    noise_seed,
    quant_inv_scale_arg,
    quant_scale_arg,
    quant_active_arg,
    qmin,
    qmax,
    # Dimensions
    num_params,
    chunk_start,
    chunk_end,
    group_base_offset,
    num_groups,
    # Autotune keys
    n_bucket,
    dtype_id,
    # Compile-time specialization
    USE_DEVICE_CLIP: tl.constexpr,
    USE_DEVICE_QUANT: tl.constexpr,
    USE_NOISE: tl.constexpr,
    USE_STATELESS_NOISE: tl.constexpr,
    USE_QUANT: tl.constexpr,
    QUANT_GROUP_SIZE: tl.constexpr,  # 0 (global/fixed), 1024, 2048, or 4096
    OUT_MODE: tl.constexpr,          # 0=fp32, 1=int8, 2=int16, 3=int4_packed
    STORE_LOCAL: tl.constexpr,
    RNG_ROUNDS: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
):
    """Non-persistent 1-CTA-per-4096-super-tile fused private update kernel.

    Eliminates persistent loop-carried register pressure (0 spills on A100/A800)
    and lets the hardware block scheduler saturate all SMs while fusing clip +
    client weight + hardware-SFU Philox-4x32 DP noise + online per-group or
    global/fixed quantization + physical INT4/INT8/INT16/FP32 slot packing.
    """
    SUPER_TILE: tl.constexpr = 4 * SUB_BLOCK
    pid = tl.program_id(0).to(tl.int64)

    num_params_64 = num_params + tl.zeros((), dtype=tl.int64)
    chunk_start_64 = chunk_start + tl.zeros((), dtype=tl.int64)
    chunk_end_64 = chunk_end + tl.zeros((), dtype=tl.int64)
    group_base_64 = group_base_offset + tl.zeros((), dtype=tl.int64)
    num_groups_64 = num_groups + tl.zeros((), dtype=tl.int64)

    first_tile = chunk_start_64 // SUPER_TILE
    tile_id = first_tile + pid
    tile_start = tile_id * SUPER_TILE
    dst_base = (tile_start - chunk_start_64) if STORE_LOCAL else tile_start

    clip_scale = tl.load(stats_ptr + 1) if USE_DEVICE_CLIP else clip_scale_arg
    combined_scale = clip_scale * client_weight

    if USE_QUANT and QUANT_GROUP_SIZE == 0:
        if USE_DEVICE_QUANT:
            quant_scale = tl.load(stats_ptr + 3)
            quant_inv_scale = tl.load(stats_ptr + 4)
            quant_active = tl.load(stats_ptr + 5)
        else:
            quant_scale = quant_scale_arg
            quant_inv_scale = quant_inv_scale_arg
            quant_active = quant_active_arg
    else:
        quant_scale = 1.0
        quant_inv_scale = 1.0
        quant_active = 0.0

    sub_offs = tl.arange(0, SUB_BLOCK)
    half_offs = tl.arange(0, SUB_BLOCK // 2)

    is_full = (
        (tile_start >= chunk_start_64)
        & (tile_start + SUPER_TILE <= num_params_64)
        & (tile_start + SUPER_TILE <= chunk_end_64)
    )

    if is_full:
        # --- Hot interior fast path: ZERO masks, ZERO predicates, 128-bit LDG/STG ---
        if USE_NOISE and USE_STATELESS_NOISE:
            n0, n1, n2, n3 = _randn4x_for_tile(tile_id, noise_seed, sub_offs, N_ROUNDS=RNG_ROUNDS)
            x0 = tl.load(flat_ptr + tile_start + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale + n0 * noise_std
            x1 = tl.load(flat_ptr + tile_start + SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale + n1 * noise_std
            x2 = tl.load(flat_ptr + tile_start + 2 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale + n2 * noise_std
            x3 = tl.load(flat_ptr + tile_start + 3 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale + n3 * noise_std
        else:
            x0 = tl.load(flat_ptr + tile_start + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            x1 = tl.load(flat_ptr + tile_start + SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            x2 = tl.load(flat_ptr + tile_start + 2 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            x3 = tl.load(flat_ptr + tile_start + 3 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32) * combined_scale
            if USE_NOISE:
                n0 = tl.load(noise_ptr + tile_start + sub_offs, eviction_policy="evict_first").to(tl.float32)
                n1 = tl.load(noise_ptr + tile_start + SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32)
                n2 = tl.load(noise_ptr + tile_start + 2 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32)
                n3 = tl.load(noise_ptr + tile_start + 3 * SUB_BLOCK + sub_offs, eviction_policy="evict_first").to(tl.float32)
                x0 = x0 + n0 * noise_std
                x1 = x1 + n1 * noise_std
                x2 = x2 + n2 * noise_std
                x3 = x3 + n3 * noise_std

        if USE_QUANT and QUANT_GROUP_SIZE == 4096:
            g_max = tl.maximum(
                tl.maximum(tl.max(tl.abs(x0), axis=0), tl.max(tl.abs(x1), axis=0)),
                tl.maximum(tl.max(tl.abs(x2), axis=0), tl.max(tl.abs(x3), axis=0)),
            )
            has_r = g_max > 1e-8
            safe_m = tl.where(has_r, g_max, 1.0)
            gs = tl.where(has_r, g_max / qmax, 1.0)
            gis = tl.where(has_r, qmax / safe_m, 1.0)
            ga = tl.where(has_r, 1.0, 0.0)
            g_idx = tile_id - group_base_64
            if g_idx < num_groups_64:
                tl.store(group_scales_ptr + g_idx, gs)
            _store_sub_full(packed_ptr, dst_base, 0, sub_offs, half_offs, x0, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 1, sub_offs, half_offs, x1, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 2, sub_offs, half_offs, x2, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 3, sub_offs, half_offs, x3, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
        elif USE_QUANT and QUANT_GROUP_SIZE == 2048:
            gm01 = tl.maximum(tl.max(tl.abs(x0), axis=0), tl.max(tl.abs(x1), axis=0))
            hr01 = gm01 > 1e-8
            sm01 = tl.where(hr01, gm01, 1.0)
            gs01 = tl.where(hr01, gm01 / qmax, 1.0)
            gis01 = tl.where(hr01, qmax / sm01, 1.0)
            ga01 = tl.where(hr01, 1.0, 0.0)
            g_idx0 = tile_id * 2 - group_base_64
            if g_idx0 < num_groups_64:
                tl.store(group_scales_ptr + g_idx0, gs01)
            _store_sub_full(packed_ptr, dst_base, 0, sub_offs, half_offs, x0, gis01, gs01, ga01, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 1, sub_offs, half_offs, x1, gis01, gs01, ga01, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm23 = tl.maximum(tl.max(tl.abs(x2), axis=0), tl.max(tl.abs(x3), axis=0))
            hr23 = gm23 > 1e-8
            sm23 = tl.where(hr23, gm23, 1.0)
            gs23 = tl.where(hr23, gm23 / qmax, 1.0)
            gis23 = tl.where(hr23, qmax / sm23, 1.0)
            ga23 = tl.where(hr23, 1.0, 0.0)
            g_idx1 = tile_id * 2 + 1 - group_base_64
            if g_idx1 < num_groups_64:
                tl.store(group_scales_ptr + g_idx1, gs23)
            _store_sub_full(packed_ptr, dst_base, 2, sub_offs, half_offs, x2, gis23, gs23, ga23, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 3, sub_offs, half_offs, x3, gis23, gs23, ga23, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
        elif USE_QUANT and QUANT_GROUP_SIZE == 1024:
            gm0 = tl.max(tl.abs(x0), axis=0)
            hr0 = gm0 > 1e-8
            gs0 = tl.where(hr0, gm0 / qmax, 1.0)
            gis0 = tl.where(hr0, qmax / tl.where(hr0, gm0, 1.0), 1.0)
            ga0 = tl.where(hr0, 1.0, 0.0)
            gi0 = tile_id * 4 - group_base_64
            if gi0 < num_groups_64:
                tl.store(group_scales_ptr + gi0, gs0)
            _store_sub_full(packed_ptr, dst_base, 0, sub_offs, half_offs, x0, gis0, gs0, ga0, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm1 = tl.max(tl.abs(x1), axis=0)
            hr1 = gm1 > 1e-8
            gs1 = tl.where(hr1, gm1 / qmax, 1.0)
            gis1 = tl.where(hr1, qmax / tl.where(hr1, gm1, 1.0), 1.0)
            ga1 = tl.where(hr1, 1.0, 0.0)
            gi1 = tile_id * 4 + 1 - group_base_64
            if gi1 < num_groups_64:
                tl.store(group_scales_ptr + gi1, gs1)
            _store_sub_full(packed_ptr, dst_base, 1, sub_offs, half_offs, x1, gis1, gs1, ga1, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm2 = tl.max(tl.abs(x2), axis=0)
            hr2 = gm2 > 1e-8
            gs2 = tl.where(hr2, gm2 / qmax, 1.0)
            gis2 = tl.where(hr2, qmax / tl.where(hr2, gm2, 1.0), 1.0)
            ga2 = tl.where(hr2, 1.0, 0.0)
            gi2 = tile_id * 4 + 2 - group_base_64
            if gi2 < num_groups_64:
                tl.store(group_scales_ptr + gi2, gs2)
            _store_sub_full(packed_ptr, dst_base, 2, sub_offs, half_offs, x2, gis2, gs2, ga2, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm3 = tl.max(tl.abs(x3), axis=0)
            hr3 = gm3 > 1e-8
            gs3 = tl.where(hr3, gm3 / qmax, 1.0)
            gis3 = tl.where(hr3, qmax / tl.where(hr3, gm3, 1.0), 1.0)
            ga3 = tl.where(hr3, 1.0, 0.0)
            gi3 = tile_id * 4 + 3 - group_base_64
            if gi3 < num_groups_64:
                tl.store(group_scales_ptr + gi3, gs3)
            _store_sub_full(packed_ptr, dst_base, 3, sub_offs, half_offs, x3, gis3, gs3, ga3, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
        else:
            _store_sub_full(packed_ptr, dst_base, 0, sub_offs, half_offs, x0, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 1, sub_offs, half_offs, x1, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 2, sub_offs, half_offs, x2, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
            _store_sub_full(packed_ptr, dst_base, 3, sub_offs, half_offs, x3, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
    else:
        # --- Boundary / tail / padding path (at most 1-2 tiles per call) ---
        if USE_NOISE and USE_STATELESS_NOISE:
            n0, n1, n2, n3 = _randn4x_for_tile(tile_id, noise_seed, sub_offs, N_ROUNDS=RNG_ROUNDS)
        else:
            n0 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)
            n1 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)
            n2 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)
            n3 = tl.zeros((SUB_BLOCK,), dtype=tl.float32)

        # Sub-block 0
        g0 = tile_start + sub_offs.to(tl.int64)
        ic0 = (g0 >= chunk_start_64) & (g0 < chunk_end_64)
        pm0 = ic0 & (g0 < num_params_64)
        x0 = tl.load(flat_ptr + tile_start + sub_offs, mask=pm0, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
        if USE_NOISE:
            if not USE_STATELESS_NOISE:
                n0 = tl.load(noise_ptr + tile_start + sub_offs, mask=pm0, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x0 = x0 + tl.where(pm0, n0, 0.0) * noise_std

        # Sub-block 1
        s1 = tile_start + SUB_BLOCK
        g1 = s1 + sub_offs.to(tl.int64)
        ic1 = (g1 >= chunk_start_64) & (g1 < chunk_end_64)
        pm1 = ic1 & (g1 < num_params_64)
        x1 = tl.load(flat_ptr + s1 + sub_offs, mask=pm1, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
        if USE_NOISE:
            if not USE_STATELESS_NOISE:
                n1 = tl.load(noise_ptr + s1 + sub_offs, mask=pm1, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x1 = x1 + tl.where(pm1, n1, 0.0) * noise_std

        # Sub-block 2
        s2 = tile_start + 2 * SUB_BLOCK
        g2 = s2 + sub_offs.to(tl.int64)
        ic2 = (g2 >= chunk_start_64) & (g2 < chunk_end_64)
        pm2 = ic2 & (g2 < num_params_64)
        x2 = tl.load(flat_ptr + s2 + sub_offs, mask=pm2, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
        if USE_NOISE:
            if not USE_STATELESS_NOISE:
                n2 = tl.load(noise_ptr + s2 + sub_offs, mask=pm2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x2 = x2 + tl.where(pm2, n2, 0.0) * noise_std

        # Sub-block 3
        s3 = tile_start + 3 * SUB_BLOCK
        g3 = s3 + sub_offs.to(tl.int64)
        ic3 = (g3 >= chunk_start_64) & (g3 < chunk_end_64)
        pm3 = ic3 & (g3 < num_params_64)
        x3 = tl.load(flat_ptr + s3 + sub_offs, mask=pm3, other=0.0, eviction_policy="evict_first").to(tl.float32) * combined_scale
        if USE_NOISE:
            if not USE_STATELESS_NOISE:
                n3 = tl.load(noise_ptr + s3 + sub_offs, mask=pm3, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x3 = x3 + tl.where(pm3, n3, 0.0) * noise_std

        if USE_QUANT and QUANT_GROUP_SIZE == 4096:
            g_max = tl.maximum(
                tl.maximum(tl.max(tl.abs(x0), axis=0), tl.max(tl.abs(x1), axis=0)),
                tl.maximum(tl.max(tl.abs(x2), axis=0), tl.max(tl.abs(x3), axis=0)),
            )
            has_r = g_max > 1e-8
            gs = tl.where(has_r, g_max / qmax, 1.0)
            gis = tl.where(has_r, qmax / tl.where(has_r, g_max, 1.0), 1.0)
            ga = tl.where(has_r, 1.0, 0.0)
            g_idx = tile_id - group_base_64
            if (tile_start >= chunk_start_64) & (tile_start < chunk_end_64) & (g_idx >= 0) & (g_idx < num_groups_64):
                tl.store(group_scales_ptr + g_idx, gs)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 0, sub_offs, half_offs, x0, pm0, ic0, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 1, sub_offs, half_offs, x1, pm1, ic1, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 2, sub_offs, half_offs, x2, pm2, ic2, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 3, sub_offs, half_offs, x3, pm3, ic3, gis, gs, ga, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
        elif USE_QUANT and QUANT_GROUP_SIZE == 2048:
            gm01 = tl.maximum(tl.max(tl.abs(x0), axis=0), tl.max(tl.abs(x1), axis=0))
            hr01 = gm01 > 1e-8
            gs01 = tl.where(hr01, gm01 / qmax, 1.0)
            gis01 = tl.where(hr01, qmax / tl.where(hr01, gm01, 1.0), 1.0)
            ga01 = tl.where(hr01, 1.0, 0.0)
            g_idx0 = tile_id * 2 - group_base_64
            if (tile_start >= chunk_start_64) & (tile_start < chunk_end_64) & (g_idx0 >= 0) & (g_idx0 < num_groups_64):
                tl.store(group_scales_ptr + g_idx0, gs01)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 0, sub_offs, half_offs, x0, pm0, ic0, gis01, gs01, ga01, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 1, sub_offs, half_offs, x1, pm1, ic1, gis01, gs01, ga01, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm23 = tl.maximum(tl.max(tl.abs(x2), axis=0), tl.max(tl.abs(x3), axis=0))
            hr23 = gm23 > 1e-8
            gs23 = tl.where(hr23, gm23 / qmax, 1.0)
            gis23 = tl.where(hr23, qmax / tl.where(hr23, gm23, 1.0), 1.0)
            ga23 = tl.where(hr23, 1.0, 0.0)
            g_idx1 = tile_id * 2 + 1 - group_base_64
            if (s2 >= chunk_start_64) & (s2 < chunk_end_64) & (g_idx1 >= 0) & (g_idx1 < num_groups_64):
                tl.store(group_scales_ptr + g_idx1, gs23)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 2, sub_offs, half_offs, x2, pm2, ic2, gis23, gs23, ga23, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 3, sub_offs, half_offs, x3, pm3, ic3, gis23, gs23, ga23, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
        elif USE_QUANT and QUANT_GROUP_SIZE == 1024:
            gm0 = tl.max(tl.abs(x0), axis=0)
            hr0 = gm0 > 1e-8
            gs0 = tl.where(hr0, gm0 / qmax, 1.0)
            gis0 = tl.where(hr0, qmax / tl.where(hr0, gm0, 1.0), 1.0)
            ga0 = tl.where(hr0, 1.0, 0.0)
            gi0 = tile_id * 4 - group_base_64
            if (tile_start >= chunk_start_64) & (tile_start < chunk_end_64) & (gi0 >= 0) & (gi0 < num_groups_64):
                tl.store(group_scales_ptr + gi0, gs0)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 0, sub_offs, half_offs, x0, pm0, ic0, gis0, gs0, ga0, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm1 = tl.max(tl.abs(x1), axis=0)
            hr1 = gm1 > 1e-8
            gs1 = tl.where(hr1, gm1 / qmax, 1.0)
            gis1 = tl.where(hr1, qmax / tl.where(hr1, gm1, 1.0), 1.0)
            ga1 = tl.where(hr1, 1.0, 0.0)
            gi1 = tile_id * 4 + 1 - group_base_64
            if (s1 >= chunk_start_64) & (s1 < chunk_end_64) & (gi1 >= 0) & (gi1 < num_groups_64):
                tl.store(group_scales_ptr + gi1, gs1)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 1, sub_offs, half_offs, x1, pm1, ic1, gis1, gs1, ga1, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm2 = tl.max(tl.abs(x2), axis=0)
            hr2 = gm2 > 1e-8
            gs2 = tl.where(hr2, gm2 / qmax, 1.0)
            gis2 = tl.where(hr2, qmax / tl.where(hr2, gm2, 1.0), 1.0)
            ga2 = tl.where(hr2, 1.0, 0.0)
            gi2 = tile_id * 4 + 2 - group_base_64
            if (s2 >= chunk_start_64) & (s2 < chunk_end_64) & (gi2 >= 0) & (gi2 < num_groups_64):
                tl.store(group_scales_ptr + gi2, gs2)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 2, sub_offs, half_offs, x2, pm2, ic2, gis2, gs2, ga2, qmin, qmax, True, OUT_MODE, SUB_BLOCK)

            gm3 = tl.max(tl.abs(x3), axis=0)
            hr3 = gm3 > 1e-8
            gs3 = tl.where(hr3, gm3 / qmax, 1.0)
            gis3 = tl.where(hr3, qmax / tl.where(hr3, gm3, 1.0), 1.0)
            ga3 = tl.where(hr3, 1.0, 0.0)
            gi3 = tile_id * 4 + 3 - group_base_64
            if (s3 >= chunk_start_64) & (s3 < chunk_end_64) & (gi3 >= 0) & (gi3 < num_groups_64):
                tl.store(group_scales_ptr + gi3, gs3)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 3, sub_offs, half_offs, x3, pm3, ic3, gis3, gs3, ga3, qmin, qmax, True, OUT_MODE, SUB_BLOCK)
        else:
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 0, sub_offs, half_offs, x0, pm0, ic0, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 1, sub_offs, half_offs, x1, pm1, ic1, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 2, sub_offs, half_offs, x2, pm2, ic2, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)
            _store_sub_masked(packed_ptr, dst_base, tile_start, chunk_start_64, chunk_end_64, 3, sub_offs, half_offs, x3, pm3, ic3, quant_inv_scale, quant_scale, quant_active, qmin, qmax, USE_QUANT, OUT_MODE, SUB_BLOCK)


# ============================================================================
# Python Wrapper Functions
# ============================================================================

def _launch_l2_stats_device(
    flat: torch.Tensor,
    workspace: FPUWorkspace,
    clip_norm: float,
    client_weight: float,
    qmax_val: float,
    compute_raw_max: bool,
    fold_quant_scale: bool,
) -> int:
    """Launch persistent 2-kernel L2 (+ optional abs-max) reduction directly into workspace.stats_buf.

    Performs ZERO CPU-GPU syncs and ZERO dynamic memory allocations.
    Returns the number of Triton kernel launches (always 2 for non-empty tensors).
    """
    n_elements = flat.numel()
    if n_elements == 0:
        workspace.stats_buf.zero_()
        workspace.stats_buf[1] = 1.0
        workspace.stats_buf[3] = 1.0
        workspace.stats_buf[4] = 1.0
        return 0

    num_ctas = min(workspace.max_ctas, max(1, triton.cdiv(n_elements, 2048)))
    reduce_block = _next_pow2(num_ctas)
    bucket = _size_bucket(n_elements)
    did = _dtype_id(flat.dtype)

    if compute_raw_max:
        _l2_norm_abs_max_persistent_partial_kernel[(num_ctas,)](
            flat,
            workspace.partial_sums,
            workspace.partial_max,
            n_elements,
            bucket,
            did,
        )
    else:
        _l2_norm_persistent_partial_kernel[(num_ctas,)](
            flat,
            workspace.partial_sums,
            n_elements,
            bucket,
            did,
        )

    _l2_stats_finalize_kernel[(1,)](
        workspace.partial_sums,
        workspace.partial_max,
        workspace.stats_buf,
        num_ctas,
        float(clip_norm),
        float(client_weight),
        float(qmax_val),
        COMPUTE_RAW_MAX=compute_raw_max,
        FOLD_QUANT_SCALE=fold_quant_scale,
        BLOCK_SIZE=reduce_block,
    )
    return 2


def _launch_l2_finalize_from_partials(
    partial_sums: torch.Tensor,
    partial_max: Optional[torch.Tensor],
    workspace: FPUWorkspace,
    clip_norm: float,
    client_weight: float,
    qmax_val: float,
    compute_raw_max: bool,
    fold_quant_scale: bool,
) -> Tuple[int, int]:
    """Finalize device-side clip/quant scales directly from upstream block partial sums.

    Skips the full Pass-1 input scan (0 CPU-GPU sync, CUDA-Graph compatible).
    Returns `(kernel_launches, hbm_bytes_read)`.
    """
    ps = partial_sums.detach().reshape(-1)
    if not ps.is_cuda or ps.device != workspace.device:
        raise ValueError("precomputed_partial_sums must be a CUDA tensor on the same device as flat")
    if ps.numel() == 0:
        raise ValueError("precomputed_partial_sums must be non-empty")
    if ps.dtype != torch.float64:
        ps = ps.to(torch.float64)
    if not ps.is_contiguous():
        ps = ps.contiguous()

    hbm_bytes = ps.numel() * ps.element_size()
    num_blocks = ps.numel()

    pm = workspace.partial_max
    if compute_raw_max:
        if partial_max is None:
            raise ValueError("precomputed_partial_max is required when folding raw abs-max from partials")
        pm = partial_max.detach().reshape(-1)
        if not pm.is_cuda or pm.device != workspace.device:
            raise ValueError("precomputed_partial_max must be a CUDA tensor on the same device as flat")
        if pm.numel() != num_blocks:
            raise ValueError(
                f"precomputed_partial_max length {pm.numel()} != precomputed_partial_sums length {num_blocks}"
            )
        if pm.dtype != torch.float32:
            pm = pm.to(torch.float32)
        if not pm.is_contiguous():
            pm = pm.contiguous()
        hbm_bytes += pm.numel() * pm.element_size()

    launches = 0
    # Single-CTA finalize supports up to 8192 partial entries directly; fold larger arrays on-device first.
    if num_blocks > 8192:
        ps = ps.sum().reshape(1)
        if compute_raw_max:
            pm = pm.amax().reshape(1)
        num_blocks = 1
        launches += 1

    reduce_block = _next_pow2(num_blocks)
    _l2_stats_finalize_kernel[(1,)](
        ps,
        pm,
        workspace.stats_buf,
        num_blocks,
        float(clip_norm),
        float(client_weight),
        float(qmax_val),
        COMPUTE_RAW_MAX=compute_raw_max,
        FOLD_QUANT_SCALE=fold_quant_scale,
        BLOCK_SIZE=reduce_block,
    )
    launches += 1
    return launches, hbm_bytes


def sub_cast_and_partial_l2(
    local_flat: torch.Tensor,
    global_flat: torch.Tensor,
    out_flat: Optional[torch.Tensor] = None,
    workspace: Optional[FPUWorkspace] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute update `out = cast(local - global, out_dtype)` while emitting exact block partial L2 & abs_max.

    The returned `(out_flat, partial_sums, partial_max)` can be fed directly into
    `fused_private_update_triton_v2(..., precomputed_partial_sums=partial_sums, precomputed_partial_max=partial_max)`
    to skip the entire Pass-1 full-tensor scan (saving 29.54 GB HBM read on Qwen3-14B BF16).
    """
    loc = local_flat.detach().reshape(-1)
    glb = global_flat.detach().reshape(-1)
    if not loc.is_cuda or not glb.is_cuda or loc.device != glb.device:
        raise ValueError("local_flat and global_flat must be CUDA tensors on the same device")
    if loc.numel() != glb.numel():
        raise ValueError(f"Shape mismatch: local_flat={loc.numel()} vs global_flat={glb.numel()}")
    if not loc.is_contiguous():
        loc = loc.contiguous()
    if not glb.is_contiguous():
        glb = glb.contiguous()

    target_dtype = out_dtype if out_dtype is not None else loc.dtype
    if target_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported out_dtype={target_dtype}; expected float32, float16, or bfloat16")

    device = loc.device
    ws = workspace if workspace is not None else FPUWorkspace(device)
    if ws.device != device:
        raise ValueError(f"workspace device {ws.device} does not match input device {device}")

    n_elements = loc.numel()
    if out_flat is None:
        out = torch.empty(n_elements, dtype=target_dtype, device=device)
    else:
        if not out_flat.is_cuda or out_flat.device != device:
            raise ValueError("out_flat must be a CUDA tensor on the same device")
        if out_flat.dtype != target_dtype or out_flat.numel() != n_elements or not out_flat.is_contiguous():
            raise ValueError("out_flat must be contiguous with matching dtype and numel")
        out = out_flat.reshape(-1)

    if n_elements == 0:
        return out, ws.partial_sums[:0], ws.partial_max[:0]

    num_ctas = min(ws.max_ctas, max(1, triton.cdiv(n_elements, 2048)))
    out_did = _dtype_id(target_dtype)
    _sub_cast_and_partial_l2_persistent_kernel[(num_ctas,)](
        loc,
        glb,
        out,
        ws.partial_sums,
        ws.partial_max,
        n_elements,
        _size_bucket(n_elements),
        _dtype_id(loc.dtype),
        OUT_DTYPE_ID=out_did,
    )
    return out, ws.partial_sums[:num_ctas], ws.partial_max[:num_ctas]


def _launch_transformed_abs_max_device(
    flat: torch.Tensor,
    noise: torch.Tensor,
    workspace: FPUWorkspace,
    n_elements: int,
    clip_scale_arg: float,
    client_weight: float,
    noise_std: float,
    qmax_val: float,
    base_offset: int = 0,
    use_device_clip: bool = False,
    stateless_noise: bool = False,
    noise_seed: int = 0,
    rng_rounds: int = 10,
) -> int:
    """Launch persistent 2-kernel transformed abs-max reduction into workspace.stats_buf[2..5]."""
    if n_elements == 0:
        return 0
    total_tiles = triton.cdiv(n_elements + (base_offset % RANDN4X_SUPER_TILE), RANDN4X_SUPER_TILE)
    num_ctas = min(workspace.max_ctas, max(1, total_tiles))
    reduce_block = _next_pow2(num_ctas)
    use_noise = noise_std > 0
    bucket = _size_bucket(n_elements)
    did = _dtype_id(flat.dtype)

    _abs_max_transform_4x_partial_kernel[(num_ctas,)](
        flat,
        noise,
        workspace.stats_buf,
        workspace.partial_max,
        base_offset,
        n_elements,
        flat.numel(),
        float(clip_scale_arg),
        float(client_weight),
        float(noise_std),
        int(noise_seed),
        bucket,
        did,
        USE_DEVICE_CLIP=use_device_clip,
        USE_NOISE=use_noise,
        USE_STATELESS_NOISE=stateless_noise,
        RNG_ROUNDS=int(rng_rounds),
        SUB_BLOCK=RANDN4X_SUB_BLOCK,
    )
    _quant_stats_finalize_kernel[(1,)](
        workspace.partial_max,
        workspace.stats_buf,
        num_ctas,
        float(qmax_val),
        BLOCK_SIZE=reduce_block,
    )
    return 2


def compute_l2_norm_triton(
    flat: torch.Tensor,
    workspace: Optional[FPUWorkspace] = None,
) -> float:
    """Compute L2 norm using persistent FP64-accumulated Triton reduction."""
    n_elements = flat.numel()
    if n_elements == 0:
        return 0.0
    ws = workspace if workspace is not None else FPUWorkspace(flat.device)
    _launch_l2_stats_device(
        flat,
        ws,
        clip_norm=1.0,
        client_weight=1.0,
        qmax_val=1.0,
        compute_raw_max=False,
        fold_quant_scale=False,
    )
    return float(ws.stats_buf[0].item())


def compute_l2_norm_and_abs_max_triton(
    flat: torch.Tensor,
    workspace: Optional[FPUWorkspace] = None,
) -> Tuple[float, float]:
    """Compute L2 norm and raw abs max in one streamed persistent pass."""
    n_elements = flat.numel()
    if n_elements == 0:
        return 0.0, 0.0
    ws = workspace if workspace is not None else FPUWorkspace(flat.device)
    _launch_l2_stats_device(
        flat,
        ws,
        clip_norm=1.0,
        client_weight=1.0,
        qmax_val=1.0,
        compute_raw_max=True,
        fold_quant_scale=False,
    )
    vals = ws.stats_buf[:3].cpu().tolist()
    return float(vals[0]), float(vals[2])


def _l2_norm_launch_count(n_elements: int) -> int:
    """Return the number of Triton launches used by persistent L2 reduction."""
    return 0 if n_elements == 0 else 2


def compute_transformed_abs_max_triton(
    flat: torch.Tensor,
    noise: torch.Tensor,
    n_elements: int,
    clip_scale: float,
    client_weight: float,
    noise_std: float,
    base_offset: int = 0,
    stateless_noise: bool = False,
    noise_seed: int = 0,
    workspace: Optional[FPUWorkspace] = None,
    rng_rounds: int = 10,
) -> float:
    """Compute max(abs(flat * clip_scale * client_weight + noise * noise_std))."""
    if n_elements == 0:
        return 0.0
    if base_offset < 0:
        raise ValueError(f"base_offset must be non-negative, got {base_offset}")
    if base_offset + n_elements > flat.numel():
        raise ValueError(
            f"base_offset + n_elements={base_offset + n_elements} "
            f"exceeds flat.numel()={flat.numel()}"
        )
    use_noise = noise_std > 0
    if use_noise and not stateless_noise and noise.numel() < base_offset + n_elements:
        raise ValueError(f"noise has {noise.numel()} elements but {n_elements} are required")
    if use_noise and stateless_noise and noise_seed is None:
        raise ValueError("stateless transformed abs-max requires noise_seed")

    ws = workspace if workspace is not None else FPUWorkspace(flat.device)
    _launch_transformed_abs_max_device(
        flat,
        noise,
        ws,
        n_elements=n_elements,
        clip_scale_arg=clip_scale,
        client_weight=client_weight,
        noise_std=noise_std,
        qmax_val=1.0,
        base_offset=base_offset,
        use_device_clip=False,
        stateless_noise=stateless_noise,
        noise_seed=0 if noise_seed is None else int(noise_seed),
        rng_rounds=rng_rounds,
    )
    return float(ws.stats_buf[2].item())


def _stat_reduce_launch_count(n_elements: int) -> int:
    """Return Triton launch count for persistent transformed abs-max reduction."""
    return 0 if n_elements == 0 else 2


def materialize_stateless_noise_triton(
    n_elements: int,
    seed: int,
    device: torch.device,
    base_offset: int = 0,
    block_size: int = RANDN4X_SUB_BLOCK,
    rng_rounds: int = 10,
) -> torch.Tensor:
    """Return the exact stateless Philox-4x32 normal stream used by v2 kernels.

    Intended for validation and reference comparisons; production/benchmark runs
    should use stateless_noise=True to avoid allocating a full noise tensor.
    """
    if n_elements < 0:
        raise ValueError(f"n_elements must be non-negative, got {n_elements}")
    if base_offset < 0:
        raise ValueError(f"base_offset must be non-negative, got {base_offset}")
    if n_elements == 0:
        return torch.empty(0, dtype=torch.float32, device=device)

    out = torch.empty(n_elements, dtype=torch.float32, device=device)
    first_tile = base_offset // RANDN4X_SUPER_TILE
    last_tile = (base_offset + n_elements + RANDN4X_SUPER_TILE - 1) // RANDN4X_SUPER_TILE
    total_tiles = last_tile - first_tile
    num_ctas = min(total_tiles, max(1, _get_sm_count(torch.device(device)) * 32))
    _stateless_noise_4x_kernel[(num_ctas,)](
        out,
        n_elements,
        int(seed),
        base_offset,
        RNG_ROUNDS=int(rng_rounds),
        SUB_BLOCK=RANDN4X_SUB_BLOCK,
    )
    return out


def _resolve_output_spec(
    config: FusedUpdateConfig,
    total_slots: int,
) -> Tuple[int, torch.dtype, int, str]:
    """Return (out_mode, torch_dtype, storage_numel, output_format)."""
    if config.physical_quantized_output and config.quant_bits == 8:
        return 1, torch.int8, total_slots, "int8_quantized"
    if config.physical_quantized_output and config.quant_bits == 16:
        return 2, torch.int16, total_slots, "int16_quantized"
    if config.physical_quantized_output and config.quant_bits == 4:
        return 3, torch.uint8, total_slots // 2, "int4_packed_quantized"
    return 0, torch.float32, total_slots, "float_slots"


def fused_private_update_triton(
    state_dict: Dict[str, torch.Tensor],
    config: FusedUpdateConfig,
    bundle_count: int,
    slot_capacity: int = 4096,
    device: torch.device = torch.device("cuda"),
    measure_time: bool = False,
) -> FusedUpdateOutput:
    """Stage-by-stage Triton implementation (kept for debugging & per-stage profiling)."""
    metrics = KernelMetrics()
    metrics.backend = "triton"
    BLOCK_SIZE = 1024

    if measure_time:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

    parts = []
    for _, tensor in state_dict.items():
        parts.append(tensor.detach().reshape(-1).float())
    if not parts:
        flat = torch.empty(0, dtype=torch.float32, device=device)
    else:
        flat = torch.cat(parts).to(device)

    num_params = flat.numel()
    total_slots = validate_fused_update_args(config, bundle_count, slot_capacity, num_params)
    metrics.input_bytes = flat.numel() * flat.element_size()
    metrics.input_dtype = str(flat.dtype).replace("torch.", "")
    metrics.logical_quantized_payload_bytes = (
        (num_params * config.quant_bits + 7) // 8 if config.quant_bits > 0 else 0
    )
    metrics.kernel_launch_count = _l2_norm_launch_count(num_params)

    if measure_time:
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        metrics.flatten_ms = (t1 - t0) * 1000

    l2_norm = compute_l2_norm_triton(flat)
    metrics.l2_norm = l2_norm
    clip_scale = min(1.0, config.clip_norm / (l2_norm + 1e-8))
    metrics.clip_scale = clip_scale

    if measure_time:
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        metrics.clip_ms = (t2 - t1) * 1000

    flat_scaled = torch.empty_like(flat)
    if num_params > 0:
        grid = (triton.cdiv(num_params, BLOCK_SIZE),)
        _scale_and_clip_kernel[grid](
            flat,
            flat_scaled,
            clip_scale,
            config.client_weight,
            num_params,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        metrics.kernel_launch_count += 1
    else:
        grid = (0,)

    if measure_time:
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()

    if config.noise_multiplier > 0:
        noise_std = config.noise_multiplier * config.clip_norm
        metrics.noise_std = noise_std

        if config.noise_seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(config.noise_seed)
            noise = torch.randn(flat_scaled.shape, generator=gen, device=device, dtype=torch.float32)
        else:
            noise = torch.randn_like(flat_scaled)

        noisy_out = torch.empty_like(flat_scaled)
        if num_params > 0:
            _add_noise_kernel[grid](
                flat_scaled,
                noise,
                noisy_out,
                num_params,
                noise_std,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            metrics.kernel_launch_count += 1
        flat_scaled = noisy_out

    if measure_time:
        torch.cuda.synchronize(device)
        t4 = time.perf_counter()
        metrics.noise_ms = (t4 - t3) * 1000

    if config.quant_bits > 0 and num_params > 0:
        qmin = -(2 ** (config.quant_bits - 1))
        qmax_val = 2 ** (config.quant_bits - 1) - 1
        abs_max = torch.max(torch.abs(flat_scaled))
        if abs_max > 1e-8:
            scale = float(abs_max.item()) / qmax_val
            inv_scale = 1.0 / scale

            quant_out = torch.empty_like(flat_scaled)
            _quantize_kernel[grid](
                flat_scaled,
                quant_out,
                num_params,
                inv_scale,
                scale,
                qmin,
                qmax_val,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            metrics.kernel_launch_count += 1
            flat_scaled = quant_out

    if measure_time:
        torch.cuda.synchronize(device)
        t5 = time.perf_counter()
        metrics.quant_ms = (t5 - t4) * 1000

    packed = torch.zeros(total_slots, dtype=torch.float32, device=device)
    if total_slots > 0 and num_params > 0:
        pack_grid = (triton.cdiv(num_params, BLOCK_SIZE),)
        _pack_to_slots_kernel[pack_grid](
            flat_scaled,
            packed,
            num_params,
            slot_capacity,
            num_params,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        metrics.kernel_launch_count += 1

    packed = packed.reshape(bundle_count, slot_capacity)
    metrics.output_bytes = packed.numel() * packed.element_size()
    metrics.output_dtype = str(packed.dtype).replace("torch.", "")

    if measure_time:
        torch.cuda.synchronize(device)
        t6 = time.perf_counter()
        metrics.pack_ms = (t6 - t5) * 1000
        metrics.fused_operator_ms = (t6 - t2) * 1000
        metrics.total_ms = (t6 - t0) * 1000

    return FusedUpdateOutput(
        packed_slots=packed,
        bundle_count=bundle_count,
        slot_capacity=slot_capacity,
        num_params=num_params,
        metadata=metrics.to_dict() if measure_time else {
            "l2_norm": l2_norm,
            "clip_scale": clip_scale,
            "noise_std": metrics.noise_std,
            "kernel_launch_count": metrics.kernel_launch_count,
            "backend": metrics.backend,
        },
    )


def fused_private_update_triton_v2(
    flat: torch.Tensor,
    config: FusedUpdateConfig,
    bundle_count: int,
    slot_capacity: int = 4096,
    measure_time: bool = False,
    noise: Optional[torch.Tensor] = None,
    packed_out: Optional[torch.Tensor] = None,
    workspace: Optional[FPUWorkspace] = None,
    group_scales_out: Optional[torch.Tensor] = None,
    sync_metadata: Optional[bool] = None,
    precomputed_partial_sums: Optional[torch.Tensor] = None,
    precomputed_partial_max: Optional[torch.Tensor] = None,
) -> FusedUpdateOutput:
    """High-throughput A100/H100 fused private update operator (v2).

    Features:
    - Native FP16 / BF16 / FP32 input support (zero FP32 copy overhead)
    - Persistent FP64-accumulated L2 reduction with zero CPU-GPU synchronization
    - Optional upstream `precomputed_partial_sums` (+ `precomputed_partial_max`) fast path
      that skips the full Pass-1 HBM input scan (saves 29.54 GB read on 14B BF16 even with DP noise)
    - Full dynamic-scale CUDA Graph compatibility when workspace & buffers are reused
    - 4x super-tile fused kernel with hardware SFU Philox-4x32 DP noise (64-bit safe, 0 spills)
    - Optional online single-pass per-group quantization (quant_group_size in {1024,2048,4096})
    - Physical INT4 (packed uint8), INT8, INT16, and float32 CKKS slot outputs
    """
    if not flat.is_cuda:
        raise ValueError("fused_private_update_triton_v2 expects a CUDA tensor")
    flat = flat.detach().reshape(-1)
    if flat.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        flat = flat.float()
    if not flat.is_contiguous():
        flat = flat.contiguous()

    capturing = _is_stream_capturing()
    if sync_metadata is None:
        should_sync_stats = not capturing
    else:
        should_sync_stats = bool(sync_metadata) and (not capturing)

    metrics = KernelMetrics()
    metrics.backend = "triton_v2"
    device = flat.device
    ws = workspace if workspace is not None else FPUWorkspace(device)
    if ws.device != device:
        raise ValueError(f"workspace device {ws.device} does not match flat device {device}")

    if measure_time and not capturing:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

    num_params = flat.numel()
    total_slots = validate_fused_update_args(config, bundle_count, slot_capacity, num_params)
    out_mode, out_dtype, out_storage_numel, out_format = _resolve_output_spec(config, total_slots)

    metrics.input_bytes = num_params * flat.element_size()
    metrics.input_dtype = str(flat.dtype).replace("torch.", "")
    metrics.logical_quantized_payload_bytes = (
        (num_params * config.quant_bits + 7) // 8 if config.quant_bits > 0 else 0
    )

    use_quant = config.quant_bits > 0
    use_fixed_clip_scale = config.fixed_clip_scale is not None
    use_fixed_quant_scale = use_quant and config.fixed_quant_scale is not None
    use_chunk_quant_scale = use_quant and config.chunk_quant_scale
    quant_group_size = int(config.quant_group_size) if (use_quant and config.quant_group_size is not None) else 0
    use_per_group_quant = quant_group_size > 0
    can_fold_quant_stat = (
        use_quant
        and config.noise_multiplier <= 0
        and not use_fixed_quant_scale
        and not use_chunk_quant_scale
        and not use_per_group_quant
        and not use_fixed_clip_scale
    )

    qmin = -(2 ** (config.quant_bits - 1)) if use_quant else 0
    qmax_val = (2 ** (config.quant_bits - 1) - 1) if use_quant else 1

    # Track exact HBM bytes traversed across passes for honest roofline reporting
    hbm_bytes = 0

    # --- Step 1: Persistent L2 norm (+ optional folded raw abs-max), ZERO CPU sync ---
    use_device_clip = not use_fixed_clip_scale and num_params > 0
    clip_scale_arg = float(config.fixed_clip_scale) if use_fixed_clip_scale else 1.0
    use_precomputed_partials = (
        use_device_clip
        and precomputed_partial_sums is not None
        and (not can_fold_quant_stat or precomputed_partial_max is not None)
    )
    l2_source = "fixed"
    if use_precomputed_partials:
        launches, partial_hbm = _launch_l2_finalize_from_partials(
            precomputed_partial_sums,
            precomputed_partial_max,
            ws,
            clip_norm=config.clip_norm,
            client_weight=config.client_weight,
            qmax_val=float(qmax_val),
            compute_raw_max=can_fold_quant_stat,
            fold_quant_scale=can_fold_quant_stat,
        )
        metrics.kernel_launch_count += launches
        hbm_bytes += partial_hbm
        l2_source = "precomputed_partial_sums"
    elif use_device_clip:
        launches = _launch_l2_stats_device(
            flat,
            ws,
            clip_norm=config.clip_norm,
            client_weight=config.client_weight,
            qmax_val=float(qmax_val),
            compute_raw_max=can_fold_quant_stat,
            fold_quant_scale=can_fold_quant_stat,
        )
        metrics.kernel_launch_count += launches
        hbm_bytes += metrics.input_bytes
        l2_source = "persistent_reduction"
    else:
        metrics.l2_norm = 0.0
        metrics.clip_scale = clip_scale_arg

    if measure_time and not capturing:
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        metrics.clip_ms = (t1 - t0) * 1000

    # --- Step 2: Prepare DP noise source ---
    noise_std = 0.0
    noise_source = "none"
    use_noise = config.noise_multiplier > 0
    use_stateless_noise = False
    noise_seed_value = 0

    if measure_time and not capturing:
        torch.cuda.synchronize(device)
        t_noise0 = time.perf_counter()

    if use_noise:
        noise_std = config.noise_multiplier * config.clip_norm
        metrics.noise_std = noise_std

        if noise is not None:
            noise_buffer = noise.detach().reshape(-1)
            if not noise_buffer.is_cuda or noise_buffer.device != device:
                raise ValueError("noise must be a CUDA tensor on the same device as flat")
            if noise_buffer.numel() < num_params:
                raise ValueError(
                    f"noise has {noise_buffer.numel()} elements but {num_params} are required"
                )
            if noise_buffer.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                noise_buffer = noise_buffer.float()
            if not noise_buffer.is_contiguous():
                noise_buffer = noise_buffer.contiguous()
            noise_source = "external"
        elif config.stateless_noise:
            if config.noise_seed is None:
                raise ValueError("stateless_noise requires noise_seed")
            noise_buffer = flat
            use_stateless_noise = True
            noise_seed_value = int(config.noise_seed)
            noise_source = "stateless"
        elif config.noise_seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(config.noise_seed)
            noise_buffer = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
            noise_source = "seeded"
        else:
            noise_buffer = torch.randn(num_params, device=device, dtype=torch.float32)
            noise_source = "random"
    else:
        noise_buffer = flat

    # Fix: report 0 noise_bytes when noise is disabled or generated statelessly
    metrics.noise_bytes = (
        0 if (not use_noise or use_stateless_noise) else num_params * noise_buffer.element_size()
    )
    metrics.noise_source = noise_source

    if measure_time and not capturing:
        torch.cuda.synchronize(device)
        t_noise1 = time.perf_counter()
        metrics.noise_ms = (t_noise1 - t_noise0) * 1000

    # --- Step 3: Global quantization statistics (only if needed; zero CPU sync) ---
    use_device_quant = False
    quant_scale_arg = 1.0
    quant_inv_scale_arg = 1.0
    quant_active_arg = 0.0
    chunk_quant_scales: List[float] = []

    if use_quant:
        if num_params == 0:
            metrics.quant_stat_source = "empty"
        elif use_fixed_quant_scale:
            quant_scale_arg = float(config.fixed_quant_scale)
            quant_inv_scale_arg = 1.0 / quant_scale_arg
            quant_active_arg = 1.0
            metrics.quant_abs_max = quant_scale_arg * qmax_val
            metrics.quant_scale = quant_scale_arg
            metrics.quant_stat_source = "fixed_scale"
        elif use_per_group_quant:
            metrics.quant_stat_source = f"per_group_{quant_group_size}"
        elif use_chunk_quant_scale:
            metrics.quant_stat_source = "chunk_abs_max"
        elif can_fold_quant_stat:
            use_device_quant = True
            metrics.quant_stat_source = "l2_abs_max"
        else:
            use_device_quant = True
            if measure_time and not capturing:
                torch.cuda.synchronize(device)
                t_stat0 = time.perf_counter()
            launches = _launch_transformed_abs_max_device(
                flat,
                noise_buffer,
                ws,
                n_elements=num_params,
                clip_scale_arg=clip_scale_arg,
                client_weight=config.client_weight,
                noise_std=noise_std,
                qmax_val=float(qmax_val),
                base_offset=0,
                use_device_clip=use_device_clip,
                stateless_noise=use_stateless_noise,
                noise_seed=noise_seed_value,
                rng_rounds=config.rng_rounds,
            )
            metrics.kernel_launch_count += launches
            metrics.quant_stat_source = "transformed_abs_max"
            hbm_bytes += metrics.input_bytes + metrics.noise_bytes
            if measure_time and not capturing:
                torch.cuda.synchronize(device)
                t_stat1 = time.perf_counter()
                metrics.quant_stat_ms = (t_stat1 - t_stat0) * 1000

    if measure_time and not capturing:
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()

    # --- Step 4: Output buffer & optional per-group scales buffer ---
    if packed_out is None:
        packed = torch.empty(out_storage_numel, dtype=out_dtype, device=device)
    else:
        if not packed_out.is_cuda or packed_out.device != device:
            raise ValueError("packed_out must be a CUDA tensor on the same device as flat")
        if packed_out.dtype != out_dtype:
            raise ValueError(
                f"packed_out must have dtype {out_dtype} for {out_format}, got {packed_out.dtype}"
            )
        if not packed_out.is_contiguous():
            raise ValueError("packed_out must be contiguous")
        if packed_out.numel() != out_storage_numel:
            raise ValueError(
                f"packed_out has {packed_out.numel()} elements but {out_storage_numel} are required"
            )
        packed = packed_out.reshape(-1)

    num_groups = triton.cdiv(total_slots, quant_group_size) if use_per_group_quant else 0
    group_scales_tensor: Optional[torch.Tensor] = None
    if use_per_group_quant:
        if group_scales_out is None:
            group_scales_tensor = torch.empty(num_groups, dtype=torch.float32, device=device)
        else:
            if not group_scales_out.is_cuda or group_scales_out.device != device:
                raise ValueError("group_scales_out must be a CUDA tensor on the same device as flat")
            if group_scales_out.dtype != torch.float32:
                raise ValueError(f"group_scales_out must be float32, got {group_scales_out.dtype}")
            if not group_scales_out.is_contiguous():
                raise ValueError("group_scales_out must be contiguous")
            if group_scales_out.numel() < num_groups:
                raise ValueError(
                    f"group_scales_out has {group_scales_out.numel()} entries, need {num_groups}"
                )
            group_scales_tensor = group_scales_out.reshape(-1)[:num_groups]
        group_scales_ptr = group_scales_tensor
    else:
        # Dummy pointer (never dereferenced when QUANT_GROUP_SIZE == 0)
        group_scales_ptr = ws.stats_buf

    # --- Step 5: Non-persistent 1-CTA-per-4096-Super-Tile Fused Pack Kernel ---
    chunk_count = 0
    post_t2_quant_stat_ms = 0.0
    did = _dtype_id(flat.dtype)

    if total_slots > 0:
        if num_params > 0:
            chunk_size = config.chunk_size or total_slots
            for base_offset in range(0, total_slots, chunk_size):
                chunk_elems = min(chunk_size, total_slots - base_offset)
                chunk_end = base_offset + chunk_elems
                chunk_count += 1

                chunk_use_dev_quant = use_device_quant
                if use_chunk_quant_scale and base_offset < num_params:
                    chunk_params = min(chunk_elems, num_params - base_offset)
                    if measure_time and not capturing:
                        torch.cuda.synchronize(device)
                        t_cs0 = time.perf_counter()
                    launches = _launch_transformed_abs_max_device(
                        flat,
                        noise_buffer,
                        ws,
                        n_elements=chunk_params,
                        clip_scale_arg=clip_scale_arg,
                        client_weight=config.client_weight,
                        noise_std=noise_std,
                        qmax_val=float(qmax_val),
                        base_offset=base_offset,
                        use_device_clip=use_device_clip,
                        stateless_noise=use_stateless_noise,
                        noise_seed=noise_seed_value,
                        rng_rounds=config.rng_rounds,
                    )
                    metrics.kernel_launch_count += launches
                    hbm_bytes += chunk_params * flat.element_size() + (
                        0 if (not use_noise or use_stateless_noise) else chunk_params * noise_buffer.element_size()
                    )
                    chunk_use_dev_quant = True
                    if measure_time and not capturing:
                        torch.cuda.synchronize(device)
                        t_cs1 = time.perf_counter()
                        cs_ms = (t_cs1 - t_cs0) * 1000
                        metrics.quant_stat_ms += cs_ms
                        post_t2_quant_stat_ms += cs_ms
                    if should_sync_stats:
                        cvals = ws.stats_buf[2:4].cpu().tolist()
                        chunk_quant_scales.append(float(cvals[1]))
                        metrics.quant_abs_max = max(metrics.quant_abs_max, float(cvals[0]))
                elif use_chunk_quant_scale:
                    chunk_use_dev_quant = False
                    if should_sync_stats:
                        chunk_quant_scales.append(1.0)

                first_tile = base_offset // RANDN4X_SUPER_TILE
                last_tile = (chunk_end + RANDN4X_SUPER_TILE - 1) // RANDN4X_SUPER_TILE
                total_tiles = last_tile - first_tile

                _fused_update_4x_kernel[(total_tiles,)](
                    flat,
                    noise_buffer,
                    packed,
                    ws.stats_buf,
                    group_scales_ptr,
                    clip_scale_arg,
                    float(config.client_weight),
                    float(noise_std),
                    int(noise_seed_value),
                    quant_inv_scale_arg,
                    quant_scale_arg,
                    quant_active_arg,
                    float(qmin),
                    float(qmax_val),
                    num_params,
                    base_offset,
                    chunk_end,
                    0,
                    num_groups,
                    _size_bucket(chunk_elems),
                    did,
                    USE_DEVICE_CLIP=use_device_clip,
                    USE_DEVICE_QUANT=chunk_use_dev_quant,
                    USE_NOISE=use_noise,
                    USE_STATELESS_NOISE=use_stateless_noise,
                    USE_QUANT=use_quant,
                    QUANT_GROUP_SIZE=quant_group_size,
                    OUT_MODE=out_mode,
                    STORE_LOCAL=False,
                    RNG_ROUNDS=config.rng_rounds,
                    SUB_BLOCK=RANDN4X_SUB_BLOCK,
                )
                metrics.kernel_launch_count += 1
        else:
            packed.zero_()
            if group_scales_tensor is not None:
                group_scales_tensor.fill_(1.0)

    out_shape = (
        (bundle_count, slot_capacity // 2) if out_mode == 3 else (bundle_count, slot_capacity)
    )
    packed = packed.reshape(*out_shape)
    metrics.output_bytes = packed.numel() * packed.element_size()
    metrics.output_dtype = str(packed.dtype).replace("torch.", "")
    metrics.output_format = out_format

    group_scales_bytes = (
        group_scales_tensor.numel() * group_scales_tensor.element_size()
        if group_scales_tensor is not None
        else 0
    )
    if num_params > 0:
        hbm_bytes += metrics.input_bytes + metrics.noise_bytes + metrics.output_bytes + group_scales_bytes
    metrics.hbm_bytes = hbm_bytes

    if measure_time and not capturing:
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()
        pack_window_ms = (t3 - t2) * 1000
        metrics.pack_ms = max(0.0, pack_window_ms - post_t2_quant_stat_ms)
        metrics.fused_operator_ms = metrics.quant_stat_ms + metrics.pack_ms
        metrics.total_ms = (t3 - t0) * 1000

    # Single tiny 24-byte D2H read at the end ONLY when syncing metadata (never during CUDA Graph!)
    if should_sync_stats:
        if use_device_clip or use_device_quant:
            s = ws.stats_buf.cpu().tolist()
            if use_device_clip:
                metrics.l2_norm = float(s[0])
                metrics.clip_scale = float(s[1])
            if use_device_quant:
                metrics.quant_abs_max = float(s[2])
                metrics.quant_scale = float(s[3])
        if use_chunk_quant_scale and chunk_quant_scales:
            metrics.quant_scale = max(chunk_quant_scales)
        elif use_per_group_quant and group_scales_tensor is not None and group_scales_tensor.numel() > 0:
            max_gs = float(group_scales_tensor.max().item())
            metrics.quant_scale = max_gs
            metrics.quant_abs_max = max_gs * qmax_val

    if measure_time:
        metadata = metrics.to_dict()
    else:
        metadata = {
            "l2_norm": metrics.l2_norm,
            "clip_scale": metrics.clip_scale,
            "noise_std": metrics.noise_std,
            "noise_bytes": metrics.noise_bytes,
            "noise_source": noise_source,
            "quant_abs_max": metrics.quant_abs_max,
            "quant_scale": metrics.quant_scale,
            "quant_stat_source": metrics.quant_stat_source,
            "kernel_launch_count": metrics.kernel_launch_count,
            "backend": metrics.backend,
            "input_bytes": metrics.input_bytes,
            "input_dtype": metrics.input_dtype,
            "output_bytes": metrics.output_bytes,
            "hbm_bytes": metrics.hbm_bytes,
            "output_dtype": metrics.output_dtype,
            "output_format": metrics.output_format,
            "logical_quantized_payload_bytes": metrics.logical_quantized_payload_bytes,
        }
    metadata.update(
        {
            "l2_source": l2_source,
            "stateless_noise": use_stateless_noise,
            "noise_seed": noise_seed_value if use_stateless_noise else config.noise_seed,
            "fixed_quant_scale": config.fixed_quant_scale,
            "fixed_clip_scale": config.fixed_clip_scale,
            "quant_group_size": config.quant_group_size,
            "group_scales": group_scales_tensor,
            "stats_tensor": ws.stats_buf,
            "chunk_size": config.chunk_size,
            "chunk_count": chunk_count,
            "chunk_quant_scale": config.chunk_quant_scale,
            "chunk_quant_scales": chunk_quant_scales,
            "pack_block_size": config.pack_block_size,
        }
    )

    return FusedUpdateOutput(
        packed_slots=packed,
        bundle_count=bundle_count,
        slot_capacity=slot_capacity,
        num_params=num_params,
        metadata=metadata,
    )


def fused_private_update_triton_v2_stream_to_cpu(
    flat: torch.Tensor,
    config: FusedUpdateConfig,
    bundle_count: int,
    slot_capacity: int = 4096,
    output_dir: Optional[str] = None,
    chunk_size: Optional[int] = None,
    prefix: str = "fpu_chunk",
    keep_cpu_chunks: bool = False,
) -> Dict[str, Any]:
    """Async double-buffered streaming pipeline (Compute || Pinned D2H || DiskWrite).

    Supports native FP16/BF16/FP32 inputs, physical INT4/INT8/INT16 quantized outputs,
    and either fixed_quant_scale or online per-group quantization (quant_group_size).
    Reuses 2 GPU chunk buffers + 2 pinned host buffers across dedicated compute and
    copy CUDA streams to keep the GPU and PCIe link overlapped.
    """
    if not flat.is_cuda:
        raise ValueError("stream_to_cpu expects a CUDA tensor")
    if not config.physical_quantized_output or config.quant_bits not in (4, 8, 16):
        raise ValueError("stream_to_cpu requires physical quantized output with quant_bits in {4, 8, 16}")
    if config.fixed_clip_scale is None:
        raise ValueError("stream_to_cpu requires fixed_clip_scale")
    if config.fixed_quant_scale is None and config.quant_group_size is None:
        raise ValueError("stream_to_cpu requires fixed_quant_scale or quant_group_size")
    if config.chunk_quant_scale:
        raise ValueError("stream_to_cpu does not support chunk_quant_scale")
    if config.noise_multiplier > 0 and (not config.stateless_noise or config.noise_seed is None):
        raise ValueError("stream_to_cpu DP noise requires stateless_noise and noise_seed")

    flat = flat.detach().reshape(-1)
    if flat.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        flat = flat.float()
    if not flat.is_contiguous():
        flat = flat.contiguous()

    device = flat.device
    num_params = flat.numel()
    total_slots = validate_fused_update_args(config, bundle_count, slot_capacity, num_params)
    actual_chunk_size = chunk_size or config.chunk_size or total_slots
    if actual_chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {actual_chunk_size}")
    if config.quant_bits == 4 and (actual_chunk_size % 2 != 0):
        raise ValueError(f"chunk_size must be even for physical int4, got {actual_chunk_size}")
    if config.quant_group_size is not None and (actual_chunk_size % config.quant_group_size != 0):
        raise ValueError(
            f"chunk_size={actual_chunk_size} must be a multiple of "
            f"quant_group_size={config.quant_group_size}"
        )

    out_mode, out_dtype, _, out_format = _resolve_output_spec(config, total_slots)
    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    noise_std = config.noise_multiplier * config.clip_norm
    use_noise = noise_std > 0
    noise_seed = int(config.noise_seed or 0)
    quant_group_size = int(config.quant_group_size) if config.quant_group_size is not None else 0
    use_per_group_quant = quant_group_size > 0
    quant_scale_arg = float(config.fixed_quant_scale) if config.fixed_quant_scale is not None else 1.0
    quant_inv_scale_arg = 1.0 / quant_scale_arg
    qmin = -(2 ** (config.quant_bits - 1))
    qmax_val = 2 ** (config.quant_bits - 1) - 1
    dummy_noise = flat
    ws = FPUWorkspace(device)
    max_pack_ctas = max(1, _get_sm_count(device) * 32)
    did = _dtype_id(flat.dtype)

    chunk_files: List[Dict[str, Any]] = []
    cpu_chunks: List[torch.Tensor] = []
    cuda_times_ms: List[float] = []
    write_times_ms: List[float] = []
    chunk_count = 0
    total_output_bytes = 0

    max_chunk_slots = min(actual_chunk_size, max(total_slots, 1))
    max_chunk_storage = max_chunk_slots // 2 if out_mode == 3 else max_chunk_slots
    max_chunk_groups = triton.cdiv(max_chunk_slots, quant_group_size) if use_per_group_quant else 1

    # Double buffers on GPU + pinned host memory
    gpu_bufs = [
        torch.empty(max_chunk_storage, dtype=out_dtype, device=device),
        torch.empty(max_chunk_storage, dtype=out_dtype, device=device),
    ]
    cpu_pinned_bufs = [
        torch.empty(max_chunk_storage, dtype=out_dtype, pin_memory=True),
        torch.empty(max_chunk_storage, dtype=out_dtype, pin_memory=True),
    ]
    gpu_scale_bufs = [
        torch.empty(max_chunk_groups, dtype=torch.float32, device=device),
        torch.empty(max_chunk_groups, dtype=torch.float32, device=device),
    ]

    # Warmup first chunk to compile/autotune before timing
    warmup_chunks = 0
    if total_slots > 0:
        w_slots = min(actual_chunk_size, total_slots)
        w_tiles = triton.cdiv(w_slots, RANDN4X_SUPER_TILE)
        w_groups = triton.cdiv(w_slots, quant_group_size) if use_per_group_quant else 0
        _fused_update_4x_kernel[(w_tiles,)](
            flat,
            dummy_noise,
            gpu_bufs[0],
            ws.stats_buf,
            gpu_scale_bufs[0],
            float(config.fixed_clip_scale),
            float(config.client_weight),
            float(noise_std),
            noise_seed,
            quant_inv_scale_arg,
            quant_scale_arg,
            1.0,
            float(qmin),
            float(qmax_val),
            num_params,
            0,
            w_slots,
            0,
            w_groups,
            _size_bucket(w_slots),
            did,
            USE_DEVICE_CLIP=False,
            USE_DEVICE_QUANT=False,
            USE_NOISE=use_noise,
            USE_STATELESS_NOISE=use_noise,
            USE_QUANT=True,
            QUANT_GROUP_SIZE=quant_group_size,
            OUT_MODE=out_mode,
            STORE_LOCAL=True,
            RNG_ROUNDS=config.rng_rounds,
            SUB_BLOCK=RANDN4X_SUB_BLOCK,
        )
        torch.cuda.synchronize(device)
        warmup_chunks = 1

    compute_stream = torch.cuda.Stream(device=device)
    copy_stream = torch.cuda.Stream(device=device)

    # Track per-slot in-flight state for 2-deep pipeline
    pending_slots: List[Optional[Dict[str, Any]]] = [None, None]
    io_futures: List[Tuple[Future[float], Dict[str, Any]]] = []

    def _write_bytes_to_disk(arr_copy: torch.Tensor, path: Path) -> float:
        t_w0 = time.perf_counter()
        arr_copy.numpy().tofile(str(path))
        return (time.perf_counter() - t_w0) * 1000

    def _drain_slot(slot_idx: int, executor: Optional[ThreadPoolExecutor]) -> None:
        info = pending_slots[slot_idx]
        if info is None:
            return
        info["copy_done"].synchronize()
        cuda_times_ms.append(float(info["start_ev"].elapsed_time(info["end_ev"])))

        storage_len = info["storage_len"]
        pinned_view = cpu_pinned_bufs[slot_idx][:storage_len]
        write_path = info["write_path"]

        if keep_cpu_chunks or write_path is not None:
            # Clone out of reusable pinned slot so GPU can immediately overwrite it
            t_c0 = time.perf_counter()
            cpu_copy = pinned_view.clone()
            clone_ms = (time.perf_counter() - t_c0) * 1000
            if keep_cpu_chunks:
                cpu_chunks.append(cpu_copy)
            if write_path is not None and executor is not None:
                fut = executor.submit(_write_bytes_to_disk, cpu_copy, write_path)
                io_futures.append((fut, {"clone_ms": clone_ms}))
            else:
                write_times_ms.append(clone_ms)
        else:
            write_times_ms.append(0.0)

        pending_slots[slot_idx] = None

    stream_start = time.perf_counter()
    executor: Optional[ThreadPoolExecutor] = (
        ThreadPoolExecutor(max_workers=2) if out_path is not None else None
    )
    try:
        for base_offset in range(0, total_slots, actual_chunk_size):
            slot = chunk_count & 1
            # Wait only if this buffer slot is still in-flight from chunk_count - 2
            _drain_slot(slot, executor)

            slots_this_chunk = min(actual_chunk_size, total_slots - base_offset)
            storage_len = slots_this_chunk // 2 if out_mode == 3 else slots_this_chunk
            chunk_end = base_offset + slots_this_chunk
            first_tile = base_offset // RANDN4X_SUPER_TILE
            last_tile = (chunk_end + RANDN4X_SUPER_TILE - 1) // RANDN4X_SUPER_TILE
            total_tiles = last_tile - first_tile
            chunk_groups = triton.cdiv(slots_this_chunk, quant_group_size) if use_per_group_quant else 0
            group_base = base_offset // quant_group_size if use_per_group_quant else 0

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            copy_done = torch.cuda.Event(enable_timing=False)

            with torch.cuda.stream(compute_stream):
                start_ev.record(compute_stream)
                _fused_update_4x_kernel[(total_tiles,)](
                    flat,
                    dummy_noise,
                    gpu_bufs[slot],
                    ws.stats_buf,
                    gpu_scale_bufs[slot],
                    float(config.fixed_clip_scale),
                    float(config.client_weight),
                    float(noise_std),
                    noise_seed,
                    quant_inv_scale_arg,
                    quant_scale_arg,
                    1.0,
                    float(qmin),
                    float(qmax_val),
                    num_params,
                    base_offset,
                    chunk_end,
                    group_base,
                    chunk_groups,
                    _size_bucket(slots_this_chunk),
                    did,
                    USE_DEVICE_CLIP=False,
                    USE_DEVICE_QUANT=False,
                    USE_NOISE=use_noise,
                    USE_STATELESS_NOISE=use_noise,
                    USE_QUANT=True,
                    QUANT_GROUP_SIZE=quant_group_size,
                    OUT_MODE=out_mode,
                    STORE_LOCAL=True,
                    RNG_ROUNDS=config.rng_rounds,
                    SUB_BLOCK=RANDN4X_SUB_BLOCK,
                )
                end_ev.record(compute_stream)

            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(end_ev)
                cpu_pinned_bufs[slot][:storage_len].copy_(
                    gpu_bufs[slot][:storage_len], non_blocking=True
                )
                copy_done.record(copy_stream)

            write_path = (
                out_path / f"{prefix}_{chunk_count:06d}.bin" if out_path is not None else None
            )
            chunk_bytes = storage_len * gpu_bufs[slot].element_size()
            total_output_bytes += chunk_bytes
            chunk_files.append(
                {
                    "index": chunk_count,
                    "base_offset": base_offset,
                    "num_slots": slots_this_chunk,
                    "bytes": chunk_bytes,
                    "path": str(write_path) if write_path is not None else "",
                }
            )
            pending_slots[slot] = {
                "start_ev": start_ev,
                "end_ev": end_ev,
                "copy_done": copy_done,
                "storage_len": storage_len,
                "write_path": write_path,
            }
            chunk_count += 1

        # Drain remaining in-flight slots in submission order
        for idx in (chunk_count & 1, (chunk_count + 1) & 1):
            _drain_slot(idx, executor)

        for fut, meta in io_futures:
            write_times_ms.append(meta["clone_ms"] + float(fut.result()))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    total_wall_ms = (time.perf_counter() - stream_start) * 1000
    cuda_total_ms = float(sum(cuda_times_ms))
    write_total_ms = float(sum(write_times_ms))
    metadata: Dict[str, Any] = {
        "backend": "triton_v2_stream_to_cpu",
        "num_params": num_params,
        "bundle_count": bundle_count,
        "slot_capacity": slot_capacity,
        "total_slots": total_slots,
        "chunk_size": actual_chunk_size,
        "chunk_count": chunk_count,
        "warmup_chunks": warmup_chunks,
        "chunk_files": chunk_files,
        "kept_cpu_chunks": keep_cpu_chunks,
        "output_dir": str(out_path) if out_path is not None else "",
        "output_dtype": str(out_dtype).replace("torch.", ""),
        "output_format": f"{out_format}_stream",
        "output_bytes": total_output_bytes,
        "input_bytes": flat.numel() * flat.element_size(),
        "input_dtype": str(flat.dtype).replace("torch.", ""),
        "compression_ratio": (flat.numel() * flat.element_size()) / max(total_output_bytes, 1),
        "noise_source": "stateless" if use_noise else "none",
        "noise_bytes": 0,
        "noise_seed": noise_seed if use_noise else None,
        "noise_std": noise_std,
        "quant_stat_source": f"per_group_{quant_group_size}" if use_per_group_quant else "fixed_scale",
        "quant_stat_ms": 0.0,
        "quant_scale": quant_scale_arg,
        "quant_group_size": config.quant_group_size,
        "fixed_clip_scale": float(config.fixed_clip_scale),
        "pack_block_size": config.pack_block_size,
        "cuda_total_ms": cuda_total_ms,
        "cuda_mean_ms": cuda_total_ms / max(chunk_count, 1),
        "write_total_ms": write_total_ms,
        "wall_total_ms": total_wall_ms,
        "kernel_launch_count": chunk_count,
        "cuda_times_ms": cuda_times_ms,
        "write_times_ms": write_times_ms,
        "cpu_chunks": cpu_chunks,
    }

    if out_path is not None:
        metadata_path = out_path / f"{prefix}_metadata.json"
        serializable = dict(metadata)
        serializable.pop("cpu_chunks", None)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
        metadata["metadata_path"] = str(metadata_path)

    return metadata
