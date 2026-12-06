"""
GPU-Accelerated Additive RNS-CKKS CUDA C++ Extension (N=8192, slots=4096)
=========================================================================

面向联邦学习（FedAvg / HE-FL）的轻量级全 GPU 同态加密内核封装，直接零拷贝衔接
`-FPU` 算子输出的 `[B, 4096]` 槽位张量：

    GPU 梯度 -> FPU 融合打包 [B, 4096]
             -> GPUCKKSContext.encrypt()  (cuFFT IFFT + 64KB SMEM NTT + 核内 Philox RLWE)
             -> GPUCKKSContext.add()      (多客户端密文同态模加)
             -> GPUCKKSContext.decrypt()  (NTT 解密 + 64KB SMEM INTT + 2-Prime CRT + cuFFT FFT)
             -> 聚合后浮点更新 [B, 4096]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

POLY_N = 8192
LOG_N = 13
SLOTS = POLY_N // 2  # 4096，与 FPU 默认 slot_capacity 精确对齐

# 与 ckks_params.cuh 严格一致的两个 60-bit NTT 友好素数（log2 Q ≈ 120, >128-bit 安全）
DEFAULT_PRIMES: Tuple[int, int] = (
    1152921504606830593,  # q0 = 0x0fffffffffffc001 (q0 ≡ 1 mod 16384)
    1152921504606748673,  # q1 = 0x0ffffffffffe8001 (q1 ≡ 1 mod 16384)
)
DEFAULT_PRIMITIVE_2N_ROOTS: Tuple[int, int] = (
    527760526715669589,   # psi_0: psi_0^8192 ≡ -1 (mod q0)
    609248293264176271,   # psi_1: psi_1^8192 ≡ -1 (mod q1)
)

_EXT_CACHE: Optional[Any] = None


def _bit_reverse(x: int, bits: int) -> int:
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def _u64_to_i64(val: int) -> int:
    """将无符号 64-bit 整数按二进制补码原样转为 signed int64（供 PyTorch torch.int64 承载）。"""
    val &= (1 << 64) - 1
    return val - (1 << 64) if val >= (1 << 63) else val


def _shoup_const(w: int, q: int) -> int:
    """预计算 Harvey/Shoup 常数 floor(w * 2^64 / q)。"""
    return (w << 64) // q


def _barrett_mu_60(q: int) -> int:
    """预计算 60-bit Barrett 常数 floor(2^120 / q)。"""
    return (1 << 120) // q


def load_cuda_ckks_extension(verbose: bool = False) -> Any:
    """按需 JIT 编译并缓存 `ckks_ops.cu` CUDA C++ 扩展。"""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    from torch.utils.cpp_extension import load

    src_dir = Path(__file__).resolve().parent
    _EXT_CACHE = load(
        name="fpu_gpu_ckks_ext",
        sources=[str(src_dir / "ckks_ops.cu")],
        extra_include_paths=[str(src_dir)],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-lineinfo",
        ],
        verbose=verbose,
    )
    return _EXT_CACHE


@dataclass
class CKKSKeyPair:
    """NTT 域存储的 RLWE 密钥对（私钥 sk 与公钥 pk0, pk1 均在 GPU 上）。"""

    sk_ntt: torch.Tensor   # [L, N] int64 (uint64 storage)
    pk0_ntt: torch.Tensor  # [L, N] int64
    pk1_ntt: torch.Tensor  # [L, N] int64


@dataclass
class CKKSCiphertext:
    """NTT 域存储的批量 RNS-CKKS 密文，对应 B 个 4096 槽位 bundle。"""

    c0_ntt: torch.Tensor   # [B, L, N] int64 (uint64 storage)
    c1_ntt: torch.Tensor   # [B, L, N] int64
    scale: float
    num_bundles: int
    slots: int = SLOTS

    @property
    def nbytes(self) -> int:
        return int(self.c0_ntt.numel() * 8 + self.c1_ntt.numel() * 8)


class GPUCKKSContext:
    """全 GPU 加法同态 RNS-CKKS 上下文（N=8192, slots=4096, 2×60-bit RNS 素数）。

    典型用法（与 FPU v0.2.0 零拷贝对接）：
        >>> ctx = GPUCKKSContext(scale=2**40, device="cuda")
        >>> keys = ctx.keygen(seed=2026)
        >>> ct1 = ctx.encrypt(fpu_out1.packed_slots, keys, seed=1)
        >>> ct2 = ctx.encrypt(fpu_out2.packed_slots, keys, seed=2)
        >>> agg_ct = ctx.add([ct1, ct2])
        >>> agg_slots = ctx.decrypt(agg_ct, keys)  # [B, 4096] float32，全程驻留 GPU！
    """

    def __init__(
        self,
        scale: float = float(1 << 40),
        device: str | torch.device = "cuda",
        verbose_build: bool = False,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"GPUCKKSContext requires a CUDA device, got {self.device}")
        self.scale = float(scale)
        self.primes_py = DEFAULT_PRIMES
        self.num_primes = len(self.primes_py)
        self.q0, self.q1 = self.primes_py
        self.mu_py = tuple(_barrett_mu_60(q) for q in self.primes_py)
        self.q0_inv_mod_q1 = pow(self.q0, -1, self.q1)

        self.ext = load_cuda_ckks_extension(verbose=verbose_build)
        self._init_tables()

    def _init_tables(self) -> None:
        """预计算位反转 NTT/INTT Shoup 旋转因子表和 CKKS 扭转因子表，一次性驻留 GPU。"""
        psi_br_rows: List[List[int]] = []
        psi_shoup_rows: List[List[int]] = []
        inv_psi_br_rows: List[List[int]] = []
        inv_psi_shoup_rows: List[List[int]] = []
        inv_n_list: List[int] = []
        inv_n_shoup_list: List[int] = []

        for q, psi in zip(self.primes_py, DEFAULT_PRIMITIVE_2N_ROOTS):
            inv_psi = pow(psi, -1, q)
            psi_br = [pow(psi, _bit_reverse(i, LOG_N), q) for i in range(POLY_N)]
            inv_psi_br = [pow(inv_psi, _bit_reverse(i, LOG_N), q) for i in range(POLY_N)]
            psi_br_rows.append([_u64_to_i64(w) for w in psi_br])
            psi_shoup_rows.append([_u64_to_i64(_shoup_const(w, q)) for w in psi_br])
            inv_psi_br_rows.append([_u64_to_i64(w) for w in inv_psi_br])
            inv_psi_shoup_rows.append([_u64_to_i64(_shoup_const(w, q)) for w in inv_psi_br])

            inv_n = pow(POLY_N, -1, q)
            inv_n_list.append(_u64_to_i64(inv_n))
            inv_n_shoup_list.append(_u64_to_i64(_shoup_const(inv_n, q)))

        i64_opts = dict(dtype=torch.int64, device=self.device)
        self.primes = torch.tensor([_u64_to_i64(q) for q in self.primes_py], **i64_opts)
        self.barrett_mu = torch.tensor([_u64_to_i64(m) for m in self.mu_py], **i64_opts)
        self.psi_br = torch.tensor(psi_br_rows, **i64_opts).contiguous()
        self.psi_shoup_br = torch.tensor(psi_shoup_rows, **i64_opts).contiguous()
        self.inv_psi_br = torch.tensor(inv_psi_br_rows, **i64_opts).contiguous()
        self.inv_psi_shoup_br = torch.tensor(inv_psi_shoup_rows, **i64_opts).contiguous()
        self.inv_n_mod_q = torch.tensor(inv_n_list, **i64_opts).contiguous()
        self.inv_n_shoup = torch.tensor(inv_n_shoup_list, **i64_opts).contiguous()

        # CKKS 扭转因子表：cos(pi * n / N), sin(pi * n / N) (FP64 保证 40+ bit 编码精度)
        angles = torch.arange(POLY_N, dtype=torch.float64, device=self.device) * (math.pi / POLY_N)
        self.twist_cos = torch.cos(angles).contiguous()
        self.twist_sin = torch.sin(angles).contiguous()

    # ------------------------------------------------------------------------
    # 底层 NTT / INTT 封装（就地修改 [B, L, N] 张量）
    # ------------------------------------------------------------------------

    def forward_ntt_(self, poly_rns: torch.Tensor) -> torch.Tensor:
        self.ext.forward_ntt_inplace(poly_rns, self.psi_br, self.psi_shoup_br, self.primes)
        return poly_rns

    def inverse_ntt_(self, poly_ntt: torch.Tensor) -> torch.Tensor:
        self.ext.inverse_ntt_inplace(
            poly_ntt,
            self.inv_psi_br,
            self.inv_psi_shoup_br,
            self.primes,
            self.inv_n_mod_q,
            self.inv_n_shoup,
        )
        return poly_ntt

    # ------------------------------------------------------------------------
    # 密钥生成 / 编码 / 加密 / 同态加法 / 解密
    # ------------------------------------------------------------------------

    def keygen(self, seed: int = 2026) -> CKKSKeyPair:
        """在 GPU 上生成 RLWE 密钥对（私钥 sk、公钥 pk0/pk1 均常驻 NTT 域）。"""
        sk_rns, e_rns, a_ntt = self.ext.rlwe_sample_keygen(self.primes, int(seed))
        self.forward_ntt_(sk_rns)
        self.forward_ntt_(e_rns)
        sk_ntt = sk_rns.squeeze(0).contiguous()
        e_ntt = e_rns.squeeze(0).contiguous()
        a_ntt_2d = a_ntt.squeeze(0).contiguous()
        pk0_ntt, pk1_ntt = self.ext.rlwe_keygen_pk_ntt(
            sk_ntt, e_ntt, a_ntt_2d, self.primes, self.barrett_mu
        )
        return CKKSKeyPair(sk_ntt=sk_ntt, pk0_ntt=pk0_ntt, pk1_ntt=pk1_ntt)

    def _encode_rns(self, slots: torch.Tensor, scale: Optional[float] = None) -> torch.Tensor:
        """将 [B, 4096] 实数槽位编码为系数域 RNS 整数多项式 m_rns [B, L, 8192]（尚未做 NTT）。"""
        if slots.dim() != 2 or slots.size(1) != SLOTS:
            raise ValueError(f"Expected slots tensor of shape [B, {SLOTS}], got {tuple(slots.shape)}")
        slots_gpu = slots.to(device=self.device, dtype=torch.float64, non_blocking=True)
        # 构造共轭对称频谱 Z[k] = z_k, Z[N-1-k] = z_k（实数槽位下共轭等于自身）
        spectrum = torch.cat([slots_gpu, torch.flip(slots_gpu, dims=[1])], dim=1)
        # 调用 NVIDIA cuFFT 做批量 N=8192 IFFT（输出 complex128，零 CPU 拷贝）
        ifft_out = torch.fft.ifft(spectrum, dim=1).contiguous()
        eff_scale = self.scale if scale is None else float(scale)
        return self.ext.ckks_encode_post_ifft(
            ifft_out, self.twist_cos, self.twist_sin, self.primes, eff_scale
        )

    def encode(self, slots: torch.Tensor, scale: Optional[float] = None) -> torch.Tensor:
        """将 [B, 4096] 实数槽位编码并变换为 NTT 域明文 [B, L, 8192]（保留独立调用接口）。"""
        m_rns = self._encode_rns(slots, scale=scale)
        return self.forward_ntt_(m_rns)

    def encrypt(
        self,
        slots: torch.Tensor,
        keys: CKKSKeyPair,
        seed: int = 1,
        scale: Optional[float] = None,
    ) -> CKKSCiphertext:
        """全 GPU 端到端 CKKS 编码 + RLWE 加密（3-NTT 线性融合版）：
        利用 NTT 线性性 c0 = T(u)*pk0 + T(m + e0)，在系数域就地把 e0 累加到 m_rns，
        仅需对 (m+e0, u, e1) 执行 3 次正向 NTT，且省去整块 e0_rns 显存分配。
        """
        eff_scale = self.scale if scale is None else float(scale)
        # 1. 编码到系数域 RNS 多项式 m_rns [B, L, 8192]
        me0_rns = self._encode_rns(slots, scale=eff_scale)
        batch_size = int(me0_rns.size(0))

        # 2. 核内 Philox 采样 (u, e0, e1)，并就地把 e0 加到 me0_rns -> (m + e0) mod q_l
        u_rns, e1_rns = self.ext.rlwe_sample_encrypt_add_e0(
            me0_rns, self.primes, int(seed)
        )

        # 3. 仅做 3 次 64KB Shared-Memory 正向 NTT（原为 4 次）
        self.forward_ntt_(me0_rns)
        self.forward_ntt_(u_rns)
        self.forward_ntt_(e1_rns)

        # 4. NTT 域融合计算 c0 = u*pk0 + T(m+e0), c1 = u*pk1 + T(e1)
        c0_ntt, c1_ntt = self.ext.rlwe_encrypt_ntt_fused_3ntt(
            me0_rns,
            u_rns,
            e1_rns,
            keys.pk0_ntt,
            keys.pk1_ntt,
            self.primes,
            self.barrett_mu,
        )
        return CKKSCiphertext(
            c0_ntt=c0_ntt,
            c1_ntt=c1_ntt,
            scale=eff_scale,
            num_bundles=batch_size,
        )

    def add(self, ciphertexts: Sequence[CKKSCiphertext]) -> CKKSCiphertext:
        """多客户端密文同态加法聚合（NTT 域逐通道模加，单核打满 HBM 带宽）。"""
        if not ciphertexts:
            raise ValueError("ciphertexts must be non-empty")
        if len(ciphertexts) == 1:
            ct = ciphertexts[0]
            return CKKSCiphertext(
                c0_ntt=ct.c0_ntt.clone(),
                c1_ntt=ct.c1_ntt.clone(),
                scale=ct.scale,
                num_bundles=ct.num_bundles,
            )
        c0_stack = torch.stack([ct.c0_ntt for ct in ciphertexts], dim=0).contiguous()
        c1_stack = torch.stack([ct.c1_ntt for ct in ciphertexts], dim=0).contiguous()
        c0_out, c1_out = self.ext.rlwe_add_ciphertexts(c0_stack, c1_stack, self.primes)
        return CKKSCiphertext(
            c0_ntt=c0_out,
            c1_ntt=c1_out,
            scale=ciphertexts[0].scale,
            num_bundles=ciphertexts[0].num_bundles,
        )

    def decrypt(
        self,
        ct: CKKSCiphertext,
        keys: CKKSKeyPair,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """全 GPU RLWE 解密 + INTT + 2-素数 Garner CRT + cuFFT 解码，返回 [B, 4096] 实数槽位。"""
        m_ntt = self.ext.rlwe_decrypt_ntt(
            ct.c0_ntt, ct.c1_ntt, keys.sk_ntt, self.primes, self.barrett_mu
        )
        m_rns = self.inverse_ntt_(m_ntt)
        fft_in = self.ext.ckks_crt2_pre_fft_twist(
            m_rns,
            self.twist_cos,
            self.twist_sin,
            _u64_to_i64(self.q0),
            _u64_to_i64(self.q1),
            _u64_to_i64(self.mu_py[1]),
            _u64_to_i64(self.q0_inv_mod_q1),
            1.0 / ct.scale,
        )
        spectrum = torch.fft.fft(fft_in, dim=1)
        slots_f64 = spectrum[:, :SLOTS].real
        return slots_f64.to(dtype=out_dtype)


__all__ = [
    "POLY_N",
    "LOG_N",
    "SLOTS",
    "DEFAULT_PRIMES",
    "DEFAULT_PRIMITIVE_2N_ROOTS",
    "CKKSKeyPair",
    "CKKSCiphertext",
    "GPUCKKSContext",
    "load_cuda_ckks_extension",
]
