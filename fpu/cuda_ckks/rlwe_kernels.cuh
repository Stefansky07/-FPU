#pragma once
/**
 * ============================================================================
 * rlwe_kernels.cuh — RLWE KeyGen / Encrypt / Homomorphic Add / Decrypt & CKKS 编解码核
 * ============================================================================
 *
 * 与 ntt_kernels.cuh 配合，构成完整的全 GPU 加法同态 CKKS 流水线：
 *
 *   [Encode]  FPU slots [B, 4096]
 *             --共轭对称展开 + cuFFT IFFT--> ifft_out [B, 8192] (complex128)
 *             --ckks_encode_post_ifft_rns_kernel--> m_rns [B, L, 8192] (uint64)
 *             --forward_ntt_8192_smem_kernel--> m_ntt [B, L, 8192]
 *
 *   [Encrypt] 核内 Philox 采样 u (三元), e0, e1 (CBD21) -> forward_ntt
 *             --rlwe_encrypt_ntt_fused_kernel--> c0, c1 [B, L, 8192]
 *
 *   [Add]     K 个客户端密文 (c0_k, c1_k)
 *             --rlwe_add_ciphertexts_kernel--> agg_c0, agg_c1 [B, L, 8192]
 *
 *   [Decrypt] agg_c0, agg_c1 + sk_ntt
 *             --rlwe_decrypt_ntt_kernel--> m_ntt [B, L, 8192]
 *             --inverse_ntt_8192_smem_kernel--> m_rns [B, L, 8192]
 *             --ckks_crt2_pre_fft_twist_kernel--> twisted [B, 8192] (complex128)
 *             --cuFFT FFT 取前 4096 实部--> 聚合浮点更新 [B, 4096]
 */

#include <stdint.h>
#include <math.h>
#include <cuda_runtime.h>
#include "ckks_params.cuh"

namespace gpu_ckks {

// ============================================================================
// 1. CKKS 编码后端核：逆旋转因子 e^{-i*pi*n/N} + 取实部 + 乘 scale 取整 + RNS 投影
// ============================================================================

/**
 * 将 cuFFT 算出的 IFFT 复数结果转换为 RNS 整数多项式 m[b, l, n] ∈ [0, q_l)。
 *
 * 数学推导（与 PyTorch / cuFFT 符号约定严格对齐：fft 用 -i，ifft 用 +i）：
 *   定义本原 2N 次单位根 ζ_j = e^{-i*pi*(2j+1)/N}，满足 ζ_{N-1-k} = conj(ζ_k)。
 *   对实系数多项式 m(X) 求值：
 *     Z[j] = sum_n m_n * ζ_j^n = FFT( m_n * e^{-i*pi*n/N} )[j]
 *   反向编码（Encode）：先对共轭对称槽位频谱 Z 做 cuFFT IFFT：
 *     X[n] = IFFT(Z)[n] = (1/N) * sum_j Z[j] * e^{+i*2*pi*j*n/N} = m_n * e^{-i*pi*n/N}
 *   因此只需乘以 e^{+i*pi*n/N} = cos(pi*n/N) + i*sin(pi*n/N) 即可还原实多项式：
 *     m_n = Re(X[n] * (cos + i*sin)) = X.x * cos - X.y * sin
 *   虚部因共轭对称严格抵消为 0，实部乘缩放因子 scale (如 2^40) 取整并模 q_l 即得 RNS 明文！
 *
 * 说明：ifft_out 以 interleaved double2 格式存储（即 PyTorch complex128 内存布局）。
 */
__global__ void ckks_encode_post_ifft_rns_kernel(
    const double2* __restrict__ ifft_out,   // [B, N] complex128
    const double* __restrict__ twist_cos,   // [N] cos(pi * n / N)
    const double* __restrict__ twist_sin,   // [N] sin(pi * n / N)
    uint64_t* __restrict__ m_rns,           // [B, L, N] uint64
    const uint64_t* __restrict__ primes,    // [L]
    int batch_size,
    int num_primes,
    double scale
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const double2 z = ifft_out[idx];
    const double c = twist_cos[n];
    const double s = twist_sin[n];

    // Re(z * (cos + i*sin)) = z.x * cos - z.y * sin
    const double real_val = z.x * c - z.y * s;
    const double scaled = real_val * scale;

    // 注意：当 |scaled| < 2^62 时可直接走精确 int64_t；
    // 这里同时兼容绝对值略超 int64 的极端情况（通过 128-bit 整数投影），确保稳健性。
    const double abs_val = fabs(scaled);
    const bool neg = (scaled < 0.0);

    // 常规路径：|scaled| < 2^62（覆盖所有正常联邦学习更新，单指令 llrint）
    if (abs_val < 4.611686018427388e18) {
        int64_t m_int = llrint(scaled);
        for (int l = 0; l < num_primes; ++l) {
            const uint64_t q = primes[l];
            const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
            m_rns[out_idx] = signed_to_mod(m_int, q);
        }
    } else {
        // 极端大值兜底路径：通过 unsigned __int128 精确取模
        unsigned __int128 mag = static_cast<unsigned __int128>(rint(abs_val));
        for (int l = 0; l < num_primes; ++l) {
            const uint64_t q = primes[l];
            uint64_t r = static_cast<uint64_t>(mag % q);
            if (neg && r != 0ULL) r = q - r;
            const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
            m_rns[out_idx] = r;
        }
    }
}

// ============================================================================
// 1b. 系数打包核（Coefficient Packing，专用于加法聚合 FedAvg）
//     —— 每密文直接承载 N = 8192 个实数，彻底省去编码 IFFT 与解码 FFT！
// ============================================================================

/**
 * 【系数打包 - 单独编码核】直接将 [B, 8192] 实数缩放取整并投影到 RNS 素数通道：
 *   m_rns[b, l, n] = round(scale * vals[b, n]) mod q_l
 * 支持 float32 / float64 模板直读（零额外 float64 拷贝），无 IFFT、无 complex128 缓冲。
 */
template <typename scalar_t>
__global__ void coeff_encode_rns_kernel(
    const scalar_t* __restrict__ vals,      // [B, N] float32 or float64
    uint64_t* __restrict__ m_rns,           // [B, L, N] uint64
    const uint64_t* __restrict__ primes,    // [L]
    int batch_size,
    int num_primes,
    double scale
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const double scaled = static_cast<double>(vals[idx]) * scale;
    const double abs_val = fabs(scaled);
    const bool neg = (scaled < 0.0);

    if (abs_val < 4.611686018427388e18) {
        const int64_t m_int = llrint(scaled);
        for (int l = 0; l < num_primes; ++l) {
            const uint64_t q = primes[l];
            const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
            m_rns[out_idx] = signed_to_mod(m_int, q);
        }
    } else {
        const unsigned __int128 mag = static_cast<unsigned __int128>(rint(abs_val));
        for (int l = 0; l < num_primes; ++l) {
            const uint64_t q = primes[l];
            uint64_t r = static_cast<uint64_t>(mag % q);
            if (neg && r != 0ULL) r = q - r;
            const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
            m_rns[out_idx] = r;
        }
    }
}

/**
 * 【系数打包 + 3-NTT 超级融合核】单趟读取 [B, 8192] 浮点更新并一步完成：
 *   1. 寄存器内转 FP64、乘共同定点尺度 scale、取整并模 q_l 得到明文系数 m；
 *   2. 核内 Philox-4x32-10 无状态采样三元 u 与 CBD(21) 误差 e0, e1；
 *   3. 寄存器内直接计算 (m + e0) mod q_l，单趟写出 me0_rns / u_rns / e1_rns！
 *
 * 相比旧版 CKKS 槽位 4-NTT 加密：
 *   - 密文数与显存/通信量减半（8192 vs 4096 实数/密文）；
 *   - 彻底省去 cuFFT IFFT、m_rns 中间写回、e0_rns 显存分配与 1 次正向 NTT！
 */
template <typename scalar_t>
__global__ void coeff_encode_sample_encrypt_add_e0_kernel(
    const scalar_t* __restrict__ vals,      // [B, N] float32 or float64
    uint64_t* __restrict__ me0_rns,         // [B, L, N] = (m + e0) mod q_l
    uint64_t* __restrict__ u_rns,           // [B, L, N] = u mod q_l
    uint64_t* __restrict__ e1_rns,          // [B, L, N] = e1 mod q_l
    const uint64_t* __restrict__ primes,    // [L]
    int batch_size,
    int num_primes,
    double scale,
    uint64_t seed
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const double scaled = static_cast<double>(vals[idx]) * scale;
    const double abs_val = fabs(scaled);
    const bool neg = (scaled < 0.0);
    const bool fits_i64 = (abs_val < 4.611686018427388e18);
    const int64_t m_i64 = fits_i64 ? llrint(scaled) : 0LL;
    const unsigned __int128 m_u128 = fits_i64 ? 0 : static_cast<unsigned __int128>(rint(abs_val));

    // 核内 Philox 采样 (u, e0, e1)
    const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    const uint4 r0 = philox4x32_10(make_uint4(static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0x33333333U, 0U), key);
    const uint4 r1 = philox4x32_10(make_uint4(static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0x44444444U, 0U), key);

    const int32_t u_val  = sample_ternary(r0.x);
    const int32_t e0_val = sample_cbd21(r0.y, r0.z);
    const int32_t e1_val = sample_cbd21(r1.x, r1.y);

    for (int l = 0; l < num_primes; ++l) {
        const uint64_t q = primes[l];
        uint64_t m_mod;
        if (fits_i64) {
            m_mod = signed_to_mod(m_i64, q);
        } else {
            m_mod = static_cast<uint64_t>(m_u128 % q);
            if (neg && m_mod != 0ULL) m_mod = q - m_mod;
        }
        const uint64_t e0_mod = signed_to_mod(e0_val, q);
        const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
        me0_rns[out_idx] = add_mod(m_mod, e0_mod, q);
        u_rns[out_idx]   = signed_to_mod(u_val, q);
        e1_rns[out_idx]  = signed_to_mod(e1_val, q);
    }
}

// ============================================================================
// 2. RLWE 密钥生成核（KeyGen）：核内 Philox 采样 sk / e / a + NTT 域构造公钥 pk
// ============================================================================

/**
 * 核内无状态采样密钥多项式：
 *   - sk_rns[l, n] : 三元私钥 s(X) ∈ {-1, 0, +1}（所有素数通道共享同一个整数多项式 s！）
 *   - e_rns[l, n]  : 误差多项式 e(X) ~ CBD(21)（所有素数通道共享同一个整数多项式 e！）
 *   - a_ntt[l, n]  : 均匀随机多项式 a(X) ∈ [0, q_l)（直接在 NTT 域采样，均匀分布在 NTT 下不变！）
 */
__global__ void rlwe_sample_keygen_kernel(
    uint64_t* __restrict__ sk_rns,        // [L, N]
    uint64_t* __restrict__ e_rns,         // [L, N]
    uint64_t* __restrict__ a_ntt,         // [L, N]
    const uint64_t* __restrict__ primes,  // [L]
    int num_primes,
    uint64_t seed
) {
    const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= POLY_N) return;

    const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    // 每个系数调用一次 Philox-4x32-10 得到 4 个独立 32-bit 随机数
    const uint4 r_se = philox4x32_10(make_uint4(static_cast<uint32_t>(n), 0x11111111U, 0U, 0U), key);
    const int32_t s_val = sample_ternary(r_se.x);
    const int32_t e_val = sample_cbd21(r_se.y, r_se.z);

    for (int l = 0; l < num_primes; ++l) {
        const uint64_t q = primes[l];
        const size_t idx = static_cast<size_t>(l) * POLY_N + n;
        sk_rns[idx] = signed_to_mod(s_val, q);
        e_rns[idx]  = signed_to_mod(e_val, q);

        // 对每个 RNS 通道独立生成均匀随机公钥分量 a_ntt[l, n] ∈ [0, q_l)
        const uint4 r_a = philox4x32_10(
            make_uint4(static_cast<uint32_t>(n), 0x22222222U, static_cast<uint32_t>(l), 0U),
            key
        );
        a_ntt[idx] = sample_uniform_mod(r_a.x, r_a.y, q);
    }
}

/**
 * 在 NTT 域组装 RLWE 公钥：
 *   pk0 = (-a * sk + e) mod q_l
 *   pk1 = a
 * 验证：pk0 + pk1 * sk = e（小误差），这就是 RLWE 加密解密正确性的核心恒等式！
 */
__global__ void rlwe_keygen_pk_ntt_kernel(
    const uint64_t* __restrict__ sk_ntt,  // [L, N]
    const uint64_t* __restrict__ e_ntt,   // [L, N]
    const uint64_t* __restrict__ a_ntt,   // [L, N]
    uint64_t* __restrict__ pk0_ntt,       // [L, N]
    uint64_t* __restrict__ pk1_ntt,       // [L, N]
    const uint64_t* __restrict__ primes,  // [L]
    const uint64_t* __restrict__ barrett_mu,  // [L]
    int num_primes
) {
    const size_t total = static_cast<size_t>(num_primes) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int l = static_cast<int>(idx / POLY_N);
    const uint64_t q = primes[l];
    const uint64_t mu = barrett_mu[l];

    const uint64_t a = a_ntt[idx];
    const uint64_t s = sk_ntt[idx];
    const uint64_t e = e_ntt[idx];

    const uint64_t a_s = mul_mod_barrett_60(a, s, q, mu);
    // pk0 = (e - a*s) mod q
    pk0_ntt[idx] = sub_mod(e, a_s, q);
    pk1_ntt[idx] = a;
}

// ============================================================================
// 3. RLWE 加密核：核内批量采样 (u, e0, e1) + NTT 域融合计算 (c0, c1)
// ============================================================================

/**
 * 【3-NTT 线性优化版】核内批量采样 (u, e0, e1)，并直接把 e0 就地累加到明文 m_rns 上：
 *   m_plus_e0[b, l, n] = (m_rns[b, l, n] + e0[b]) mod q_l
 *   u_rns[b, l, n]     = u[b]  mod q_l
 *   e1_rns[b, l, n]    = e1[b] mod q_l
 *
 * 数学依据（NTT 线性性，记 T = ForwardNTT）：
 *   c0 = T(u)*pk0 + T(e0) + T(m) = T(u)*pk0 + T(m + e0)   (mod q_l)
 *
 * 收益：
 *   1. 每批加密的正向 NTT 次数从 4 次（m, u, e0, e1）直接减为 3 次（m+e0, u, e1），省去 25% NTT 算力；
 *   2. 彻底省去整块 e0_rns [B, L, N] 的 HBM 显存分配与读写带宽；
 *   3. 模整数算术下与 4-NTT 版本逐比特完全一致（bit-for-bit identical）。
 */
__global__ void rlwe_sample_encrypt_add_e0_kernel(
    uint64_t* __restrict__ m_rns_inout,   // [B, L, N] 输入 m_rns，就地更新为 (m + e0) mod q_l
    uint64_t* __restrict__ u_rns,         // [B, L, N]
    uint64_t* __restrict__ e1_rns,        // [B, L, N]
    const uint64_t* __restrict__ primes,  // [L]
    int batch_size,
    int num_primes,
    uint64_t seed
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    // 与 rlwe_sample_encrypt_noise_kernel 使用完全一致的 Philox 计数器，确保同 seed 下逐比特等价
    const uint4 r0 = philox4x32_10(make_uint4(static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0x33333333U, 0U), key);
    const uint4 r1 = philox4x32_10(make_uint4(static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0x44444444U, 0U), key);

    const int32_t u_val  = sample_ternary(r0.x);
    const int32_t e0_val = sample_cbd21(r0.y, r0.z);
    const int32_t e1_val = sample_cbd21(r1.x, r1.y);

    for (int l = 0; l < num_primes; ++l) {
        const uint64_t q = primes[l];
        const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
        const uint64_t e0_mod = signed_to_mod(e0_val, q);
        m_rns_inout[out_idx] = add_mod(m_rns_inout[out_idx], e0_mod, q);
        u_rns[out_idx]       = signed_to_mod(u_val, q);
        e1_rns[out_idx]      = signed_to_mod(e1_val, q);
    }
}

/**
 * 【3-NTT 融合加密核】在 NTT 域直接计算密文 (c0, c1)：
 *   c0 = (u_ntt * pk0_ntt + me0_ntt) mod q_l   （其中 me0_ntt = T(m + e0)）
 *   c1 = (u_ntt * pk1_ntt + e1_ntt)  mod q_l
 * 相比 4-NTT 版同时省去一次 e0_ntt 显存读与一次模加指令。
 */
__global__ void rlwe_encrypt_ntt_fused_3ntt_kernel(
    const uint64_t* __restrict__ me0_ntt,     // [B, L, N] = NTT(m + e0)
    const uint64_t* __restrict__ u_ntt,       // [B, L, N] = NTT(u)
    const uint64_t* __restrict__ e1_ntt,      // [B, L, N] = NTT(e1)
    const uint64_t* __restrict__ pk0_ntt,     // [L, N]
    const uint64_t* __restrict__ pk1_ntt,     // [L, N]
    uint64_t* __restrict__ c0_ntt,            // [B, L, N]
    uint64_t* __restrict__ c1_ntt,            // [B, L, N]
    const uint64_t* __restrict__ primes,      // [L]
    const uint64_t* __restrict__ barrett_mu,  // [L]
    int batch_size,
    int num_primes
) {
    const size_t total = static_cast<size_t>(batch_size) * num_primes * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t ln_size = static_cast<size_t>(num_primes) * POLY_N;
    const size_t pk_idx = idx % ln_size;
    const int l = static_cast<int>(pk_idx / POLY_N);

    const uint64_t q = primes[l];
    const uint64_t mu = barrett_mu[l];

    const uint64_t u   = u_ntt[idx];
    const uint64_t pk0 = pk0_ntt[pk_idx];
    const uint64_t pk1 = pk1_ntt[pk_idx];

    const uint64_t upk0 = mul_mod_barrett_60(u, pk0, q, mu);
    const uint64_t upk1 = mul_mod_barrett_60(u, pk1, q, mu);

    c0_ntt[idx] = add_mod(upk0, me0_ntt[idx], q);
    c1_ntt[idx] = add_mod(upk1, e1_ntt[idx], q);
}

/**
 * 【参考 4-NTT 版】为整批 B 个密文并行采样加密随机多项式 (u, e0, e1)。
 * 保留用于与 3-NTT 版本做逐比特等价校验或独立的 NTT 域明文加密。
 */
__global__ void rlwe_sample_encrypt_noise_kernel(
    uint64_t* __restrict__ u_rns,         // [B, L, N]
    uint64_t* __restrict__ e0_rns,        // [B, L, N]
    uint64_t* __restrict__ e1_rns,        // [B, L, N]
    const uint64_t* __restrict__ primes,  // [L]
    int batch_size,
    int num_primes,
    uint64_t seed
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    // 两次 Philox 共产生 8 个 uint32：1 个用于 u，2 个用于 e0，2 个用于 e1
    const uint4 r0 = philox4x32_10(make_uint4(static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0x33333333U, 0U), key);
    const uint4 r1 = philox4x32_10(make_uint4(static_cast<uint32_t>(n), static_cast<uint32_t>(b), 0x44444444U, 0U), key);

    const int32_t u_val  = sample_ternary(r0.x);
    const int32_t e0_val = sample_cbd21(r0.y, r0.z);
    const int32_t e1_val = sample_cbd21(r1.x, r1.y);

    for (int l = 0; l < num_primes; ++l) {
        const uint64_t q = primes[l];
        const size_t out_idx = (static_cast<size_t>(b) * num_primes + l) * POLY_N + n;
        u_rns[out_idx]  = signed_to_mod(u_val, q);
        e0_rns[out_idx] = signed_to_mod(e0_val, q);
        e1_rns[out_idx] = signed_to_mod(e1_val, q);
    }
}

/**
 * NTT 域融合 RLWE 加密核（4-NTT 通用版，适用于明文 m 已处于 NTT 域的场景）：
 *   c0 = (u_ntt * pk0_ntt + e0_ntt + m_ntt) mod q_l
 *   c1 = (u_ntt * pk1_ntt + e1_ntt)         mod q_l
 *
 * 解密恒等式验证：
 *   c0 + c1 * sk = u * (pk0 + pk1*sk) + e0 + e1*sk + m
 *                = u * e + e0 + e1*sk + m
 *                = m + 小噪声（噪声量级 ~ 10^3，而缩放后明文量级 Δ = 2^40 ≈ 10^12，
 *                              信噪比高达 ~10^9，解密误差 < 10^-8！）
 */
__global__ void rlwe_encrypt_ntt_fused_kernel(
    const uint64_t* __restrict__ m_ntt,       // [B, L, N]
    const uint64_t* __restrict__ u_ntt,       // [B, L, N]
    const uint64_t* __restrict__ e0_ntt,      // [B, L, N]
    const uint64_t* __restrict__ e1_ntt,      // [B, L, N]
    const uint64_t* __restrict__ pk0_ntt,     // [L, N]（全批广播复用，自动命中 L2 缓存）
    const uint64_t* __restrict__ pk1_ntt,     // [L, N]
    uint64_t* __restrict__ c0_ntt,            // [B, L, N]
    uint64_t* __restrict__ c1_ntt,            // [B, L, N]
    const uint64_t* __restrict__ primes,      // [L]
    const uint64_t* __restrict__ barrett_mu,  // [L]
    int batch_size,
    int num_primes
) {
    const size_t total = static_cast<size_t>(batch_size) * num_primes * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t ln_size = static_cast<size_t>(num_primes) * POLY_N;
    const size_t pk_idx = idx % ln_size;
    const int l = static_cast<int>(pk_idx / POLY_N);

    const uint64_t q = primes[l];
    const uint64_t mu = barrett_mu[l];

    const uint64_t u   = u_ntt[idx];
    const uint64_t pk0 = pk0_ntt[pk_idx];
    const uint64_t pk1 = pk1_ntt[pk_idx];

    const uint64_t upk0 = mul_mod_barrett_60(u, pk0, q, mu);
    const uint64_t upk1 = mul_mod_barrett_60(u, pk1, q, mu);

    const uint64_t t0 = add_mod(upk0, e0_ntt[idx], q);
    c0_ntt[idx] = add_mod(t0, m_ntt[idx], q);
    c1_ntt[idx] = add_mod(upk1, e1_ntt[idx], q);
}

// ============================================================================
// 4. 同态密文加法核（联邦聚合核心）：acc_c += in_c (mod q_l)
// ============================================================================

/**
 * 将 K 个客户端密文 [K, B, L, N] 在单个 GPU 核内按通道模加聚合成 [B, L, N]。
 * 纯访存密集操作，每个元素只读 K 次、写 1 次，可直接跑满 HBM 带宽。
 */
__global__ void rlwe_add_ciphertexts_kernel(
    const uint64_t* __restrict__ c0_stack,  // [K, B, L, N]
    const uint64_t* __restrict__ c1_stack,  // [K, B, L, N]
    uint64_t* __restrict__ c0_out,          // [B, L, N]
    uint64_t* __restrict__ c1_out,          // [B, L, N]
    const uint64_t* __restrict__ primes,    // [L]
    int num_clients,
    int batch_size,
    int num_primes
) {
    const size_t stride = static_cast<size_t>(batch_size) * num_primes * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= stride) return;

    const int l = static_cast<int>((idx / POLY_N) % num_primes);
    const uint64_t q = primes[l];

    uint64_t acc0 = c0_stack[idx];
    uint64_t acc1 = c1_stack[idx];
    for (int k = 1; k < num_clients; ++k) {
        const size_t off = static_cast<size_t>(k) * stride + idx;
        acc0 = add_mod(acc0, c0_stack[off], q);
        acc1 = add_mod(acc1, c1_stack[off], q);
    }
    c0_out[idx] = acc0;
    c1_out[idx] = acc1;
}

// ============================================================================
// 5. RLWE 解密核 & 2-素数 Garner CRT + 正向扭转因子 e^{+i*pi*n/N}
// ============================================================================

/**
 * NTT 域解密：m_ntt = (c0 + c1 * sk) mod q_l
 * 解密后再调用一次 inverse_ntt_8192_smem_kernel 即可回到系数域 RNS 表示。
 */
__global__ void rlwe_decrypt_ntt_kernel(
    const uint64_t* __restrict__ c0_ntt,      // [B, L, N]
    const uint64_t* __restrict__ c1_ntt,      // [B, L, N]
    const uint64_t* __restrict__ sk_ntt,      // [L, N]
    uint64_t* __restrict__ m_ntt,             // [B, L, N]
    const uint64_t* __restrict__ primes,      // [L]
    const uint64_t* __restrict__ barrett_mu,  // [L]
    int batch_size,
    int num_primes
) {
    const size_t total = static_cast<size_t>(batch_size) * num_primes * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const size_t ln_size = static_cast<size_t>(num_primes) * POLY_N;
    const size_t sk_idx = idx % ln_size;
    const int l = static_cast<int>(sk_idx / POLY_N);

    const uint64_t q = primes[l];
    const uint64_t mu = barrett_mu[l];

    const uint64_t c1_s = mul_mod_barrett_60(c1_ntt[idx], sk_ntt[sk_idx], q, mu);
    m_ntt[idx] = add_mod(c0_ntt[idx], c1_s, q);
}

/**
 * 2-素数 Garner CRT 重构 + 除 scale + 乘正向扭转因子 e^{+i*pi*n/N}。
 *
 * 数学推导：
 *   已知 r0 = x mod q0, r1 = x mod q1，且 q0 > q1, q0 < 2*q1：
 *     1. r0_mod_q1 = (r0 >= q1) ? (r0 - q1) : r0
 *     2. k = ((r1 - r0_mod_q1) mod q1) * q0^(-1) mod q1
 *     3. x_unsigned = r0 + k * q0 ∈ [0, Q)  （用 __uint128_t 精确表示，Q = q0*q1 < 2^120）
 *     4. 居中还原有符号数：若 x_unsigned > Q/2，则为负数 -(Q - x_unsigned)
 *     5. 除以缩放因子 scale，再乘以正向扭转因子 (cos(pi*n/N) + i*sin(pi*n/N))，
 *        输出到 complex128 缓冲，下游直接调 cuFFT FFT 取前 4096 项实部即得原始槽位！
 */
__global__ void ckks_crt2_pre_fft_twist_kernel(
    const uint64_t* __restrict__ m_rns,     // [B, 2, N]
    const double* __restrict__ twist_cos,   // [N] cos(pi * n / N)
    const double* __restrict__ twist_sin,   // [N] sin(pi * n / N)
    double2* __restrict__ fft_in,           // [B, N] complex128
    uint64_t q0,
    uint64_t q1,
    uint64_t mu1,
    uint64_t q0_inv_mod_q1,
    int batch_size,
    double inv_scale
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const size_t base = static_cast<size_t>(b) * 2 * POLY_N + n;
    const uint64_t r0 = m_rns[base];
    const uint64_t r1 = m_rns[base + POLY_N];

    // Step 1-2: Garner CRT 系数 k ∈ [0, q1)
    const uint64_t r0_mod_q1 = (r0 >= q1) ? (r0 - q1) : r0;
    const uint64_t diff = sub_mod(r1, r0_mod_q1, q1);
    const uint64_t k = mul_mod_barrett_60(diff, q0_inv_mod_q1, q1, mu1);

    // Step 3-4: 精确 128-bit 重构并居中映射为有符号 double
    const unsigned __int128 Q = static_cast<unsigned __int128>(q0) * q1;
    const unsigned __int128 half_Q = Q >> 1;
    const unsigned __int128 x_u128 = static_cast<unsigned __int128>(r0) + static_cast<unsigned __int128>(k) * q0;

    double coeff_d;
    if (x_u128 > half_Q) {
        const unsigned __int128 mag = Q - x_u128;
        // 将 128-bit 无符号整数高/低 64 位无损转成 double（高 64 位乘 2^64 + 低 64 位）
        const double hi = static_cast<double>(static_cast<uint64_t>(mag >> 64)) * 18446744073709551616.0;
        const double lo = static_cast<double>(static_cast<uint64_t>(mag));
        coeff_d = -(hi + lo);
    } else {
        const double hi = static_cast<double>(static_cast<uint64_t>(x_u128 >> 64)) * 18446744073709551616.0;
        const double lo = static_cast<double>(static_cast<uint64_t>(x_u128));
        coeff_d = hi + lo;
    }

    // Step 5: 除以 scale 并乘以正向扭转因子 e^{-i*pi*n/N} = cos - i*sin（与 cuFFT fft 的 -i 对齐）
    const double scaled = coeff_d * inv_scale;
    fft_in[idx] = make_double2(scaled * twist_cos[n], -scaled * twist_sin[n]);
}

/**
 * 【系数打包 - 免 FFT 解码核】2-素数 Garner CRT 居中重构 + 除以 scale，直接输出 [B, 8192] 实数！
 * 彻底省去正向扭转因子乘法、complex128 中间缓冲与 cuFFT FFT，且消除 FFT 浮点舍入放大。
 */
__global__ void coeff_crt2_decode_kernel(
    const uint64_t* __restrict__ m_rns,     // [B, 2, N]
    double* __restrict__ out_vals,          // [B, N] float64
    uint64_t q0,
    uint64_t q1,
    uint64_t mu1,
    uint64_t q0_inv_mod_q1,
    int batch_size,
    double inv_scale
) {
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / POLY_N);
    const int n = static_cast<int>(idx % POLY_N);

    const size_t base = static_cast<size_t>(b) * 2 * POLY_N + n;
    const uint64_t r0 = m_rns[base];
    const uint64_t r1 = m_rns[base + POLY_N];

    const uint64_t r0_mod_q1 = (r0 >= q1) ? (r0 - q1) : r0;
    const uint64_t diff = sub_mod(r1, r0_mod_q1, q1);
    const uint64_t k = mul_mod_barrett_60(diff, q0_inv_mod_q1, q1, mu1);

    const unsigned __int128 Q = static_cast<unsigned __int128>(q0) * q1;
    const unsigned __int128 half_Q = Q >> 1;
    const unsigned __int128 x_u128 = static_cast<unsigned __int128>(r0) + static_cast<unsigned __int128>(k) * q0;

    double coeff_d;
    if (x_u128 > half_Q) {
        const unsigned __int128 mag = Q - x_u128;
        const double hi = static_cast<double>(static_cast<uint64_t>(mag >> 64)) * 18446744073709551616.0;
        const double lo = static_cast<double>(static_cast<uint64_t>(mag));
        coeff_d = -(hi + lo);
    } else {
        const double hi = static_cast<double>(static_cast<uint64_t>(x_u128 >> 64)) * 18446744073709551616.0;
        const double lo = static_cast<double>(static_cast<uint64_t>(x_u128));
        coeff_d = hi + lo;
    }

    out_vals[idx] = coeff_d * inv_scale;
}

}  // namespace gpu_ckks
