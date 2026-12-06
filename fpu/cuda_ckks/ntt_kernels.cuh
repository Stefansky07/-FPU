#pragma once
/**
 * ============================================================================
 * ntt_kernels.cuh — 64 KB Shared-Memory Negacyclic NTT / INTT (N = 8192)
 * ============================================================================
 *
 * 设计亮点：
 *   1. **单 CTA 全程常驻 Shared Memory**：
 *      N = 8192 个 uint64_t 系数恰好占 65,536 字节（64 KB）。
 *      在 A100/A800（164 KB/SM）、H100（228 KB/SM）、RTX 3090/4090（100 KB/SM）上，
 *      通过 cudaFuncAttributeMaxDynamicSharedMemorySize 开启 64 KB 动态共享内存后，
 *      单个多项式的全部 13 层蝶形运算只在 Shared Memory 内完成——
 *      每个多项式全流程仅触发 **1 次 HBM 读 + 1 次 HBM 写**（相比多趟全局内存 NTT 节省 13x 带宽）！
 *
 *   2. **CT-GS 免位反转配对（Zero Bit-Reversal）**：
 *      - Forward NTT 采用 Cooley-Tukey（正常序 -> 位反转序）
 *      - NTT 域的逐点乘加（Encrypt / Add / Decrypt）对顺序不敏感，直接在位反转序完成
 *      - Inverse NTT 采用 Gentleman-Sande（位反转序 -> 正常序），并在写回前乘 N^(-1) mod q
 *      整个加密/聚合/解密链路完全不需要显式位反转置换。
 *
 *   3. **负循环卷积内置（Negacyclic Twist Folded）**：
 *      直接把 2N 次本原单位根 ψ 的幂次折叠进旋转因子表 psi_br[m + group]，
 *      从而直接计算 R_q = Z_q[X] / (X^N + 1) 上的负循环卷积，无需把长度翻倍补零到 2N。
 *
 *   4. **Harvey 惰性约简 + Shoup 3 指令模乘**：
 *      所有蝶形内层循环零除法、零 128-bit Barrett、仅用 __umul64hi 3 指令 Shoup 乘。
 */

#include <stdint.h>
#include <cuda_runtime.h>
#include "ckks_params.cuh"

namespace gpu_ckks {

constexpr int NTT_BLOCK_SIZE = 512;               // 16 warps / CTA
constexpr int NTT_ELEMS_PER_THREAD = POLY_N / NTT_BLOCK_SIZE;  // 16 元素/线程 = 8 对蝶形/线程

/**
 * Forward Negacyclic Cooley-Tukey NTT Kernel (N = 8192)
 *
 * 网格排布：
 *   - gridDim.x = B * L（批量大小 B × RNS 素数通道数 L，每个 CTA 独立负责一个多项式）
 *   - blockDim.x = 512
 *   - 动态共享内存 = 8192 * sizeof(uint64_t) = 65536 字节
 *
 * 参数说明：
 *   - data          : [B, L, N] 就地变换（in-place），输入正常序 [0, q)，输出位反转序 [0, q)
 *   - psi_br        : [L, N] 位反转排列的 ψ 幂次表
 *   - psi_shoup_br  : [L, N] 对应的 Shoup 预计算表 floor(psi_br * 2^64 / q)
 *   - primes        : [L]    每个 RNS 通道对应的素数 q_l
 *   - num_primes    : L      RNS 素数数量
 */
__global__ void forward_ntt_8192_smem_kernel(
    uint64_t* __restrict__ data,
    const uint64_t* __restrict__ psi_br,
    const uint64_t* __restrict__ psi_shoup_br,
    const uint64_t* __restrict__ primes,
    int num_primes
) {
    extern __shared__ uint64_t s_poly[];

    const int poly_idx = blockIdx.x;
    const int prime_idx = poly_idx % num_primes;
    const uint64_t q = primes[prime_idx];
    const uint64_t two_q = q << 1;

    uint64_t* g_poly = data + static_cast<size_t>(poly_idx) * POLY_N;
    const uint64_t* g_psi = psi_br + static_cast<size_t>(prime_idx) * POLY_N;
    const uint64_t* g_psi_shoup = psi_shoup_br + static_cast<size_t>(prime_idx) * POLY_N;

    const int tid = threadIdx.x;

    // ------------------------------------------------------------------------
    // Step 1: 合并访存，把 8192 个系数从 HBM 加载到 64 KB Shared Memory
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int k = 0; k < NTT_ELEMS_PER_THREAD; ++k) {
        int idx = tid + k * NTT_BLOCK_SIZE;
        s_poly[idx] = g_poly[idx];
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Step 2: 13 层 Cooley-Tukey 蝶形（s = 0..12，全程在 Shared Memory 内完成）
    //
    // 第 s 层参数：
    //   m = 1 << s           （当前层分组数：1, 2, 4, ..., 4096）
    //   t = 1 << (12 - s)    （当前层蝶形半跨度：4096, 2048, ..., 1）
    //   每层共有 N/2 = 4096 对蝶形，由 512 个线程平分（每线程 8 对）。
    //   第 b 对蝶形 (0 <= b < 4096) 精确映射到：
    //     group  = b >> (12 - s)
    //     offset = b & (t - 1)
    //     j      = (group << (13 - s)) + offset
    //     配对索引 (j, j + t)，旋转因子 W = psi_br[m + group]
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int s = 0; s < LOG_N; ++s) {
        const int shift = (LOG_N - 1) - s;  // 12 - s
        const int m = 1 << s;
        const int t = 1 << shift;
        const int mask = t - 1;

        #pragma unroll
        for (int k = 0; k < (NTT_ELEMS_PER_THREAD / 2); ++k) {
            const int b = tid + k * NTT_BLOCK_SIZE;
            const int group = b >> shift;
            const int offset = b & mask;
            const int j = (group << (shift + 1)) + offset;

            const uint64_t W = g_psi[m + group];
            const uint64_t W_shoup = g_psi_shoup[m + group];

            // Harvey 惰性 Cooley-Tukey 蝶形：
            //   U 归约到 [0, 2q)，V = mul_shoup_lazy ∈ [0, 2q)
            //   输出 U+V ∈ [0, 4q)，U+2q-V ∈ (0, 4q)
            uint64_t U = s_poly[j];
            if (U >= two_q) U -= two_q;
            uint64_t V = mul_shoup_lazy(s_poly[j + t], W, W_shoup, q);

            s_poly[j]     = U + V;
            s_poly[j + t] = U + two_q - V;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Step 3: 最终规约回标准区间 [0, q) 并合并写回 HBM
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int k = 0; k < NTT_ELEMS_PER_THREAD; ++k) {
        int idx = tid + k * NTT_BLOCK_SIZE;
        uint64_t val = s_poly[idx];
        if (val >= two_q) val -= two_q;
        if (val >= q)     val -= q;
        g_poly[idx] = val;
    }
}

/**
 * Inverse Negacyclic Gentleman-Sande NTT Kernel (N = 8192)
 *
 * 与 Forward CT-NTT 严格对偶：
 *   - 输入：位反转序 NTT 域系数 [0, q)
 *   - 内部：s 从 12 递减到 0（t 从 1 翻倍到 4096），全程 Shared Memory 惰性规约
 *   - 输出：乘以 N^(-1) mod q 并规约到 [0, q)，直接还原为正常序多项式系数！
 */
__global__ void inverse_ntt_8192_smem_kernel(
    uint64_t* __restrict__ data,
    const uint64_t* __restrict__ inv_psi_br,
    const uint64_t* __restrict__ inv_psi_shoup_br,
    const uint64_t* __restrict__ primes,
    const uint64_t* __restrict__ inv_n_mod_q,
    const uint64_t* __restrict__ inv_n_shoup,
    int num_primes
) {
    extern __shared__ uint64_t s_poly[];

    const int poly_idx = blockIdx.x;
    const int prime_idx = poly_idx % num_primes;
    const uint64_t q = primes[prime_idx];
    const uint64_t two_q = q << 1;
    const uint64_t inv_n = inv_n_mod_q[prime_idx];
    const uint64_t inv_n_s = inv_n_shoup[prime_idx];

    uint64_t* g_poly = data + static_cast<size_t>(poly_idx) * POLY_N;
    const uint64_t* g_inv_psi = inv_psi_br + static_cast<size_t>(prime_idx) * POLY_N;
    const uint64_t* g_inv_psi_shoup = inv_psi_shoup_br + static_cast<size_t>(prime_idx) * POLY_N;

    const int tid = threadIdx.x;

    // Step 1: HBM -> 64 KB Shared Memory
    #pragma unroll
    for (int k = 0; k < NTT_ELEMS_PER_THREAD; ++k) {
        int idx = tid + k * NTT_BLOCK_SIZE;
        s_poly[idx] = g_poly[idx];
    }
    __syncthreads();

    // Step 2: 13 层 Gentleman-Sande 逆蝶形（s = 12 倒序至 0）
    #pragma unroll
    for (int s = LOG_N - 1; s >= 0; --s) {
        const int shift = (LOG_N - 1) - s;  // 0, 1, ..., 12
        const int h = 1 << s;               // 4096, 2048, ..., 1
        const int t = 1 << shift;           // 1, 2, ..., 4096
        const int mask = t - 1;

        #pragma unroll
        for (int k = 0; k < (NTT_ELEMS_PER_THREAD / 2); ++k) {
            const int b = tid + k * NTT_BLOCK_SIZE;
            const int group = b >> shift;
            const int offset = b & mask;
            const int j = (group << (shift + 1)) + offset;

            const uint64_t W = g_inv_psi[h + group];
            const uint64_t W_shoup = g_inv_psi_shoup[h + group];

            // Harvey 惰性 Gentleman-Sande 蝶形：
            //   U, V ∈ [0, 2q) =>
            //     sum  = (U + V) 规约到 [0, 2q)
            //     diff = U + 2q - V ∈ (0, 4q) => mul_shoup_lazy ∈ [0, 2q)
            uint64_t U = s_poly[j];
            uint64_t V = s_poly[j + t];

            uint64_t sum = U + V;
            if (sum >= two_q) sum -= two_q;
            uint64_t diff = U + two_q - V;

            s_poly[j]     = sum;
            s_poly[j + t] = mul_shoup_lazy(diff, W, W_shoup, q);
        }
        __syncthreads();
    }

    // Step 3: 乘以 N^(-1) mod q 并精确规约到 [0, q) 写回 HBM
    #pragma unroll
    for (int k = 0; k < NTT_ELEMS_PER_THREAD; ++k) {
        int idx = tid + k * NTT_BLOCK_SIZE;
        uint64_t val = mul_shoup_lazy(s_poly[idx], inv_n, inv_n_s, q);
        if (val >= q) val -= q;
        g_poly[idx] = val;
    }
}

}  // namespace gpu_ckks
