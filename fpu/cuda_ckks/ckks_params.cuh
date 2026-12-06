#pragma once
/**
 * ============================================================================
 * ckks_params.cuh — RNS-CKKS 数学常数、64-bit 模运算与核内 Philox RNG
 * ============================================================================
 *
 * 目标场景：面向联邦学习（FedAvg / HE-FL）的轻量级全 GPU 加法同态 CKKS 内核。
 *
 * 环参数设计：
 *   - 多项式环：R_Q = Z_Q[X] / (X^N + 1)，其中 N = 8192 (log2 N = 13)
 *   - 槽位数量：slots = N / 2 = 4096（与 FPU 默认 slot_capacity=4096 精确 1:1 对齐）
 *   - RNS 模数链（L = 2 个 60-bit NTT 友好素数，总模数 Q = q0 * q1 ≈ 2^120）：
 *       q0 = 1152921504606830593 = 0x0fffffffffffc001  (q0 ≡ 1 mod 16384)
 *       q1 = 1152921504606748673 = 0x0ffffffffffe8001  (q1 ≡ 1 mod 16384)
 *   - 安全性：根据同态加密安全标准，N = 8192 在 128-bit 经典安全下允许 log2(Q) <= 218；
 *             本实现 log2(Q) ≈ 120 << 218，满足 >128-bit（甚至 >192-bit）RLWE 安全性。
 *   - 动态范围：默认缩放因子 Δ = 2^40，单系数剩余约 79 bit 整数位，支持数千个客户端密文直接累加
 *             而不发生模回绕（wraparound），且密文膨胀率仅 8x（对比 4–8 素数链的 16x–32x）。
 *   - Harvey 惰性约简前提：每个素数 q < 2^60，严格满足 4q < 2^64，因此 NTT 蝶形运算中
 *             中间值允许暂存在 [0, 4q) 内而永不发生 uint64_t 溢出，减少分支与约简指令。
 */

#include <stdint.h>
#include <cuda_runtime.h>

namespace gpu_ckks {

constexpr int POLY_N = 8192;
constexpr int LOG_N = 13;
constexpr int SLOTS = POLY_N / 2;   // 4096 个实数/复数 CKKS 槽位
constexpr int NUM_PRIMES = 2;       // 默认 2 素数 RNS 链（~120-bit Q）

// 默认的两个 60-bit NTT 友好素数：均满足 q ≡ 1 (mod 2*N = 16384)，且 q0 > q1
constexpr uint64_t DEFAULT_Q_MOD[NUM_PRIMES] = {
    1152921504606830593ULL,  // q0 = 0x0fffffffffffc001
    1152921504606748673ULL   // q1 = 0x0ffffffffffe8001
};

// 60-bit Barrett 约简常数：mu_i = floor(2^120 / q_i) < 2^61（可精确放入 uint64_t）
constexpr uint64_t DEFAULT_Q_BARRETT_MU[NUM_PRIMES] = {
    1152921504606863359ULL,  // floor(2^120 / q0)
    1152921504606945279ULL   // floor(2^120 / q1)
};

// Garner 2-素数 CRT 逆元：q0^(-1) mod q1
constexpr uint64_t DEFAULT_Q0_INV_MOD_Q1 = 230570227172514203ULL;

// ============================================================================
// 基础 64-bit 模加 / 模减
// ============================================================================

/** 模加：(a + b) mod q，要求 a, b ∈ [0, q)，且 2q < 2^64 */
__device__ __forceinline__ uint64_t add_mod(uint64_t a, uint64_t b, uint64_t q) {
    uint64_t sum = a + b;
    return (sum >= q) ? (sum - q) : sum;
}

/** 模减：(a - b) mod q，要求 a, b ∈ [0, q) */
__device__ __forceinline__ uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t q) {
    return (a >= b) ? (a - b) : (a + q - b);
}

/** 将有符号小整数（如三元分布 {-1,0,1} 或 CBD 误差）映射到 [0, q) */
__device__ __forceinline__ uint64_t signed_to_mod(int64_t v, uint64_t q) {
    if (v >= 0) {
        uint64_t uv = static_cast<uint64_t>(v);
        return (uv >= q) ? (uv % q) : uv;
    } else {
        uint64_t mag = static_cast<uint64_t>(-v);
        if (mag >= q) mag %= q;
        return (mag == 0) ? 0ULL : (q - mag);
    }
}

// ============================================================================
// 高性能 64-bit 模乘：Barrett 约简（通用输入） & Harvey/Shoup 约简（固定旋转因子）
// ============================================================================

/**
 * 128-bit Barrett 模乘：计算 (a * b) mod q，严格返回 [0, q)。
 *
 * 原理（q < 2^60，mu = floor(2^120 / q)）：
 *   1. 先用 __uint128_t 算精确 120-bit 乘积 prod = a * b < q^2 < 2^120；
 *   2. 估商 q_hat = floor( (prod >> 60) * mu / 2^60 )，可证 0 <= floor(prod/q) - q_hat <= 2；
 *   3. rem = prod - q_hat * q ∈ [0, 3q)，最多做两次条件减法即可精确落回 [0, q)。
 *
 * 适用场景：两个操作数都在运行期变化的模乘（如 RLWE 的 pk * u、c1 * sk、CRT 重构）。
 */
__device__ __forceinline__ uint64_t mul_mod_barrett_60(
    uint64_t a,
    uint64_t b,
    uint64_t q,
    uint64_t mu
) {
    unsigned __int128 prod = static_cast<unsigned __int128>(a) * b;
    uint64_t prod_hi60 = static_cast<uint64_t>(prod >> 60);
    // prod_hi60 < 2^60, mu < 2^61 => 乘积 < 2^121，右移 60 位精确落入 uint64_t
    uint64_t q_hat = static_cast<uint64_t>((static_cast<unsigned __int128>(prod_hi60) * mu) >> 60);
    unsigned __int128 rem128 = prod - static_cast<unsigned __int128>(q_hat) * q;
    uint64_t rem = static_cast<uint64_t>(rem128);
    if (rem >= q) rem -= q;
    if (rem >= q) rem -= q;
    return rem;
}

/**
 * Harvey / Shoup 惰性模乘：计算 t * W mod q，输出保证落在 [0, 2q)。
 *
 * 原理（David Harvey 2014，SEAL / OpenFHE / PhantomFHE 核心技巧）：
 *   当其中一个乘数 W 是预先已知的 NTT 旋转因子时，主机端预先算好：
 *       W_shoup = floor(W * 2^64 / q)
 *   核内仅需 3 条算术指令（1 次 __umul64hi + 2 次低 64 位乘法 + 1 次减法，零分支）：
 *       q_hat = __umul64hi(t, W_shoup)
 *       res   = t * W - q_hat * q       (uint64_t 自动按 mod 2^64 截断)
 *   可严格证明：对任意 t ∈ [0, 2^64)，精确差值 t*W - q_hat*q ∈ [0, 2q) < 2^61，
 *   因此低 64 位截断后的结果与精确值完全一致，无溢出风险！
 *
 * 适用场景：NTT / INTT 蝶形内层热循环。
 */
__device__ __forceinline__ uint64_t mul_shoup_lazy(
    uint64_t t,
    uint64_t w,
    uint64_t w_shoup,
    uint64_t q
) {
    uint64_t q_hat = __umul64hi(t, w_shoup);
    return t * w - q_hat * q;
}

// ============================================================================
// 核内无状态 Philox-4x32-10 与密码学分布采样（三元分布 / 中心二项分布 CBD）
// ============================================================================

/**
 * 标准 10 轮 Philox-4x32 计数器型 PRNG（与 FPU 中采用的计数器架构一致）。
 * 无全局状态、完全可复现、每个线程可独立并行生成 4 个 32-bit 均匀随机数。
 */
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53U;
    constexpr uint32_t M1 = 0xCD9E8D57U;
    constexpr uint32_t W0 = 0x9E3779B9U;
    constexpr uint32_t W1 = 0xBB67AE85U;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * ctr.x;
        uint64_t p1 = static_cast<uint64_t>(M1) * ctr.z;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);

        ctr = make_uint4(
            hi1 ^ ctr.y ^ key.x,
            lo1,
            hi0 ^ ctr.w ^ key.y,
            lo0
        );
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

/**
 * 采样 RLWE 秘密/加密随机多项式系数：三元分布 {-1, 0, +1}（各占约 1/3 概率）。
 * 说明：采用 32-bit 乘加阈值避免取模指令，且无分支偏差极小 (< 10^-9)。
 */
__device__ __forceinline__ int32_t sample_ternary(uint32_t r) {
    // 将 uint32 均匀划分为三段：[0, 2^32/3) -> -1, [2^32/3, 2*2^32/3) -> 0, 其余 -> +1
    constexpr uint32_t T1 = 1431655765U;  // floor(2^32 / 3)
    constexpr uint32_t T2 = 2863311531U;  // floor(2 * 2^32 / 3)
    return (r < T1) ? -1 : ((r < T2) ? 0 : 1);
}

/**
 * 采样 RLWE 离散误差：中心二项分布 CBD(η = 21)。
 *
 * 为什么用 CBD(η=21) 替代传统离散高斯查表？
 *   - 均值 = 0，方差 = η / 2 = 10.5 => 标准差 σ = sqrt(10.5) ≈ 3.240
 *     （同态加密安全标准 HE Standard 规定 RLWE 误差标准差 σ ≈ 3.19，极其接近！）
 *   - 硬件实现仅需两条 PTX `popc.b32` 指令，100% 常数时间、零分支、无查表缓存侧信道、
 *     且严格有界在 [-21, +21] 内（不会出现极端长尾噪声导致解密失败）。
 */
__device__ __forceinline__ int32_t sample_cbd21(uint32_t r0, uint32_t r1) {
    constexpr uint32_t MASK21 = (1U << 21) - 1U;
    return __popc(r0 & MASK21) - __popc(r1 & MASK21);
}

/**
 * 利用两个 32-bit 随机数采样均匀分布于 [0, q) 的公钥多项式系数 a(X)。
 * 因为 q ≈ 2^60，直接掩去高 4 bit 后做一次拒绝/折叠即可保持极高均匀性。
 */
__device__ __forceinline__ uint64_t sample_uniform_mod(uint32_t lo, uint32_t hi, uint64_t q) {
    uint64_t v = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    v &= ((1ULL << 60) - 1ULL);
    return (v >= q) ? (v - q) : v;
}

}  // namespace gpu_ckks
