/**
 * ============================================================================
 * ckks_ops.cu — PyTorch CUDA C++ Extension 绑定入口
 * ============================================================================
 *
 * 负责：
 *   1. 检查 PyTorch CUDA Tensor 的设备、连续性与维度；
 *   2. 首次启动 NTT/INTT 时自动申请 64 KB 动态 Shared Memory
 *      （cudaFuncAttributeMaxDynamicSharedMemorySize = 65536）；
 *   3. 全部核函数提交到 at::cuda::getCurrentCUDAStream()，天然兼容 PyTorch
 *      多流流水线与 CUDA Graph；
 *   4. 所有 64-bit 无符号整数张量以 PyTorch `torch.int64` 视图零拷贝传递
 *      （底层字节按 uint64_t 解释，PyTorch 2.x 无需额外 uint64 算子支持）。
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mutex>

#include "ckks_params.cuh"
#include "ntt_kernels.cuh"
#include "rlwe_kernels.cuh"

namespace gpu_ckks {

namespace {

constexpr int LINEAR_THREADS = 256;
constexpr size_t NTT_SMEM_BYTES = POLY_N * sizeof(uint64_t);  // 65536 bytes (64 KB)

inline int div_ceil(size_t n, int d) {
    return static_cast<int>((n + static_cast<size_t>(d) - 1) / static_cast<size_t>(d));
}

void ensure_ntt_smem_configured() {
    static std::once_flag once;
    std::call_once(once, []() {
        cudaError_t err1 = cudaFuncSetAttribute(
            forward_ntt_8192_smem_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(NTT_SMEM_BYTES)
        );
        TORCH_CHECK(
            err1 == cudaSuccess,
            "Failed to configure 64 KB dynamic shared memory for forward_ntt_8192_smem_kernel: ",
            cudaGetErrorString(err1)
        );
        cudaError_t err2 = cudaFuncSetAttribute(
            inverse_ntt_8192_smem_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(NTT_SMEM_BYTES)
        );
        TORCH_CHECK(
            err2 == cudaSuccess,
            "Failed to configure 64 KB dynamic shared memory for inverse_ntt_8192_smem_kernel: ",
            cudaGetErrorString(err2)
        );
    });
}

inline uint64_t* u64_ptr(torch::Tensor& t) {
    return reinterpret_cast<uint64_t*>(t.data_ptr<int64_t>());
}

inline const uint64_t* u64_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const uint64_t*>(t.data_ptr<int64_t>());
}

inline void check_cuda_i64(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == torch::kInt64, name, " must have dtype int64 (uint64 storage)");
}

}  // namespace

// ============================================================================
// 1. Forward / Inverse Shared-Memory NTT (In-Place)
// ============================================================================

void forward_ntt_inplace(
    torch::Tensor data,          // [B, L, N] int64 (uint64 bit pattern)
    torch::Tensor psi_br,        // [L, N]
    torch::Tensor psi_shoup_br,  // [L, N]
    torch::Tensor primes         // [L]
) {
    check_cuda_i64(data, "data");
    check_cuda_i64(psi_br, "psi_br");
    check_cuda_i64(psi_shoup_br, "psi_shoup_br");
    check_cuda_i64(primes, "primes");
    TORCH_CHECK(data.dim() == 3 && data.size(2) == POLY_N, "data must have shape [B, L, 8192]");

    const int batch_size = static_cast<int>(data.size(0));
    const int num_primes = static_cast<int>(data.size(1));
    if (batch_size == 0) return;

    ensure_ntt_smem_configured();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    forward_ntt_8192_smem_kernel<<<batch_size * num_primes, NTT_BLOCK_SIZE, NTT_SMEM_BYTES, stream>>>(
        u64_ptr(data),
        u64_cptr(psi_br),
        u64_cptr(psi_shoup_br),
        u64_cptr(primes),
        num_primes
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inverse_ntt_inplace(
    torch::Tensor data,              // [B, L, N] int64
    torch::Tensor inv_psi_br,        // [L, N]
    torch::Tensor inv_psi_shoup_br,  // [L, N]
    torch::Tensor primes,            // [L]
    torch::Tensor inv_n_mod_q,       // [L]
    torch::Tensor inv_n_shoup        // [L]
) {
    check_cuda_i64(data, "data");
    check_cuda_i64(inv_psi_br, "inv_psi_br");
    check_cuda_i64(inv_psi_shoup_br, "inv_psi_shoup_br");
    check_cuda_i64(primes, "primes");
    check_cuda_i64(inv_n_mod_q, "inv_n_mod_q");
    check_cuda_i64(inv_n_shoup, "inv_n_shoup");
    TORCH_CHECK(data.dim() == 3 && data.size(2) == POLY_N, "data must have shape [B, L, 8192]");

    const int batch_size = static_cast<int>(data.size(0));
    const int num_primes = static_cast<int>(data.size(1));
    if (batch_size == 0) return;

    ensure_ntt_smem_configured();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    inverse_ntt_8192_smem_kernel<<<batch_size * num_primes, NTT_BLOCK_SIZE, NTT_SMEM_BYTES, stream>>>(
        u64_ptr(data),
        u64_cptr(inv_psi_br),
        u64_cptr(inv_psi_shoup_br),
        u64_cptr(primes),
        u64_cptr(inv_n_mod_q),
        u64_cptr(inv_n_shoup),
        num_primes
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 2. CKKS Encode (Post-IFFT) & Decode (Pre-FFT CRT2)
// ============================================================================

torch::Tensor ckks_encode_post_ifft(
    torch::Tensor ifft_out,   // [B, N] complex128
    torch::Tensor twist_cos,  // [N] float64
    torch::Tensor twist_sin,  // [N] float64
    torch::Tensor primes,     // [L] int64
    double scale
) {
    TORCH_CHECK(ifft_out.is_cuda() && ifft_out.is_contiguous(), "ifft_out must be contiguous CUDA");
    TORCH_CHECK(ifft_out.scalar_type() == torch::kComplexDouble, "ifft_out must be complex128");
    TORCH_CHECK(ifft_out.dim() == 2 && ifft_out.size(1) == POLY_N, "ifft_out must be [B, 8192]");
    check_cuda_i64(primes, "primes");

    const int batch_size = static_cast<int>(ifft_out.size(0));
    const int num_primes = static_cast<int>(primes.size(0));
    auto m_rns = torch::empty({batch_size, num_primes, POLY_N}, primes.options());
    if (batch_size == 0) return m_rns;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    ckks_encode_post_ifft_rns_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        reinterpret_cast<const double2*>(ifft_out.data_ptr<c10::complex<double>>()),
        twist_cos.data_ptr<double>(),
        twist_sin.data_ptr<double>(),
        u64_ptr(m_rns),
        u64_cptr(primes),
        batch_size,
        num_primes,
        scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return m_rns;
}

torch::Tensor ckks_crt2_pre_fft_twist(
    torch::Tensor m_rns,      // [B, 2, N] int64
    torch::Tensor twist_cos,  // [N] float64
    torch::Tensor twist_sin,  // [N] float64
    int64_t q0,
    int64_t q1,
    int64_t mu1,
    int64_t q0_inv_mod_q1,
    double inv_scale
) {
    check_cuda_i64(m_rns, "m_rns");
    TORCH_CHECK(m_rns.dim() == 3 && m_rns.size(1) == 2 && m_rns.size(2) == POLY_N, "m_rns must be [B, 2, 8192]");

    const int batch_size = static_cast<int>(m_rns.size(0));
    auto fft_in = torch::empty(
        {batch_size, POLY_N},
        torch::TensorOptions().device(m_rns.device()).dtype(torch::kComplexDouble)
    );
    if (batch_size == 0) return fft_in;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(batch_size) * POLY_N;
    ckks_crt2_pre_fft_twist_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(m_rns),
        twist_cos.data_ptr<double>(),
        twist_sin.data_ptr<double>(),
        reinterpret_cast<double2*>(fft_in.data_ptr<c10::complex<double>>()),
        static_cast<uint64_t>(q0),
        static_cast<uint64_t>(q1),
        static_cast<uint64_t>(mu1),
        static_cast<uint64_t>(q0_inv_mod_q1),
        batch_size,
        inv_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return fft_in;
}

// ============================================================================
// 2b. 系数打包（Coefficient Packing）编解码与超级融合加密绑定
// ============================================================================

torch::Tensor coeff_encode_rns(
    torch::Tensor vals,    // [B, N] float32 or float64
    torch::Tensor primes,  // [L] int64
    double scale
) {
    TORCH_CHECK(vals.is_cuda() && vals.is_contiguous(), "vals must be contiguous CUDA");
    TORCH_CHECK(vals.dim() == 2 && vals.size(1) == POLY_N, "vals must have shape [B, 8192]");
    check_cuda_i64(primes, "primes");

    const int B = static_cast<int>(vals.size(0));
    const int L = static_cast<int>(primes.size(0));
    auto m_rns = torch::empty({B, L, POLY_N}, primes.options());
    if (B == 0) return m_rns;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * POLY_N;
    AT_DISPATCH_FLOATING_TYPES(vals.scalar_type(), "coeff_encode_rns", [&]() {
        coeff_encode_rns_kernel<scalar_t><<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
            vals.data_ptr<scalar_t>(),
            u64_ptr(m_rns),
            u64_cptr(primes),
            B,
            L,
            scale
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return m_rns;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> coeff_encode_sample_encrypt_add_e0(
    torch::Tensor vals,    // [B, N] float32 or float64
    torch::Tensor primes,  // [L] int64
    double scale,
    int64_t seed
) {
    TORCH_CHECK(vals.is_cuda() && vals.is_contiguous(), "vals must be contiguous CUDA");
    TORCH_CHECK(vals.dim() == 2 && vals.size(1) == POLY_N, "vals must have shape [B, 8192]");
    check_cuda_i64(primes, "primes");

    const int B = static_cast<int>(vals.size(0));
    const int L = static_cast<int>(primes.size(0));
    auto me0_rns = torch::empty({B, L, POLY_N}, primes.options());
    auto u_rns   = torch::empty({B, L, POLY_N}, primes.options());
    auto e1_rns  = torch::empty({B, L, POLY_N}, primes.options());
    if (B == 0) return std::make_tuple(me0_rns, u_rns, e1_rns);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * POLY_N;
    AT_DISPATCH_FLOATING_TYPES(vals.scalar_type(), "coeff_encode_sample_encrypt_add_e0", [&]() {
        coeff_encode_sample_encrypt_add_e0_kernel<scalar_t><<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
            vals.data_ptr<scalar_t>(),
            u64_ptr(me0_rns),
            u64_ptr(u_rns),
            u64_ptr(e1_rns),
            u64_cptr(primes),
            B,
            L,
            scale,
            static_cast<uint64_t>(seed)
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(me0_rns, u_rns, e1_rns);
}

torch::Tensor coeff_crt2_decode(
    torch::Tensor m_rns,   // [B, 2, N] int64
    int64_t q0,
    int64_t q1,
    int64_t mu1,
    int64_t q0_inv_mod_q1,
    double inv_scale
) {
    check_cuda_i64(m_rns, "m_rns");
    TORCH_CHECK(m_rns.dim() == 3 && m_rns.size(1) == 2 && m_rns.size(2) == POLY_N, "m_rns must be [B, 2, 8192]");

    const int B = static_cast<int>(m_rns.size(0));
    auto out_vals = torch::empty(
        {B, POLY_N},
        torch::TensorOptions().device(m_rns.device()).dtype(torch::kFloat64)
    );
    if (B == 0) return out_vals;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * POLY_N;
    coeff_crt2_decode_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(m_rns),
        out_vals.data_ptr<double>(),
        static_cast<uint64_t>(q0),
        static_cast<uint64_t>(q1),
        static_cast<uint64_t>(mu1),
        static_cast<uint64_t>(q0_inv_mod_q1),
        B,
        inv_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_vals;
}

// ============================================================================
// 3. RLWE KeyGen / Encrypt / Add / Decrypt
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rlwe_sample_keygen(
    torch::Tensor primes,  // [L] int64
    int64_t seed
) {
    check_cuda_i64(primes, "primes");
    const int num_primes = static_cast<int>(primes.size(0));
    auto sk_rns = torch::empty({1, num_primes, POLY_N}, primes.options());
    auto e_rns  = torch::empty({1, num_primes, POLY_N}, primes.options());
    auto a_ntt  = torch::empty({1, num_primes, POLY_N}, primes.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    rlwe_sample_keygen_kernel<<<div_ceil(POLY_N, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_ptr(sk_rns),
        u64_ptr(e_rns),
        u64_ptr(a_ntt),
        u64_cptr(primes),
        num_primes,
        static_cast<uint64_t>(seed)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(sk_rns, e_rns, a_ntt);
}

std::tuple<torch::Tensor, torch::Tensor> rlwe_keygen_pk_ntt(
    torch::Tensor sk_ntt,      // [L, N]
    torch::Tensor e_ntt,       // [L, N]
    torch::Tensor a_ntt,       // [L, N]
    torch::Tensor primes,      // [L]
    torch::Tensor barrett_mu   // [L]
) {
    check_cuda_i64(sk_ntt, "sk_ntt");
    check_cuda_i64(e_ntt, "e_ntt");
    check_cuda_i64(a_ntt, "a_ntt");
    check_cuda_i64(primes, "primes");
    check_cuda_i64(barrett_mu, "barrett_mu");

    const int num_primes = static_cast<int>(primes.size(0));
    auto pk0 = torch::empty_like(sk_ntt);
    auto pk1 = torch::empty_like(sk_ntt);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(num_primes) * POLY_N;
    rlwe_keygen_pk_ntt_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(sk_ntt),
        u64_cptr(e_ntt),
        u64_cptr(a_ntt),
        u64_ptr(pk0),
        u64_ptr(pk1),
        u64_cptr(primes),
        u64_cptr(barrett_mu),
        num_primes
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(pk0, pk1);
}

std::tuple<torch::Tensor, torch::Tensor> rlwe_sample_encrypt_add_e0(
    torch::Tensor m_rns_inout,  // [B, L, N] 就地加 e0 -> (m + e0) mod q_l
    torch::Tensor primes,       // [L]
    int64_t seed
) {
    check_cuda_i64(m_rns_inout, "m_rns_inout");
    check_cuda_i64(primes, "primes");
    TORCH_CHECK(m_rns_inout.dim() == 3 && m_rns_inout.size(2) == POLY_N, "m_rns_inout must be [B, L, 8192]");

    const int B = static_cast<int>(m_rns_inout.size(0));
    const int L = static_cast<int>(m_rns_inout.size(1));
    auto u_rns  = torch::empty({B, L, POLY_N}, primes.options());
    auto e1_rns = torch::empty({B, L, POLY_N}, primes.options());
    if (B == 0) return std::make_tuple(u_rns, e1_rns);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * POLY_N;
    rlwe_sample_encrypt_add_e0_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_ptr(m_rns_inout),
        u64_ptr(u_rns),
        u64_ptr(e1_rns),
        u64_cptr(primes),
        B,
        L,
        static_cast<uint64_t>(seed)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(u_rns, e1_rns);
}

std::tuple<torch::Tensor, torch::Tensor> rlwe_encrypt_ntt_fused_3ntt(
    torch::Tensor me0_ntt,
    torch::Tensor u_ntt,
    torch::Tensor e1_ntt,
    torch::Tensor pk0_ntt,
    torch::Tensor pk1_ntt,
    torch::Tensor primes,
    torch::Tensor barrett_mu
) {
    check_cuda_i64(me0_ntt, "me0_ntt");
    check_cuda_i64(u_ntt, "u_ntt");
    check_cuda_i64(e1_ntt, "e1_ntt");
    check_cuda_i64(pk0_ntt, "pk0_ntt");
    check_cuda_i64(pk1_ntt, "pk1_ntt");

    const int B = static_cast<int>(me0_ntt.size(0));
    const int L = static_cast<int>(me0_ntt.size(1));
    auto c0 = torch::empty_like(me0_ntt);
    auto c1 = torch::empty_like(me0_ntt);
    if (B == 0) return std::make_tuple(c0, c1);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * L * POLY_N;
    rlwe_encrypt_ntt_fused_3ntt_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(me0_ntt),
        u64_cptr(u_ntt),
        u64_cptr(e1_ntt),
        u64_cptr(pk0_ntt),
        u64_cptr(pk1_ntt),
        u64_ptr(c0),
        u64_ptr(c1),
        u64_cptr(primes),
        u64_cptr(barrett_mu),
        B,
        L
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(c0, c1);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rlwe_sample_encrypt_noise(
    int64_t batch_size,
    torch::Tensor primes,
    int64_t seed
) {
    check_cuda_i64(primes, "primes");
    const int B = static_cast<int>(batch_size);
    const int L = static_cast<int>(primes.size(0));
    auto u_rns  = torch::empty({B, L, POLY_N}, primes.options());
    auto e0_rns = torch::empty({B, L, POLY_N}, primes.options());
    auto e1_rns = torch::empty({B, L, POLY_N}, primes.options());
    if (B == 0) return std::make_tuple(u_rns, e0_rns, e1_rns);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * POLY_N;
    rlwe_sample_encrypt_noise_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_ptr(u_rns),
        u64_ptr(e0_rns),
        u64_ptr(e1_rns),
        u64_cptr(primes),
        B,
        L,
        static_cast<uint64_t>(seed)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(u_rns, e0_rns, e1_rns);
}

std::tuple<torch::Tensor, torch::Tensor> rlwe_encrypt_ntt_fused(
    torch::Tensor m_ntt,
    torch::Tensor u_ntt,
    torch::Tensor e0_ntt,
    torch::Tensor e1_ntt,
    torch::Tensor pk0_ntt,
    torch::Tensor pk1_ntt,
    torch::Tensor primes,
    torch::Tensor barrett_mu
) {
    check_cuda_i64(m_ntt, "m_ntt");
    check_cuda_i64(u_ntt, "u_ntt");
    check_cuda_i64(e0_ntt, "e0_ntt");
    check_cuda_i64(e1_ntt, "e1_ntt");
    check_cuda_i64(pk0_ntt, "pk0_ntt");
    check_cuda_i64(pk1_ntt, "pk1_ntt");

    const int B = static_cast<int>(m_ntt.size(0));
    const int L = static_cast<int>(m_ntt.size(1));
    auto c0 = torch::empty_like(m_ntt);
    auto c1 = torch::empty_like(m_ntt);
    if (B == 0) return std::make_tuple(c0, c1);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * L * POLY_N;
    rlwe_encrypt_ntt_fused_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(m_ntt),
        u64_cptr(u_ntt),
        u64_cptr(e0_ntt),
        u64_cptr(e1_ntt),
        u64_cptr(pk0_ntt),
        u64_cptr(pk1_ntt),
        u64_ptr(c0),
        u64_ptr(c1),
        u64_cptr(primes),
        u64_cptr(barrett_mu),
        B,
        L
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(c0, c1);
}

std::tuple<torch::Tensor, torch::Tensor> rlwe_add_ciphertexts(
    torch::Tensor c0_stack,  // [K, B, L, N]
    torch::Tensor c1_stack,  // [K, B, L, N]
    torch::Tensor primes     // [L]
) {
    check_cuda_i64(c0_stack, "c0_stack");
    check_cuda_i64(c1_stack, "c1_stack");
    check_cuda_i64(primes, "primes");
    TORCH_CHECK(c0_stack.dim() == 4 && c0_stack.size(3) == POLY_N, "c0_stack must be [K, B, L, 8192]");

    const int K = static_cast<int>(c0_stack.size(0));
    const int B = static_cast<int>(c0_stack.size(1));
    const int L = static_cast<int>(c0_stack.size(2));
    auto c0_out = torch::empty({B, L, POLY_N}, c0_stack.options());
    auto c1_out = torch::empty({B, L, POLY_N}, c1_stack.options());
    if (K == 0 || B == 0) return std::make_tuple(c0_out, c1_out);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t stride = static_cast<size_t>(B) * L * POLY_N;
    rlwe_add_ciphertexts_kernel<<<div_ceil(stride, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(c0_stack),
        u64_cptr(c1_stack),
        u64_ptr(c0_out),
        u64_ptr(c1_out),
        u64_cptr(primes),
        K,
        B,
        L
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(c0_out, c1_out);
}

torch::Tensor rlwe_decrypt_ntt(
    torch::Tensor c0_ntt,      // [B, L, N]
    torch::Tensor c1_ntt,      // [B, L, N]
    torch::Tensor sk_ntt,      // [L, N]
    torch::Tensor primes,      // [L]
    torch::Tensor barrett_mu   // [L]
) {
    check_cuda_i64(c0_ntt, "c0_ntt");
    check_cuda_i64(c1_ntt, "c1_ntt");
    check_cuda_i64(sk_ntt, "sk_ntt");

    const int B = static_cast<int>(c0_ntt.size(0));
    const int L = static_cast<int>(c0_ntt.size(1));
    auto m_ntt = torch::empty_like(c0_ntt);
    if (B == 0) return m_ntt;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t total = static_cast<size_t>(B) * L * POLY_N;
    rlwe_decrypt_ntt_kernel<<<div_ceil(total, LINEAR_THREADS), LINEAR_THREADS, 0, stream>>>(
        u64_cptr(c0_ntt),
        u64_cptr(c1_ntt),
        u64_cptr(sk_ntt),
        u64_ptr(m_ntt),
        u64_cptr(primes),
        u64_cptr(barrett_mu),
        B,
        L
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return m_ntt;
}

}  // namespace gpu_ckks

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Additive RNS-CKKS CUDA C++ kernels for GPU-accelerated HE-FL (N=8192, slots=4096)";
    m.def("forward_ntt_inplace", &gpu_ckks::forward_ntt_inplace, "64KB Shared-Memory Forward Cooley-Tukey NTT (N=8192)");
    m.def("inverse_ntt_inplace", &gpu_ckks::inverse_ntt_inplace, "64KB Shared-Memory Inverse Gentleman-Sande NTT (N=8192)");
    m.def("ckks_encode_post_ifft", &gpu_ckks::ckks_encode_post_ifft, "Post-IFFT inverse twist + scale + RNS projection");
    m.def("ckks_crt2_pre_fft_twist", &gpu_ckks::ckks_crt2_pre_fft_twist, "2-prime Garner CRT + inv_scale + pre-FFT twist");
    m.def("coeff_encode_rns", &gpu_ckks::coeff_encode_rns, "Coefficient Packing: direct [B, 8192] float -> RNS encode (zero IFFT)");
    m.def("coeff_encode_sample_encrypt_add_e0", &gpu_ckks::coeff_encode_sample_encrypt_add_e0, "Coefficient Packing super-fused 1-pass: encode + Philox(u,e0,e1) + m+e0");
    m.def("coeff_crt2_decode", &gpu_ckks::coeff_crt2_decode, "Coefficient Packing: 2-prime Garner CRT decode -> [B, 8192] float64 (zero FFT)");
    m.def("rlwe_sample_keygen", &gpu_ckks::rlwe_sample_keygen, "In-kernel Philox RLWE KeyGen polynomial sampling");
    m.def("rlwe_keygen_pk_ntt", &gpu_ckks::rlwe_keygen_pk_ntt, "Assemble RLWE public key (pk0, pk1) in NTT domain");
    m.def("rlwe_sample_encrypt_add_e0", &gpu_ckks::rlwe_sample_encrypt_add_e0, "3-NTT optimized: sample (u, e0, e1) and add e0 into m_rns in-place");
    m.def("rlwe_encrypt_ntt_fused_3ntt", &gpu_ckks::rlwe_encrypt_ntt_fused_3ntt, "3-NTT optimized fused RLWE encrypt using T(m+e0), T(u), T(e1)");
    m.def("rlwe_sample_encrypt_noise", &gpu_ckks::rlwe_sample_encrypt_noise, "In-kernel Philox RLWE encryption noise (u, e0, e1) sampling (4-NTT ref)");
    m.def("rlwe_encrypt_ntt_fused", &gpu_ckks::rlwe_encrypt_ntt_fused, "Fused NTT-domain RLWE encryption (4-NTT ref)");
    m.def("rlwe_add_ciphertexts", &gpu_ckks::rlwe_add_ciphertexts, "Vectorized K-client homomorphic ciphertext addition");
    m.def("rlwe_decrypt_ntt", &gpu_ckks::rlwe_decrypt_ntt, "NTT-domain RLWE decryption c0 + c1*sk mod q");
}
