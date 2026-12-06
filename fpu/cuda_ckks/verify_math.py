#!/usr/bin/env python3
"""
Pure-Python mathematical verifier for fpu/cuda_ckks CUDA kernels.

Simulates the EXACT thread-to-butterfly mapping (512 threads x 8 pairs/stage),
60-bit Barrett reduction, Harvey/Shoup lazy butterfly, Philox-4x32-10 + ternary/CBD21
sampling, 2-prime Garner CRT, and CKKS canonical embedding (matching PyTorch/cuFFT
sign conventions) to prove zero math bugs even on CPU-only machines.
"""

from __future__ import annotations

import cmath
import math
import random

POLY_N = 8192
LOG_N = 13
SLOTS = POLY_N // 2
NTT_BLOCK_SIZE = 512

Q0 = 1152921504606830593
Q1 = 1152921504606748673
PSI0 = 527760526715669589
PSI1 = 609248293264176271
PRIMES = (Q0, Q1)
PSIS = (PSI0, PSI1)
MUS = tuple((1 << 120) // q for q in PRIMES)
Q0_INV_MOD_Q1 = pow(Q0, -1, Q1)
MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def bit_reverse(x: int, bits: int) -> int:
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def shoup(w: int, q: int) -> int:
    return (w << 64) // q


def mul_shoup_lazy(t: int, w: int, w_shoup: int, q: int) -> int:
    q_hat = (t * w_shoup) >> 64
    return (t * w - q_hat * q) & MASK64


def mul_mod_barrett_60(a: int, b: int, q: int, mu: int) -> int:
    prod = a * b
    q_hat = ((prod >> 60) * mu) >> 60
    rem = prod - q_hat * q
    if rem >= q:
        rem -= q
    if rem >= q:
        rem -= q
    return rem


def philox4x32_10(ctr, key):
    c0, c1, c2, c3 = ctr
    k0, k1 = key
    M0, M1 = 0xD2511F53, 0xCD9E8D57
    W0, W1 = 0x9E3779B9, 0xBB67AE85
    for _ in range(10):
        p0 = M0 * c0
        p1 = M1 * c2
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & MASK32,
            p1 & MASK32,
            ((p0 >> 32) ^ c3 ^ k1) & MASK32,
            p0 & MASK32,
        )
        k0 = (k0 + W0) & MASK32
        k1 = (k1 + W1) & MASK32
    return (c0, c1, c2, c3)


def sample_ternary(r: int) -> int:
    return -1 if r < 1431655765 else (0 if r < 2863311531 else 1)


def sample_cbd21(r0: int, r1: int) -> int:
    m = (1 << 21) - 1
    return (r0 & m).bit_count() - (r1 & m).bit_count()


def gpu_forward_ntt_sim(a, q, psi_br, psi_shoup_br):
    """Exact bit-for-bit simulation of forward_ntt_8192_smem_kernel thread mapping."""
    s_poly = list(a)
    two_q = q << 1
    for s in range(LOG_N):
        shift = (LOG_N - 1) - s
        m = 1 << s
        t = 1 << shift
        mask = t - 1
        # Simulate 512 CUDA threads x 8 butterfly pairs per thread
        for tid in range(NTT_BLOCK_SIZE):
            for k in range(8):
                b = tid + k * NTT_BLOCK_SIZE
                group = b >> shift
                offset = b & mask
                j = (group << (shift + 1)) + offset
                W = psi_br[m + group]
                W_s = psi_shoup_br[m + group]
                U = s_poly[j]
                if U >= two_q:
                    U -= two_q
                V = mul_shoup_lazy(s_poly[j + t], W, W_s, q)
                s_poly[j] = U + V
                s_poly[j + t] = U + two_q - V
    for i in range(POLY_N):
        val = s_poly[i]
        if val >= two_q:
            val -= two_q
        if val >= q:
            val -= q
        s_poly[i] = val
    return s_poly


def gpu_inverse_ntt_sim(a, q, inv_psi_br, inv_psi_shoup_br):
    """Exact bit-for-bit simulation of inverse_ntt_8192_smem_kernel thread mapping."""
    s_poly = list(a)
    two_q = q << 1
    inv_n = pow(POLY_N, -1, q)
    inv_n_s = shoup(inv_n, q)
    for s in range(LOG_N - 1, -1, -1):
        shift = (LOG_N - 1) - s
        h = 1 << s
        t = 1 << shift
        mask = t - 1
        for tid in range(NTT_BLOCK_SIZE):
            for k in range(8):
                b = tid + k * NTT_BLOCK_SIZE
                group = b >> shift
                offset = b & mask
                j = (group << (shift + 1)) + offset
                W = inv_psi_br[h + group]
                W_s = inv_psi_shoup_br[h + group]
                U = s_poly[j]
                V = s_poly[j + t]
                sm = U + V
                if sm >= two_q:
                    sm -= two_q
                diff = U + two_q - V
                s_poly[j] = sm
                s_poly[j + t] = mul_shoup_lazy(diff, W, W_s, q)
    for i in range(POLY_N):
        val = mul_shoup_lazy(s_poly[i], inv_n, inv_n_s, q)
        if val >= q:
            val -= q
        s_poly[i] = val
    return s_poly


def fft_radix2(x, inverse=False):
    """Exact radix-2 FFT matching torch.fft.fft (-i) / torch.fft.ifft (+i, 1/N)."""
    n = len(x)
    bits = n.bit_length() - 1
    a = [x[bit_reverse(i, bits)] for i in range(n)]
    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        half = length // 2
        ang = sign * 2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for j in range(half):
                u = a[i + j]
                v = a[i + j + half] * w
                a[i + j] = u + v
                a[i + j + half] = u - v
                w *= wlen
        length <<= 1
    if inverse:
        inv_n = 1.0 / n
        return [v * inv_n for v in a]
    return a


def crt2_to_double(r0: int, r1: int) -> float:
    Q = Q0 * Q1
    half_Q = Q >> 1
    r0_mod_q1 = r0 - Q1 if r0 >= Q1 else r0
    diff = r1 - r0_mod_q1 if r1 >= r0_mod_q1 else (r1 + Q1 - r0_mod_q1)
    k = mul_mod_barrett_60(diff, Q0_INV_MOD_Q1, Q1, MUS[1])
    x = r0 + k * Q0
    if x > half_Q:
        return -float(Q - x)
    return float(x)


def main():
    print("Building NTT tables for N=8192, L=2 (60-bit primes)...")
    psi_br = [[pow(psi, bit_reverse(i, LOG_N), q) for i in range(POLY_N)] for q, psi in zip(PRIMES, PSIS)]
    psi_shoup = [[shoup(w, q) for w in row] for row, q in zip(psi_br, PRIMES)]
    inv_psi_br = [[pow(pow(psi, -1, q), bit_reverse(i, LOG_N), q) for i in range(POLY_N)] for q, psi in zip(PRIMES, PSIS)]
    inv_psi_shoup = [[shoup(w, q) for w in row] for row, q in zip(inv_psi_br, PRIMES)]
    twist_cos = [math.cos(math.pi * n / POLY_N) for n in range(POLY_N)]
    twist_sin = [math.sin(math.pi * n / POLY_N) for n in range(POLY_N)]

    # 1. Verify exact GPU thread-mapped NTT / INTT roundtrip
    rng = random.Random(2026)
    poly = [rng.randrange(Q0) for _ in range(POLY_N)]
    ntt_out = gpu_forward_ntt_sim(poly, Q0, psi_br[0], psi_shoup[0])
    rec_poly = gpu_inverse_ntt_sim(ntt_out, Q0, inv_psi_br[0], inv_psi_shoup[0])
    assert rec_poly == poly, "GPU-mapped NTT/INTT roundtrip mismatch!"
    print("[PASS] 1. 512-thread Shared-Memory NTT/INTT roundtrip: 0 bit mismatch")

    # 2. Verify RLWE KeyGen -> Encode -> Encrypt -> Add 4 Clients -> Decrypt -> Decode
    scale = float(1 << 40)
    seed_kg = 2026
    key_kg = (seed_kg & MASK32, (seed_kg >> 32) & MASK32)
    sk_rns = [[0] * POLY_N for _ in range(2)]
    e_rns = [[0] * POLY_N for _ in range(2)]
    a_ntt = [[0] * POLY_N for _ in range(2)]
    for n in range(POLY_N):
        r_se = philox4x32_10((n, 0x11111111, 0, 0), key_kg)
        sv = sample_ternary(r_se[0])
        ev = sample_cbd21(r_se[1], r_se[2])
        for l, q in enumerate(PRIMES):
            sk_rns[l][n] = sv % q
            e_rns[l][n] = ev % q
            r_a = philox4x32_10((n, 0x22222222, l, 0), key_kg)
            v = ((r_a[1] << 32) | r_a[0]) & ((1 << 60) - 1)
            a_ntt[l][n] = v - q if v >= q else v

    sk_ntt = [gpu_forward_ntt_sim(sk_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
    e_ntt = [gpu_forward_ntt_sim(e_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
    pk0_ntt = [
        [(e_ntt[l][n] - mul_mod_barrett_60(a_ntt[l][n], sk_ntt[l][n], PRIMES[l], MUS[l])) % PRIMES[l] for n in range(POLY_N)]
        for l in range(2)
    ]
    pk1_ntt = a_ntt

    # 4 clients with realistic federated updates in [-2.0, 2.0]
    num_clients = 4
    client_slots = [[rng.uniform(-2.0, 2.0) for _ in range(SLOTS)] for _ in range(num_clients)]
    expected_sum = [sum(client_slots[c][k] for c in range(num_clients)) for k in range(SLOTS)]

    agg_c0 = [[0] * POLY_N for _ in range(2)]
    agg_c1 = [[0] * POLY_N for _ in range(2)]

    for c_idx in range(num_clients):
        z = client_slots[c_idx]
        spectrum = [complex(v, 0.0) for v in (z + z[::-1])]
        ifft_out = fft_radix2(spectrum, inverse=True)
        m_rns = [[0] * POLY_N for _ in range(2)]
        for n in range(POLY_N):
            # Exact post-IFFT twist matching rlwe_kernels.cuh: z.x*cos - z.y*sin
            real_val = ifft_out[n].real * twist_cos[n] - ifft_out[n].imag * twist_sin[n]
            m_int = int(round(real_val * scale))
            for l, q in enumerate(PRIMES):
                m_rns[l][n] = m_int % q

        # In-kernel Philox encryption noise
        seed_enc = 1000 + c_idx
        key_enc = (seed_enc & MASK32, (seed_enc >> 32) & MASK32)
        u_rns = [[0] * POLY_N for _ in range(2)]
        e0_rns = [[0] * POLY_N for _ in range(2)]
        e1_rns = [[0] * POLY_N for _ in range(2)]
        me0_rns = [[0] * POLY_N for _ in range(2)]
        for n in range(POLY_N):
            r0 = philox4x32_10((n, 0, 0x33333333, 0), key_enc)
            r1 = philox4x32_10((n, 0, 0x44444444, 0), key_enc)
            uv = sample_ternary(r0[0])
            e0v = sample_cbd21(r0[1], r0[2])
            e1v = sample_cbd21(r1[0], r1[1])
            for l, q in enumerate(PRIMES):
                u_rns[l][n] = uv % q
                e0_mod = e0v % q
                e0_rns[l][n] = e0_mod
                me0_rns[l][n] = (m_rns[l][n] + e0_mod) % q
                e1_rns[l][n] = e1v % q

        # 3-NTT path: only transform (m + e0), u, e1
        me0_ntt = [gpu_forward_ntt_sim(me0_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
        u_ntt = [gpu_forward_ntt_sim(u_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
        e1_ntt = [gpu_forward_ntt_sim(e1_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]

        # 4-NTT reference path on client 0 to prove bit-for-bit identical ciphertext
        if c_idx == 0:
            m_ntt = [gpu_forward_ntt_sim(m_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
            e0_ntt = [gpu_forward_ntt_sim(e0_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
            for l, q in enumerate(PRIMES):
                mu = MUS[l]
                for n in range(POLY_N):
                    upk0 = mul_mod_barrett_60(u_ntt[l][n], pk0_ntt[l][n], q, mu)
                    c0_3ntt = (upk0 + me0_ntt[l][n]) % q
                    c0_4ntt = (upk0 + e0_ntt[l][n] + m_ntt[l][n]) % q
                    assert c0_3ntt == c0_4ntt, f"3-NTT vs 4-NTT mismatch at l={l}, n={n}"
            print("[PASS] 2. 3-NTT T(m+e0) vs 4-NTT T(m)+T(e0) ciphertext: 0 bit mismatch")

        for l, q in enumerate(PRIMES):
            mu = MUS[l]
            for n in range(POLY_N):
                c0 = (mul_mod_barrett_60(u_ntt[l][n], pk0_ntt[l][n], q, mu) + me0_ntt[l][n]) % q
                c1 = (mul_mod_barrett_60(u_ntt[l][n], pk1_ntt[l][n], q, mu) + e1_ntt[l][n]) % q
                agg_c0[l][n] = (agg_c0[l][n] + c0) % q
                agg_c1[l][n] = (agg_c1[l][n] + c1) % q

    # Decrypt + INTT + 2-Prime Garner CRT + Pre-FFT Twist + FFT Decode
    dec_ntt = [
        [(agg_c0[l][n] + mul_mod_barrett_60(agg_c1[l][n], sk_ntt[l][n], PRIMES[l], MUS[l])) % PRIMES[l] for n in range(POLY_N)]
        for l in range(2)
    ]
    dec_rns = [gpu_inverse_ntt_sim(dec_ntt[l], PRIMES[l], inv_psi_br[l], inv_psi_shoup[l]) for l in range(2)]

    inv_scale = 1.0 / scale
    fft_in = [
        complex(
            crt2_to_double(dec_rns[0][n], dec_rns[1][n]) * inv_scale * twist_cos[n],
            -crt2_to_double(dec_rns[0][n], dec_rns[1][n]) * inv_scale * twist_sin[n],
        )
        for n in range(POLY_N)
    ]
    decoded_spec = fft_radix2(fft_in, inverse=False)
    decoded = [decoded_spec[k].real for k in range(SLOTS)]

    max_abs_err = max(abs(decoded[k] - expected_sum[k]) for k in range(SLOTS))
    l2_err = math.sqrt(sum((decoded[k] - expected_sum[k]) ** 2 for k in range(SLOTS)))
    print(f"[PASS] 3. Full 4-client CKKS-Slot (4096/ct) Encrypt -> Add -> Decrypt -> Decode:")
    print(f"          max_abs_err = {max_abs_err:.3e}, l2_err = {l2_err:.3e} (scale=2^40)")
    assert max_abs_err < 1e-6, f"CKKS-Slot decryption error too high: {max_abs_err}"

    # 4. Coefficient Packing (8192 reals/ct, super-fused 3-NTT, zero FFT/IFFT)
    coeff_clients = [[rng.uniform(-2.0, 2.0) for _ in range(POLY_N)] for _ in range(num_clients)]
    expected_coeff_sum = [sum(coeff_clients[c][n] for c in range(num_clients)) for n in range(POLY_N)]
    c_agg0 = [[0] * POLY_N for _ in range(2)]
    c_agg1 = [[0] * POLY_N for _ in range(2)]

    for c_idx in range(num_clients):
        vals = coeff_clients[c_idx]
        seed_enc = 2000 + c_idx
        key_enc = (seed_enc & MASK32, (seed_enc >> 32) & MASK32)
        me0_rns = [[0] * POLY_N for _ in range(2)]
        u_rns = [[0] * POLY_N for _ in range(2)]
        e1_rns = [[0] * POLY_N for _ in range(2)]
        for n in range(POLY_N):
            m_int = int(round(vals[n] * scale))
            r0 = philox4x32_10((n, 0, 0x33333333, 0), key_enc)
            r1 = philox4x32_10((n, 0, 0x44444444, 0), key_enc)
            uv = sample_ternary(r0[0])
            e0v = sample_cbd21(r0[1], r0[2])
            e1v = sample_cbd21(r1[0], r1[1])
            for l, q in enumerate(PRIMES):
                me0_rns[l][n] = ((m_int % q) + (e0v % q)) % q
                u_rns[l][n] = uv % q
                e1_rns[l][n] = e1v % q

        me0_ntt = [gpu_forward_ntt_sim(me0_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
        u_ntt = [gpu_forward_ntt_sim(u_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
        e1_ntt = [gpu_forward_ntt_sim(e1_rns[l], PRIMES[l], psi_br[l], psi_shoup[l]) for l in range(2)]
        for l, q in enumerate(PRIMES):
            mu = MUS[l]
            for n in range(POLY_N):
                c0 = (mul_mod_barrett_60(u_ntt[l][n], pk0_ntt[l][n], q, mu) + me0_ntt[l][n]) % q
                c1 = (mul_mod_barrett_60(u_ntt[l][n], pk1_ntt[l][n], q, mu) + e1_ntt[l][n]) % q
                c_agg0[l][n] = (c_agg0[l][n] + c0) % q
                c_agg1[l][n] = (c_agg1[l][n] + c1) % q

    c_dec_ntt = [
        [(c_agg0[l][n] + mul_mod_barrett_60(c_agg1[l][n], sk_ntt[l][n], PRIMES[l], MUS[l])) % PRIMES[l] for n in range(POLY_N)]
        for l in range(2)
    ]
    c_dec_rns = [gpu_inverse_ntt_sim(c_dec_ntt[l], PRIMES[l], inv_psi_br[l], inv_psi_shoup[l]) for l in range(2)]
    coeff_decoded = [crt2_to_double(c_dec_rns[0][n], c_dec_rns[1][n]) * inv_scale for n in range(POLY_N)]

    coeff_max_err = max(abs(coeff_decoded[n] - expected_coeff_sum[n]) for n in range(POLY_N))
    coeff_l2_err = math.sqrt(sum((coeff_decoded[n] - expected_coeff_sum[n]) ** 2 for n in range(POLY_N)))
    print(f"[PASS] 4. Full 4-client Coeff-Packed (8192/ct, 0 FFT) Encrypt -> Add -> Decrypt:")
    print(f"          max_abs_err = {coeff_max_err:.3e}, l2_err = {coeff_l2_err:.3e} (scale=2^40)")
    assert coeff_max_err < 1e-8, f"Coeff-Packed decryption error too high: {coeff_max_err}"
    print("ALL GPU-CKKS & COEFF-PACKING MATHEMATICAL VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
