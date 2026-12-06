"""
Validation utilities for verifying kernel correctness.
"""

from __future__ import annotations

import sys
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from .types import FusedUpdateConfig, FusedUpdateOutput
from .torch_ref import fused_private_update_ref, flatten_state_dict

try:
    import triton
    from .triton_kernel import (
        FPUWorkspace,
        compute_l2_norm_and_abs_max_triton,
        compute_transformed_abs_max_triton,
        dequantize_group_slots,
        fused_private_update_triton,
        fused_private_update_triton_v2,
        fused_private_update_triton_v2_stream_to_cpu,
        materialize_stateless_noise_triton,
        unpack_int4_slots,
    )
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def check_triton_available() -> bool:
    """Check if Triton is available and CUDA is accessible."""
    if not _HAS_TRITON:
        print("WARNING: Triton not installed, skipping GPU tests")
        return False
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, skipping GPU tests")
        return False
    return True


def _compute_error_metrics(
    ref_slots: torch.Tensor,
    test_slots: torch.Tensor,
) -> Dict[str, float]:
    """Compute absolute and relative error metrics for validation."""
    if ref_slots.numel() == 0:
        return {
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "max_rel_error": 0.0,
            "mean_rel_error": 0.0,
        }

    abs_diff = torch.abs(ref_slots - test_slots)
    ref_abs = torch.abs(ref_slots) + 1e-8
    rel_diff = abs_diff / ref_abs
    return {
        "max_abs_error": float(torch.max(abs_diff).item()),
        "mean_abs_error": float(torch.mean(abs_diff).item()),
        "max_rel_error": float(torch.max(rel_diff).item()),
        "mean_rel_error": float(torch.mean(rel_diff).item()),
    }


def validate_against_reference(
    state_dict: Dict[str, torch.Tensor],
    config: FusedUpdateConfig,
    bundle_count: int,
    slot_capacity: int = 4096,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    backend: str = "triton",
    verbose: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Validate Triton implementation against PyTorch reference.

    Args:
        state_dict: Model update state dict
        config: Fused update configuration
        bundle_count: Number of bundles
        slot_capacity: Slots per bundle
        rtol: Relative tolerance
        atol: Absolute tolerance
        backend: "triton" for the staged Triton path or "triton_v2" for fused path
        verbose: Print details

    Returns:
        passed: Whether validation passed
        metrics: Error metrics
    """
    if not check_triton_available():
        return True, {"skipped": True}

    device = torch.device("cuda")

    # Run reference implementation
    ref_output = fused_private_update_ref(
        state_dict, config, bundle_count, slot_capacity, device, measure_time=False
    )

    # Run Triton implementation
    if backend == "triton":
        triton_output = fused_private_update_triton(
            state_dict, config, bundle_count, slot_capacity, device, measure_time=False
        )
    elif backend == "triton_v2":
        flat_gpu = flatten_state_dict(state_dict).to(device)
        triton_output = fused_private_update_triton_v2(
            flat_gpu, config, bundle_count, slot_capacity, measure_time=False
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # Compare outputs
    ref_slots = ref_output.packed_slots
    triton_slots = triton_output.packed_slots

    metrics = _compute_error_metrics(ref_slots, triton_slots)
    metrics["backend"] = backend

    # Check tolerances
    passed = metrics["max_abs_error"] < atol or metrics["max_rel_error"] < rtol

    if verbose:
        print(f"Validation ({backend}) {'PASSED' if passed else 'FAILED'}:")
        print(f"  Max absolute error: {metrics['max_abs_error']:.2e}")
        print(f"  Mean absolute error: {metrics['mean_abs_error']:.2e}")
        print(f"  Max relative error: {metrics['max_rel_error']:.2e}")
        print(f"  Mean relative error: {metrics['mean_rel_error']:.2e}")

    return passed, metrics


def validate_slot_packing(
    flat: torch.Tensor,
    bundle_count: int,
    slot_capacity: int,
    rtol: float = 1e-5,
    verbose: bool = True,
) -> bool:
    """
    Validate that slot packing preserves values correctly.

    Args:
        flat: Input flat tensor
        bundle_count: Number of bundles
        slot_capacity: Slots per bundle
        rtol: Relative tolerance
        verbose: Print details

    Returns:
        passed: Whether validation passed
    """
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    flat_gpu = flat.to(device)
    num_params = flat_gpu.numel()
    total_slots = bundle_count * slot_capacity

    # Manual packing
    padded = torch.zeros(total_slots, dtype=torch.float32, device=device)
    padded[:num_params] = flat_gpu
    expected = padded.reshape(bundle_count, slot_capacity)

    # Triton packing
    from .triton_kernel import _pack_to_slots_kernel
    packed = torch.zeros(total_slots, dtype=torch.float32, device=device)

    BLOCK_SIZE = 1024
    if num_params > 0:
        grid = (triton.cdiv(num_params, BLOCK_SIZE),)
        _pack_to_slots_kernel[grid](
            flat_gpu,
            packed,
            num_params,
            slot_capacity,
            num_params,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    packed = packed.reshape(bundle_count, slot_capacity)

    # Compare
    max_error = float(torch.max(torch.abs(expected - packed)).item())
    passed = max_error < rtol

    if verbose:
        print(f"Slot packing validation {'PASSED' if passed else 'FAILED'}:")
        print(f"  Max error: {max_error:.2e}")

    return passed


def validate_l2_norm(
    flat: torch.Tensor,
    rtol: float = 1e-5,
    verbose: bool = True,
) -> bool:
    """
    Validate L2 norm computation.

    Args:
        flat: Input tensor
        rtol: Relative tolerance
        verbose: Print details

    Returns:
        passed: Whether validation passed
    """
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    flat_gpu = flat.to(device)

    # Reference
    ref_norm = float(torch.linalg.vector_norm(flat_gpu).item())

    # Triton
    from .triton_kernel import compute_l2_norm_triton
    triton_norm = compute_l2_norm_triton(flat_gpu)

    # Compare
    error = abs(ref_norm - triton_norm) / (ref_norm + 1e-8)
    passed = error < rtol

    if verbose:
        print(f"L2 norm validation {'PASSED' if passed else 'FAILED'}:")
        print(f"  Reference: {ref_norm:.6f}")
        print(f"  Triton: {triton_norm:.6f}")
        print(f"  Relative error: {error:.2e}")

    return passed


def validate_l2_abs_max_fused_stat(
    flat: torch.Tensor,
    rtol: float = 1e-5,
    verbose: bool = True,
) -> bool:
    """Validate the combined L2 + abs-max reduction used by no-noise quantization."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    flat_gpu = flat.to(device)

    ref_norm = float(torch.linalg.vector_norm(flat_gpu).item())
    ref_abs_max = float(torch.max(torch.abs(flat_gpu)).item()) if flat_gpu.numel() else 0.0
    triton_norm, triton_abs_max = compute_l2_norm_and_abs_max_triton(flat_gpu)

    norm_error = abs(ref_norm - triton_norm) / (ref_norm + 1e-8)
    max_error = abs(ref_abs_max - triton_abs_max) / (ref_abs_max + 1e-8)
    passed = norm_error < rtol and max_error < rtol

    if verbose:
        print(f"L2 + abs-max fused stat validation {'PASSED' if passed else 'FAILED'}:")
        print(f"  L2 relative error: {norm_error:.2e}")
        print(f"  Abs-max relative error: {max_error:.2e}")

    return passed


def validate_edge_cases(verbose: bool = True) -> bool:
    """Validate empty updates and argument checks that should fail fast."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    all_passed = True

    if verbose:
        print("\n--- Edge Case Test ---")

    empty_state: Dict[str, torch.Tensor] = {}
    empty_config = FusedUpdateConfig()
    ref_empty = fused_private_update_ref(empty_state, empty_config, 1, 4096, device)
    triton_empty = fused_private_update_triton(empty_state, empty_config, 1, 4096, device)
    flat_empty = torch.empty(0, dtype=torch.float32, device=device)
    v2_empty = fused_private_update_triton_v2(flat_empty, empty_config, 1, 4096)

    for name, output in (("triton", triton_empty), ("triton_v2", v2_empty)):
        metrics = _compute_error_metrics(ref_empty.packed_slots, output.packed_slots)
        passed = metrics["max_abs_error"] == 0.0
        all_passed = all_passed and passed
        if verbose:
            print(f"  Empty update {name}: {'PASSED' if passed else 'FAILED'}")

    state_dict = create_test_state_dict("tiny_mlp")
    flat_gpu = flatten_state_dict(state_dict).to(device)
    too_small_bundle_count = 1
    bad_config = FusedUpdateConfig(quant_bits=1)

    expected_errors = [
        (
            "capacity check",
            lambda: fused_private_update_triton(
                state_dict, empty_config, too_small_bundle_count, 4096, device
            ),
        ),
        (
            "v2 capacity check",
            lambda: fused_private_update_triton_v2(
                flat_gpu, empty_config, too_small_bundle_count, 4096
            ),
        ),
        (
            "invalid quant_bits",
            lambda: fused_private_update_triton(
                state_dict, bad_config, 13, 4096, device
            ),
        ),
    ]

    for label, fn in expected_errors:
        try:
            fn()
        except (TypeError, ValueError):
            passed = True
        else:
            passed = False
        all_passed = all_passed and passed
        if verbose:
            print(f"  {label}: {'PASSED' if passed else 'FAILED'}")

    return all_passed


def validate_quant_stat_folding(
    num_params: int = 1_000_000,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Smoke-test that v2 folds no-noise quantization stats into the L2 pass."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.0,
        quant_bits=8,
        client_weight=1.0,
    )

    output = fused_private_update_triton_v2(
        flat,
        config,
        bundle_count,
        slot_capacity,
        measure_time=True,
    )

    clip_scale = float(output.metadata["clip_scale"])
    expected_abs_max = float(torch.max(torch.abs(flat)).item()) * abs(clip_scale * config.client_weight)
    actual_abs_max = float(output.metadata["quant_abs_max"])
    rel_error = abs(expected_abs_max - actual_abs_max) / (expected_abs_max + 1e-8)
    padding_ok = True
    if output.padding_slots > 0:
        padding_ok = bool(torch.all(output.packed_slots.reshape(-1)[num_params:] == 0).item())
    source_ok = output.metadata.get("quant_stat_source") == "l2_abs_max"
    stat_time_ok = float(output.metadata.get("quant_stat_ms", 0.0)) == 0.0
    passed = rel_error < 1e-5 and padding_ok and source_ok and stat_time_ok

    if verbose:
        print("\n--- Quant Stat Folding Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Quant stat source: {output.metadata.get('quant_stat_source')}")
        print(f"  Abs-max relative error: {rel_error:.2e}")
        print(f"  Quant stat ms: {output.metadata.get('quant_stat_ms', 0.0):.3f}")
        print(f"  Padding zeroed: {'yes' if padding_ok else 'no'}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_large_scale_readiness(
    num_params: int = 1_000_000,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Smoke-test the fused v2 path used by large-scale callers."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    noise = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        client_weight=0.25,
    )

    packed_out = torch.empty(bundle_count, slot_capacity, dtype=torch.float32, device=device)
    output = fused_private_update_triton_v2(
        flat,
        config,
        bundle_count,
        slot_capacity,
        measure_time=True,
        noise=noise,
        packed_out=packed_out,
    )

    clip_scale = float(output.metadata["clip_scale"])
    noise_std = float(output.metadata["noise_std"])
    quant_scale = float(output.metadata["quant_scale"])
    transformed = flat * clip_scale * config.client_weight + noise * noise_std
    qmin = -(2 ** (config.quant_bits - 1))
    qmax = 2 ** (config.quant_bits - 1) - 1
    expected_flat = torch.clamp(torch.round(transformed / quant_scale), qmin, qmax) * quant_scale

    expected = torch.zeros(bundle_count * slot_capacity, dtype=torch.float32, device=device)
    expected[:num_params] = expected_flat
    expected = expected.reshape(bundle_count, slot_capacity)

    metrics = _compute_error_metrics(expected, output.packed_slots)
    output_reused = output.packed_slots.data_ptr() == packed_out.data_ptr()
    stat_abs_max = compute_transformed_abs_max_triton(
        flat,
        noise,
        num_params,
        clip_scale,
        config.client_weight,
        noise_std,
    )
    ref_abs_max = float(torch.max(torch.abs(transformed)).item())
    stat_rel_error = abs(stat_abs_max - ref_abs_max) / (ref_abs_max + 1e-8)
    quant_lsb_ok = metrics["max_abs_error"] <= quant_scale * 1.01

    passed = (
        quant_lsb_ok
        and output_reused
        and stat_rel_error < 1e-5
        and output.metadata.get("noise_source") == "external"
    )

    if verbose:
        print("\n--- Large-Scale Readiness Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Bundles: {bundle_count}")
        print(f"  Output buffer reused: {'yes' if output_reused else 'no'}")
        print(f"  Max absolute error: {metrics['max_abs_error']:.2e}")
        print(f"  Max relative error: {metrics['max_rel_error']:.2e}")
        print(f"  Quant scale: {quant_scale:.2e}")
        print(f"  Abs-max stat relative error: {stat_rel_error:.2e}")
        print(f"  Kernel launches: {output.metadata.get('kernel_launch_count', 0)}")
        print(f"  Noise bytes: {output.metadata.get('noise_bytes', 0):,}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_physical_int8_output(
    num_params: int = 1_000_000,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate that physical_quantized_output=True produces real int8 output.

    This is the critical test for the 12GB vs 3GB output size question.
    With quant_bits=8 and physical_quantized_output=True, the packed tensor
    must be int8, and output_bytes must be total_slots * 1 (not * 4).
    """
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    total_slots = bundle_count * slot_capacity

    # --- Run float32 path (physical_quantized_output=False) ---
    config_f32 = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.0,
        quant_bits=8,
        client_weight=1.0,
        physical_quantized_output=False,
    )
    out_f32 = fused_private_update_triton_v2(
        flat, config_f32, bundle_count, slot_capacity, measure_time=True,
    )

    # --- Run int8 path (physical_quantized_output=True) ---
    config_i8 = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.0,
        quant_bits=8,
        client_weight=1.0,
        physical_quantized_output=True,
    )
    out_i8 = fused_private_update_triton_v2(
        flat, config_i8, bundle_count, slot_capacity, measure_time=True,
    )

    # --- Checks ---
    dtype_ok = out_i8.packed_slots.dtype == torch.int8
    f32_dtype_ok = out_f32.packed_slots.dtype == torch.float32

    actual_bytes_i8 = out_i8.packed_slots.numel() * out_i8.packed_slots.element_size()
    actual_bytes_f32 = out_f32.packed_slots.numel() * out_f32.packed_slots.element_size()
    bytes_ratio = actual_bytes_f32 / max(actual_bytes_i8, 1)
    compression_ok = abs(bytes_ratio - 4.0) < 0.01  # int8 is 4x smaller

    reported_bytes_ok = out_i8.metadata.get("output_bytes", 0) == actual_bytes_i8
    format_ok = out_i8.metadata.get("output_format") == "int8_quantized"

    # Round-trip correctness: dequantize int8 and compare to float32 path
    quant_scale_i8 = float(out_i8.metadata.get("quant_scale", 1.0))
    dequantized = out_i8.packed_slots.float() * quant_scale_i8
    # The float32 path already did quantize→dequantize, so they should match
    quant_scale_f32 = float(out_f32.metadata.get("quant_scale", 1.0))
    max_err = float(torch.max(torch.abs(dequantized - out_f32.packed_slots)).item())
    # Allow up to 1 quantization step difference due to scale rounding
    max_allowed_err = max(quant_scale_i8, quant_scale_f32) * 1.01
    numerics_ok = max_err <= max_allowed_err

    # Padding check: slots beyond num_params should be 0
    padding_ok = True
    if out_i8.padding_slots > 0:
        padding_vals = out_i8.packed_slots.reshape(-1)[num_params:]
        padding_ok = bool(torch.all(padding_vals == 0).item())

    passed = dtype_ok and f32_dtype_ok and compression_ok and reported_bytes_ok and format_ok and numerics_ok and padding_ok

    if verbose:
        print("\n--- Physical Int8 Output Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Float32 output:")
        print(f"    dtype={out_f32.packed_slots.dtype}, bytes={actual_bytes_f32:,}")
        print(f"    format={out_f32.metadata.get('output_format')}")
        print(f"  Int8 output:")
        print(f"    dtype={out_i8.packed_slots.dtype}, bytes={actual_bytes_i8:,}")
        print(f"    format={out_i8.metadata.get('output_format')}")
        print(f"  Compression ratio: {bytes_ratio:.2f}x (expect 4.00x)")
        print(f"  Reported output_bytes matches actual: {'yes' if reported_bytes_ok else 'NO'}")
        print(f"  Round-trip max error: {max_err:.2e} (allowed: {max_allowed_err:.2e})")
        print(f"  Padding zeroed: {'yes' if padding_ok else 'NO'}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_stateless_noise_reproducibility(
    num_params: int = 100_000,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate seeded stateless Triton noise is reproducible and buffer-free."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity

    config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=1234,
        stateless_noise=True,
    )
    out_a = fused_private_update_triton_v2(
        flat, config, bundle_count, slot_capacity, measure_time=True,
    )
    out_b = fused_private_update_triton_v2(
        flat, config, bundle_count, slot_capacity, measure_time=True,
    )
    materialized_noise = materialize_stateless_noise_triton(
        num_params, seed=1234, device=device,
    )
    external_ref_config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
    )
    out_external_ref = fused_private_update_triton_v2(
        flat,
        external_ref_config,
        bundle_count,
        slot_capacity,
        measure_time=True,
        noise=materialized_noise,
    )

    config_other_seed = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=1235,
        stateless_noise=True,
    )
    out_c = fused_private_update_triton_v2(
        flat, config_other_seed, bundle_count, slot_capacity, measure_time=True,
    )

    same_seed_ok = bool(torch.equal(out_a.packed_slots, out_b.packed_slots))
    different_seed_changes = bool(not torch.equal(out_a.packed_slots, out_c.packed_slots))
    external_ref_ok = bool(torch.equal(out_a.packed_slots, out_external_ref.packed_slots))
    scale_ref_ok = (
        abs(float(out_a.metadata.get("quant_scale", 0.0))
            - float(out_external_ref.metadata.get("quant_scale", -1.0)))
        < 1e-12
    )
    stateless_abs_max = compute_transformed_abs_max_triton(
        flat,
        flat,
        num_params,
        float(out_a.metadata["clip_scale"]),
        config.client_weight,
        float(out_a.metadata["noise_std"]),
        stateless_noise=True,
        noise_seed=1234,
    )
    ref_abs_max = compute_transformed_abs_max_triton(
        flat,
        materialized_noise,
        num_params,
        float(out_a.metadata["clip_scale"]),
        config.client_weight,
        float(out_a.metadata["noise_std"]),
    )
    stat_ref_ok = abs(stateless_abs_max - ref_abs_max) / (abs(ref_abs_max) + 1e-8) < 1e-6
    source_ok = out_a.metadata.get("noise_source") == "stateless"
    bytes_ok = int(out_a.metadata.get("noise_bytes", -1)) == 0
    seed_ok = out_a.metadata.get("noise_seed") == 1234
    passed = (
        same_seed_ok
        and different_seed_changes
        and external_ref_ok
        and scale_ref_ok
        and stat_ref_ok
        and source_ok
        and bytes_ok
        and seed_ok
    )

    if verbose:
        print("\n--- Stateless Noise Reproducibility Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Same seed deterministic: {'yes' if same_seed_ok else 'NO'}")
        print(f"  Different seed changes output: {'yes' if different_seed_changes else 'NO'}")
        print(f"  Matches materialized external-noise reference: {'yes' if external_ref_ok else 'NO'}")
        print(f"  Quant scale matches reference: {'yes' if scale_ref_ok else 'NO'}")
        print(f"  Abs-max stat matches reference: {'yes' if stat_ref_ok else 'NO'}")
        print(f"  Noise source: {out_a.metadata.get('noise_source')}")
        print(f"  Noise bytes: {out_a.metadata.get('noise_bytes')}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_fixed_quant_scale_fast_path(
    num_params: int = 100_000,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate fixed quant scale skips transformed abs-max statistics."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    fixed_scale = 1.0 / 127.0

    config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=42,
        stateless_noise=True,
        fixed_quant_scale=fixed_scale,
    )
    output = fused_private_update_triton_v2(
        flat, config, bundle_count, slot_capacity, measure_time=True,
    )

    noise = materialize_stateless_noise_triton(num_params, seed=42, device=device)
    clip_scale = float(output.metadata["clip_scale"])
    noise_std = float(output.metadata["noise_std"])
    transformed = flat * (clip_scale * config.client_weight) + noise * noise_std
    qmin = -(2 ** (config.quant_bits - 1))
    qmax = 2 ** (config.quant_bits - 1) - 1
    expected_q = torch.clamp(torch.round(transformed / fixed_scale), qmin, qmax).to(torch.int8)
    expected = torch.zeros(bundle_count * slot_capacity, dtype=torch.int8, device=device)
    expected[:num_params] = expected_q
    expected = expected.reshape(bundle_count, slot_capacity)

    output_ok = bool(torch.equal(output.packed_slots, expected))
    saturation_rate = float(((expected_q == qmin) | (expected_q == qmax)).float().mean().item())
    dequantized = expected_q.float() * fixed_scale
    max_recon_error = float(torch.max(torch.abs(dequantized - transformed)).item())
    finite_error_ok = math.isfinite(max_recon_error)
    source_ok = output.metadata.get("quant_stat_source") == "fixed_scale"
    stat_time_ok = float(output.metadata.get("quant_stat_ms", -1.0)) == 0.0
    scale_ok = abs(float(output.metadata.get("quant_scale", 0.0)) - fixed_scale) < 1e-12
    noise_ok = output.metadata.get("noise_source") == "stateless"
    dtype_ok = output.packed_slots.dtype == torch.int8
    passed = (
        source_ok
        and stat_time_ok
        and scale_ok
        and noise_ok
        and dtype_ok
        and output_ok
        and finite_error_ok
    )

    if verbose:
        print("\n--- Fixed Quant Scale Fast Path Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Quant stat source: {output.metadata.get('quant_stat_source')}")
        print(f"  Quant stat ms: {output.metadata.get('quant_stat_ms', 0.0):.3f}")
        print(f"  Quant scale: {output.metadata.get('quant_scale'):.6e}")
        print(f"  Noise source: {output.metadata.get('noise_source')}")
        print(f"  Output matches manual fixed-scale int8: {'yes' if output_ok else 'NO'}")
        print(f"  Saturation rate: {saturation_rate:.4%}")
        print(f"  Max reconstruction error: {max_recon_error:.3e}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_chunked_v2_paths(
    num_params: int = 100_000,
    slot_capacity: int = 4096,
    chunk_size: int = 8192,
    verbose: bool = True,
) -> bool:
    """Validate chunked launches match unchunked fixed-scale output."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    fixed_scale = 1.0 / 127.0

    base_config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=2027,
        stateless_noise=True,
        fixed_quant_scale=fixed_scale,
    )
    chunk_config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=2027,
        stateless_noise=True,
        fixed_quant_scale=fixed_scale,
        chunk_size=chunk_size,
    )
    chunk_scale_config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=2027,
        stateless_noise=True,
        chunk_size=chunk_size,
        chunk_quant_scale=True,
    )

    base = fused_private_update_triton_v2(
        flat, base_config, bundle_count, slot_capacity, measure_time=True,
    )
    chunked = fused_private_update_triton_v2(
        flat, chunk_config, bundle_count, slot_capacity, measure_time=True,
    )
    chunk_scaled = fused_private_update_triton_v2(
        flat, chunk_scale_config, bundle_count, slot_capacity, measure_time=True,
    )

    output_match = bool(torch.equal(base.packed_slots, chunked.packed_slots))
    chunk_count = int(chunked.metadata.get("chunk_count", 0))
    expected_chunks = (bundle_count * slot_capacity + chunk_size - 1) // chunk_size
    chunk_count_ok = chunk_count == expected_chunks
    scale_list_ok = len(chunk_scaled.metadata.get("chunk_quant_scales", [])) == expected_chunks
    source_ok = chunk_scaled.metadata.get("quant_stat_source") == "chunk_abs_max"
    dtype_ok = chunk_scaled.packed_slots.dtype == torch.int8
    padding_ok = True
    if chunk_scaled.padding_slots > 0:
        padding = chunk_scaled.packed_slots.reshape(-1)[num_params:]
        padding_ok = bool(torch.all(padding == 0).item())

    passed = output_match and chunk_count_ok and scale_list_ok and source_ok and dtype_ok and padding_ok

    if verbose:
        print("\n--- Chunked V2 Path Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Chunk size: {chunk_size:,}")
        print(f"  Chunk count: {chunk_count} (expected {expected_chunks})")
        print(f"  Fixed-scale chunk output matches unchunked: {'yes' if output_match else 'NO'}")
        print(f"  Chunk scale entries: {len(chunk_scaled.metadata.get('chunk_quant_scales', []))}")
        print(f"  Chunk quant source: {chunk_scaled.metadata.get('quant_stat_source')}")
        print(f"  Padding zeroed: {'yes' if padding_ok else 'NO'}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_stream_to_cpu_matches_full_output(
    num_params: int = 100_000,
    slot_capacity: int = 4096,
    chunk_size: int = 8192,
    verbose: bool = True,
) -> bool:
    """Validate streaming int8 chunks reconstruct the normal full output."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=2027,
        stateless_noise=True,
        fixed_clip_scale=1.0,
        fixed_quant_scale=1.0 / 127.0,
        chunk_size=chunk_size,
    )

    full = fused_private_update_triton_v2(
        flat, config, bundle_count, slot_capacity, measure_time=True,
    )
    streamed = fused_private_update_triton_v2_stream_to_cpu(
        flat,
        config,
        bundle_count,
        slot_capacity=slot_capacity,
        chunk_size=chunk_size,
        keep_cpu_chunks=True,
    )

    reconstructed = torch.cat(streamed["cpu_chunks"]).reshape(bundle_count, slot_capacity)
    output_match = bool(torch.equal(reconstructed, full.packed_slots.cpu()))
    source_ok = streamed.get("noise_source") == "stateless"
    bytes_ok = streamed.get("noise_bytes") == 0
    stat_ok = streamed.get("quant_stat_source") == "fixed_scale"
    chunk_count_ok = streamed.get("chunk_count", 0) == (
        (bundle_count * slot_capacity + chunk_size - 1) // chunk_size
    )
    passed = output_match and source_ok and bytes_ok and stat_ok and chunk_count_ok

    if verbose:
        print("\n--- Stream-to-CPU Output Test ---")
        print(f"  Params: {num_params:,}")
        print(f"  Chunk size: {chunk_size:,}")
        print(f"  Chunk count: {streamed.get('chunk_count')}")
        print(f"  Reconstructed output matches full output: {'yes' if output_match else 'NO'}")
        print(f"  Noise source: {streamed.get('noise_source')}")
        print(f"  Quant stat source: {streamed.get('quant_stat_source')}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_bf16_fp16_native_input(
    num_params: int = 100_005,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate BF16 and FP16 native inputs match FP32-upcast reference without copy."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    base_f32 = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity

    all_passed = True
    for dtype, label in ((torch.bfloat16, "bfloat16"), (torch.float16, "float16")):
        flat_lp = base_f32.to(dtype)
        flat_ref = flat_lp.float()
        config = FusedUpdateConfig(
            clip_norm=1.0,
            noise_multiplier=0.1,
            quant_bits=8,
            physical_quantized_output=True,
            noise_seed=777,
            stateless_noise=True,
            quant_group_size=4096,
        )
        out_lp = fused_private_update_triton_v2(
            flat_lp, config, bundle_count, slot_capacity, measure_time=True,
        )
        out_ref = fused_private_update_triton_v2(
            flat_ref, config, bundle_count, slot_capacity, measure_time=True,
        )
        dtype_reported = out_lp.metadata.get("input_dtype") == label
        bytes_ok = out_lp.metadata.get("input_bytes") == num_params * 2
        exact_match = bool(torch.equal(out_lp.packed_slots, out_ref.packed_slots))
        scale_err = float(
            torch.max(torch.abs(out_lp.metadata["group_scales"] - out_ref.metadata["group_scales"])).item()
        )
        passed = dtype_reported and bytes_ok and exact_match and scale_err < 1e-6
        all_passed = all_passed and passed
        if verbose:
            print(f"\n--- Native {label.upper()} Input Test ---")
            print(f"  input_dtype={out_lp.metadata.get('input_dtype')}, input_bytes={out_lp.metadata.get('input_bytes'):,}")
            print(f"  Exact int8 match vs FP32-cast: {'yes' if exact_match else 'NO'}")
            print(f"  Max group scale diff: {scale_err:.2e}")
            print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return all_passed


def validate_physical_int4_and_int16_output(
    num_params: int = 100_005,  # intentionally odd to test INT4 tail nibble padding
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate bit-packed physical INT4 (8x vs FP32) and physical INT16 outputs."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    total_slots = bundle_count * slot_capacity

    # --- Physical INT4 ---
    cfg_i4 = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.05,
        quant_bits=4,
        physical_quantized_output=True,
        noise_seed=123,
        stateless_noise=True,
    )
    out_i4 = fused_private_update_triton_v2(
        flat, cfg_i4, bundle_count, slot_capacity, measure_time=True,
    )
    noise = materialize_stateless_noise_triton(num_params, seed=123, device=device)
    transformed = flat * float(out_i4.metadata["clip_scale"]) + noise * float(out_i4.metadata["noise_std"])
    scale_i4 = float(out_i4.metadata["quant_scale"])
    expected_i4 = torch.zeros(total_slots, dtype=torch.int8, device=device)
    expected_i4[:num_params] = torch.clamp(torch.round(transformed / scale_i4), -8, 7).to(torch.int8)
    expected_i4 = expected_i4.reshape(bundle_count, slot_capacity)

    unpacked_i4 = unpack_int4_slots(out_i4.packed_slots)
    i4_shape_ok = tuple(out_i4.packed_slots.shape) == (bundle_count, slot_capacity // 2)
    i4_dtype_ok = out_i4.packed_slots.dtype == torch.uint8
    i4_bytes_ok = out_i4.metadata.get("output_bytes") == total_slots // 2
    i4_max_diff = int(torch.max(torch.abs(unpacked_i4.int() - expected_i4.int())).item())
    i4_padding_ok = bool(torch.all(unpacked_i4.reshape(-1)[num_params:] == 0).item())
    i4_ok = i4_shape_ok and i4_dtype_ok and i4_bytes_ok and i4_max_diff <= 1 and i4_padding_ok

    # --- Physical INT16 ---
    cfg_i16 = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.0,
        quant_bits=16,
        physical_quantized_output=True,
    )
    out_i16 = fused_private_update_triton_v2(
        flat, cfg_i16, bundle_count, slot_capacity, measure_time=True,
    )
    i16_dtype_ok = out_i16.packed_slots.dtype == torch.int16
    i16_bytes_ok = out_i16.metadata.get("output_bytes") == total_slots * 2
    i16_padding_ok = bool(torch.all(out_i16.packed_slots.reshape(-1)[num_params:] == 0).item())
    i16_deq = out_i16.packed_slots.float() * float(out_i16.metadata["quant_scale"])
    expected_scaled = torch.zeros(total_slots, dtype=torch.float32, device=device)
    expected_scaled[:num_params] = flat * float(out_i16.metadata["clip_scale"])
    i16_err = float(torch.max(torch.abs(i16_deq.reshape(-1) - expected_scaled)).item())
    i16_ok = i16_dtype_ok and i16_bytes_ok and i16_padding_ok and i16_err <= float(out_i16.metadata["quant_scale"]) * 1.01

    passed = i4_ok and i16_ok
    if verbose:
        print("\n--- Physical INT4 & INT16 Output Test ---")
        print(f"  INT4 shape={tuple(out_i4.packed_slots.shape)}, bytes={out_i4.metadata.get('output_bytes'):,}, max_q_diff={i4_max_diff}, pad_zero={i4_padding_ok}")
        print(f"  INT16 dtype={out_i16.packed_slots.dtype}, bytes={out_i16.metadata.get('output_bytes'):,}, deq_err={i16_err:.2e}, pad_zero={i16_padding_ok}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_per_group_online_quant(
    num_params: int = 100_005,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate single-pass online per-group quantization (1024/2048/4096) with DP noise."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    flat = torch.randn(num_params, generator=gen, device=device, dtype=torch.float32)
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    total_slots = bundle_count * slot_capacity
    noise = materialize_stateless_noise_triton(num_params, seed=99, device=device)

    all_passed = True
    for gsize in (1024, 2048, 4096):
        cfg = FusedUpdateConfig(
            clip_norm=1.0,
            noise_multiplier=0.1,
            quant_bits=8,
            physical_quantized_output=True,
            noise_seed=99,
            stateless_noise=True,
            quant_group_size=gsize,
        )
        out = fused_private_update_triton_v2(
            flat, cfg, bundle_count, slot_capacity, measure_time=True,
        )
        # Also test chunked consistency with group_size
        cfg_chunked = FusedUpdateConfig(
            clip_norm=1.0,
            noise_multiplier=0.1,
            quant_bits=8,
            physical_quantized_output=True,
            noise_seed=99,
            stateless_noise=True,
            quant_group_size=gsize,
            chunk_size=gsize * 2,
        )
        out_chunked = fused_private_update_triton_v2(
            flat, cfg_chunked, bundle_count, slot_capacity, measure_time=True,
        )

        # Manual per-group reference
        transformed = torch.zeros(total_slots, dtype=torch.float32, device=device)
        transformed[:num_params] = flat * float(out.metadata["clip_scale"]) + noise * float(out.metadata["noise_std"])
        deq = dequantize_group_slots(
            out.packed_slots, out.metadata["group_scales"], group_size=gsize, quant_bits=8
        ).reshape(-1)
        max_group_scale = float(out.metadata["group_scales"].max().item())
        max_recon_err = float(torch.max(torch.abs(deq[:num_params] - transformed[:num_params])).item())

        no_pass2 = float(out.metadata.get("quant_stat_ms", -1.0)) == 0.0
        chunk_eq = bool(
            torch.equal(out.packed_slots, out_chunked.packed_slots)
            and torch.equal(out.metadata["group_scales"], out_chunked.metadata["group_scales"])
        )
        recon_ok = max_recon_err <= max_group_scale * 0.55
        pad_ok = bool(torch.all(out.packed_slots.reshape(-1)[num_params:] == 0).item())
        passed = no_pass2 and chunk_eq and recon_ok and pad_ok
        all_passed = all_passed and passed

        if verbose:
            print(f"\n--- Online Per-Group Quant Test (group_size={gsize}) ---")
            print(f"  quant_stat_ms={out.metadata.get('quant_stat_ms', 0.0):.3f} (expect 0.0)")
            print(f"  chunked exact match: {'yes' if chunk_eq else 'NO'}")
            print(f"  max recon err: {max_recon_err:.3e} (<= 0.55 * max_scale={max_group_scale * 0.55:.3e})")
            print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return all_passed


def validate_dynamic_cuda_graph(
    num_params: int = 100_000,
    slot_capacity: int = 4096,
    verbose: bool = True,
) -> bool:
    """Validate FULL dynamic L2 + stateless DP noise + per-group quant captures into CUDA Graph."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    total_slots = bundle_count * slot_capacity

    flat = torch.randn(num_params, device=device, dtype=torch.bfloat16)
    packed_out = torch.empty(total_slots, dtype=torch.int8, device=device)
    group_scales_out = torch.empty(total_slots // 4096, dtype=torch.float32, device=device)
    ws = FPUWorkspace(device)

    config = FusedUpdateConfig(
        clip_norm=1.0,
        noise_multiplier=0.1,
        quant_bits=8,
        physical_quantized_output=True,
        noise_seed=2026,
        stateless_noise=True,
        quant_group_size=4096,
    )

    # Warmup / compile / autotune before capture
    for _ in range(3):
        fused_private_update_triton_v2(
            flat, config, bundle_count, slot_capacity,
            packed_out=packed_out, workspace=ws, group_scales_out=group_scales_out,
            sync_metadata=False,
        )
    torch.cuda.synchronize()

    # Capture FULL dynamic pipeline (dynamic L2 norm -> clip -> noise -> group quant -> int8 pack)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_private_update_triton_v2(
            flat, config, bundle_count, slot_capacity,
            packed_out=packed_out, workspace=ws, group_scales_out=group_scales_out,
            sync_metadata=False,
        )
    torch.cuda.synchronize()

    # Mutate input in-place with a completely different magnitude & replay graph
    flat.copy_(torch.randn(num_params, device=device, dtype=torch.bfloat16) * 5.0)
    g.replay()
    torch.cuda.synchronize()
    graph_packed = packed_out.clone().reshape(bundle_count, slot_capacity)
    graph_scales = group_scales_out.clone()

    # Compare against eager execution on the mutated input
    eager = fused_private_update_triton_v2(
        flat, config, bundle_count, slot_capacity, measure_time=False,
    )
    packed_match = bool(torch.equal(graph_packed, eager.packed_slots))
    scales_match = bool(torch.equal(graph_scales, eager.metadata["group_scales"]))
    passed = packed_match and scales_match

    if verbose:
        print("\n--- Full Dynamic CUDA Graph Capture Test ---")
        print(f"  Packed int8 matches eager after in-place input update: {'yes' if packed_match else 'NO'}")
        print(f"  Group scales match eager: {'yes' if scales_match else 'NO'}")
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_zero_noise_bytes_and_large_offset_rng(verbose: bool = True) -> bool:
    """Verify noise_bytes==0 when noise is off, 64-bit RNG streams don't wrap past 2^33,
    and hardware-SFU Box-Muller produces finite standard normal N(0, 1) samples."""
    if not check_triton_available():
        return True

    device = torch.device("cuda")
    flat = torch.randn(8192, device=device, dtype=torch.float32)
    cfg = FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.0, quant_bits=8)
    out = fused_private_update_triton_v2(flat, cfg, 2, 4096, measure_time=True)
    zero_bytes_ok = int(out.metadata.get("noise_bytes", -1)) == 0

    # Check 64-bit collision-free Philox streams across the 2^33 (8.59B) boundary
    n_low = materialize_stateless_noise_triton(4096, seed=42, device=device, base_offset=0)
    n_high = materialize_stateless_noise_triton(4096, seed=42, device=device, base_offset=1 << 33)
    n_high_repeat = materialize_stateless_noise_triton(4096, seed=42, device=device, base_offset=1 << 33)
    distinct_ok = bool(not torch.equal(n_low, n_high))
    deterministic_ok = bool(torch.equal(n_high, n_high_repeat))

    # Statistical sanity check on 1M samples for both Philox-4x32-10 and Philox-4x32-7
    dist_ok = True
    stat_lines = []
    for rounds in (10, 7):
        sample = materialize_stateless_noise_triton(1_048_576, seed=2026, device=device, rng_rounds=rounds)
        all_finite = bool(torch.isfinite(sample).all().item())
        mean_val = float(sample.mean().item())
        std_val = float(sample.std().item())
        ok_r = all_finite and abs(mean_val) < 0.01 and abs(std_val - 1.0) < 0.01
        dist_ok = dist_ok and ok_r
        stat_lines.append(f"  Philox-r{rounds} (1M samples): finite={all_finite}, mean={mean_val:+.5f}, std={std_val:.5f}")

    passed = zero_bytes_ok and distinct_ok and deterministic_ok and dist_ok

    if verbose:
        print("\n--- Zero Noise Bytes, 64-Bit RNG & Gaussian Distribution Test ---")
        print(f"  noise_bytes==0 when noise disabled: {'yes' if zero_bytes_ok else 'NO'}")
        print(f"  Offset 0 vs 2^33 (8.59B) distinct: {'yes' if distinct_ok else 'NO'}")
        print(f"  Offset 2^33 deterministic: {'yes' if deterministic_ok else 'NO'}")
        for line in stat_lines:
            print(line)
        print(f"  Result: {'PASSED' if passed else 'FAILED'}")

    return passed


def create_test_state_dict(
    model_type: str = "tiny_cnn",
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Create a test state dict for validation.

    Args:
        model_type: Type of model (tiny_cnn, tiny_mlp, resnet18)
        seed: Random seed

    Returns:
        state_dict: Test state dict
    """
    gen = torch.Generator()
    gen.manual_seed(seed)

    if model_type == "tiny_cnn":
        return {
            "conv1.weight": torch.randn(8, 3, 3, 3, generator=gen),
            "conv1.bias": torch.randn(8, generator=gen),
            "conv2.weight": torch.randn(16, 8, 3, 3, generator=gen),
            "conv2.bias": torch.randn(16, generator=gen),
            "fc1.weight": torch.randn(128, 16 * 6 * 6, generator=gen),
            "fc1.bias": torch.randn(128, generator=gen),
            "fc2.weight": torch.randn(10, 128, generator=gen),
            "fc2.bias": torch.randn(10, generator=gen),
        }
    elif model_type == "tiny_mlp":
        return {
            "fc1.weight": torch.randn(64, 784, generator=gen),
            "fc1.bias": torch.randn(64, generator=gen),
            "fc2.weight": torch.randn(32, 64, generator=gen),
            "fc2.bias": torch.randn(32, generator=gen),
            "fc3.weight": torch.randn(10, 32, generator=gen),
            "fc3.bias": torch.randn(10, generator=gen),
        }
    elif model_type == "resnet18":
        # Simplified ResNet18-like structure
        return {
            "conv1.weight": torch.randn(64, 3, 7, 7, generator=gen),
            "bn1.weight": torch.randn(64, generator=gen),
            "bn1.bias": torch.randn(64, generator=gen),
            "layer1.0.conv1.weight": torch.randn(64, 64, 3, 3, generator=gen),
            "layer1.0.bn1.weight": torch.randn(64, generator=gen),
            "layer1.0.conv2.weight": torch.randn(64, 64, 3, 3, generator=gen),
            "layer1.0.bn2.weight": torch.randn(64, generator=gen),
            "fc.weight": torch.randn(10, 512, generator=gen),
            "fc.bias": torch.randn(10, generator=gen),
        }
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_validation_suite(
    verbose: bool = True,
) -> bool:
    """
    Run complete validation suite.

    Args:
        verbose: Print details

    Returns:
        all_passed: Whether all tests passed
    """
    if not check_triton_available():
        print("Skipping validation (Triton/CUDA not available)")
        return True

    all_passed = True

    # Test configurations
    configs = [
        ("baseline", FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.0, quant_bits=0)),
        ("noise_only", FusedUpdateConfig(clip_norm=0.5, noise_multiplier=0.1, quant_bits=0, noise_seed=42)),
        ("quant_only", FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.0, quant_bits=8)),
        ("noise_quant", FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.1, quant_bits=8, noise_seed=42)),
        (
            "weighted_noise_quant",
            FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=0.1,
                quant_bits=8,
                client_weight=0.25,
                noise_seed=42,
            ),
        ),
    ]

    models = ["tiny_cnn", "tiny_mlp"]
    backends = ["triton", "triton_v2"]

    for model_type in models:
        state_dict = create_test_state_dict(model_type)
        num_params = sum(t.numel() for t in state_dict.values())
        bundle_count = (num_params + 4095) // 4096  # Ceiling division

        for i, (config_name, config) in enumerate(configs):
            for backend in backends:
                if verbose:
                    print(f"\n--- Test {model_type} config {i} ({config_name}) backend={backend} ---")

                passed, metrics = validate_against_reference(
                    state_dict, config, bundle_count, backend=backend, verbose=verbose
                )
                if not passed:
                    all_passed = False

    # Test L2 norm
    if verbose:
        print("\n--- L2 Norm Test ---")
    flat = torch.randn(10000)
    if not validate_l2_norm(flat, verbose=verbose):
        all_passed = False
    if not validate_l2_abs_max_fused_stat(flat, verbose=verbose):
        all_passed = False

    # Test slot packing
    if verbose:
        print("\n--- Slot Packing Test ---")
    flat = torch.randn(5000)
    if not validate_slot_packing(flat, 2, 4096, verbose=verbose):
        all_passed = False

    for test_fn in (
        validate_edge_cases,
        validate_quant_stat_folding,
        validate_large_scale_readiness,
        validate_physical_int8_output,
        validate_stateless_noise_reproducibility,
        validate_fixed_quant_scale_fast_path,
        validate_chunked_v2_paths,
        validate_stream_to_cpu_matches_full_output,
        validate_bf16_fp16_native_input,
        validate_physical_int4_and_int16_output,
        validate_per_group_online_quant,
        validate_dynamic_cuda_graph,
        validate_zero_noise_bytes_and_large_offset_rng,
    ):
        if not test_fn(verbose=verbose):
            all_passed = False

    if verbose:
        print(f"\n{'='*50}")
        print(f"Validation {'PASSED' if all_passed else 'FAILED'}")

    return all_passed


if __name__ == "__main__":
    success = run_validation_suite(verbose=True)
    sys.exit(0 if success else 1)
