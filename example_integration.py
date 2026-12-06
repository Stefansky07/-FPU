#!/usr/bin/env python
"""
Example: Integrating FPU v0.2.0 with hefl-runtime.

Demonstrates:
1. Standalone high-throughput FPU v0.2.0 usage (BF16 -> INT8/INT4 Group4096 + FPUWorkspace)
2. Direct integration with hefl-runtime's LayoutPlan & SimHEBackend.aggregate_updates_fpu
3. Multi-client GPU aggregation with dequantize_group_slots
"""

import sys
from pathlib import Path

# Auto-discover sibling hefl-runtime checkout if not pip-installed
for sibling in ("hefl-runtime", "hefl_runtime"):
    cand = Path(__file__).resolve().parent.parent / sibling
    if (cand / "hefl").exists():
        sys.path.insert(0, str(cand))
        break

import torch

from fpu import (
    FPUWorkspace,
    FusedUpdateConfig,
    _HAS_TRITON,
    dequantize_group_slots,
    fused_private_update_ref,
    fused_private_update_triton_v2,
)
from fpu.validate import create_test_state_dict

try:
    from hefl.fpu_adapter import FPURunner, FPURuntimeConfig
    from hefl.layout import HeuristicLayoutPlanner
    from hefl.sim_he import SimHEBackend
    from hefl.types import CryptoParams

    HAS_HEFL = True
except ImportError:
    print("INFO: hefl-runtime not found on PYTHONPATH; running standalone examples only")
    HAS_HEFL = False


def example_standalone_v2():
    """Standalone FPU v0.2.0 example (BF16 -> DP Philox-r10 + Online Group4096 + INT8/INT4)."""
    print("=" * 64)
    print("Example 1: Standalone FPU v0.2.0 (BF16 + Group4096 + INT4/INT8)")
    print("=" * 64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = {
        "layer1.weight": torch.randn(512, 256, dtype=torch.bfloat16, device=device),
        "layer1.bias": torch.randn(512, dtype=torch.bfloat16, device=device),
        "layer2.weight": torch.randn(10, 512, dtype=torch.bfloat16, device=device),
        "layer2.bias": torch.randn(10, dtype=torch.bfloat16, device=device),
    }
    flat = torch.cat([t.reshape(-1) for t in state_dict.values()])
    num_params = flat.numel()
    slot_capacity = 4096
    bundle_count = (num_params + slot_capacity - 1) // slot_capacity
    print(f"Device: {device} | Params: {num_params:,} (BF16) | Bundles: {bundle_count}")

    if device.type == "cuda" and _HAS_TRITON:
        ws = FPUWorkspace(device)
        for quant_bits in (8, 4):
            config = FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=0.1,
                quant_bits=quant_bits,
                quant_group_size=4096,
                physical_quantized_output=True,
                client_weight=0.25,
                noise_seed=2026,
                stateless_noise=True,
                rng_rounds=10,
            )
            out = fused_private_update_triton_v2(
                flat,
                config,
                bundle_count=bundle_count,
                slot_capacity=slot_capacity,
                measure_time=True,
                workspace=ws,
            )
            deq = dequantize_group_slots(
                out.packed_slots,
                out.metadata["group_scales"],
                group_size=4096,
                quant_bits=quant_bits,
            )
            print(
                f"  INT{quant_bits}: packed={tuple(out.packed_slots.shape)} ({out.packed_slots.dtype}), "
                f"dequant={tuple(deq.shape)}, total={out.metadata['total_ms']:.3f} ms, "
                f"hbm={out.metadata['effective_hbm_gbps']:.1f} GB/s"
            )
    else:
        config = FusedUpdateConfig(clip_norm=1.0, noise_multiplier=0.1, quant_bits=8, client_weight=0.25)
        out = fused_private_update_ref(
            {k: v.float() for k, v in state_dict.items()},
            config,
            bundle_count=bundle_count,
            slot_capacity=slot_capacity,
            device=device,
            measure_time=True,
        )
        print(f"  TorchRef fallback: packed={tuple(out.packed_slots.shape)}, total={out.metadata['total_ms']:.3f} ms")


def example_with_hefl_runtime():
    """End-to-end integration with hefl-runtime's LayoutPlan + SimHEBackend.aggregate_updates_fpu."""
    print("\n" + "=" * 64)
    print("Example 2: Integration with hefl-runtime (LayoutPlan + SimHEBackend)")
    print("=" * 64)

    if not HAS_HEFL:
        print("Skipping (hefl-runtime not available)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crypto = CryptoParams(
        scheme="CKKS",
        poly_modulus_degree=8192,
        slots=4096,
        coeff_mod_bit_sizes=(60, 40, 40, 60),
    )
    planner = HeuristicLayoutPlanner(crypto)

    state_dicts = [create_test_state_dict("tiny_cnn") for _ in range(4)]
    weights = [0.3, 0.25, 0.25, 0.2]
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

    print(f"Backend: {result.metadata['preprocess_backend']}")
    print(f"Bundles: {layout.bundle_count} | Utilization: {layout.slot_utilization:.1%}")
    print(
        f"Timings: preprocess={result.timings['preprocess_ms']:.3f} ms, "
        f"fpu_pack={result.timings['pack_ms']:.3f} ms, "
        f"agg={result.timings['agg_ms']:.3f} ms"
    )
    print(f"FPU Effective HBM BW: {result.metadata['fpu_hbm_gbps']:.1f} GB/s")


def main():
    example_standalone_v2()
    example_with_hefl_runtime()
    print("\nAll FPU v0.2.0 integration examples completed!")


if __name__ == "__main__":
    main()
