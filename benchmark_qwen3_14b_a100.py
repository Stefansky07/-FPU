#!/usr/bin/env python
"""
Qwen3-14B Single-Card A100 Peak Throughput Benchmark for FPU-Kernel.

Targets Qwen3-14B (~14.8B parameters, native BF16 = 29.6 GB input) on an A100-80GB
(2,039 GB/s HBM2e peak bandwidth, 108 SMs).

Usage:
    # Full Qwen3-14B (14.8B BF16 params) benchmark matrix on A100-80GB:
    python benchmark_qwen3_14b_a100.py --validate-first --lock-clocks

    # Smaller quick test (e.g. 1B params on smaller GPUs):
    python benchmark_qwen3_14b_a100.py --params 1000000000 --warmup 5 --iterations 20
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch


QWEN3_14B_PARAMS = 14_800_000_000
A100_80GB_HBM_PEAK_GBPS = 2039.0


def build_scenarios(noise_multiplier: float) -> List[Dict[str, Any]]:
    from fpu.types import FusedUpdateConfig

    return [
        {
            "name": "S1_dp_int8_grp4096_dyn_graph",
            "desc": "DP+INT8 | Dyn L2 + Stateless randn4x + Group4096 (2-pass, Graph)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=8,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
                quant_group_size=4096,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S2_dp_int4_grp4096_dyn_graph",
            "desc": "DP+INT4 | Dyn L2 + Stateless randn4x + Group4096 (2-pass, Graph)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=4,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
                quant_group_size=4096,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S3_nonoise_int8_folded_dyn_graph",
            "desc": "NoNoise+INT8 | Folded L2+AbsMax + Global INT8 (2-pass, Graph)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=0.0,
                quant_bits=8,
                physical_quantized_output=True,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S4_dp_int8_global_3pass_graph",
            "desc": "DP+INT8 | Dyn L2 + Global AbsMax + INT8 (3-pass baseline, Graph)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=8,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S5_packonly_dp_int8_grp4096_graph",
            "desc": "Ceiling INT8 | Fixed Clip + Stateless randn4x + Group4096 (1-pass)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=8,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
                fixed_clip_scale=1.0,
                quant_group_size=4096,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S6_packonly_dp_int4_grp4096_graph",
            "desc": "Ceiling INT4 | Fixed Clip + Philox-r10 + Group4096 (1-pass)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=4,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
                fixed_clip_scale=1.0,
                quant_group_size=4096,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S7_dp_int8_grp4096_r7_dyn_graph",
            "desc": "DP+INT8 | Dyn L2 + Philox-r7 + Group4096 (2-pass, Graph)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=8,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
                rng_rounds=7,
                quant_group_size=4096,
            ),
            "cuda_graph": True,
        },
        {
            "name": "S8_packonly_dp_int4_r7_graph",
            "desc": "Ceiling INT4 | Fixed Clip + Philox-r7 + Group4096 (1-pass)",
            "config": FusedUpdateConfig(
                clip_norm=1.0,
                noise_multiplier=noise_multiplier,
                quant_bits=4,
                physical_quantized_output=True,
                noise_seed=2026,
                stateless_noise=True,
                rng_rounds=7,
                fixed_clip_scale=1.0,
                quant_group_size=4096,
            ),
            "cuda_graph": True,
        },
    ]


def load_real_safetensors_flat_gpu(model_dir: str, target_dtype: torch.dtype) -> torch.Tensor:
    """Load real Qwen3-14B safetensors shards directly into a single flat GPU tensor."""
    from safetensors import safe_open

    shard_files = sorted(Path(model_dir).glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    # First pass: count exact total parameters without loading tensors
    total_params = 0
    tensor_metas = []
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                s = f.get_slice(key)
                shape = s.get_shape()
                n = 1
                for dim in shape:
                    n *= dim
                tensor_metas.append((sf, key, n))
                total_params += n

    print(
        f"Loading {len(tensor_metas)} real tensors ({total_params:,} params, "
        f"{total_params * torch.tensor([], dtype=target_dtype).element_size() / 1e9:.2f} GB) "
        f"from {model_dir}..."
    )
    flat_gpu = torch.empty(total_params, device="cuda", dtype=target_dtype)
    offset = 0
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key).reshape(-1)
                if t.dtype != target_dtype:
                    t = t.to(dtype=target_dtype)
                n = t.numel()
                flat_gpu[offset : offset + n].copy_(t, non_blocking=False)
                offset += n
    torch.cuda.synchronize()
    return flat_gpu


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen3-14B Single-Card A100 Peak Throughput Benchmark"
    )
    parser.add_argument(
        "--params",
        type=int,
        default=QWEN3_14B_PARAMS,
        help=f"Parameter count (default: {QWEN3_14B_PARAMS:,} for Qwen3-14B)",
    )
    parser.add_argument(
        "--real-weights",
        type=str,
        default=None,
        help="Optional path to real Qwen3-14B safetensors directory (overrides --params)",
    )
    parser.add_argument(
        "--input-dtype",
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Input tensor dtype (default: bf16 for Qwen3-14B on A100)",
    )
    parser.add_argument(
        "--slot-capacity",
        type=int,
        default=4096,
        help="CKKS slot capacity (default: 4096)",
    )
    parser.add_argument(
        "--noise-multiplier",
        type=float,
        default=0.1,
        help="DP noise multiplier for DP scenarios (default: 0.1)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warmup iterations per scenario (default: 10)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Measurement iterations per scenario (default: 50)",
    )
    parser.add_argument(
        "--hbm-peak-gbps",
        type=float,
        default=A100_80GB_HBM_PEAK_GBPS,
        help=f"Reference GPU HBM peak GB/s for roofline %% (default: {A100_80GB_HBM_PEAK_GBPS})",
    )
    parser.add_argument(
        "--validate-first",
        action="store_true",
        help="Run full correctness validation suite before benchmarking",
    )
    parser.add_argument(
        "--lock-clocks",
        action="store_true",
        help="Attempt to lock GPU clocks via nvidia-smi",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory for JSON report (default: results)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.")
        sys.exit(1)

    import triton
    from fpu.benchmark import benchmark_kernel, get_gpu_environment
    from fpu.validate import run_validation_suite

    gpu_env = get_gpu_environment()
    print("=" * 80)
    print("FPU-Kernel Qwen3-14B Single-Card A100 Peak Throughput Benchmark")
    print("=" * 80)
    print(f"GPU:      {gpu_env.get('gpu_name')} (Triton {triton.__version__}, PyTorch {torch.__version__})")

    if args.validate_first:
        print("Running correctness validation suite...")
        if not run_validation_suite(verbose=True):
            print("ERROR: Validation failed, aborting benchmark.")
            sys.exit(1)
        gc.collect()
        torch.cuda.empty_cache()

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    target_dtype = dtype_map[args.input_dtype]

    if args.real_weights:
        flat_gpu = load_real_safetensors_flat_gpu(args.real_weights, target_dtype)
        actual_params = flat_gpu.numel()
        source_label = f"real:{args.real_weights}"
    else:
        actual_params = args.params
        input_gb = actual_params * torch.tensor([], dtype=target_dtype).element_size() / 1e9
        print(f"Allocating {actual_params:,} {args.input_dtype} parameters on GPU ({input_gb:.2f} GB)...")
        flat_gpu = torch.empty(actual_params, device="cuda", dtype=target_dtype)
        gen = torch.Generator(device="cuda")
        gen.manual_seed(2026)
        flat_gpu.normal_(mean=0.0, std=0.02, generator=gen)
        torch.cuda.synchronize()
        source_label = "synthetic"

    print(f"Params:   {actual_params:,} ({actual_params / 1e9:.3f}B) | Input dtype: {args.input_dtype} | Source: {source_label}")
    print(f"Slots:    slot_capacity={args.slot_capacity}, bundles={(actual_params + args.slot_capacity - 1) // args.slot_capacity:,}")
    print()

    state_dict = {"flat": flat_gpu}
    bundle_count = (actual_params + args.slot_capacity - 1) // args.slot_capacity
    scenarios = build_scenarios(args.noise_multiplier)
    all_results: List[Dict[str, Any]] = []

    for sc in scenarios:
        print("\n" + "-" * 80)
        print(f"Scenario: {sc['name']} — {sc['desc']}")
        print("-" * 80)
        res = benchmark_kernel(
            state_dict,
            sc["config"],
            bundle_count,
            slot_capacity=args.slot_capacity,
            num_warmup=args.warmup,
            num_iterations=args.iterations,
            backend="triton_v2",
            reuse_buffers=True,
            use_cuda_graph=sc["cuda_graph"],
            lock_clocks=args.lock_clocks,
            verbose=True,
        )
        res["scenario_name"] = sc["name"]
        res["scenario_desc"] = sc["desc"]
        res["roofline_pct"] = round(
            100.0 * res.get("effective_hbm_gbps", 0.0) / max(args.hbm_peak_gbps, 1.0), 1
        )
        all_results.append(res)
        gc.collect()
        torch.cuda.empty_cache()

    # Summary table
    print("\n" + "=" * 116)
    print(f"SUMMARY — {actual_params / 1e9:.3f}B ({args.input_dtype}, {source_label}) on {gpu_env.get('gpu_name')}")
    print("=" * 116)
    hdr = (
        f"{'Scenario':<34} {'Mean ms':>8} {'Med ms':>8} {'CV%':>5} {'Graph':>5} "
        f"{'Out GB':>7} {'HBM GB':>7} {'HBM GB/s':>9} {'Roof%':>6} {'B param/s':>10} {'Peak GB':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in all_results:
        print(
            f"{r['scenario_name']:<34} "
            f"{r['cuda_mean_ms']:>8.2f} "
            f"{r['cuda_median_ms']:>8.2f} "
            f"{r['cuda_cv_pct']:>5.2f} "
            f"{('Y' if r['cuda_graph_enabled'] else 'N'):>5} "
            f"{r['actual_output_mb'] / 1000.0:>7.2f} "
            f"{r.get('hbm_gb', 0.0):>7.2f} "
            f"{r.get('effective_hbm_gbps', 0.0):>9.1f} "
            f"{r.get('roofline_pct', 0.0):>5.1f}% "
            f"{r.get('params_per_sec_b', 0.0):>10.2f} "
            f"{r['peak_memory_mb'] / 1000.0:>8.2f}"
        )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = "real" if args.real_weights else "synth"
    report_path = out_dir / f"qwen3_14b_a100_{tag}_{args.input_dtype}_{ts}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": ts,
                "source": source_label,
                "gpu_environment": gpu_env,
                "params": actual_params,
                "input_dtype": args.input_dtype,
                "slot_capacity": args.slot_capacity,
                "hbm_peak_gbps": args.hbm_peak_gbps,
                "scenarios": all_results,
            },
            f,
            indent=2,
        )
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
