#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable

import torch
import triton.language as tl

import alpha_moe  # noqa: F401
from alpha_moe_python.utils import get_best_config
from sgl_kernel import silu_and_mul
from sglang.srt.layers.moe.fused_moe_triton.fused_moe import (
    invoke_fused_moe_kernel,
    moe_align_block_size,
    moe_sum_reduce_triton,
    try_get_optimal_moe_config,
)
from sglang.srt.layers.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.server_args import set_global_server_args_for_scheduler


SGLANG_COMMIT = "883454397186d15dbca0931d7c42733f7facfc8d"
ALPHA_MOE_COMMIT = "0fbed62bdda3702fd5d4b8c497e68746f0304c3a"


class FakeServerArgs:
    enable_deterministic_inference = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "No-profiler CUDA-event equivalent of Alpha-MoE's published "
            "test/test_moe_performance.py workload"
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[8, 32, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument(
        "--balancedness",
        type=float,
        nargs="+",
        default=[0.8, 0.7, 0.6, 0.5],
    )
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=7168)
    parser.add_argument("--E", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--shared-expert", default=True, action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--scaling-factor", type=float, default=2.5)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--rtol", type=float, default=1e-1)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def emit(handle, payload: dict) -> None:
    payload["timestamp_ns"] = time.time_ns()
    line = json.dumps(payload, sort_keys=True)
    handle.write(line + "\n")
    handle.flush()
    print(line, flush=True)


def interleave_tensor(tensor: torch.Tensor, rep: int = 8) -> torch.Tensor:
    experts, width, depth = tensor.shape
    first_half = tensor[:, : width // 2, :]
    second_half = tensor[:, width // 2 :, :]
    first_chunks = first_half.view(experts, width // (2 * rep), rep, depth)
    second_chunks = second_half.view(experts, width // (2 * rep), rep, depth)
    return torch.stack([first_chunks, second_chunks], dim=2).view(
        experts, width, depth
    ).contiguous()


def generate_topk_ids(
    num_experts: int,
    num_tokens: int,
    top_k: int,
    balancedness: float,
) -> torch.Tensor:
    uniform = torch.ones(num_experts, device="cuda") / num_experts
    skewed = torch.zeros(num_experts, device="cuda")
    skewed[0] = 1.0
    probabilities = balancedness * uniform + (1.0 - balancedness) * skewed
    return torch.multinomial(
        probabilities, num_tokens * top_k, replacement=True
    ).view(num_tokens, top_k)


def measure_cuda_events(
    function: Callable[[], torch.Tensor], warmups: int, iterations: int
) -> float:
    for _ in range(warmups):
        function()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def main() -> int:
    args = parse_args()
    if (args.warmups, args.iterations, args.repeats) != (3, 25, 3):
        raise ValueError("Campaign requires warmups=3, iterations=25, repeats=3")

    config_path = Path(args.config).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite raw output: {output_path}")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_default_device("cuda:0")
    set_global_server_args_for_scheduler(FakeServerArgs())

    block_shape = [128, 128]
    num_experts = args.E + int(args.shared_expert)
    top_k = args.top_k + int(args.shared_expert)
    w1 = torch.randn((num_experts, args.N, args.K)).to(torch.float8_e4m3fn)
    w2 = torch.randn((num_experts, args.K, args.N // 2)).to(
        torch.float8_e4m3fn
    )
    w1_scale = (
        torch.randn(
            (
                num_experts,
                w1.shape[1] // block_shape[0],
                w1.shape[2] // block_shape[1],
            ),
            dtype=torch.float32,
        )
        * 0.01
    )
    w2_scale = (
        torch.randn(
            (
                num_experts,
                w2.shape[1] // block_shape[0],
                w2.shape[2] // block_shape[1],
            ),
            dtype=torch.float32,
        )
        * 0.01
    )
    w1_alpha = interleave_tensor(w1)
    w1_scale_alpha = interleave_tensor(w1_scale, rep=1)

    all_correct = True
    with output_path.open("x", encoding="utf-8", newline="\n") as output:
        emit(
            output,
            {
                "record_type": "environment",
                "measurement": "cuda_events",
                "profiler_used": False,
                "sglang_commit": SGLANG_COMMIT,
                "alpha_moe_commit": ALPHA_MOE_COMMIT,
                "config_path": str(config_path),
                "config_sha256": sha256_file(config_path),
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
                "seed": args.seed,
                "warmups": args.warmups,
                "iterations": args.iterations,
                "repeats": args.repeats,
                "batch_sizes": args.batch_sizes,
                "balancedness": args.balancedness,
                "E": args.E,
                "N": args.N,
                "K": args.K,
                "top_k": args.top_k,
                "shared_expert": args.shared_expert,
                "atol": args.atol,
                "rtol": args.rtol,
            },
        )

        for num_tokens in args.batch_sizes:
            topk_weights = torch.softmax(
                torch.randn((num_tokens, top_k), dtype=torch.float32), dim=-1
            )
            triton_config = try_get_optimal_moe_config(
                w1.shape,
                w2.shape,
                top_k,
                "fp8_w8a8",
                block_shape=block_shape,
                M=num_tokens,
            )
            for balancedness in args.balancedness:
                topk_ids = generate_topk_ids(
                    num_experts - int(args.shared_expert),
                    num_tokens,
                    top_k - int(args.shared_expert),
                    balancedness,
                )
                if args.shared_expert:
                    shared_ids = torch.full(
                        (num_tokens, 1),
                        num_experts - 1,
                        dtype=torch.int32,
                    )
                    topk_ids = torch.cat((topk_ids, shared_ids), dim=1)

                hidden_states = torch.empty(
                    (num_tokens, args.K), dtype=torch.bfloat16
                ).normal_(mean=0, std=0.05)
                hidden_fp8, hidden_scale = sglang_per_token_group_quant_fp8(
                    hidden_states, block_shape[1]
                )
                alpha_config = get_best_config(str(config_path), num_tokens)
                triton_sorted = moe_align_block_size(
                    topk_ids, triton_config["BLOCK_SIZE_M"], num_experts
                )
                alpha_sorted = moe_align_block_size(
                    topk_ids, alpha_config["block_m"], num_experts
                )

                out_up = torch.empty(
                    (num_tokens, top_k, w1.shape[1]),
                    dtype=hidden_states.dtype,
                )
                out_swiglu = torch.empty(
                    (num_tokens * top_k, w1.shape[1] // 2),
                    dtype=hidden_states.dtype,
                )
                out_down = torch.empty(
                    (num_tokens, top_k, hidden_states.shape[1]),
                    dtype=hidden_states.dtype,
                )
                out_triton = torch.empty_like(hidden_states)
                out_alpha = torch.zeros_like(hidden_states)

                def run_triton() -> torch.Tensor:
                    invoke_fused_moe_kernel(
                        hidden_states,
                        w1,
                        None,
                        out_up,
                        None,
                        w1_scale,
                        None,
                        topk_weights,
                        topk_ids,
                        *triton_sorted,
                        False,
                        top_k,
                        triton_config,
                        tl.bfloat16,
                        True,
                        False,
                        False,
                        False,
                        False,
                        block_shape,
                    )
                    silu_and_mul(out_up.view(-1, w1.shape[1]), out_swiglu)
                    invoke_fused_moe_kernel(
                        out_swiglu,
                        w2,
                        None,
                        out_down,
                        None,
                        w2_scale,
                        None,
                        topk_weights,
                        topk_ids,
                        *triton_sorted,
                        True,
                        1,
                        triton_config,
                        tl.bfloat16,
                        True,
                        False,
                        False,
                        False,
                        False,
                        block_shape,
                    )
                    moe_sum_reduce_triton(
                        out_down, out_triton, args.scaling_factor
                    )
                    return out_triton

                def run_alpha() -> torch.Tensor:
                    torch.ops.alpha_moe.fused_moe_w8a8_up_down(
                        hidden_fp8,
                        hidden_scale,
                        w1_alpha,
                        w1_scale_alpha,
                        w2,
                        w2_scale,
                        *alpha_sorted,
                        topk_weights,
                        out_alpha,
                        top_k,
                        alpha_config["block_m"],
                        alpha_config["block_n"],
                        alpha_config["warp_n"],
                        alpha_config["stages"],
                        args.scaling_factor,
                    )
                    return out_alpha

                triton_result = run_triton().clone()
                out_alpha.zero_()
                alpha_result = run_alpha().clone()
                torch.cuda.synchronize()
                difference = (alpha_result - triton_result).abs()
                passed = torch.allclose(
                    alpha_result,
                    triton_result,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                all_correct = all_correct and passed
                emit(
                    output,
                    {
                        "record_type": "correctness",
                        "m": num_tokens,
                        "balancedness": balancedness,
                        "passed": passed,
                        "mean_abs_diff": difference.mean().item(),
                        "max_abs_diff": difference.max().item(),
                        "triton_config": triton_config,
                        "alpha_config": alpha_config,
                    },
                )
                if not passed:
                    continue

                functions = {"triton": run_triton, "alpha_moe": run_alpha}
                orders = (
                    ("triton", "alpha_moe"),
                    ("alpha_moe", "triton"),
                    ("triton", "alpha_moe"),
                )
                for repeat, order in enumerate(orders, start=1):
                    for backend in order:
                        latency_us = measure_cuda_events(
                            functions[backend], args.warmups, args.iterations
                        )
                        if not math.isfinite(latency_us) or latency_us <= 0:
                            raise RuntimeError(
                                f"Invalid latency for {backend}: {latency_us}"
                            )
                        emit(
                            output,
                            {
                                "record_type": "microbenchmark",
                                "backend": backend,
                                "m": num_tokens,
                                "balancedness": balancedness,
                                "repeat": repeat,
                                "latency_us": latency_us,
                                "order": list(order),
                                "alpha_config": alpha_config,
                            },
                        )

        emit(
            output,
            {
                "record_type": "summary",
                "status": "passed" if all_correct else "failed_correctness",
            },
        )
    return 0 if all_correct else 2


if __name__ == "__main__":
    raise SystemExit(main())
