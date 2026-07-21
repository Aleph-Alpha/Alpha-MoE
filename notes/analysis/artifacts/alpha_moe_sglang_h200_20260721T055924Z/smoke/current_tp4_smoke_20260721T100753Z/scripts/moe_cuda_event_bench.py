#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Callable

import torch

from sglang.srt.layers.moe.moe_runner.alpha_moe import (
    AlphaMoeRunnerCore,
    interleave_alpha_moe_weights,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import (
    TritonMoeQuantInfo,
    TritonRunnerInput,
)
from sglang.srt.layers.moe.moe_runner.triton_utils import moe_align_block_size
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Alpha-MoE correctness and CUDA-event microbenchmark"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument(
        "--m-values",
        type=int,
        nargs="+",
        default=[1, 3, 4, 8, 64, 128, 256, 512, 768, 2048],
    )
    parser.add_argument(
        "--balancedness",
        type=float,
        nargs="+",
        default=[0.8, 0.7, 0.6, 0.5],
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260720)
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


def generate_topk(
    num_experts: int,
    num_tokens: int,
    top_k: int,
    balancedness: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    routed_experts = num_experts - 1
    uniform = torch.full(
        (routed_experts,), 1.0 / routed_experts, device="cuda", dtype=torch.float32
    )
    skewed = torch.zeros(routed_experts, device="cuda", dtype=torch.float32)
    skewed[0] = 1.0
    probabilities = balancedness * uniform + (1.0 - balancedness) * skewed
    routed_ids = torch.multinomial(
        probabilities,
        num_tokens * (top_k - 1),
        replacement=True,
        generator=generator,
    ).view(num_tokens, top_k - 1)
    shared_ids = torch.full(
        (num_tokens, 1), num_experts - 1, device="cuda", dtype=torch.int64
    )
    topk_ids = torch.cat((routed_ids, shared_ids), dim=1).contiguous()
    logits = torch.randn(
        (num_tokens, top_k),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    topk_weights = torch.softmax(logits, dim=-1).contiguous()
    return topk_weights, topk_ids


def measure_cuda_events(
    function: Callable[[], torch.Tensor],
    warmups: int,
    iterations: int,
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
    if args.warmups != 3 or args.iterations != 25 or args.repeats != 3:
        raise ValueError("Campaign requires warmups=3, iterations=25, repeats=3.")

    config_path = Path(args.config).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite raw output: {output_path}")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    num_experts = 512
    hidden_size = 2048
    combined_intermediate_size = 256
    top_k = 10
    block_shape = [128, 128]
    routed_scaling_factor = 2.5

    w13 = torch.randn(
        (num_experts, combined_intermediate_size, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    w2 = torch.randn(
        (num_experts, hidden_size, combined_intermediate_size // 2),
        device="cuda",
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    w13_scale = (
        torch.randn(
            (
                num_experts,
                combined_intermediate_size // block_shape[0],
                hidden_size // block_shape[1],
            ),
            device="cuda",
            dtype=torch.float32,
        )
        * 0.001
    ).contiguous()
    w2_scale = (
        torch.randn(
            (
                num_experts,
                hidden_size // block_shape[0],
                (combined_intermediate_size // 2) // block_shape[1],
            ),
            device="cuda",
            dtype=torch.float32,
        )
        * 0.001
    ).contiguous()

    alpha_layer = torch.nn.Module()
    alpha_layer.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
    alpha_layer.w13_weight_scale_inv = torch.nn.Parameter(
        w13_scale.clone(), requires_grad=False
    )
    interleave_alpha_moe_weights(alpha_layer, block_shape)

    runner_config = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=combined_intermediate_size // 2,
        top_k=top_k,
        params_dtype=torch.bfloat16,
        activation="silu",
        is_gated=True,
        inplace=False,
        routed_scaling_factor=routed_scaling_factor,
        alpha_moe_config_path=str(config_path),
    )
    alpha_runner = AlphaMoeRunnerCore(runner_config)
    alpha_quant_info = TritonMoeQuantInfo(
        w13_weight=alpha_layer.w13_weight,
        w2_weight=w2,
        use_fp8_w8a8=True,
        w13_scale=alpha_layer.w13_weight_scale_inv,
        w2_scale=w2_scale,
        block_shape=block_shape,
    )

    with output_path.open("x", encoding="utf-8", newline="\n") as output:
        emit(
            output,
            {
                "record_type": "environment",
                "candidate_id": args.candidate_id,
                "config_path": str(config_path),
                "config_sha256": sha256_file(config_path),
                "output_path": str(output_path),
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
                "driver_version": torch.cuda.driver_version()
                if hasattr(torch.cuda, "driver_version")
                else None,
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
                "seed": args.seed,
                "warmups": args.warmups,
                "iterations": args.iterations,
                "repeats": args.repeats,
                "atol": args.atol,
                "rtol": args.rtol,
            },
        )

        all_correct = True
        for m_index, num_tokens in enumerate(args.m_values):
            for balance_index, balancedness in enumerate(args.balancedness):
                point_seed = (
                    args.seed
                    + num_tokens * 1009
                    + int(round(balancedness * 1000)) * 9176
                )
                generator = torch.Generator(device="cuda")
                generator.manual_seed(point_seed)
                hidden_states = (
                    torch.randn(
                        (num_tokens, hidden_size),
                        device="cuda",
                        dtype=torch.bfloat16,
                        generator=generator,
                    )
                    * 0.05
                ).contiguous()
                topk_weights, topk_ids = generate_topk(
                    num_experts, num_tokens, top_k, balancedness, point_seed + 1
                )
                topk_output = StandardTopKOutput(topk_weights, topk_ids, None)

                triton_output = fused_moe(
                    hidden_states,
                    w13,
                    w2,
                    topk_output,
                    runner_config,
                    use_fp8_w8a8=True,
                    w1_scale=w13_scale,
                    w2_scale=w2_scale,
                    block_shape=block_shape,
                )

                with config_path.open("r", encoding="utf-8") as config_handle:
                    config = json.load(config_handle)
                selected_key = min(
                    (int(key) for key in config),
                    key=lambda key: abs(key - num_tokens),
                )
                selected = config[str(selected_key)]
                sorted_token_ids, expert_ids, num_tokens_post_padded = (
                    moe_align_block_size(
                        topk_ids, int(selected["block_m"]), num_experts
                    )
                )
                runner_input = TritonRunnerInput(
                    hidden_states=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    sorted_token_ids=sorted_token_ids,
                    expert_ids=expert_ids,
                    num_tokens_post_padded=num_tokens_post_padded,
                )
                alpha_output = alpha_runner.run(
                    runner_input, alpha_quant_info, {}
                ).hidden_states

                difference = (alpha_output - triton_output).abs()
                passed = torch.allclose(
                    alpha_output, triton_output, atol=args.atol, rtol=args.rtol
                )
                all_correct = all_correct and passed
                emit(
                    output,
                    {
                        "record_type": "correctness",
                        "candidate_id": args.candidate_id,
                        "m": num_tokens,
                        "balancedness": balancedness,
                        "selected_config_key": selected_key,
                        "config": selected,
                        "passed": passed,
                        "mean_abs_diff": difference.mean().item(),
                        "max_abs_diff": difference.max().item(),
                    },
                )
                if not passed:
                    continue

                def run_triton() -> torch.Tensor:
                    return fused_moe(
                        hidden_states,
                        w13,
                        w2,
                        topk_output,
                        runner_config,
                        use_fp8_w8a8=True,
                        w1_scale=w13_scale,
                        w2_scale=w2_scale,
                        block_shape=block_shape,
                    )

                def run_alpha() -> torch.Tensor:
                    return alpha_runner.run(
                        runner_input, alpha_quant_info, {}
                    ).hidden_states

                orders = (
                    ("triton", "alpha_moe"),
                    ("alpha_moe", "triton"),
                    ("triton", "alpha_moe"),
                )
                functions = {"triton": run_triton, "alpha_moe": run_alpha}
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
                                "candidate_id": args.candidate_id,
                                "backend": backend,
                                "m": num_tokens,
                                "balancedness": balancedness,
                                "repeat": repeat,
                                "latency_us": latency_us,
                                "selected_config_key": selected_key,
                                "config": selected,
                                "order": list(order),
                            },
                        )

        emit(
            output,
            {
                "record_type": "summary",
                "candidate_id": args.candidate_id,
                "status": "passed" if all_correct else "failed_correctness",
            },
        )
    return 0 if all_correct else 2


if __name__ == "__main__":
    raise SystemExit(main())
