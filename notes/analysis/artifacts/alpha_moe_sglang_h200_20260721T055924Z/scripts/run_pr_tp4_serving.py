#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import run_current_tp4_campaign as current


BASE_URL = "http://127.0.0.1:30200"
MODEL_ID = "Qwen/Qwen3-Next-80B-A3B-Thinking-FP8"
MODEL_REVISION = "1a28d48a94e799860201879be67616b9e21c4bd2"
MODEL_SNAPSHOT = (
    "/data/hf/t-chendili/hub/"
    "models--Qwen--Qwen3-Next-80B-A3B-Thinking-FP8/"
    f"snapshots/{MODEL_REVISION}"
)
ALPHA_CONFIG = "/opt/pinned/alpha_moe/configs/moe_jit_512_256_2048.json"
ALPHA_CONFIG_SHA256 = "a435c53e64b3a7ba79b7de6a224a26ed56cc4d10db337acbcc0c84a27ed3e9cc"
EXPECTED_TORCH = "2.9.1+cu129"
EXPECTED_CUDA = "12.9"
DEFAULT_OUTPUT_REL = "raw/pr_reproduction/tp4_serving"
ORIGINAL_PR_ALPHA_IMAGE = (
    "sha256:1f5411bbeae47a22235b1509f198e338f4de666e45faa637c65b7f8d9b5c036a"
)
REPAIRED_PR_ALPHA_IMAGE = (
    "sha256:bc19cef2e9e971120219b81cb5a90b13b79480b9732bdc0bf97eb4364ac95f1e"
)


@dataclass(frozen=True)
class Backend:
    id: str
    image: str
    sglang_commit: str
    moe_runner_backend: str
    alpha_config: str | None


BACKENDS = (
    Backend(
        id="base_triton",
        image="sha256:579dbf86345a4d3d8a6b9835f39bf70ab8f980212d706193643cb959324c4d6e",
        sglang_commit="9325f94534e820be725fc5fb036258afaf12f6ea",
        moe_runner_backend="triton",
        alpha_config=None,
    ),
    Backend(
        id="pr_alpha_moe",
        image=REPAIRED_PR_ALPHA_IMAGE,
        sglang_commit="883454397186d15dbca0931d7c42733f7facfc8d",
        moe_runner_backend="alpha_moe",
        alpha_config=ALPHA_CONFIG,
    ),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def default_artifact_root() -> Path:
    return Path(__file__).resolve().parent.parent


def attempt_output_rel(attempt_name: str | None) -> str:
    if attempt_name is None:
        return DEFAULT_OUTPUT_REL
    if not re.fullmatch(r"tp4_serving_attempt\d{2}_[a-z0-9_]+", attempt_name):
        raise ValueError(f"invalid attempt name {attempt_name!r}")
    return f"raw/pr_reproduction/{attempt_name}"


def write_json_new(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")


def shell_display(argv: list[str]) -> str:
    return subprocess.list2cmdline(argv) if os.name == "nt" else current.shlex.join(argv)


class Runner:
    def __init__(self, artifact_root: Path) -> None:
        self.artifact_root = artifact_root
        self.ledger = artifact_root / "ledgers" / "pr_reproduction_command_ledger.jsonl"

    def run(
        self,
        argv: list[str],
        *,
        log_rel: str,
        backend: str | None,
        kind: str,
        timeout: float,
    ) -> dict[str, Any]:
        log_path = self.artifact_root / log_rel
        if log_path.exists():
            raise FileExistsError(f"refusing to overwrite {log_path}")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started_at = utc_now()
        start = time.monotonic()
        timed_out = False
        try:
            completed = subprocess.run(
                argv,
                cwd=self.artifact_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            return_code = completed.returncode
            output = completed.stdout
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            return_code = 124
            output = (exc.stdout or "") + (exc.stderr or "")
        log_path.write_text(output, encoding="utf-8", newline="\n")
        status = "timeout" if timed_out else ("success" if return_code == 0 else "failed")
        row = {
            "schema_version": 1,
            "started_at_utc": started_at,
            "ended_at_utc": utc_now(),
            "duration_s": time.monotonic() - start,
            "backend": backend,
            "kind": kind,
            "argv": argv,
            "shell_display": shell_display(argv),
            "return_code": return_code,
            "status": status,
            "timed_out": timed_out,
            "timeout_s": timeout,
            "log_path": str(log_path),
        }
        append_jsonl(self.ledger, row)
        return row


def docker_gpu_request(gpu_uuids: list[str]) -> str:
    return f'"device={",".join(gpu_uuids)}"'


def common_server_argv(backend: Backend) -> list[str]:
    return [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        MODEL_SNAPSHOT,
        "--revision",
        MODEL_REVISION,
        "--served-model-name",
        MODEL_ID,
        "--tp-size",
        "4",
        "--dtype",
        "bfloat16",
        "--max-running-requests",
        "32",
        "--context-length",
        "16384",
        "--mem-fraction-static",
        "0.85",
        "--quantization",
        "fp8",
        "--host",
        "0.0.0.0",
        "--port",
        "30200",
        "--cuda-graph-bs",
        "1",
        "2",
        "4",
        "8",
        "--cuda-graph-max-bs",
        "8",
        "--disable-shared-experts-fusion",
        "--moe-runner-backend",
        backend.moe_runner_backend,
    ]


def container_name(backend: Backend) -> str:
    return f"alpha-pr14238-{backend.id}"


def owns_pr_container(
    inspect_payload: Any, backend: Backend, container_id: str
) -> bool:
    if not isinstance(inspect_payload, list) or len(inspect_payload) != 1:
        return False
    item = inspect_payload[0]
    if not isinstance(item, dict) or item.get("Id") != container_id:
        return False
    labels = item.get("Config", {}).get("Labels", {})
    return (
        labels.get("alpha_moe_pr_reproduction") == "pr14238"
        and labels.get("alpha_moe_pr_backend") == backend.id
    )


def docker_run_argv(
    artifact_root: Path,
    campaign: dict[str, Any],
    backend: Backend,
) -> list[str]:
    gpu_uuids = campaign["host"]["gpu_uuids"]
    argv = [
        "sudo",
        "docker",
        "run",
        "--detach",
        "--name",
        container_name(backend),
        "--label",
        "alpha_moe_pr_reproduction=pr14238",
        "--label",
        f"alpha_moe_pr_backend={backend.id}",
        "--network",
        "host",
        "--ipc",
        "host",
        "--shm-size",
        "32g",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "--gpus",
        docker_gpu_request(gpu_uuids),
        "-e",
        f"NVIDIA_VISIBLE_DEVICES={','.join(gpu_uuids)}",
        "-e",
        "CUDA_VISIBLE_DEVICES=0,1,2,3",
        "-e",
        "HF_HOME=/data/hf/t-chendili",
        "-e",
        "HF_HUB_CACHE=/data/hf/t-chendili/hub",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
    ]
    if backend.alpha_config:
        argv.extend(["-e", f"ALPHA_MOE_CONFIG={backend.alpha_config}"])
    remote_root = campaign["remote_artifact_root"]
    argv.extend(
        [
            "-v",
            "/data/hf:/data/hf:ro",
            "-v",
            f"{remote_root}:{remote_root}:rw",
            "-w",
            remote_root,
            backend.image,
            "bash",
            "-lc",
            "exec " + current.shlex.join(common_server_argv(backend)),
        ]
    )
    return argv


def bench_argv(
    campaign: dict[str, Any],
    backend: Backend,
    regime: dict[str, Any],
    repeat: int,
    container_ref: str | None = None,
    output_rel: str = DEFAULT_OUTPUT_REL,
) -> list[str]:
    repeat_dir = current.remote_join(
        campaign["remote_artifact_root"],
        current.rel_path(
            *output_rel.split("/"),
            backend.id,
            regime["name"],
            f"repeat_{repeat:02d}",
        ),
    )
    return [
        "sudo",
        "docker",
        "exec",
        container_ref or container_name(backend),
        "python3",
        "-m",
        "sglang.bench_serving",
        "--backend",
        "sglang",
        "--base-url",
        BASE_URL,
        "--model",
        MODEL_ID,
        "--served-model-name",
        MODEL_ID,
        "--tokenizer",
        MODEL_SNAPSHOT,
        "--dataset-name",
        "random",
        "--num-prompts",
        str(regime["num_prompts"]),
        "--random-input-len",
        str(regime["input_length"]),
        "--random-output-len",
        str(regime["output_length"]),
        "--random-range-ratio",
        str(regime["random_range_ratio"]),
        "--request-rate",
        str(regime["request_rate"]),
        "--max-concurrency",
        str(regime["max_concurrency"]),
        "--seed",
        str(campaign["serving"]["seed"]),
        "--warmup-requests",
        "1",
        "--flush-cache",
        "--disable-tqdm",
        "--output-details",
        "--tokenize-prompt",
        "--output-file",
        current.remote_join(repeat_dir, "bench.jsonl"),
    ]


def build_plan(
    artifact_root: Path,
    campaign: dict[str, Any],
    workloads: dict[str, Any],
    output_rel: str = DEFAULT_OUTPUT_REL,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for backend in BACKENDS:
        rows.append(
            {
                "kind": "backend_launch",
                "backend": backend.id,
                "argv": docker_run_argv(artifact_root, campaign, backend),
            }
        )
        for regime in workloads["regimes"]:
            for repeat in (1, 2, 3):
                rows.append(
                    {
                        "kind": "serving_repeat",
                        "backend": backend.id,
                        "regime": regime["name"],
                        "repeat": repeat,
                        "argv": bench_argv(
                            campaign,
                            backend,
                            regime,
                            repeat,
                            output_rel=output_rel,
                        ),
                    }
                )
    return rows


def get_json(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{url} returned non-object JSON")
    return payload


def wait_for_server(timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_error: str | None = None
    while time.monotonic() < deadline:
        try:
            return get_json(BASE_URL + "/server_info", timeout=10.0)
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(5.0)
    raise TimeoutError(f"server did not become ready: {last_error}")


def find_field(payload: Any, key: str) -> Any:
    if isinstance(payload, dict):
        if key in payload and payload[key] is not None:
            return payload[key]
        for value in payload.values():
            found = find_field(value, key)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = find_field(value, key)
            if found is not None:
                return found
    return None


def parse_gpu_inventory(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "memory_total_mib": int(parts[3]),
                "memory_used_mib": int(parts[4]),
                "utilization_percent": int(parts[5]),
            }
        )
    return rows


def run_preflight(
    artifact_root: Path,
    campaign: dict[str, Any],
    runner: Runner,
    output_rel: str,
) -> dict[str, Any]:
    base = output_rel
    inventory = runner.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        log_rel=f"{base}/host_gpu_inventory.csv",
        backend=None,
        kind="host_gpu_inventory",
        timeout=120,
    )
    processes = runner.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        log_rel=f"{base}/host_compute_processes.csv",
        backend=None,
        kind="host_compute_processes",
        timeout=120,
    )
    errors: list[str] = []
    rows = parse_gpu_inventory(Path(inventory["log_path"]).read_text(encoding="utf-8"))
    indexed = {row["index"]: row for row in rows}
    expected_indices = campaign["host"]["gpu_indices"]
    expected_uuids = campaign["host"]["gpu_uuids"]
    for index, expected_uuid in zip(expected_indices, expected_uuids):
        row = indexed.get(index)
        if row is None:
            errors.append(f"missing GPU index {index}")
            continue
        if row["uuid"] != expected_uuid:
            errors.append(f"GPU {index} UUID {row['uuid']} != {expected_uuid}")
        if "H200" not in row["name"]:
            errors.append(f"GPU {index} is not H200: {row['name']}")
        if row["memory_used_mib"] > 2048 or row["utilization_percent"] > 10:
            errors.append(f"GPU {index} is busy: {row}")
    process_text = Path(processes["log_path"]).read_text(encoding="utf-8").strip()
    for expected_uuid in expected_uuids:
        if expected_uuid in process_text:
            errors.append(f"compute process already uses {expected_uuid}")
    payload = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "status": "success" if not errors else "failed",
        "errors": errors,
        "gpu_indices": expected_indices,
        "gpu_uuids": expected_uuids,
        "lease_ids": campaign["host"]["lease_ids"],
        "inventory": rows,
    }
    write_json_new(artifact_root / base / "preflight_status.json", payload)
    return payload


def validate_identity(
    *,
    backend: Backend,
    campaign: dict[str, Any],
    server_info: dict[str, Any],
    inspect_payload: list[Any],
    gpu_text: str,
    runtime_text: str,
    server_log: str,
) -> dict[str, Any]:
    errors: list[str] = []
    if not inspect_payload or not isinstance(inspect_payload[0], dict):
        errors.append("container inspect payload is missing")
        container = {}
    else:
        container = inspect_payload[0]
    if container.get("Image") != backend.image:
        errors.append(f"container image {container.get('Image')!r} != {backend.image!r}")
    labels = container.get("Config", {}).get("Labels", {})
    if labels.get("org.opencontainers.image.revision") != backend.sglang_commit:
        errors.append("SGLang image commit label mismatch")
    expected_uuids = campaign["host"]["gpu_uuids"]
    actual_uuids = []
    for line in gpu_text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2:
            actual_uuids.append(parts[1])
    if actual_uuids != expected_uuids:
        errors.append(f"container GPU UUID order {actual_uuids!r} != {expected_uuids!r}")
    runtime = json.loads(runtime_text)
    if runtime.get("torch_version") != EXPECTED_TORCH:
        errors.append(f"torch {runtime.get('torch_version')!r} != {EXPECTED_TORCH!r}")
    if runtime.get("torch_cuda") != EXPECTED_CUDA:
        errors.append(f"CUDA {runtime.get('torch_cuda')!r} != {EXPECTED_CUDA!r}")
    resolved_backend = find_field(server_info, "moe_runner_backend")
    if resolved_backend != backend.moe_runner_backend:
        errors.append(
            f"moe_runner_backend {resolved_backend!r} != {backend.moe_runner_backend!r}"
        )
    env = container.get("Config", {}).get("Env", [])
    alpha_env = [item for item in env if item.startswith("ALPHA_MOE_CONFIG=")]
    expected_env = (
        [f"ALPHA_MOE_CONFIG={backend.alpha_config}"] if backend.alpha_config else []
    )
    if alpha_env != expected_env:
        errors.append(f"ALPHA_MOE_CONFIG environment {alpha_env!r} != {expected_env!r}")
    if backend.alpha_config and runtime.get("alpha_config_sha256") != ALPHA_CONFIG_SHA256:
        errors.append("Alpha-MoE config SHA-256 mismatch")
    if "Capture cuda graph" not in server_log:
        errors.append("server log does not prove CUDA graph capture")
    reject = [
        marker
        for marker in (
            "Traceback (most recent call last)",
            "Capture cuda graph failed",
            "CUDA graph capture failed",
        )
        if marker in server_log
    ]
    if reject:
        errors.append(f"server log rejected markers: {reject}")
    return {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "backend": backend.id,
        "status": "success" if not errors else "failed",
        "errors": errors,
        "image": backend.image,
        "sglang_commit": backend.sglang_commit,
        "requested_moe_runner_backend": backend.moe_runner_backend,
        "resolved_moe_runner_backend": resolved_backend,
        "alpha_moe_config": backend.alpha_config,
        "alpha_moe_config_sha256": runtime.get("alpha_config_sha256"),
        "container_gpu_uuids": actual_uuids,
        "runtime": runtime,
    }


def run_backend(
    artifact_root: Path,
    campaign: dict[str, Any],
    workloads: dict[str, Any],
    backend: Backend,
    runner: Runner,
    output_rel: str,
) -> dict[str, Any]:
    base_rel = f"{output_rel}/{backend.id}"
    base_dir = artifact_root / base_rel
    base_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "schema_version": 1,
        "backend": backend.id,
        "started_at_utc": utc_now(),
        "status": "incomplete",
        "phases": {},
    }
    name = container_name(backend)
    launched_container_id: str | None = None
    try:
        launch = runner.run(
            docker_run_argv(artifact_root, campaign, backend),
            log_rel=f"{base_rel}/server_launch.log",
            backend=backend.id,
            kind="server_launch",
            timeout=300,
        )
        if launch["status"] != "success":
            status["status"] = launch["status"]
            return status
        launch_lines = [
            line.strip()
            for line in Path(launch["log_path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not launch_lines or re.fullmatch(r"[0-9a-f]{12,64}", launch_lines[-1]) is None:
            status["status"] = "failed"
            status["error"] = "docker run did not return a valid container ID"
            return status
        launched_container_id = launch_lines[-1]
        status["container_id"] = launched_container_id
        server_info = wait_for_server(1800)
        write_json_new(base_dir / "server_info.json", server_info)
        logs = runner.run(
            ["sudo", "docker", "logs", launched_container_id],
            log_rel=f"{base_rel}/server_startup.log",
            backend=backend.id,
            kind="server_startup_logs",
            timeout=300,
        )
        inspect = runner.run(
            ["sudo", "docker", "inspect", launched_container_id],
            log_rel=f"{base_rel}/container_inspect.json",
            backend=backend.id,
            kind="container_inspect",
            timeout=120,
        )
        gpu = runner.run(
            [
                "sudo",
                "docker",
                "exec",
                launched_container_id,
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            log_rel=f"{base_rel}/container_gpu_inventory.csv",
            backend=backend.id,
            kind="container_gpu_inventory",
            timeout=120,
        )
        runtime_code = (
            "import hashlib,json,pathlib,torch,sglang; "
            f"p=pathlib.Path({backend.alpha_config!r}) if {backend.alpha_config is not None!r} else None; "
            "h=hashlib.sha256(p.read_bytes()).hexdigest() if p else None; "
            "print(json.dumps({'torch_version':torch.__version__,'torch_cuda':torch.version.cuda,"
            "'sglang_file':str(pathlib.Path(sglang.__file__).resolve()),"
            "'alpha_config_sha256':h},sort_keys=True))"
        )
        runtime = runner.run(
            [
                "sudo",
                "docker",
                "exec",
                launched_container_id,
                "python3",
                "-c",
                runtime_code,
            ],
            log_rel=f"{base_rel}/runtime_identity.json",
            backend=backend.id,
            kind="runtime_identity",
            timeout=120,
        )
        required = (logs, inspect, gpu, runtime)
        if any(item["status"] != "success" for item in required):
            status["status"] = "failed"
            status["error"] = "identity evidence command failed"
            return status
        identity = validate_identity(
            backend=backend,
            campaign=campaign,
            server_info=server_info,
            inspect_payload=json.loads(Path(inspect["log_path"]).read_text(encoding="utf-8")),
            gpu_text=Path(gpu["log_path"]).read_text(encoding="utf-8"),
            runtime_text=Path(runtime["log_path"]).read_text(encoding="utf-8"),
            server_log=Path(logs["log_path"]).read_text(encoding="utf-8"),
        )
        write_json_new(base_dir / "identity_status.json", identity)
        status["phases"]["identity"] = identity["status"]
        if identity["status"] != "success":
            status["status"] = "failed"
            status["error"] = "identity validation failed"
            return status

        repeats: list[dict[str, Any]] = []
        for regime in workloads["regimes"]:
            for repeat in (1, 2, 3):
                repeat_rel = (
                    f"{base_rel}/{regime['name']}/repeat_{repeat:02d}"
                )
                bench_path = artifact_root / repeat_rel / "bench.jsonl"
                repeat_argv = bench_argv(
                    campaign,
                    backend,
                    regime,
                    repeat,
                    container_ref=launched_container_id,
                    output_rel=output_rel,
                )
                result = runner.run(
                    repeat_argv,
                    log_rel=f"{repeat_rel}/bench.log",
                    backend=backend.id,
                    kind=f"serving_{regime['name']}_repeat_{repeat:02d}",
                    timeout=4 * 3600,
                )
                validation = (
                    current.validate_bench_output(bench_path, regime)
                    if result["status"] == "success"
                    else {"status": result["status"], "errors": [result["status"]]}
                )
                validation.update(
                    {
                        "schema_version": 1,
                        "backend": backend.id,
                        "regime": regime["name"],
                        "repeat": repeat,
                        "command_status": result["status"],
                        "argv": repeat_argv,
                    }
                )
                write_json_new(artifact_root / repeat_rel / "status.json", validation)
                repeats.append(validation)
        failures = [item for item in repeats if item.get("status") != "success"]
        status["phases"]["serving"] = "success" if not failures else "failed"
        status["serving_summary"] = {
            "expected_repeats": 15,
            "validated_repeats": len(repeats),
            "failed_repeats": failures,
        }
        status["status"] = "success" if len(repeats) == 15 and not failures else "failed"
        return status
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = repr(exc)
        return status
    finally:
        if launched_container_id and not (base_dir / "server.log").exists():
            runner.run(
                ["sudo", "docker", "logs", launched_container_id],
                log_rel=f"{base_rel}/server.log",
                backend=backend.id,
                kind="server_final_logs",
                timeout=300,
            )
        if launched_container_id:
            final_inspect = runner.run(
                ["sudo", "docker", "inspect", launched_container_id],
                log_rel=f"{base_rel}/server_final_inspect.json",
                backend=backend.id,
                kind="server_final_inspect",
                timeout=120,
            )
            if final_inspect["status"] != "success":
                status["cleanup"] = {
                    "status": "failed",
                    "reason": "could not inspect launched container ID before cleanup",
                    "container_id": launched_container_id,
                }
                status["status"] = "failed"
            else:
                inspect_payload = json.loads(
                    Path(final_inspect["log_path"]).read_text(encoding="utf-8")
                )
                actual_id = (
                    str(inspect_payload[0].get("Id", ""))
                    if isinstance(inspect_payload, list) and inspect_payload
                    else ""
                )
                owned = owns_pr_container(
                    inspect_payload, backend, launched_container_id
                )
                if not owned:
                    status["cleanup"] = {
                        "status": "failed",
                        "reason": "container ID or campaign label changed before cleanup",
                        "container_id": launched_container_id,
                        "actual_id": actual_id,
                    }
                    status["status"] = "failed"
                else:
                    stop = runner.run(
                        ["sudo", "docker", "rm", "-f", launched_container_id],
                        log_rel=f"{base_rel}/server_stop.log",
                        backend=backend.id,
                        kind="server_stop",
                        timeout=300,
                    )
                    status["cleanup"] = {
                        "status": stop["status"],
                        "container_id": launched_container_id,
                    }
                    if stop["status"] != "success":
                        status["status"] = "failed"
        status["ended_at_utc"] = utc_now()
        write_json_new(base_dir / "backend_status.json", status)


def run_actual(
    artifact_root: Path,
    campaign: dict[str, Any],
    workloads: dict[str, Any],
    output_rel: str,
) -> int:
    campaign_status = artifact_root / output_rel / "campaign_status.json"
    if campaign_status.exists():
        raise FileExistsError(f"refusing to overwrite {campaign_status}")
    runner = Runner(artifact_root)
    preflight = run_preflight(artifact_root, campaign, runner, output_rel)
    results = []
    if preflight["status"] == "success":
        for backend in BACKENDS:
            results.append(
                run_backend(
                    artifact_root,
                    campaign,
                    workloads,
                    backend,
                    runner,
                    output_rel,
                )
            )
    payload = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "status": (
            "success"
            if preflight["status"] == "success"
            and len(results) == len(BACKENDS)
            and all(item["status"] == "success" for item in results)
            else "failed"
        ),
        "preflight": preflight,
        "backends": results,
        "expected_cells": 10,
        "expected_measured_repeats": 30,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "alpha_moe_commit": campaign["source_identities"]["alpha_moe_dependency_commit"],
        "alpha_moe_config_sha256": ALPHA_CONFIG_SHA256,
        "original_pr_image": ORIGINAL_PR_ALPHA_IMAGE,
        "measured_pr_image": REPAIRED_PR_ALPHA_IMAGE,
        "packaging_recovery": "inputs/pr_serving_recovery.json",
        "pr_body_command": (
            "ALPHA_MOE_CONFIG=ALPHA_MOE_DIR/configs/moe_jit_512_256_2048.json "
            "python -m sglang.launch_server "
            "--model Qwen/Qwen3-Next-80B-A3B-Thinking-FP8 "
            "--tp 4 --moe-runner-backend alpha_moe"
        ),
        "pinning_note": (
            "The replay uses the PR-body command's model, TP4 backend, and config "
            "with an offline full-revision snapshot plus identical non-MoE args."
        ),
    }
    write_json_new(campaign_status, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "success" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay SGLang PR 14238 Qwen3-Next TP4 Serving on base and PR head"
    )
    parser.add_argument("--artifact-root", default=str(default_artifact_root()))
    parser.add_argument(
        "--attempt-name",
        help="Write a preserved retry under raw/pr_reproduction/<attempt-name>.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifact_root = Path(args.artifact_root).resolve()
    campaign = current.load_json(artifact_root / "inputs/serving_campaign.json")
    workloads = current.load_json(artifact_root / "inputs/serving_workloads.json")
    output_rel = attempt_output_rel(args.attempt_name)
    if args.dry_run:
        payload = {
            "schema_version": 1,
            "backends": [backend.id for backend in BACKENDS],
            "serving_cells": len(BACKENDS) * len(workloads["regimes"]),
            "measured_repeats": len(BACKENDS) * len(workloads["regimes"]) * 3,
            "output_rel": output_rel,
            "plan": build_plan(artifact_root, campaign, workloads, output_rel),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    return run_actual(artifact_root, campaign, workloads, output_rel)


if __name__ == "__main__":
    raise SystemExit(main())
