#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shlex
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATUSES = {"success", "failed", "timeout", "unsupported", "incomplete"}
DEFAULT_PHASES = ("token_alignment", "gsm8k", "serving")
BASE_URL = "http://127.0.0.1:30100"
SMOKE_SERVING_WARNING = (
    "limited token/GSM8K correctness is diagnostic only; smoke serving cannot "
    "satisfy full correctness gates, be ranked, or mark the campaign complete"
)


@dataclasses.dataclass(frozen=True)
class Step:
    kind: str
    argv: list[str]
    log_rel: str
    backend: str | None = None
    phase: str | None = None
    regime: str | None = None
    repeat: int | None = None
    output_rel: str | None = None

    def as_dict(self, remote_root: str) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "backend": self.backend,
            "phase": self.phase,
            "regime": self.regime,
            "repeat": self.repeat,
            "argv": self.argv,
            "shell_display": shlex.join(self.argv),
            "remote_log_path": remote_join(remote_root, self.log_rel),
            "remote_output_path": remote_join(remote_root, self.output_rel)
            if self.output_rel
            else None,
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def default_artifact_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row must be an object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_new(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def next_available(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}.attempt{index:02d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"no available non-overwrite path for {path}")


def write_json_unique(path: Path, payload: dict[str, Any]) -> Path:
    return write_json_new(next_available(path), payload)


def remote_join(remote_root: str, rel: str | None) -> str:
    if rel is None:
        return remote_root
    return remote_root.rstrip("/") + "/" + rel.replace("\\", "/").lstrip("/")


def rel_path(*parts: str) -> str:
    return "/".join(part.strip("/\\") for part in parts if part)


def docker_cmd(campaign: dict[str, Any], *args: str) -> list[str]:
    return [*campaign["docker"].get("command", ["docker"]), *args]


def parse_csv(value: str | None, default: list[str]) -> list[str]:
    if value is None or value.strip() == "":
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def selected_backends(campaign: dict[str, Any], requested: list[str]) -> list[dict[str, Any]]:
    by_id = {backend["id"]: backend for backend in campaign["backends"]}
    missing = [backend for backend in requested if backend not in by_id]
    if missing:
        raise ValueError(f"unknown backend(s): {missing}")
    return [by_id[backend] for backend in requested]


def validate_smoke_serving_selection(
    *,
    allow_smoke_serving: bool,
    token_alignment_limit: int | None,
    gsm8k_limit: int | None,
    backend_ids: list[str],
    phase_names: list[str],
    regime_names: list[str],
    repeats: list[int],
) -> None:
    if not allow_smoke_serving:
        return
    if token_alignment_limit is None and gsm8k_limit is None:
        raise ValueError("--allow-smoke-serving requires --token-alignment-limit or --gsm8k-limit")
    if "serving" not in phase_names:
        raise ValueError("--allow-smoke-serving requires the serving phase")
    if len(backend_ids) != 1:
        raise ValueError("--allow-smoke-serving requires exactly one selected backend")
    if len(regime_names) != 1:
        raise ValueError("--allow-smoke-serving requires exactly one selected regime")
    if len(repeats) != 1:
        raise ValueError("--allow-smoke-serving requires exactly one selected repeat")


def load_workloads(artifact_root: Path, campaign: dict[str, Any]) -> dict[str, Any]:
    spec = campaign["inputs"]["serving_workloads"]
    path = artifact_root / spec["path"]
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise ValueError(f"{path} SHA-256 {digest} != expected {spec['sha256']}")
    return load_json(path)


def verify_static_hashes(artifact_root: Path, campaign: dict[str, Any]) -> None:
    for key in ("serving_workloads", "token_alignment_prompts"):
        spec = campaign["inputs"][key]
        path = artifact_root / spec["path"]
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            raise ValueError(f"{path} SHA-256 {digest} != expected {spec['sha256']}")
    for backend in campaign["backends"]:
        rel = backend.get("alpha_moe_config")
        expected = backend.get("alpha_moe_config_sha256")
        if rel and expected:
            path = artifact_root / rel
            digest = sha256_file(path)
            if digest != expected:
                raise ValueError(f"{path} SHA-256 {digest} != expected {expected}")


def gsm8k_expected_sha(campaign: dict[str, Any]) -> str:
    value = campaign["inputs"]["gsm8k"].get("sha256")
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(
            "inputs.gsm8k.sha256 must be the official 64-character dataset SHA-256 "
            "before executing GSM8K or serving phases"
        )
    return value


def server_argv(campaign: dict[str, Any], backend: dict[str, Any]) -> list[str]:
    server = campaign["server"]
    argv = ["python3", "-m", server["module"]]
    for flag, value in server["common_args"].items():
        argv.append(flag)
        if isinstance(value, list):
            argv.extend(str(item) for item in value)
        else:
            argv.append(str(value))
    argv.extend(server["common_flags"])
    argv.extend(["--moe-runner-backend", backend["moe_runner_backend"]])
    if backend.get("alpha_moe_config"):
        argv.extend(
            [
                "--alpha-moe-config",
                remote_join(campaign["remote_artifact_root"], backend["alpha_moe_config"]),
            ]
        )
    return argv


def container_name(campaign: dict[str, Any], backend_id: str) -> str:
    return f"{campaign['campaign_id']}-{backend_id}".replace("_", "-")


def docker_run_argv(campaign: dict[str, Any], backend: dict[str, Any]) -> list[str]:
    docker = campaign["docker"]
    mounts = campaign["mounts"]
    gpu_uuids = ",".join(campaign["host"]["gpu_uuids"])
    server_cmd = "exec " + shlex.join(server_argv(campaign, backend))
    argv = docker_cmd(
        campaign,
        "run",
        "--detach",
        "--name",
        container_name(campaign, backend["id"]),
        "--label",
        f"{docker['label_key']}={docker['label_value']}",
        "--network",
        docker["network"],
        "--ipc",
        docker["ipc"],
        "--shm-size",
        docker["shm_size"],
    )
    for ulimit in docker.get("ulimits", []):
        argv.extend(["--ulimit", ulimit])
    argv.extend(
        [
        "--gpus",
        f'"device={gpu_uuids}"',
        "-e",
        f"NVIDIA_VISIBLE_DEVICES={gpu_uuids}",
        ]
    )
    for key, value in docker.get("env", {}).items():
        argv.extend(["-e", f"{key}={value}"])
    argv.extend(
        [
        "-v",
        f"{mounts['model_cache']['host_path']}:{mounts['model_cache']['container_path']}:{mounts['model_cache']['mode']}",
        "-v",
        f"{mounts['artifact_root']['host_path']}:{mounts['artifact_root']['container_path']}:{mounts['artifact_root']['mode']}",
        "-w",
        campaign["remote_artifact_root"],
        campaign["image"]["run_reference"],
        "bash",
        "-lc",
        server_cmd,
        ]
    )
    return argv


def docker_exec(campaign: dict[str, Any], backend: dict[str, Any], inner: list[str]) -> list[str]:
    return docker_cmd(campaign, "exec", container_name(campaign, backend["id"]), *inner)


def runtime_identity_argv(campaign: dict[str, Any], backend: dict[str, Any]) -> list[str]:
    code = (
        "import json, os, pathlib, torch, sglang; "
        "from sglang.srt.alpha_moe_config import ALPHA_MOE_DEPENDENCY_COMMIT; "
        "p=pathlib.Path(sglang.__file__).resolve(); "
        "print(json.dumps({"
        "'torch_version': torch.__version__, "
        "'torch_cuda': torch.version.cuda, "
        "'sglang_version': getattr(sglang, '__version__', None), "
        "'sglang_file': str(p), "
        "'stale_env_sglang_build_commit': os.environ.get('SGLANG_BUILD_COMMIT'), "
        "'alpha_moe_dependency_commit': ALPHA_MOE_DEPENDENCY_COMMIT"
        "}, sort_keys=True))"
    )
    return docker_exec(campaign, backend, ["python3", "-c", code])


def container_gpu_inventory_argv(
    campaign: dict[str, Any], backend: dict[str, Any]
) -> list[str]:
    return docker_exec(
        campaign,
        backend,
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
    )


def token_run_argv(
    campaign: dict[str, Any], backend: dict[str, Any], limit: int | None = None
) -> list[str]:
    remote_root = campaign["remote_artifact_root"]
    backend_id = backend["id"]
    inner = [
            "python3",
            remote_join(remote_root, "scripts/token_alignment.py"),
            "run",
            "--prompts",
            remote_join(remote_root, campaign["inputs"]["token_alignment_prompts"]["path"]),
            "--expected-prompts-sha256",
            campaign["inputs"]["token_alignment_prompts"]["sha256"],
            "--base-url",
            BASE_URL,
            "--backend",
            backend_id,
            "--model",
            campaign["model"]["id"],
            "--model-revision",
            campaign["model"]["revision"],
            "--tokenizer-path",
            campaign["model"]["snapshot_path"],
            "--output-jsonl",
            remote_join(remote_root, rel_path("raw", "current_serving", backend_id, "token_alignment.jsonl")),
            "--summary",
            remote_join(remote_root, rel_path("raw", "current_serving", backend_id, "token_alignment_summary.json")),
            "--seed",
            str(campaign["token_alignment"]["seed"]),
    ]
    if limit is not None:
        inner.extend(["--limit", str(limit)])
    return docker_exec(campaign, backend, inner)


def token_compare_argv(campaign: dict[str, Any], backend: dict[str, Any]) -> list[str]:
    remote_root = campaign["remote_artifact_root"]
    backend_id = backend["id"]
    return docker_exec(
        campaign,
        backend,
        [
            "python3",
            remote_join(remote_root, "scripts/token_alignment.py"),
            "compare",
            "--baseline-jsonl",
            remote_join(remote_root, "raw/current_serving/triton/token_alignment.jsonl"),
            "--candidate-jsonl",
            remote_join(remote_root, rel_path("raw", "current_serving", backend_id, "token_alignment.jsonl")),
            "--output-summary",
            remote_join(remote_root, rel_path("raw", "current_serving", backend_id, "token_alignment_compare.json")),
        ],
    )


def gsm8k_argv(
    campaign: dict[str, Any], backend: dict[str, Any], limit: int | None = None
) -> list[str]:
    remote_root = campaign["remote_artifact_root"]
    backend_id = backend["id"]
    gsm = campaign["gsm8k"]
    inputs = campaign["inputs"]["gsm8k"]
    inner = [
            "python3",
            remote_join(remote_root, "scripts/gsm8k_eval.py"),
            "evaluate",
            "--data-path",
            remote_join(remote_root, inputs["local_path"]),
            "--base-url",
            BASE_URL,
            "--backend",
            backend_id,
            "--model",
            campaign["model"]["id"],
            "--model-revision",
            campaign["model"]["revision"],
            "--mode",
            gsm.get("mode", "chat"),
            "--output-jsonl",
            remote_join(remote_root, rel_path("raw", "current_serving", backend_id, "gsm8k.jsonl")),
            "--summary",
            remote_join(remote_root, rel_path("raw", "current_serving", backend_id, "gsm8k_summary.json")),
            "--concurrency",
            str(gsm["concurrency"]),
            "--max-tokens",
            str(gsm["max_tokens"]),
            "--expected-dataset-rows",
            str(inputs["expected_dataset_rows"]),
            "--expected-total",
            str(inputs["expected_total"]),
            "--expected-dataset-sha256",
            str(inputs["sha256"]),
    ]
    if limit is not None:
        inner.extend(["--limit", str(limit)])
    return docker_exec(campaign, backend, inner)


def bench_argv(
    campaign: dict[str, Any],
    backend: dict[str, Any],
    regime: dict[str, Any],
    repeat: int,
) -> list[str]:
    remote_root = campaign["remote_artifact_root"]
    output_rel = rel_path(
        "raw",
        "current_serving",
        backend["id"],
        regime["name"],
        f"repeat_{repeat:02d}",
        "bench.jsonl",
    )
    request_rate = regime["request_rate"]
    argv = [
        "python3",
        "-m",
        campaign["serving"].get("module", "sglang.bench_serving"),
        "--backend",
        "sglang",
        "--base-url",
        BASE_URL,
        "--model",
        campaign["model"]["served_model_name"],
        "--served-model-name",
        campaign["model"]["served_model_name"],
        "--tokenizer",
        campaign["model"]["snapshot_path"],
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
        "inf" if request_rate == "inf" else str(request_rate),
        "--max-concurrency",
        str(regime["max_concurrency"]),
        "--seed",
        str(campaign["serving"]["seed"]),
        "--warmup-requests",
        str(campaign["serving"]["warmup_repeats"]),
        "--flush-cache",
        "--disable-tqdm",
        "--output-details",
        "--tokenize-prompt",
        "--output-file",
        remote_join(remote_root, output_rel),
    ]
    return docker_exec(campaign, backend, argv)


def build_plan(
    campaign: dict[str, Any],
    workloads: dict[str, Any],
    *,
    backends: list[dict[str, Any]],
    phases: list[str],
    regimes: list[str],
    repeats: list[int],
    token_alignment_limit: int | None = None,
    gsm8k_limit: int | None = None,
    allow_smoke_serving: bool = False,
) -> list[Step]:
    smoke_scope = token_alignment_limit is not None or gsm8k_limit is not None
    include_serving = "serving" in phases and (not smoke_scope or allow_smoke_serving)
    steps: list[Step] = [
        Step(
            kind="host_hostname",
            phase="identity",
            argv=["hostname"],
            log_rel="raw/current_serving/host_hostname.log",
        ),
        Step(
            kind="host_inventory",
            phase="identity",
            argv=[
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            log_rel="raw/current_serving/host_nvidia_smi_inventory.log",
        ),
        Step(
            kind="host_compute_apps",
            phase="identity",
            argv=[
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            log_rel="raw/current_serving/host_compute_apps.log",
        ),
        Step(
            kind="host_pmon",
            phase="identity",
            argv=["nvidia-smi", "pmon", "-c", "1"],
            log_rel="raw/current_serving/host_pmon.log",
        ),
        Step(
            kind="image_inspect",
            phase="identity",
            argv=docker_cmd(campaign, "image", "inspect", campaign["image"]["name"]),
            log_rel="raw/current_serving/image_inspect.json",
        ),
    ]
    regime_by_name = {regime["name"]: regime for regime in workloads["regimes"]}
    missing_regimes = [name for name in regimes if name not in regime_by_name]
    if missing_regimes:
        raise ValueError(f"unknown regime(s): {missing_regimes}")

    for backend in backends:
        backend_id = backend["id"]
        steps.append(
            Step(
                kind="backend_launch",
                backend=backend_id,
                phase="server",
                argv=docker_run_argv(campaign, backend),
                log_rel=rel_path("raw", "current_serving", backend_id, "server_launch.log"),
            )
        )
        steps.append(
            Step(
                kind="container_inspect",
                backend=backend_id,
                phase="identity",
                argv=docker_cmd(campaign, "inspect", container_name(campaign, backend_id)),
                log_rel=rel_path("raw", "current_serving", backend_id, "container_inspect.json"),
            )
        )
        steps.append(
            Step(
                kind="container_gpu_inventory",
                backend=backend_id,
                phase="identity",
                argv=container_gpu_inventory_argv(campaign, backend),
                log_rel=rel_path(
                    "raw", "current_serving", backend_id, "container_gpu_inventory.log"
                ),
            )
        )
        steps.append(
            Step(
                kind="runtime_identity",
                backend=backend_id,
                phase="identity",
                argv=runtime_identity_argv(campaign, backend),
                log_rel=rel_path("raw", "current_serving", backend_id, "runtime_identity.json"),
            )
        )
        if "token_alignment" in phases:
            steps.append(
                Step(
                    kind="token_alignment_run",
                    backend=backend_id,
                    phase="token_alignment",
                    argv=token_run_argv(campaign, backend, token_alignment_limit),
                    log_rel=rel_path("raw", "current_serving", backend_id, "token_alignment.log"),
                    output_rel=rel_path("raw", "current_serving", backend_id, "token_alignment.jsonl"),
                )
            )
            if backend_id != "triton":
                steps.append(
                    Step(
                        kind="token_alignment_compare",
                        backend=backend_id,
                        phase="token_alignment",
                        argv=token_compare_argv(campaign, backend),
                        log_rel=rel_path("raw", "current_serving", backend_id, "token_alignment_compare.log"),
                        output_rel=rel_path("raw", "current_serving", backend_id, "token_alignment_compare.json"),
                    )
                )
        if "gsm8k" in phases:
            steps.append(
                Step(
                    kind="gsm8k_eval",
                    backend=backend_id,
                    phase="gsm8k",
                    argv=gsm8k_argv(campaign, backend, gsm8k_limit),
                    log_rel=rel_path("raw", "current_serving", backend_id, "gsm8k.log"),
                    output_rel=rel_path("raw", "current_serving", backend_id, "gsm8k_summary.json"),
                )
            )
        if include_serving:
            for regime_name in regimes:
                regime = regime_by_name[regime_name]
                for repeat in repeats:
                    steps.append(
                        Step(
                            kind="serving_repeat",
                            backend=backend_id,
                            phase="serving",
                            regime=regime_name,
                            repeat=repeat,
                            argv=bench_argv(campaign, backend, regime, repeat),
                            log_rel=rel_path(
                                "raw",
                                "current_serving",
                                backend_id,
                                regime_name,
                                f"repeat_{repeat:02d}",
                                "bench.log",
                            ),
                            output_rel=rel_path(
                                "raw",
                                "current_serving",
                                backend_id,
                                regime_name,
                                f"repeat_{repeat:02d}",
                                "bench.jsonl",
                            ),
                        )
                    )
        steps.append(
            Step(
                kind="server_logs",
                backend=backend_id,
                phase="server",
                argv=docker_cmd(campaign, "logs", container_name(campaign, backend_id)),
                log_rel=rel_path("raw", "current_serving", backend_id, "server.log"),
            )
        )
        steps.append(
            Step(
                kind="backend_stop",
                backend=backend_id,
                phase="server",
                argv=docker_cmd(campaign, "rm", "-f", container_name(campaign, backend_id)),
                log_rel=rel_path("raw", "current_serving", backend_id, "server_stop.log"),
            )
        )
    return steps


class CommandRunner:
    def __init__(self, artifact_root: Path, campaign: dict[str, Any]) -> None:
        self.artifact_root = artifact_root
        self.campaign = campaign
        self.ledger = artifact_root / "ledgers" / "command_ledger.jsonl"
        self.ledger.parent.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        step: Step,
        *,
        timeout: float | None = None,
        cwd: Path | None = None,
    ) -> dict[str, Any]:
        log_path = self.artifact_root / step.log_rel
        if log_path.exists():
            log_path = next_available(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = utc_now()
        start_perf = time.perf_counter()
        status = "success"
        returncode: int | None = None
        timed_out = False
        output = ""
        try:
            completed = subprocess.run(
                step.argv,
                cwd=str(cwd or self.artifact_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
            )
            returncode = completed.returncode
            output = completed.stdout
            if returncode != 0:
                status = "failed"
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            status = "timeout"
            returncode = None
            output = (exc.stdout or "") + (exc.stderr or "")
        ended = utc_now()
        log_path.write_text(output, encoding="utf-8", newline="\n")
        ledger_row = {
            "schema_version": 1,
            "started_at_utc": started,
            "ended_at_utc": ended,
            "duration_s": time.perf_counter() - start_perf,
            "argv": step.argv,
            "shell_display": shlex.join(step.argv),
            "cwd": str(cwd or self.artifact_root),
            "return_code": returncode,
            "timeout_s": timeout,
            "timed_out": timed_out,
            "status": status,
            "log_path": str(log_path),
            "remote_log_path": remote_join(
                self.campaign["remote_artifact_root"],
                str(log_path.relative_to(self.artifact_root)).replace(os.sep, "/"),
            ),
            "scope": {
                "kind": step.kind,
                "backend": step.backend,
                "phase": step.phase,
                "regime": step.regime,
                "repeat": step.repeat,
            },
        }
        with self.ledger.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(ledger_row, sort_keys=True) + "\n")
        return ledger_row


def parse_gpu_inventory(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            raise ValueError(f"invalid nvidia-smi GPU inventory row: {line!r}")
        row: dict[str, Any] = {
            "index": int(parts[0]),
            "uuid": parts[1],
            "name": parts[2],
            "memory_total_mib": int(float(parts[3])),
        }
        if len(parts) >= 6:
            row["memory_used_mib"] = int(float(parts[4]))
            row["utilization_gpu_percent"] = int(float(parts[5]))
        if len(parts) >= 7:
            row["driver_version"] = parts[6]
        rows.append(row)
    return rows


def parse_compute_apps(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("no running processes"):
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 4:
            raise ValueError(f"unrecognized compute-apps row: {line!r}")
        rows.append(
            {
                "gpu_uuid": parts[0],
                "pid": parts[1],
                "process_name": parts[2],
                "used_memory_mib": parts[3],
            }
        )
    return rows


def validate_host_preflight(
    campaign: dict[str, Any],
    *,
    hostname: str,
    gpu_inventory_text: str,
    compute_apps_text: str,
    image_inspect_text: str,
) -> dict[str, Any]:
    errors: list[str] = []
    host = campaign["host"]
    hostname = hostname.strip()
    if hostname not in {host["name"], host["fqdn"]}:
        errors.append(f"hostname {hostname!r} not in expected set")

    rows = parse_gpu_inventory(gpu_inventory_text)
    by_index = {row["index"]: row for row in rows}
    gpu_preflight = host["gpu_preflight"]
    for index, expected_uuid in zip(host["gpu_indices"], host["gpu_uuids"]):
        row = by_index.get(index)
        if row is None:
            errors.append(f"missing GPU index {index}")
            continue
        if row["uuid"] != expected_uuid:
            errors.append(f"GPU {index} uuid {row['uuid']!r} != {expected_uuid!r}")
        if gpu_preflight["required_name_substring"] not in row["name"]:
            errors.append(f"GPU {index} name {row['name']!r} does not include H200")
        if row.get("utilization_gpu_percent", 101) > gpu_preflight["max_utilization_percent"]:
            errors.append(f"GPU {index} utilization {row.get('utilization_gpu_percent')} too high")
        if row.get("memory_used_mib", 10**12) > gpu_preflight["max_memory_used_mib"]:
            errors.append(f"GPU {index} memory {row.get('memory_used_mib')} MiB too high")

    compute_apps = parse_compute_apps(compute_apps_text)
    selected_compute_apps = [
        row for row in compute_apps if row["gpu_uuid"] in set(host["gpu_uuids"])
    ]
    if gpu_preflight["require_no_compute_processes"] and selected_compute_apps:
        errors.append(f"selected GPUs have compute processes: {selected_compute_apps}")

    try:
        image_inspect = json.loads(image_inspect_text)
    except json.JSONDecodeError as exc:
        raise ValueError("image inspect output is not JSON") from exc
    image_id = image_inspect[0].get("Id") if isinstance(image_inspect, list) and image_inspect else None
    if image_id != campaign["image"]["id"]:
        errors.append(f"image id {image_id!r} != {campaign['image']['id']!r}")
    image_labels = (
        image_inspect[0].get("Config", {}).get("Labels", {})
        if isinstance(image_inspect, list) and image_inspect and isinstance(image_inspect[0], dict)
        else {}
    )
    for key, expected in campaign["image"].get("expected_labels", {}).items():
        actual = image_labels.get(key)
        if actual != expected:
            errors.append(f"image label {key} {actual!r} != {expected!r}")

    return {
        "schema_version": 1,
        "status": "success" if not errors else "failed",
        "errors": errors,
        "hostname": hostname,
        "gpu_inventory": rows,
        "compute_apps": compute_apps,
        "selected_compute_apps": selected_compute_apps,
        "image_id": image_id,
        "image_labels": image_labels,
    }


def validate_container_identity(
    campaign: dict[str, Any],
    backend: dict[str, Any],
    *,
    inspect_text: str,
    gpu_inventory_text: str,
    runtime_identity_text: str,
) -> dict[str, Any]:
    errors: list[str] = []
    inspect_payload = json.loads(inspect_text)
    if not isinstance(inspect_payload, list) or not inspect_payload:
        raise ValueError("container inspect output must be a non-empty JSON list")
    container = inspect_payload[0]
    if container.get("Image") != campaign["image"]["id"]:
        errors.append(f"container image {container.get('Image')!r} != {campaign['image']['id']!r}")
    if not label_matches(campaign, inspect_payload):
        errors.append("container label does not match campaign label")
    container_labels = container.get("Config", {}).get("Labels", {})
    for key, expected in campaign["image"].get("expected_labels", {}).items():
        actual = container_labels.get(key)
        if actual != expected:
            errors.append(f"container/image label {key} {actual!r} != {expected!r}")

    rows = parse_gpu_inventory(gpu_inventory_text)
    actual_uuids = [row["uuid"] for row in rows]
    expected_uuids = campaign["host"]["gpu_uuids"]
    if actual_uuids != expected_uuids:
        errors.append(f"container GPU UUID order {actual_uuids!r} != {expected_uuids!r}")

    runtime = json.loads(runtime_identity_text)
    expected_runtime = campaign["runtime_identity"]["expected"]
    for key, expected in expected_runtime.items():
        if expected is not None and runtime.get(key) != expected:
            errors.append(f"runtime {key} {runtime.get(key)!r} != {expected!r}")
    if runtime.get("alpha_moe_dependency_commit") != campaign["source_identities"]["alpha_moe_dependency_commit"]:
        errors.append("Alpha-MoE dependency commit mismatch")

    return {
        "schema_version": 1,
        "backend": backend["id"],
        "status": "success" if not errors else "failed",
        "errors": errors,
        "container_image": container.get("Image"),
        "container_labels": container_labels,
        "container_gpu_uuids": actual_uuids,
        "runtime_identity": runtime,
    }


def find_values(payload: Any, key: str) -> list[Any]:
    values: list[Any] = []
    if isinstance(payload, dict):
        if key in payload:
            values.append(payload[key])
        for value in payload.values():
            values.extend(find_values(value, key))
    elif isinstance(payload, list):
        for value in payload:
            values.extend(find_values(value, key))
    return values


def find_field(payload: Any, key: str) -> Any:
    values = find_values(payload, key)
    for value in values:
        if value is not None:
            return value
    if values:
        return None
    return None


def validate_startup_log(campaign: dict[str, Any], log_text: str) -> dict[str, Any]:
    lower_log = log_text.lower()
    reject_hits = [
        pattern
        for pattern in campaign["server"]["startup_log_reject_patterns"]
        if pattern.lower() in lower_log
    ]
    warning_hits = [
        pattern
        for pattern in campaign["server"].get("startup_log_warning_patterns", [])
        if pattern.lower() in lower_log
    ]
    markers = campaign["server"]["startup_log_required_markers"]
    marker_hits = [marker for marker in markers if marker in log_text]
    missing_markers = [marker for marker in markers if marker not in marker_hits]
    errors = []
    if reject_hits:
        errors.append(f"rejected startup log patterns present: {reject_hits}")
    if missing_markers:
        errors.append(f"missing required startup markers: {missing_markers}")
    return {
        "schema_version": 1,
        "status": "success" if not errors else "failed",
        "errors": errors,
        "marker_hits": marker_hits,
        "missing_markers": missing_markers,
        "reject_hits": reject_hits,
        "warning_hits": warning_hits,
    }


def get_json_url(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{url} returned non-object JSON")
    return parsed


def wait_for_server(base_url: str, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_error: str | None = None
    while time.monotonic() < deadline:
        try:
            return get_json_url(base_url.rstrip("/") + "/server_info", timeout=10.0)
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(5.0)
    raise TimeoutError(f"server_info did not become ready: {last_error}")


def normalize_server_info(server_info: dict[str, Any]) -> dict[str, Any]:
    if isinstance(server_info.get("decode"), list) and server_info["decode"]:
        first = server_info["decode"][0]
        if isinstance(first, dict):
            return first
    return server_info


def validate_backend_resolution(
    server_info: dict[str, Any],
    backend: dict[str, Any],
    campaign: dict[str, Any],
    artifact_root: Path,
) -> dict[str, Any]:
    info = normalize_server_info(server_info)
    errors: list[str] = []
    expected_backend = backend["expected_resolved_backend"]
    actual_backend = find_field(info, "moe_runner_backend")
    if actual_backend != expected_backend:
        errors.append(f"moe_runner_backend {actual_backend!r} != {expected_backend!r}")

    expected_config_rel = backend.get("alpha_moe_config")
    actual_config = find_field(info, "alpha_moe_config")
    expected_config_remote = (
        remote_join(campaign["remote_artifact_root"], expected_config_rel)
        if expected_config_rel
        else None
    )
    config_hash = None
    if expected_config_rel:
        if actual_config != expected_config_remote:
            errors.append(
                f"alpha_moe_config {actual_config!r} != {expected_config_remote!r}"
            )
        config_path = artifact_root / expected_config_rel
        config_hash = sha256_file(config_path)
        if config_hash != backend["alpha_moe_config_sha256"]:
            errors.append(
                f"config SHA-256 {config_hash} != {backend['alpha_moe_config_sha256']}"
            )
    elif actual_config not in (None, ""):
        errors.append(f"non-alpha backend unexpectedly set alpha_moe_config={actual_config!r}")

    for key, expected in campaign["server"]["expected_server_info"].items():
        actual = find_field(info, key)
        if isinstance(expected, float):
            if actual is None or abs(float(actual) - expected) > 1e-9:
                errors.append(f"{key} {actual!r} != {expected!r}")
        elif actual != expected:
            errors.append(f"{key} {actual!r} != {expected!r}")

    if find_field(info, "disable_cuda_graph") is not False:
        errors.append("disable_cuda_graph is not false")
    cuda_graph_bs = find_field(info, "cuda_graph_bs")
    if not isinstance(cuda_graph_bs, list) or not cuda_graph_bs:
        errors.append("cuda_graph_bs is missing or empty")

    payload = {
        "schema_version": 1,
        "backend": backend["id"],
        "status": "success" if not errors else "failed",
        "errors": errors,
        "evidence": {
            "requested_moe_runner_backend": backend["moe_runner_backend"],
            "resolved_moe_runner_backend": actual_backend,
            "expected_alpha_moe_config": expected_config_remote,
            "resolved_alpha_moe_config": actual_config,
            "alpha_moe_config_sha256": config_hash,
        },
    }
    return payload


BENCH_NUMERIC_FIELDS = (
    "duration",
    "completed",
    "total_input_tokens",
    "total_output_tokens",
    "request_throughput",
    "input_throughput",
    "output_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "mean_e2e_latency_ms",
    "median_e2e_latency_ms",
    "p99_e2e_latency_ms",
)


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def request_rate_matches(actual: Any, expected: Any) -> bool:
    if expected == "inf":
        return (isinstance(actual, str) and actual == "inf") or (
            isinstance(actual, (int, float)) and math.isinf(float(actual))
        )
    return isinstance(actual, (int, float)) and math.isclose(
        float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9
    )


def validate_bench_output(path: Path, regime: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if not path.is_file():
        return {"status": "failed", "errors": [f"missing {path}"]}
    rows = read_jsonl(path)
    if len(rows) != 1:
        errors.append(f"expected one JSONL row, found {len(rows)}")
    row = rows[0] if rows else {}
    if row.get("completed") != regime["num_prompts"]:
        errors.append(
            f"completed {row.get('completed')!r} != expected {regime['num_prompts']}"
        )
    for key in BENCH_NUMERIC_FIELDS:
        if key not in row:
            errors.append(f"missing key {key!r}")
        elif not finite_number(row[key]):
            errors.append(f"{key} is not finite numeric: {row[key]!r}")
    expected_fields = {
        "backend": "sglang",
        "dataset_name": "random",
        "max_concurrency": regime["max_concurrency"],
        "random_input_len": regime["input_length"],
        "random_output_len": regime["output_length"],
    }
    for key, expected in expected_fields.items():
        if row.get(key) != expected:
            errors.append(f"{key} {row.get(key)!r} != expected {expected!r}")
    if "seed" in row and row["seed"] != 20260720:
        errors.append(f"seed {row['seed']!r} != expected 20260720")
    if "num_prompts" in row and row["num_prompts"] != regime["num_prompts"]:
        errors.append(
            f"num_prompts {row['num_prompts']!r} != expected {regime['num_prompts']}"
        )
    if not request_rate_matches(row.get("request_rate"), regime["request_rate"]):
        errors.append(
            f"request_rate {row.get('request_rate')!r} != expected {regime['request_rate']!r}"
        )
    if not math.isclose(
        float(row.get("random_range_ratio", float("nan"))),
        float(regime["random_range_ratio"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        errors.append(
            f"random_range_ratio {row.get('random_range_ratio')!r} != expected {regime['random_range_ratio']!r}"
        )
    if regime["primary_metric"] not in row:
        errors.append(f"missing primary metric {regime['primary_metric']!r}")
    if any(row.get("errors") or []):
        errors.append("bench_serving reported per-request errors")
    return {
        "schema_version": 1,
        "status": "success" if not errors else "failed",
        "errors": errors,
        "completed": row.get("completed"),
        "primary_metric": regime["primary_metric"],
        "primary_metric_value": row.get(regime["primary_metric"]),
    }


def validate_token_gate(
    artifact_root: Path,
    campaign: dict[str, Any],
    backend_id: str,
    *,
    require_full: bool = True,
) -> dict[str, Any]:
    backend_dir = artifact_root / "raw" / "current_serving" / backend_id
    errors: list[str] = []
    summary_path = backend_dir / "token_alignment_summary.json"
    raw_path = backend_dir / "token_alignment.jsonl"
    if not raw_path.is_file():
        errors.append(f"missing {raw_path}")
    if not summary_path.is_file():
        errors.append(f"missing {summary_path}")
    else:
        summary = load_json(summary_path)
        if summary.get("status") != "success":
            errors.append(f"token summary status {summary.get('status')!r}")
        if require_full and summary.get("scope") != "full":
            errors.append(f"token summary scope {summary.get('scope')!r} is not full")
        if summary.get("success_count") != summary.get("prompt_count"):
            errors.append("token summary has failed prompts")
        if summary.get("campaign_server_token_methods_only") is not True:
            errors.append("token summary did not prove campaign server-token-only methods")
        if (
            summary.get("prompts_sha256")
            != campaign["inputs"]["token_alignment_prompts"]["sha256"]
        ):
            errors.append("token prompt corpus SHA-256 mismatch")
        if summary.get("sampling_seed") != campaign["token_alignment"]["seed"]:
            errors.append("token sampling seed mismatch")
    if backend_id != campaign["token_alignment"]["baseline_backend"]:
        baseline = artifact_root / "raw/current_serving/triton/token_alignment.jsonl"
        compare_path = backend_dir / "token_alignment_compare.json"
        if not baseline.is_file():
            errors.append(f"missing triton token baseline {baseline}")
        if not compare_path.is_file():
            errors.append(f"missing {compare_path}")
        else:
            compare = load_json(compare_path)
            if compare.get("status") != "success":
                errors.append(f"token compare status {compare.get('status')!r}")
    return {"status": "success" if not errors else "failed", "errors": errors}


def validate_gsm_gate(
    artifact_root: Path,
    campaign: dict[str, Any],
    backend_id: str,
    *,
    require_full: bool = True,
) -> dict[str, Any]:
    summary_path = artifact_root / "raw" / "current_serving" / backend_id / "gsm8k_summary.json"
    errors: list[str] = []
    if not summary_path.is_file():
        errors.append(f"missing {summary_path}")
        return {"status": "failed", "errors": errors}
    summary = load_json(summary_path)
    expected = campaign["inputs"]["gsm8k"]
    if summary.get("status") != "success":
        errors.append(f"GSM8K summary status {summary.get('status')!r}")
    if require_full and summary.get("scope") != "full":
        errors.append(f"GSM8K scope {summary.get('scope')!r} is not full")
    if summary.get("mode") != "chat":
        errors.append(f"GSM8K mode {summary.get('mode')!r} is not chat")
    if require_full and int(summary.get("total", -1)) != int(expected["expected_total"]):
        errors.append(f"GSM8K total {summary.get('total')!r} != {expected['expected_total']}")
    if int(summary.get("invalid", -1)) != int(campaign["gsm8k"]["invalid_must_equal"]):
        errors.append(f"GSM8K invalid {summary.get('invalid')!r}")
    if summary.get("dataset_sha256") != expected.get("sha256"):
        errors.append("GSM8K dataset SHA-256 mismatch")
    if require_full and backend_id != "triton":
        baseline_path = artifact_root / "raw/current_serving/triton/gsm8k_summary.json"
        if not baseline_path.is_file():
            errors.append(f"missing triton GSM8K baseline {baseline_path}")
        else:
            baseline = load_json(baseline_path)
            floor = float(baseline["accuracy"]) - float(
                campaign["gsm8k"]["accuracy_tolerance_vs_triton"]
            )
            if float(summary.get("accuracy", -1.0)) < floor:
                errors.append(
                    f"GSM8K accuracy {summary.get('accuracy')} below triton floor {floor}"
                )
    return {"status": "success" if not errors else "failed", "errors": errors}


def validate_correctness_gates(
    artifact_root: Path, campaign: dict[str, Any], backend_id: str
) -> dict[str, Any]:
    token = validate_token_gate(artifact_root, campaign, backend_id)
    gsm = validate_gsm_gate(artifact_root, campaign, backend_id)
    errors = token["errors"] + gsm["errors"]
    return {
        "status": "success" if not errors else "failed",
        "errors": errors,
        "token_alignment": token,
        "gsm8k": gsm,
    }


def load_repeat_status(status_path: Path, bench_path: Path, regime: dict[str, Any]) -> dict[str, Any]:
    if status_path.is_file():
        status = load_json(status_path)
        if status.get("status") != "success":
            return status
        fresh = validate_bench_output(bench_path, regime)
        if fresh["status"] != "success":
            return fresh
        return status
    if bench_path.exists():
        return {
            "schema_version": 1,
            "status": "incomplete",
            "errors": ["bench.jsonl exists without status.json; refusing overwrite/retry"],
        }
    return {"schema_version": 1, "status": "missing", "errors": ["missing status"]}


def label_matches(campaign: dict[str, Any], inspect_payload: list[Any]) -> bool:
    if not inspect_payload:
        return False
    labels = (
        inspect_payload[0]
        .get("Config", {})
        .get("Labels", {})
        if isinstance(inspect_payload[0], dict)
        else {}
    )
    return labels.get(campaign["docker"]["label_key"]) == campaign["docker"]["label_value"]


def inspect_container_logged(
    campaign: dict[str, Any],
    name: str,
    runner: CommandRunner,
    backend_id: str,
    kind: str,
) -> list[Any] | None:
    result = runner.run(
        Step(
            kind=kind,
            backend=backend_id,
            phase="server",
            argv=docker_cmd(campaign, "inspect", name),
            log_rel=rel_path("raw", "current_serving", backend_id, f"{kind}.json"),
        ),
        timeout=120,
    )
    if result["status"] != "success":
        return None
    parsed = json.loads(Path(result["log_path"]).read_text(encoding="utf-8"))
    return parsed if isinstance(parsed, list) else None


def remove_labeled_container(campaign: dict[str, Any], name: str, runner: CommandRunner, backend_id: str) -> None:
    inspected = inspect_container_logged(
        campaign, name, runner, backend_id, "server_preclean_inspect"
    )
    if inspected is None:
        return
    if not label_matches(campaign, inspected):
        raise RuntimeError(f"container {name!r} exists but is not labeled for this campaign")
    runner.run(
        Step(
            kind="preclean_labeled_container",
            backend=backend_id,
            phase="server",
            argv=docker_cmd(campaign, "rm", "-f", name),
            log_rel=rel_path("raw", "current_serving", backend_id, "server_preclean.log"),
        ),
        timeout=120,
    )


def run_host_preflight(
    artifact_root: Path, campaign: dict[str, Any], runner: CommandRunner
) -> dict[str, Any]:
    steps = {
        "hostname": Step(
            kind="host_hostname",
            phase="identity",
            argv=["hostname"],
            log_rel="raw/current_serving/host_hostname.log",
        ),
        "gpu_inventory": Step(
            kind="host_inventory",
            phase="identity",
            argv=[
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            log_rel="raw/current_serving/host_nvidia_smi_inventory.log",
        ),
        "compute_apps": Step(
            kind="host_compute_apps",
            phase="identity",
            argv=[
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            log_rel="raw/current_serving/host_compute_apps.log",
        ),
        "pmon": Step(
            kind="host_pmon",
            phase="identity",
            argv=["nvidia-smi", "pmon", "-c", "1"],
            log_rel="raw/current_serving/host_pmon.log",
        ),
        "image": Step(
            kind="image_inspect",
            phase="identity",
            argv=docker_cmd(campaign, "image", "inspect", campaign["image"]["name"]),
            log_rel="raw/current_serving/image_inspect.json",
        ),
    }
    results = {name: runner.run(step, timeout=120) for name, step in steps.items()}
    errors = [
        f"{name} command status {result['status']}"
        for name, result in results.items()
        if result["status"] != "success"
    ]
    payload: dict[str, Any]
    if errors:
        payload = {"schema_version": 1, "status": "failed", "errors": errors}
    else:
        payload = validate_host_preflight(
            campaign,
            hostname=Path(results["hostname"]["log_path"]).read_text(encoding="utf-8"),
            gpu_inventory_text=Path(results["gpu_inventory"]["log_path"]).read_text(
                encoding="utf-8"
            ),
            compute_apps_text=Path(results["compute_apps"]["log_path"]).read_text(
                encoding="utf-8"
            ),
            image_inspect_text=Path(results["image"]["log_path"]).read_text(
                encoding="utf-8"
            ),
        )
    payload["pmon_log_path"] = results["pmon"]["log_path"]
    payload["created_at_utc"] = utc_now()
    write_json_unique(artifact_root / "raw/current_serving/preflight_status.json", payload)
    return payload


def run_container_identity(
    artifact_root: Path,
    campaign: dict[str, Any],
    backend: dict[str, Any],
    runner: CommandRunner,
    name: str,
) -> dict[str, Any]:
    backend_id = backend["id"]
    steps = {
        "inspect": Step(
            kind="container_inspect",
            backend=backend_id,
            phase="identity",
            argv=docker_cmd(campaign, "inspect", name),
            log_rel=rel_path("raw", "current_serving", backend_id, "container_inspect.json"),
        ),
        "gpu": Step(
            kind="container_gpu_inventory",
            backend=backend_id,
            phase="identity",
            argv=container_gpu_inventory_argv(campaign, backend),
            log_rel=rel_path(
                "raw", "current_serving", backend_id, "container_gpu_inventory.log"
            ),
        ),
        "runtime": Step(
            kind="runtime_identity",
            backend=backend_id,
            phase="identity",
            argv=runtime_identity_argv(campaign, backend),
            log_rel=rel_path("raw", "current_serving", backend_id, "runtime_identity.json"),
        ),
    }
    results = {key: runner.run(step, timeout=120) for key, step in steps.items()}
    errors = [
        f"{key} command status {result['status']}"
        for key, result in results.items()
        if result["status"] != "success"
    ]
    if errors:
        payload = {"schema_version": 1, "backend": backend_id, "status": "failed", "errors": errors}
    else:
        payload = validate_container_identity(
            campaign,
            backend,
            inspect_text=Path(results["inspect"]["log_path"]).read_text(encoding="utf-8"),
            gpu_inventory_text=Path(results["gpu"]["log_path"]).read_text(encoding="utf-8"),
            runtime_identity_text=Path(results["runtime"]["log_path"]).read_text(
                encoding="utf-8"
            ),
        )
    payload["created_at_utc"] = utc_now()
    write_json_unique(
        artifact_root / "raw" / "current_serving" / backend_id / "identity_status.json",
        payload,
    )
    return payload


def wait_for_startup_log_marker(
    artifact_root: Path,
    campaign: dict[str, Any],
    backend: dict[str, Any],
    runner: CommandRunner,
    name: str,
    timeout_s: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        result = runner.run(
            Step(
                kind="server_logs_startup_probe",
                backend=backend["id"],
                phase="server",
                argv=docker_cmd(campaign, "logs", name),
                log_rel=rel_path("raw", "current_serving", backend["id"], "server_startup_probe.log"),
            ),
            timeout=120,
        )
        if result["status"] != "success":
            last_payload = {
                "schema_version": 1,
                "backend": backend["id"],
                "status": result["status"],
                "errors": [f"docker logs status {result['status']}"],
            }
        else:
            log_text = Path(result["log_path"]).read_text(encoding="utf-8")
            last_payload = validate_startup_log(campaign, log_text)
            last_payload["backend"] = backend["id"]
            last_payload["log_path"] = result["log_path"]
            if last_payload["status"] == "success":
                write_json_unique(
                    artifact_root
                    / "raw"
                    / "current_serving"
                    / backend["id"]
                    / "server_startup_status.json",
                    last_payload,
                )
                return last_payload
        time.sleep(10.0)
    payload = last_payload or {
        "schema_version": 1,
        "backend": backend["id"],
        "status": "timeout",
        "errors": ["server log marker wait timed out"],
    }
    if payload.get("status") == "success":
        payload["status"] = "timeout"
    payload.setdefault("errors", []).append("server log marker wait timed out")
    write_json_unique(
        artifact_root
        / "raw"
        / "current_serving"
        / backend["id"]
        / "server_startup_status.json",
        payload,
    )
    return payload


def serving_correctness_gate(
    artifact_root: Path,
    campaign: dict[str, Any],
    backend_id: str,
    *,
    smoke_scope: bool,
    allow_smoke_serving: bool,
) -> dict[str, Any]:
    if smoke_scope:
        if not allow_smoke_serving:
            return {
                "status": "incomplete",
                "phase": "incomplete",
                "error": "smoke-limited correctness cannot satisfy serving/ranking gates",
            }
        token = validate_token_gate(artifact_root, campaign, backend_id, require_full=False)
        gsm = validate_gsm_gate(artifact_root, campaign, backend_id, require_full=False)
        errors = token["errors"] + gsm["errors"]
        if errors:
            return {
                "status": "failed",
                "phase": "failed",
                "error": "limited correctness gates failed before smoke serving",
                "errors": errors,
                "token_alignment": token,
                "gsm8k": gsm,
            }
        return {
            "status": "success",
            "phase": "smoke_success",
            "warning": SMOKE_SERVING_WARNING,
            "token_alignment": token,
            "gsm8k": gsm,
        }
    gates = validate_correctness_gates(artifact_root, campaign, backend_id)
    return {"status": gates["status"], "phase": gates["status"], "gates": gates}


def run_backend(
    artifact_root: Path,
    campaign: dict[str, Any],
    workloads: dict[str, Any],
    backend: dict[str, Any],
    phases: list[str],
    regimes: list[str],
    repeats: list[int],
    runner: CommandRunner,
    token_alignment_limit: int | None = None,
    gsm8k_limit: int | None = None,
    allow_smoke_serving: bool = False,
) -> dict[str, Any]:
    backend_id = backend["id"]
    smoke_scope = token_alignment_limit is not None or gsm8k_limit is not None
    backend_dir = artifact_root / "raw" / "current_serving" / backend_id
    backend_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "schema_version": 1,
        "backend": backend_id,
        "started_at_utc": utc_now(),
        "status": "incomplete",
        "scope": "smoke" if smoke_scope else "full",
        "token_alignment_limit": token_alignment_limit,
        "gsm8k_limit": gsm8k_limit,
        "phases": {},
    }
    name = container_name(campaign, backend_id)
    try:
        remove_labeled_container(campaign, name, runner, backend_id)
        launch = Step(
            kind="backend_launch",
            backend=backend_id,
            phase="server",
            argv=docker_run_argv(campaign, backend),
            log_rel=rel_path("raw", "current_serving", backend_id, "server_launch.log"),
        )
        launch_result = runner.run(launch, timeout=300)
        if launch_result["status"] != "success":
            status["status"] = launch_result["status"]
            return status

        server_info = wait_for_server(BASE_URL, campaign["server"]["startup_timeout_s"])
        server_info_path = write_json_unique(backend_dir / "server_info.json", server_info)
        startup = wait_for_startup_log_marker(
            artifact_root,
            campaign,
            backend,
            runner,
            name,
            campaign["server"]["startup_timeout_s"],
        )
        status["phases"]["server_startup"] = startup["status"]
        if startup["status"] != "success":
            status["status"] = startup["status"]
            status["error"] = "server startup log/CUDA graph evidence failed"
            return status
        resolution = validate_backend_resolution(server_info, backend, campaign, artifact_root)
        resolution["server_info_path"] = str(server_info_path)
        write_json_unique(backend_dir / "backend_resolution.json", resolution)
        status["phases"]["backend_resolution"] = resolution["status"]
        if resolution["status"] != "success":
            status["status"] = "failed"
            return status

        identity = run_container_identity(artifact_root, campaign, backend, runner, name)
        status["phases"]["container_identity"] = identity["status"]
        if identity["status"] != "success":
            status["status"] = "failed"
            status["error"] = "container identity validation failed"
            return status

        if "token_alignment" in phases:
            token_summary = backend_dir / "token_alignment_summary.json"
            if token_summary.exists():
                token_gate = validate_token_gate(
                    artifact_root,
                    campaign,
                    backend_id,
                    require_full=token_alignment_limit is None,
                )
                status["phases"]["token_alignment"] = token_gate["status"]
                if token_gate["status"] != "success":
                    status["status"] = "failed"
                    status["error"] = "existing token alignment artifacts failed validation"
                    return status
            else:
                token_step = Step(
                    kind="token_alignment_run",
                    backend=backend_id,
                    phase="token_alignment",
                    argv=token_run_argv(campaign, backend, token_alignment_limit),
                    log_rel=rel_path("raw", "current_serving", backend_id, "token_alignment.log"),
                )
                result = runner.run(token_step, timeout=3600)
                status["phases"]["token_alignment"] = result["status"]
                if result["status"] == "success" and backend_id != "triton":
                    compare_step = Step(
                        kind="token_alignment_compare",
                        backend=backend_id,
                        phase="token_alignment",
                        argv=token_compare_argv(campaign, backend),
                        log_rel=rel_path(
                            "raw",
                            "current_serving",
                            backend_id,
                            "token_alignment_compare.log",
                        ),
                    )
                    compare_result = runner.run(compare_step, timeout=600)
                    status["phases"]["token_alignment_compare"] = compare_result["status"]
                    if compare_result["status"] != "success":
                        status["status"] = "failed"
                        return status
                elif result["status"] != "success":
                    status["status"] = result["status"]
                    return status
            token_gate = validate_token_gate(
                artifact_root,
                campaign,
                backend_id,
                require_full=token_alignment_limit is None,
            )
            if token_gate["status"] != "success":
                status["status"] = "failed"
                status["error"] = "token alignment gate failed"
                return status

        if "gsm8k" in phases:
            data_path = artifact_root / campaign["inputs"]["gsm8k"]["local_path"]
            expected_sha = gsm8k_expected_sha(campaign)
            if not data_path.is_file():
                status["phases"]["gsm8k"] = "unsupported"
                status["status"] = "unsupported"
                status["error"] = f"missing GSM8K dataset {data_path}; run gsm8k_eval.py fetch explicitly"
                return status
            actual_sha = sha256_file(data_path)
            if actual_sha != expected_sha:
                status["phases"]["gsm8k"] = "failed"
                status["status"] = "failed"
                status["error"] = f"GSM8K dataset SHA-256 {actual_sha} != {expected_sha}"
                return status
            gsm_summary = backend_dir / "gsm8k_summary.json"
            if gsm_summary.exists():
                gsm_gate = validate_gsm_gate(
                    artifact_root,
                    campaign,
                    backend_id,
                    require_full=gsm8k_limit is None,
                )
                status["phases"]["gsm8k"] = gsm_gate["status"]
                if gsm_gate["status"] != "success":
                    status["status"] = "failed"
                    status["error"] = "existing GSM8K artifacts failed validation"
                    return status
            else:
                gsm_step = Step(
                    kind="gsm8k_eval",
                    backend=backend_id,
                    phase="gsm8k",
                    argv=gsm8k_argv(campaign, backend, gsm8k_limit),
                    log_rel=rel_path("raw", "current_serving", backend_id, "gsm8k.log"),
                )
                gsm_result = runner.run(gsm_step, timeout=24 * 3600)
                status["phases"]["gsm8k"] = gsm_result["status"]
                if gsm_result["status"] != "success":
                    status["status"] = gsm_result["status"]
                    return status
            gsm_gate = validate_gsm_gate(
                artifact_root,
                campaign,
                backend_id,
                require_full=gsm8k_limit is None,
            )
            if gsm_gate["status"] != "success":
                status["status"] = "failed"
                status["error"] = "GSM8K gate failed"
                return status

        if "serving" in phases:
            serving_gate = serving_correctness_gate(
                artifact_root,
                campaign,
                backend_id,
                smoke_scope=smoke_scope,
                allow_smoke_serving=allow_smoke_serving,
            )
            status["phases"]["correctness_before_serving"] = serving_gate["phase"]
            if serving_gate.get("warning"):
                status.setdefault("warnings", []).append(serving_gate["warning"])
            if serving_gate["status"] != "success":
                status["status"] = serving_gate["status"]
                status["phases"]["serving"] = "incomplete"
                status["error"] = serving_gate.get(
                    "error", "serving requested without passing correctness gates"
                )
                if serving_gate.get("errors"):
                    status["serving_gate_errors"] = serving_gate["errors"]
                return status
            regime_by_name = {regime["name"]: regime for regime in workloads["regimes"]}
            serving_results = []
            for regime_name in regimes:
                regime = regime_by_name[regime_name]
                for repeat in repeats:
                    repeat_dir = (
                        artifact_root
                        / "raw"
                        / "current_serving"
                        / backend_id
                        / regime_name
                        / f"repeat_{repeat:02d}"
                    )
                    repeat_dir.mkdir(parents=True, exist_ok=True)
                    status_path = repeat_dir / "status.json"
                    if status_path.exists():
                        existing = load_repeat_status(status_path, repeat_dir / "bench.jsonl", regime)
                        existing.update({"backend": backend_id, "regime": regime_name, "repeat": repeat})
                        serving_results.append(existing)
                        continue
                    bench_path = repeat_dir / "bench.jsonl"
                    if bench_path.exists():
                        incomplete = {
                            "schema_version": 1,
                            "status": "incomplete",
                            "errors": [
                                "bench.jsonl existed before status; refusing overwrite/retry"
                            ],
                        }
                        write_json_new(status_path, incomplete)
                        serving_results.append(incomplete)
                        continue
                    step = Step(
                        kind="serving_repeat",
                        backend=backend_id,
                        phase="serving",
                        regime=regime_name,
                        repeat=repeat,
                        argv=bench_argv(campaign, backend, regime, repeat),
                        log_rel=rel_path(
                            "raw",
                            "current_serving",
                            backend_id,
                            regime_name,
                            f"repeat_{repeat:02d}",
                            "bench.log",
                        ),
                    )
                    result = runner.run(step, timeout=4 * 3600)
                    validation = (
                        validate_bench_output(bench_path, regime)
                        if result["status"] == "success"
                        else {"status": result["status"], "errors": [result["status"]]}
                    )
                    validation.update(
                        {
                            "backend": backend_id,
                            "regime": regime_name,
                            "repeat": repeat,
                            "command_status": result["status"],
                            "argv": step.argv,
                        }
                    )
                    write_json_new(status_path, validation)
                    serving_results.append(validation)
            failed_repeats = [
                item for item in serving_results if item.get("status") != "success"
            ]
            expected_count = len(regimes) * len(repeats)
            if len(serving_results) != expected_count or failed_repeats:
                status["status"] = "failed"
                status["error"] = "one or more serving repeats failed validation"
                status["serving_summary"] = {
                    "expected_repeats": expected_count,
                    "validated_repeats": len(serving_results),
                    "failed_repeats": failed_repeats,
                }
                return status
            status["phases"]["serving"] = "success"
            status["serving_summary"] = {
                "expected_repeats": expected_count,
                "validated_repeats": len(serving_results),
                "failed_repeats": [],
            }

        if smoke_scope:
            status["status"] = "incomplete"
            status["error"] = "smoke limit used; result cannot satisfy full correctness or ranking audit"
        else:
            status["status"] = "success"
        return status
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = repr(exc)
        return status
    finally:
        inspected = inspect_container_logged(
            campaign, name, runner, backend_id, "server_final_inspect"
        )
        if inspected is not None and label_matches(campaign, inspected):
            runner.run(
                Step(
                    kind="server_logs",
                    backend=backend_id,
                    phase="server",
                    argv=docker_cmd(campaign, "logs", name),
                    log_rel=rel_path("raw", "current_serving", backend_id, "server.log"),
                ),
                timeout=300,
            )
            runner.run(
                Step(
                    kind="backend_stop",
                    backend=backend_id,
                    phase="server",
                    argv=docker_cmd(campaign, "rm", "-f", name),
                    log_rel=rel_path("raw", "current_serving", backend_id, "server_stop.log"),
                ),
                timeout=300,
            )
        status["ended_at_utc"] = utc_now()
        write_json_unique(backend_dir / "backend_status.json", status)


def run_actual(args: argparse.Namespace, artifact_root: Path, campaign: dict[str, Any], workloads: dict[str, Any]) -> int:
    runner = CommandRunner(artifact_root, campaign)
    backend_ids = parse_csv(args.backends, [backend["id"] for backend in campaign["backends"]])
    phase_names = parse_csv(args.phases, list(DEFAULT_PHASES))
    regime_names = parse_csv(args.regimes, [regime["name"] for regime in workloads["regimes"]])
    repeats = [int(item) for item in parse_csv(args.repeats, ["1", "2", "3"])]
    smoke_scope = args.token_alignment_limit is not None or args.gsm8k_limit is not None
    validate_smoke_serving_selection(
        allow_smoke_serving=args.allow_smoke_serving,
        token_alignment_limit=args.token_alignment_limit,
        gsm8k_limit=args.gsm8k_limit,
        backend_ids=backend_ids,
        phase_names=phase_names,
        regime_names=regime_names,
        repeats=repeats,
    )
    full_campaign = (
        not smoke_scope
        and args.backends is None
        and args.phases is None
        and args.regimes is None
        and repeats == [1, 2, 3]
    )
    if full_campaign:
        if backend_ids != [backend["id"] for backend in campaign["backends"]]:
            raise ValueError("full campaign must run all five backends")
        if phase_names != list(DEFAULT_PHASES):
            raise ValueError("full campaign must run token_alignment,gsm8k,serving")
        if regime_names != [regime["name"] for regime in workloads["regimes"]] or len(regime_names) != 5:
            raise ValueError("full campaign must run exactly five regimes")
    if "gsm8k" in phase_names or "serving" in phase_names:
        try:
            gsm8k_expected_sha(campaign)
        except ValueError as exc:
            aggregate = {
                "schema_version": 1,
                "created_at_utc": utc_now(),
                "status": "failed",
                "full_campaign": full_campaign,
                "error": str(exc),
                "backend_statuses": [],
            }
            write_json_unique(
                artifact_root / "raw/current_serving/campaign_status.json", aggregate
            )
            print(json.dumps(aggregate, indent=2, sort_keys=True))
            return 1

    preflight = run_host_preflight(artifact_root, campaign, runner)
    if preflight["status"] != "success":
        aggregate = {
            "schema_version": 1,
            "created_at_utc": utc_now(),
            "status": "failed",
            "full_campaign": full_campaign,
            "preflight": preflight,
            "backend_statuses": [],
        }
        write_json_unique(artifact_root / "raw/current_serving/campaign_status.json", aggregate)
        print(json.dumps(aggregate, indent=2, sort_keys=True))
        return 1

    results = []
    for backend in selected_backends(campaign, backend_ids):
        result = run_backend(
            artifact_root,
            campaign,
            workloads,
            backend,
            phase_names,
            regime_names,
            repeats,
            runner,
            token_alignment_limit=args.token_alignment_limit,
            gsm8k_limit=args.gsm8k_limit,
            allow_smoke_serving=args.allow_smoke_serving,
        )
        results.append(result)
        if result["status"] not in STATUSES:
            result["status"] = "failed"
    expected_repeats_per_backend = len(regime_names) * len(repeats)
    full_complete = (
        full_campaign
        and expected_repeats_per_backend == 15
        and all(
            result.get("status") == "success"
            and result.get("serving_summary", {}).get("validated_repeats") == 15
            for result in results
        )
    )
    aggregate = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "status": "success"
        if (not full_campaign and all(result["status"] == "success" for result in results))
        or full_complete
        else "incomplete",
        "full_campaign": full_campaign,
        "full_complete": full_complete,
        "scope": "smoke" if smoke_scope else "full",
        "token_alignment_limit": args.token_alignment_limit,
        "gsm8k_limit": args.gsm8k_limit,
        "allow_smoke_serving": args.allow_smoke_serving,
        "expected_serving_repeats_per_backend": expected_repeats_per_backend,
        "preflight_status": preflight["status"],
        "backend_statuses": results,
    }
    write_json_unique(artifact_root / "raw/current_serving/campaign_status.json", aggregate)
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    return 0 if aggregate["status"] == "success" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replayable current-SGLang TP4 H200 campaign harness")
    parser.add_argument("--artifact-root", default=str(default_artifact_root()))
    parser.add_argument("--campaign", default="inputs/serving_campaign.json")
    parser.add_argument("--backends", help="Comma-separated backend IDs")
    parser.add_argument("--phases", help="Comma-separated phases: token_alignment,gsm8k,serving")
    parser.add_argument("--regimes", help="Comma-separated serving regime names")
    parser.add_argument("--repeats", default="1,2,3", help="Comma-separated measured repeat numbers")
    parser.add_argument(
        "--token-alignment-limit",
        type=int,
        help="Smoke only: limit token-alignment prompt count; cannot satisfy full audit.",
    )
    parser.add_argument(
        "--gsm8k-limit",
        type=int,
        help="Smoke only: limit GSM8K evaluated examples; cannot satisfy full audit.",
    )
    parser.add_argument(
        "--allow-smoke-serving",
        action="store_true",
        help=(
            "Smoke only: permit exactly one serving repeat after limited correctness "
            "for bench command/schema diagnostics."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Emit planned commands without Docker/GPU access")
    parser.add_argument("--dry-run-json", action="store_true", help="Emit dry-run plan as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifact_root = Path(args.artifact_root).resolve()
    campaign_path = Path(args.campaign)
    if not campaign_path.is_absolute():
        campaign_path = artifact_root / campaign_path
    campaign = load_json(campaign_path)
    verify_static_hashes(artifact_root, campaign)
    workloads = load_workloads(artifact_root, campaign)

    backend_ids = parse_csv(args.backends, [backend["id"] for backend in campaign["backends"]])
    phase_names = parse_csv(args.phases, list(DEFAULT_PHASES))
    unknown_phases = sorted(set(phase_names) - set(DEFAULT_PHASES))
    if unknown_phases:
        raise ValueError(f"unknown phase(s): {unknown_phases}")
    regime_names = parse_csv(args.regimes, [regime["name"] for regime in workloads["regimes"]])
    repeats = [int(item) for item in parse_csv(args.repeats, ["1", "2", "3"])]
    if any(repeat not in (1, 2, 3) for repeat in repeats):
        raise ValueError("measured repeat numbers must be within 1,2,3")
    for name, value in (
        ("--token-alignment-limit", args.token_alignment_limit),
        ("--gsm8k-limit", args.gsm8k_limit),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be >= 1")

    backends = selected_backends(campaign, backend_ids)
    validate_smoke_serving_selection(
        allow_smoke_serving=args.allow_smoke_serving,
        token_alignment_limit=args.token_alignment_limit,
        gsm8k_limit=args.gsm8k_limit,
        backend_ids=backend_ids,
        phase_names=phase_names,
        regime_names=regime_names,
        repeats=repeats,
    )
    if args.dry_run:
        plan = build_plan(
            campaign,
            workloads,
            backends=backends,
            phases=phase_names,
            regimes=regime_names,
            repeats=repeats,
            token_alignment_limit=args.token_alignment_limit,
            gsm8k_limit=args.gsm8k_limit,
            allow_smoke_serving=args.allow_smoke_serving,
        )
        serving_repeat_steps = [step for step in plan if step.kind == "serving_repeat"]
        serving_cells = {(step.backend, step.regime) for step in serving_repeat_steps}
        payload = {
            "schema_version": 1,
            "campaign_id": campaign["campaign_id"],
            "dry_run": True,
            "scope": "smoke"
            if args.token_alignment_limit is not None or args.gsm8k_limit is not None
            else "full",
            "token_alignment_limit": args.token_alignment_limit,
            "gsm8k_limit": args.gsm8k_limit,
            "allow_smoke_serving": args.allow_smoke_serving,
            "backend_count": len(backends),
            "serving_cell_count": len(serving_cells),
            "serving_measured_repeat_count": len(serving_repeat_steps),
            "steps": [step.as_dict(campaign["remote_artifact_root"]) for step in plan],
        }
        if args.dry_run_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            for step in payload["steps"]:
                print(
                    f"{step['kind']}: {step['shell_display']} > {step['remote_log_path']}"
                )
            print(
                f"SUMMARY backends={payload['backend_count']} serving_cells={payload['serving_cell_count']} measured_repeats={payload['serving_measured_repeat_count']}"
            )
        return 0

    return run_actual(args, artifact_root, campaign, workloads)


if __name__ == "__main__":
    raise SystemExit(main())
