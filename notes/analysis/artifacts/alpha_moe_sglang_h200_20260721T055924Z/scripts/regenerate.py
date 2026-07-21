#!/usr/bin/env python3
"""Regenerate deterministic aggregates and reports from immutable raw evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import re
import statistics
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterable


SCHEMA_VERSION = 1
BENCH_METRICS = (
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
CURRENT_BASELINE = "triton"
PR_BASELINE = "base_triton"
PR_BACKEND_IDENTITIES = {
    "base_triton": {
        "image": "sha256:579dbf86345a4d3d8a6b9835f39bf70ab8f980212d706193643cb959324c4d6e",
        "sglang_commit": "9325f94534e820be725fc5fb036258afaf12f6ea",
        "moe_runner_backend": "triton",
        "alpha_config_sha256": None,
    },
    "pr_alpha_moe": {
        "image": "sha256:bc19cef2e9e971120219b81cb5a90b13b79480b9732bdc0bf97eb4364ac95f1e",
        "sglang_commit": "883454397186d15dbca0931d7c42733f7facfc8d",
        "moe_runner_backend": "alpha_moe",
        "alpha_config_sha256": "a435c53e64b3a7ba79b7de6a224a26ed56cc4d10db337acbcc0c84a27ed3e9cc",
    },
}
BAD_STATUSES = {"failed", "timeout", "unsupported", "incomplete", "missing", "invalid"}
GENERATED_PATHS = (
    "aggregates/serving/current_repeats.csv",
    "aggregates/serving/current_cells.csv",
    "aggregates/serving/current_summary.json",
    "aggregates/serving/pr_reproduction_repeats.csv",
    "aggregates/serving/pr_reproduction_cells.csv",
    "aggregates/serving/pr_reproduction_summary.json",
    "aggregates/pr_reproduction/performance_cells.csv",
    "aggregates/pr_reproduction/performance_summary.json",
    "aggregates/correctness.json",
    "aggregates/runtime_identity.json",
    "aggregates/microbench_summary.csv",
    "aggregates/microbench_summary.json",
    "aggregates/results.jsonl",
    "reports/summary.json",
    "reports/report.md",
    "reports/report.html",
    "research_state.json",
)


def artifact_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object at {path}:{line_number}")
        rows.append(value)
    return rows


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, value: Any) -> None:
    write_text(path, canonical_json(value))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    write_text(path, text)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key) for key in fieldnames})
    write_text(path, stream.getvalue())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def remote_absolute(campaign: dict[str, Any], relative_path: str) -> str:
    return campaign["remote_artifact_root"].rstrip("/") + "/" + relative_path.lstrip("/")


def local_absolute(campaign: dict[str, Any], relative_path: str) -> str:
    return str(PureWindowsPath(campaign["local_artifact_root"]) / PureWindowsPath(relative_path))


def report_link(relative_path: str) -> str:
    return "../" + relative_path


def report_reference(
    relative_path: str, style: str, label: str = "raw"
) -> str | dict[str, str]:
    href = report_link(relative_path)
    if style == "markdown":
        return f"[{label}]({href})"
    if style == "html":
        return {"href": href, "text": label}
    if style == "path":
        return href
    raise ValueError(f"unsupported report reference style: {style}")


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(
        float(value)
    )


def request_rate_matches(actual: Any, expected: Any) -> bool:
    if expected == "inf":
        return (isinstance(actual, str) and actual == "inf") or (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isinf(float(actual))
        )
    return finite_number(actual) and math.isclose(
        float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9
    )


def argv_value(argv: list[Any], option: str) -> Any:
    try:
        index = argv.index(option)
    except ValueError:
        return None
    return argv[index + 1] if index + 1 < len(argv) else None


def validate_serving_evidence(
    row: dict[str, Any],
    status: dict[str, Any],
    campaign: dict[str, Any],
    backend: str,
    regime: dict[str, Any],
    repeat: int,
    expected_output: str,
) -> list[str]:
    errors: list[str] = []
    expected_row_fields = {
        "completed": regime["num_prompts"],
        "backend": "sglang",
        "dataset_name": "random",
        "max_concurrency": regime["max_concurrency"],
        "random_input_len": regime["input_length"],
        "random_output_len": regime["output_length"],
    }
    for key, expected in expected_row_fields.items():
        if row.get(key) != expected:
            errors.append(f"{key} {row.get(key)!r} != expected {expected!r}")
    if "num_prompts" in row and row["num_prompts"] != regime["num_prompts"]:
        errors.append(
            f"num_prompts {row['num_prompts']!r} != expected {regime['num_prompts']!r}"
        )
    if "seed" in row and row["seed"] != campaign["serving"]["seed"]:
        errors.append(
            f"seed {row['seed']!r} != expected {campaign['serving']['seed']!r}"
        )
    if not request_rate_matches(row.get("request_rate"), regime["request_rate"]):
        errors.append(
            f"request_rate {row.get('request_rate')!r} != expected {regime['request_rate']!r}"
        )
    if not finite_number(row.get("random_range_ratio")) or not math.isclose(
        float(row["random_range_ratio"]),
        float(regime["random_range_ratio"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        errors.append(
            f"random_range_ratio {row.get('random_range_ratio')!r} != expected {regime['random_range_ratio']!r}"
        )
    if any(row.get("errors") or []):
        errors.append("bench_serving reported per-request errors")
    expected_status_fields = {
        "backend": backend,
        "regime": regime["name"],
        "repeat": repeat,
        "command_status": "success",
    }
    for key, expected in expected_status_fields.items():
        if status.get(key) != expected:
            errors.append(
                f"status {key} {status.get(key)!r} != expected {expected!r}"
            )
    argv = status.get("argv")
    if not isinstance(argv, list):
        errors.append("status argv is missing")
        return errors
    expected_options = {
        "--backend": "sglang",
        "--dataset-name": "random",
        "--num-prompts": str(regime["num_prompts"]),
        "--random-input-len": str(regime["input_length"]),
        "--random-output-len": str(regime["output_length"]),
        "--random-range-ratio": str(regime["random_range_ratio"]),
        "--request-rate": str(regime["request_rate"]),
        "--max-concurrency": str(regime["max_concurrency"]),
        "--seed": str(campaign["serving"]["seed"]),
        "--warmup-requests": str(campaign["serving"]["warmup_repeats"]),
        "--output-file": expected_output,
    }
    for option, expected in expected_options.items():
        actual = argv_value(argv, option)
        if actual != expected:
            errors.append(f"argv {option} {actual!r} != expected {expected!r}")
    for flag in (
        "--flush-cache",
        "--disable-tqdm",
        "--output-details",
        "--tokenize-prompt",
    ):
        if flag not in argv:
            errors.append(f"argv missing required flag {flag}")
    return errors


def sample_stats(values: list[float]) -> dict[str, float | int | None]:
    mean = statistics.fmean(values) if values else None
    sample_std = statistics.stdev(values) if len(values) > 1 else 0.0 if values else None
    cv = (
        abs(float(sample_std) / float(mean))
        if mean is not None and sample_std is not None and mean != 0
        else None
    )
    return {
        "count": len(values),
        "mean": mean,
        "sample_std": sample_std,
        "cv": cv,
    }


def direction_speedup(
    baseline_value: float | None, candidate_value: float | None, direction: str
) -> float | None:
    if (
        baseline_value is None
        or candidate_value is None
        or baseline_value <= 0
        or candidate_value <= 0
    ):
        return None
    if direction == "lower":
        return baseline_value / candidate_value
    if direction == "higher":
        return candidate_value / baseline_value
    raise ValueError(f"unsupported metric direction {direction!r}")


def read_single_bench(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    try:
        rows = read_jsonl(path)
    except Exception as exc:
        return None, [repr(exc)]
    if len(rows) != 1:
        errors.append(f"expected one row, found {len(rows)}")
        return rows[0] if rows else None, errors
    row = rows[0]
    for metric in BENCH_METRICS:
        if not finite_number(row.get(metric)):
            errors.append(f"{metric} is missing or non-finite")
    return row, errors


def serving_repeat_row(
    root: Path,
    campaign: dict[str, Any],
    suite: str,
    raw_prefix: str,
    backend: str,
    regime: dict[str, Any],
    repeat: int,
) -> dict[str, Any]:
    relative_dir = (
        f"{raw_prefix.rstrip('/')}/{backend}/{regime['name']}/repeat_{repeat:02d}"
    )
    status_path = root / relative_dir / "status.json"
    bench_path = root / relative_dir / "bench.jsonl"
    status_payload: dict[str, Any] = {}
    errors: list[str] = []
    if status_path.is_file():
        try:
            status_payload = load_json(status_path)
        except Exception as exc:
            errors.append(f"invalid status.json: {exc!r}")
    else:
        errors.append("missing status.json")
    bench, bench_errors = read_single_bench(bench_path)
    errors.extend(bench_errors)
    status = str(status_payload.get("status", "missing"))
    if status != "success":
        errors.extend(str(item) for item in status_payload.get("errors", []) or [])
    if bench is None:
        status = "missing" if status == "success" else status
    else:
        errors.extend(
            validate_serving_evidence(
                bench,
                status_payload,
                campaign,
                backend,
                regime,
                repeat,
                remote_absolute(campaign, f"{relative_dir}/bench.jsonl"),
            )
        )
        if errors:
            status = "failed" if status == "success" else status
    row: dict[str, Any] = {
        "record_type": "serving_repeat",
        "suite": suite,
        "backend": backend,
        "regime": regime["name"],
        "repeat": repeat,
        "status": status,
        "valid": status == "success" and not errors,
        "errors": "; ".join(dict.fromkeys(errors)),
        "primary_metric": regime["primary_metric"],
        "direction": regime["direction"],
        "input_length": regime["input_length"],
        "output_length": regime["output_length"],
        "num_prompts": regime["num_prompts"],
        "max_concurrency": regime["max_concurrency"],
        "request_rate": regime["request_rate"],
        "random_range_ratio": regime["random_range_ratio"],
        "raw_path": f"{relative_dir}/bench.jsonl",
        "status_path": f"{relative_dir}/status.json",
        "remote_absolute_path": remote_absolute(
            campaign, f"{relative_dir}/bench.jsonl"
        ),
        "local_absolute_path": local_absolute(campaign, f"{relative_dir}/bench.jsonl"),
    }
    if bench is not None:
        for metric in BENCH_METRICS:
            row[metric] = bench.get(metric)
    return row


def pareto_frontier(
    cells: list[dict[str, Any]], backends: list[str], regimes: list[dict[str, Any]]
) -> list[str]:
    cell_index = {(row["backend"], row["regime"]): row for row in cells}
    vectors: dict[str, list[float]] = {}
    for backend in backends:
        vector: list[float] = []
        for regime in regimes:
            row = cell_index.get((backend, regime["name"]))
            if row is None or row.get("status") != "success":
                vector = []
                break
            value = row.get(f"{regime['primary_metric']}_mean")
            if not finite_number(value):
                vector = []
                break
            vector.append(float(value) if regime["direction"] == "lower" else -float(value))
        if vector:
            vectors[backend] = vector
    frontier: list[str] = []
    for backend, vector in vectors.items():
        dominated = False
        for other, other_vector in vectors.items():
            if other == backend:
                continue
            no_worse = all(left <= right for left, right in zip(other_vector, vector))
            strictly_better = any(left < right for left, right in zip(other_vector, vector))
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(backend)
    return sorted(frontier)


def collect_serving(
    root: Path,
    campaign: dict[str, Any],
    workloads: dict[str, Any],
    *,
    suite: str,
    raw_prefix: str,
    backends: list[str],
    baseline: str,
    expected_repeats: int = 3,
) -> dict[str, Any]:
    repeats = [
        serving_repeat_row(
            root,
            campaign,
            suite,
            raw_prefix,
            backend,
            regime,
            repeat,
        )
        for backend in backends
        for regime in workloads["regimes"]
        for repeat in range(1, expected_repeats + 1)
    ]
    cells: list[dict[str, Any]] = []
    for backend in backends:
        for regime in workloads["regimes"]:
            members = [
                row
                for row in repeats
                if row["backend"] == backend and row["regime"] == regime["name"]
            ]
            valid = [row for row in members if row["valid"]]
            cell: dict[str, Any] = {
                "record_type": "serving_cell",
                "suite": suite,
                "backend": backend,
                "regime": regime["name"],
                "status": "success"
                if len(valid) == expected_repeats
                and {row["repeat"] for row in valid}
                == set(range(1, expected_repeats + 1))
                else "incomplete",
                "valid_repeats": len(valid),
                "expected_repeats": expected_repeats,
                "primary_metric": regime["primary_metric"],
                "direction": regime["direction"],
                "raw_directory": f"{raw_prefix.rstrip('/')}/{backend}/{regime['name']}",
                "remote_absolute_path": remote_absolute(
                    campaign, f"{raw_prefix.rstrip('/')}/{backend}/{regime['name']}"
                ),
                "local_absolute_path": local_absolute(
                    campaign, f"{raw_prefix.rstrip('/')}/{backend}/{regime['name']}"
                ),
            }
            for metric in BENCH_METRICS:
                values = [
                    float(row[metric])
                    for row in valid
                    if finite_number(row.get(metric))
                ]
                stats = sample_stats(values)
                cell[f"{metric}_mean"] = stats["mean"]
                cell[f"{metric}_sample_std"] = stats["sample_std"]
                cell[f"{metric}_cv"] = stats["cv"]
            cells.append(cell)
    index = {(row["backend"], row["regime"]): row for row in cells}
    for row in cells:
        baseline_row = index.get((baseline, row["regime"]))
        primary = row["primary_metric"]
        row["speedup_vs_baseline"] = direction_speedup(
            baseline_row.get(f"{primary}_mean") if baseline_row else None,
            row.get(f"{primary}_mean"),
            row["direction"],
        )
        row["baseline_backend"] = baseline
    successful_repeats = sum(1 for row in repeats if row["valid"])
    successful_cells = sum(1 for row in cells if row["status"] == "success")
    expected_cells = len(backends) * len(workloads["regimes"])
    expected_repeat_total = expected_cells * expected_repeats
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "status": "success"
        if successful_cells == expected_cells and successful_repeats == expected_repeat_total
        else "incomplete",
        "baseline_backend": baseline,
        "expected_cells": expected_cells,
        "successful_cells": successful_cells,
        "expected_repeats": expected_repeat_total,
        "successful_repeats": successful_repeats,
        "repeats_per_cell": expected_repeats,
        "backends": backends,
        "regimes": [regime["name"] for regime in workloads["regimes"]],
        "pareto_frontier": pareto_frontier(cells, backends, workloads["regimes"]),
        "repeat_rows": repeats,
        "cell_rows": cells,
    }


def latest_directory(root: Path, pattern: str) -> Path | None:
    matches = sorted(path for path in root.glob(pattern) if path.is_dir())
    return matches[-1] if matches else None


def collect_pr_correctness(root: Path, campaign: dict[str, Any]) -> dict[str, Any]:
    parent = root / "raw" / "pr_reproduction"
    run_dir = latest_directory(parent, "full_upstream_correctness_*")
    result: dict[str, Any] = {
        "status": "missing",
        "passed": 0,
        "total": 0,
        "failed": 0,
        "failures": [],
    }
    if run_dir is None:
        return result
    summary_path = run_dir / "result_summary.log"
    status_path = run_dir / "status.txt"
    text = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else ""
    match = re.search(r"Summary:\s*(\d+)/(\d+)\s+tests passed", text)
    failures = [line.strip() for line in text.splitlines() if line.startswith("FAIL:")]
    passed = int(match.group(1)) if match else 0
    total = int(match.group(2)) if match else 0
    relative = rel(root, run_dir)
    result.update(
        {
            "status": "failed" if total and passed != total else "success" if total else "failed",
            "reproduced": bool(match),
            "passed": passed,
            "total": total,
            "failed": total - passed if total else len(failures),
            "failures": failures,
            "raw_path": rel(root, summary_path),
            "status_path": rel(root, status_path),
            "remote_absolute_path": remote_absolute(campaign, relative),
            "local_absolute_path": local_absolute(campaign, relative),
        }
    )
    return result


def collect_pr_performance(root: Path, campaign: dict[str, Any]) -> dict[str, Any]:
    parent = root / "raw" / "pr_reproduction"
    run_dir = latest_directory(parent, "performance_event_full_*")
    if run_dir is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "missing",
            "correctness_rows": 0,
            "microbenchmark_rows": 0,
            "cell_rows": [],
        }
    results_path = run_dir / "results.jsonl"
    rows = read_jsonl(results_path)
    correctness = [row for row in rows if row.get("record_type") == "correctness"]
    micro = [row for row in rows if row.get("record_type") == "microbenchmark"]
    summaries = [row for row in rows if row.get("record_type") == "summary"]
    groups: dict[tuple[str, int, float], list[float]] = {}
    for row in micro:
        key = (str(row["backend"]), int(row["m"]), float(row["balancedness"]))
        groups.setdefault(key, []).append(float(row["latency_us"]))
    cells: list[dict[str, Any]] = []
    for (backend, m_value, balancedness), values in sorted(groups.items()):
        stats = sample_stats(values)
        cells.append(
            {
                "backend": backend,
                "m": m_value,
                "balancedness": balancedness,
                "repeat_count": stats["count"],
                "mean_latency_us": stats["mean"],
                "sample_std_latency_us": stats["sample_std"],
                "cv": stats["cv"],
            }
        )
    index = {
        (row["backend"], row["m"], row["balancedness"]): row for row in cells
    }
    for row in cells:
        baseline = index.get(("triton", row["m"], row["balancedness"]))
        row["speedup_vs_triton"] = direction_speedup(
            baseline.get("mean_latency_us") if baseline else None,
            row.get("mean_latency_us"),
            "lower",
        )
    correct_passed = sum(1 for row in correctness if row.get("passed") is True)
    complete = (
        len(correctness) == 36
        and correct_passed == 36
        and len(micro) == 216
        and len(cells) == 72
        and all(row["repeat_count"] == 3 for row in cells)
        and len(summaries) == 1
        and summaries[0].get("status") == "passed"
    )
    relative = rel(root, run_dir)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "success" if complete else "incomplete",
        "correctness_rows": len(correctness),
        "correctness_passed": correct_passed,
        "microbenchmark_rows": len(micro),
        "cell_count": len(cells),
        "raw_path": rel(root, results_path),
        "remote_absolute_path": remote_absolute(campaign, relative),
        "local_absolute_path": local_absolute(campaign, relative),
        "cell_rows": cells,
    }


def validate_microbench_raw(
    root: Path, aggregate: dict[str, Any]
) -> dict[str, Any]:
    raw_relative = aggregate.get("raw_path")
    errors: list[str] = []
    if not isinstance(raw_relative, str) or not raw_relative:
        return {"status": "failed", "errors": ["aggregate has no raw_path"]}
    raw_path = root / raw_relative
    if not raw_path.is_file():
        return {
            "status": "failed",
            "errors": [f"missing raw microbenchmark evidence {raw_relative}"],
            "raw_path": raw_relative,
        }
    rows = read_jsonl(raw_path)
    environments = [row for row in rows if row.get("record_type") == "environment"]
    correctness = [row for row in rows if row.get("record_type") == "correctness"]
    micro = [row for row in rows if row.get("record_type") == "microbenchmark"]
    if len(environments) != 1:
        errors.append(f"expected one environment row, found {len(environments)}")
    if len(correctness) != 40:
        errors.append(f"expected 40 correctness rows, found {len(correctness)}")
    if sum(1 for row in correctness if row.get("passed") is True) != 40:
        errors.append("one or more raw correctness rows failed")
    if len(micro) != 240:
        errors.append(f"expected 240 microbenchmark rows, found {len(micro)}")
    groups: dict[tuple[str, int, float], list[dict[str, Any]]] = {}
    for row in micro:
        try:
            key = (
                str(row["backend"]),
                int(row["m"]),
                float(row["balancedness"]),
            )
            groups.setdefault(key, []).append(row)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"invalid raw microbenchmark row: {exc!r}")
    aggregate_cells = {
        (
            str(cell.get("backend")),
            int(cell.get("m")),
            float(cell.get("balancedness")),
        ): cell
        for cell in aggregate.get("cells", {}).values()
    }
    if set(groups) != set(aggregate_cells):
        errors.append("raw microbenchmark cell keys do not match aggregate cell keys")
    for key, members in groups.items():
        ordered = sorted(members, key=lambda row: int(row.get("repeat", -1)))
        repeats = [int(row.get("repeat", -1)) for row in ordered]
        if repeats != [1, 2, 3]:
            errors.append(f"{key} repeats are {repeats}, expected [1, 2, 3]")
            continue
        values = [float(row["latency_us"]) for row in ordered]
        cell = aggregate_cells.get(key)
        if cell is None:
            continue
        aggregate_values = [float(value) for value in cell.get("repeats_us", [])]
        if values != aggregate_values:
            errors.append(f"{key} raw repeats do not match aggregate repeats")
            continue
        stats = sample_stats(values)
        comparisons = (
            ("mean_us", stats["mean"]),
            ("sample_std_us", stats["sample_std"]),
            ("cv", stats["cv"]),
        )
        for field, expected in comparisons:
            actual = cell.get(field)
            if (
                not finite_number(actual)
                or expected is None
                or not math.isclose(
                    float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12
                )
            ):
                errors.append(f"{key} {field} does not match raw repeats")
    return {
        "status": "success" if not errors else "failed",
        "errors": errors,
        "raw_path": raw_relative,
        "environment_rows": len(environments),
        "correctness_rows": len(correctness),
        "correctness_passed": sum(
            1 for row in correctness if row.get("passed") is True
        ),
        "microbenchmark_rows": len(micro),
        "cell_count": len(groups),
    }


def collect_microbench(root: Path, frontier: dict[str, Any]) -> dict[str, Any]:
    candidate_ids = list(frontier["evaluated_order"])
    rows: list[dict[str, Any]] = []
    for candidate_id in candidate_ids:
        path = root / "aggregates" / "microbench" / f"{candidate_id}.json"
        if not path.is_file():
            rows.append({"candidate_id": candidate_id, "status": "missing"})
            continue
        aggregate = load_json(path)
        raw_validation = validate_microbench_raw(root, aggregate)
        alpha_cells = [
            cell
            for cell in aggregate.get("cells", {}).values()
            if cell.get("backend") == "alpha_moe"
        ]
        repeat_ok = (
            len(alpha_cells) == 40
            and all(len(cell.get("repeats_us", [])) == 3 for cell in alpha_cells)
        )
        metrics = aggregate.get("metrics", {})
        selected_slots = [
            slot
            for slot, selection in frontier.get("final_selection", {}).items()
            if selection.get("candidate_id") == candidate_id
        ]
        rows.append(
            {
                "candidate_id": candidate_id,
                "status": "success"
                if aggregate.get("complete")
                and aggregate.get("correctness_pass")
                and repeat_ok
                and raw_validation["status"] == "success"
                else "incomplete",
                "correctness_passed": aggregate.get("correctness_passed"),
                "correctness_total": aggregate.get("correctness_total"),
                "cell_count": len(alpha_cells),
                "repeats_per_cell": 3 if repeat_ok else None,
                "all_m_geomean_latency_us": metrics.get("all", {}).get(
                    "alpha_moe_geomean_latency_us"
                ),
                "decode_geomean_latency_us": metrics.get("decode_small", {}).get(
                    "alpha_moe_geomean_latency_us"
                ),
                "prefill_geomean_latency_us": metrics.get("prefill_large", {}).get(
                    "alpha_moe_geomean_latency_us"
                ),
                "refresh": aggregate.get("refresh"),
                "evidence_frontier": candidate_id
                in frontier.get("evidence_frontier", []),
                "selected_slots": ",".join(selected_slots),
                "raw_path": aggregate.get("raw_path"),
                "raw_to_aggregate_match": raw_validation["status"] == "success",
                "raw_environment_rows": raw_validation.get("environment_rows"),
                "raw_correctness_rows": raw_validation.get("correctness_rows"),
                "raw_microbenchmark_rows": raw_validation.get(
                    "microbenchmark_rows"
                ),
                "raw_validation_errors": raw_validation.get("errors", []),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "success"
        if rows and all(row["status"] == "success" for row in rows)
        else "incomplete",
        "evaluated_order": candidate_ids,
        "optimized_candidates_evaluated": max(0, len(candidate_ids) - 1),
        "stop_reason": frontier.get("stop_reason"),
        "consecutive_non_frontier": frontier.get("consecutive_non_frontier"),
        "evidence_frontier": frontier.get("evidence_frontier", []),
        "final_selection": frontier.get("final_selection", {}),
        "selection_warning": frontier.get("selection_warning"),
        "rows": rows,
    }


def collect_correctness(
    root: Path,
    campaign: dict[str, Any],
    microbench: dict[str, Any],
) -> dict[str, Any]:
    token_rows: list[dict[str, Any]] = []
    gsm_rows: list[dict[str, Any]] = []
    for backend in campaign["backends"]:
        backend_id = backend["id"]
        backend_dir = root / "raw" / "current_serving" / backend_id
        token_path = backend_dir / "token_alignment_summary.json"
        compare_path = backend_dir / "token_alignment_compare.json"
        token_raw_path = backend_dir / "token_alignment.jsonl"
        token = load_json(token_path) if token_path.is_file() else {}
        compare = load_json(compare_path) if compare_path.is_file() else {}
        token_raw = read_jsonl(token_raw_path) if token_raw_path.is_file() else []
        token_success = sum(
            1 for item in token_raw if item.get("status") == "success"
        )
        token_raw_consistent = bool(
            token_raw_path.is_file()
            and len(token_raw) == token.get("prompt_count")
            and token_success == token.get("success_count")
            and token_success == len(token_raw)
            and token.get("prompts_sha256")
            == campaign["inputs"]["token_alignment_prompts"]["sha256"]
            and token.get("sampling_seed") == campaign["token_alignment"]["seed"]
            and token.get("campaign_server_token_methods_only") is True
        )
        token_rows.append(
            {
                "backend": backend_id,
                "status": token.get("status", "missing")
                if token_raw_consistent
                else "failed",
                "scope": token.get("scope"),
                "success_count": token.get("success_count"),
                "prompt_count": token.get("prompt_count"),
                "sampling_seed": token.get("sampling_seed"),
                "token_id_methods": token.get("token_id_methods", []),
                "compare_status": "baseline"
                if backend_id == CURRENT_BASELINE
                else compare.get("status", "missing"),
                "raw_consistent": token_raw_consistent,
                "raw_path": rel(root, token_raw_path),
                "summary_path": rel(root, token_path),
            }
        )
        gsm_path = backend_dir / "gsm8k_summary.json"
        gsm_raw_path = backend_dir / "gsm8k.jsonl"
        gsm = load_json(gsm_path) if gsm_path.is_file() else {}
        gsm_raw = read_jsonl(gsm_raw_path) if gsm_raw_path.is_file() else []
        gsm_raw_consistent = bool(
            gsm_raw_path.is_file()
            and len(gsm_raw) == gsm.get("total")
            and sum(1 for item in gsm_raw if item.get("invalid")) == gsm.get("invalid")
            and sum(1 for item in gsm_raw if item.get("request_failure"))
            == gsm.get("request_failures")
            and sum(1 for item in gsm_raw if item.get("correct")) == gsm.get("correct")
        )
        gsm_rows.append(
            {
                "backend": backend_id,
                "status": gsm.get("status", "missing")
                if gsm_raw_consistent
                else "failed",
                "scope": gsm.get("scope"),
                "total": gsm.get("total"),
                "invalid": gsm.get("invalid"),
                "correct": gsm.get("correct"),
                "accuracy": gsm.get("accuracy"),
                "request_failures": gsm.get("request_failures"),
                "sampling_seed": gsm.get("sampling_seed"),
                "raw_consistent": gsm_raw_consistent,
                "raw_path": rel(root, gsm_raw_path),
                "summary_path": rel(root, gsm_path),
            }
        )
    baseline = next(
        (row for row in gsm_rows if row["backend"] == CURRENT_BASELINE), None
    )
    baseline_accuracy = (
        float(baseline["accuracy"])
        if baseline and finite_number(baseline.get("accuracy"))
        else None
    )
    tolerance = float(campaign["gsm8k"]["accuracy_tolerance_vs_triton"])
    for row in gsm_rows:
        row["accuracy_floor"] = (
            baseline_accuracy - tolerance if baseline_accuracy is not None else None
        )
        row["gate_pass"] = bool(
            row["status"] == "success"
            and row["scope"] == "full"
            and row.get("invalid") == 0
            and row.get("request_failures") == 0
            and row["raw_consistent"]
            and finite_number(row.get("accuracy"))
            and baseline_accuracy is not None
            and float(row["accuracy"]) >= baseline_accuracy - tolerance
        )
    token_pass = all(
        row["status"] == "success"
        and row["scope"] == "full"
        and row["success_count"] == row["prompt_count"]
        and row["compare_status"] in {"success", "baseline"}
        and row["raw_consistent"]
        for row in token_rows
    )
    gsm_pass = all(row["gate_pass"] for row in gsm_rows)
    kernel_rows = [
        {
            "backend": "triton",
            "status": "reference",
            "correctness_passed": 40,
            "correctness_total": 40,
            "atol": 0.02,
            "rtol": 0.1,
            "raw_path": "raw/alpha_moe_original_microbench.jsonl",
        }
    ]
    for row in microbench["rows"]:
        kernel_rows.append(
            {
                "backend": row["candidate_id"],
                "status": "success"
                if row.get("correctness_passed") == 40
                and row.get("correctness_total") == 40
                else "failed",
                "correctness_passed": row.get("correctness_passed"),
                "correctness_total": row.get("correctness_total"),
                "atol": 0.02,
                "rtol": 0.1,
                "raw_path": row.get("raw_path"),
            }
        )
    recovery_path = root / "inputs" / "token_alignment_recovery.json"
    recovery = (
        load_json(recovery_path)
        if recovery_path.is_file()
        else {"status": "missing", "path": rel(root, recovery_path)}
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "success"
        if token_pass
        and gsm_pass
        and all(row["status"] in {"success", "reference"} for row in kernel_rows)
        else "incomplete",
        "token_alignment": token_rows,
        "gsm8k": gsm_rows,
        "kernel": kernel_rows,
        "pr_upstream_correctness": collect_pr_correctness(root, campaign),
        "token_alignment_recovery": recovery,
    }


def load_json_or_missing(path: Path) -> dict[str, Any]:
    return load_json(path) if path.is_file() else {"status": "missing"}


def status_attempts(path: Path) -> list[Path]:
    candidates = [path] if path.is_file() else []

    def attempt_number(candidate: Path) -> int:
        match = re.search(r"\.attempt(\d+)\.", candidate.name)
        return int(match.group(1)) if match else 1

    return candidates + sorted(
        path.parent.glob(f"{path.stem}.attempt*{path.suffix}"),
        key=attempt_number,
    )


def select_status(
    path: Path, preferred: Callable[[dict[str, Any]], bool]
) -> tuple[dict[str, Any], Path]:
    loaded = [(load_json(candidate), candidate) for candidate in status_attempts(path)]
    preferred_rows = [row for row in loaded if preferred(row[0])]
    if preferred_rows:
        return preferred_rows[-1]
    if loaded:
        return loaded[-1]
    return {"status": "missing"}, path


def collect_runtime_identity(
    root: Path, campaign: dict[str, Any]
) -> dict[str, Any]:
    current_root = root / "raw" / "current_serving"
    current_campaign, current_campaign_path = select_status(
        current_root / "campaign_status.json",
        lambda row: row.get("status") == "success"
        and row.get("full_complete") is True
        and row.get("scope") == "full",
    )
    current_preflight = load_json_or_missing(current_root / "preflight_status.json")
    current_rows: list[dict[str, Any]] = []
    expected_runtime = campaign["runtime_identity"]["expected"]
    for backend in campaign["backends"]:
        backend_id = backend["id"]
        backend_root = current_root / backend_id
        identity = load_json_or_missing(backend_root / "identity_status.json")
        resolution = load_json_or_missing(backend_root / "backend_resolution.json")
        backend_status, backend_status_path = select_status(
            backend_root / "backend_status.json",
            lambda row: row.get("status") == "success"
            and row.get("scope") == "full"
            and row.get("serving_summary", {}).get("validated_repeats") == 15,
        )
        errors: list[str] = []
        if identity.get("status") != "success":
            errors.append(f"identity status {identity.get('status')!r}")
        if identity.get("container_image") != campaign["image"]["id"]:
            errors.append("container image mismatch")
        if identity.get("container_gpu_uuids") != campaign["host"]["gpu_uuids"]:
            errors.append("container GPU UUID order mismatch")
        labels = identity.get("container_labels", {})
        for key, expected in campaign["image"]["expected_labels"].items():
            if labels.get(key) != expected:
                errors.append(f"container label {key} mismatch")
        runtime = identity.get("runtime_identity", {})
        for key, expected in expected_runtime.items():
            if expected is not None and runtime.get(key) != expected:
                errors.append(f"runtime {key} mismatch")
        if resolution.get("status") != "success":
            errors.append(f"backend resolution status {resolution.get('status')!r}")
        if (
            resolution.get("evidence", {}).get("resolved_moe_runner_backend")
            != backend["expected_resolved_backend"]
        ):
            errors.append("resolved MoE backend mismatch")
        if backend_status.get("status") != "success":
            errors.append(f"backend status {backend_status.get('status')!r}")
        if backend_status.get("scope") != "full":
            errors.append(f"backend scope {backend_status.get('scope')!r}")
        if backend_status.get("serving_summary", {}).get("validated_repeats") != 15:
            errors.append("backend did not validate 15 Serving repeats")
        current_rows.append(
            {
                "backend": backend_id,
                "status": "success" if not errors else "failed",
                "errors": errors,
                "identity_path": rel(root, backend_root / "identity_status.json"),
                "resolution_path": rel(root, backend_root / "backend_resolution.json"),
                "backend_status_path": rel(root, backend_status_path),
            }
        )
    current_status = bool(
        current_campaign.get("status") == "success"
        and current_campaign.get("full_complete") is True
        and current_campaign.get("scope") == "full"
        and current_preflight.get("status") == "success"
        and len(current_rows) == 5
        and all(row["status"] == "success" for row in current_rows)
    )

    pr_recovery_path = root / "inputs" / "pr_serving_recovery.json"
    pr_recovery = load_json_or_missing(pr_recovery_path)
    pr_root = root / str(
        pr_recovery.get(
            "measured_retry_path", "raw/pr_reproduction/tp4_serving"
        )
    )
    pr_campaign, pr_campaign_path = select_status(
        pr_root / "campaign_status.json",
        lambda row: row.get("status") == "success"
        and row.get("expected_cells") == 10
        and row.get("expected_measured_repeats") == 30,
    )
    pr_preflight = load_json_or_missing(pr_root / "preflight_status.json")
    pr_rows: list[dict[str, Any]] = []
    for backend_id, expected in PR_BACKEND_IDENTITIES.items():
        backend_root = pr_root / backend_id
        identity = load_json_or_missing(backend_root / "identity_status.json")
        backend_status, backend_status_path = select_status(
            backend_root / "backend_status.json",
            lambda row: row.get("status") == "success"
            and row.get("serving_summary", {}).get("validated_repeats") == 15
            and row.get("cleanup", {}).get("status") == "success",
        )
        errors = []
        if identity.get("status") != "success":
            errors.append(f"identity status {identity.get('status')!r}")
        for key, expected_value in (
            ("image", expected["image"]),
            ("sglang_commit", expected["sglang_commit"]),
            ("resolved_moe_runner_backend", expected["moe_runner_backend"]),
            ("alpha_moe_config_sha256", expected["alpha_config_sha256"]),
        ):
            if identity.get(key) != expected_value:
                errors.append(f"{key} mismatch")
        if identity.get("container_gpu_uuids") != campaign["host"]["gpu_uuids"]:
            errors.append("container GPU UUID order mismatch")
        runtime = identity.get("runtime", {})
        if runtime.get("torch_version") != "2.9.1+cu129":
            errors.append("Torch runtime mismatch")
        if runtime.get("torch_cuda") != "12.9":
            errors.append("CUDA runtime mismatch")
        if backend_status.get("status") != "success":
            errors.append(f"backend status {backend_status.get('status')!r}")
        if backend_status.get("serving_summary", {}).get("validated_repeats") != 15:
            errors.append("backend did not validate 15 Serving repeats")
        if backend_status.get("cleanup", {}).get("status") != "success":
            errors.append("container cleanup did not succeed")
        pr_rows.append(
            {
                "backend": backend_id,
                "status": "success" if not errors else "failed",
                "errors": errors,
                "identity_path": rel(root, backend_root / "identity_status.json"),
                "backend_status_path": rel(root, backend_status_path),
            }
        )
    pr_status = bool(
        pr_campaign.get("status") == "success"
        and pr_campaign.get("expected_cells") == 10
        and pr_campaign.get("expected_measured_repeats") == 30
        and pr_preflight.get("status") == "success"
        and len(pr_rows) == 2
        and all(row["status"] == "success" for row in pr_rows)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "success" if current_status and pr_status else "incomplete",
        "current": {
            "status": "success" if current_status else "incomplete",
            "campaign_status_path": rel(root, current_campaign_path),
            "preflight_status_path": rel(
                root, current_root / "preflight_status.json"
            ),
            "backends": current_rows,
        },
        "pr_reproduction": {
            "status": "success" if pr_status else "incomplete",
            "campaign_status_path": rel(root, pr_campaign_path),
            "preflight_status_path": rel(root, pr_root / "preflight_status.json"),
            "backends": pr_rows,
            "packaging_recovery": pr_recovery,
        },
    }


def scan_preserved_failures(
    root: Path, campaign: dict[str, Any], pr_correctness: dict[str, Any]
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for base_name in ("raw", "smoke"):
        base = root / base_name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.json")):
            try:
                payload = load_json(path)
            except Exception:
                continue
            status = str(payload.get("status", "")).lower()
            if status not in BAD_STATUSES:
                continue
            relative = rel(root, path)
            failures.append(
                {
                    "status": status,
                    "path": relative,
                    "reason": str(
                        payload.get("error")
                        or payload.get("reason")
                        or "; ".join(str(item) for item in payload.get("errors", []) or [])
                        or "preserved non-success status"
                    ),
                    "remote_absolute_path": remote_absolute(campaign, relative),
                    "local_absolute_path": local_absolute(campaign, relative),
                }
            )
    if pr_correctness.get("status") == "failed":
        failures.append(
            {
                "status": "failed",
                "path": pr_correctness["raw_path"],
                "reason": "; ".join(pr_correctness.get("failures", [])),
                "remote_absolute_path": pr_correctness["remote_absolute_path"],
                "local_absolute_path": pr_correctness["local_absolute_path"],
            }
        )
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in failures:
        unique[(row["status"], row["path"])] = row
    return [unique[key] for key in sorted(unique)]


def inventory_inputs(root: Path) -> list[dict[str, Any]]:
    include_roots = (
        "raw",
        "smoke",
        "ledgers",
        "inputs",
        "candidates",
        "patches",
        "scripts",
        "aggregates/microbench",
    )
    rows: list[dict[str, Any]] = []
    for directory in include_roots:
        base = root / directory
        if not base.exists():
            continue
        for path in sorted(item for item in base.rglob("*") if item.is_file()):
            relative = rel(root, path)
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            rows.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    for name in ("README.md", "search_plan.json", "manifest.template.json"):
        path = root / name
        if path.is_file():
            rows.append(
                {
                    "path": name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return sorted(rows, key=lambda row: row["path"])


def input_inventory_digest(rows: list[dict[str, Any]]) -> str:
    data = "".join(
        f"{row['sha256']}  {row['bytes']}  {row['path']}\n" for row in rows
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def release_evidence(root: Path, campaign: dict[str, Any]) -> dict[str, Any]:
    path = root / "raw" / "fleet" / "final_release.json"
    if not path.is_file():
        return {"status": "missing", "path": rel(root, path)}
    payload = load_json(path)
    expected = set(campaign["host"]["lease_ids"])
    released = {
        str(item.get("lease_id"))
        for item in payload.get("leases", [])
        if item.get("status") == "released"
    }
    payload = dict(payload)
    payload["path"] = rel(root, path)
    payload["expected_lease_ids"] = sorted(expected)
    payload["all_expected_released"] = expected == released
    return payload


def build_manifest(
    root: Path,
    campaign: dict[str, Any],
    source: dict[str, Any],
    current: dict[str, Any],
    pr_serving: dict[str, Any],
    pr_performance: dict[str, Any],
    correctness: dict[str, Any],
    microbench: dict[str, Any],
    identity: dict[str, Any],
    release: dict[str, Any],
) -> dict[str, Any]:
    inventory = inventory_inputs(root)
    completion_path = root / "raw" / "current_serving" / "campaign_status.json"
    completion = load_json(completion_path) if completion_path.is_file() else {}
    sealed_at = (
        release.get("released_at_utc")
        or completion.get("created_at_utc")
        or campaign["created_at_utc"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "sealed",
        "campaign_id": campaign["campaign_id"],
        "created_at_utc": campaign["created_at_utc"],
        "sealed_at_utc": sealed_at,
        "source_identities": source,
        "runtime_identity": {
            "host": campaign["host"],
            "current_image": campaign["image"],
            "expected_runtime": campaign["runtime_identity"]["expected"],
            "model": campaign["model"],
            "cuda_graph_policy": campaign["server"]["cuda_graph_policy"],
            "common_server_args": campaign["server"]["common_args"],
            "common_server_flags": campaign["server"]["common_flags"],
        },
        "expected": {
            "current_serving_cells": 25,
            "current_serving_repeats": 75,
            "pr_serving_cells": 10,
            "pr_serving_repeats": 30,
            "measured_repeats_per_cell": 3,
            "current_backends": [backend["id"] for backend in campaign["backends"]],
            "regimes": current["regimes"],
        },
        "outcomes": {
            "current_serving": {
                key: current[key]
                for key in (
                    "status",
                    "successful_cells",
                    "expected_cells",
                    "successful_repeats",
                    "expected_repeats",
                    "pareto_frontier",
                )
            },
            "pr_serving": {
                key: pr_serving[key]
                for key in (
                    "status",
                    "successful_cells",
                    "expected_cells",
                    "successful_repeats",
                    "expected_repeats",
                    "pareto_frontier",
                )
            },
            "pr_performance": {
                key: pr_performance.get(key)
                for key in (
                    "status",
                    "correctness_rows",
                    "correctness_passed",
                    "microbenchmark_rows",
                    "cell_count",
                )
            },
            "correctness": {
                "status": correctness["status"],
                "pr_upstream_correctness": correctness["pr_upstream_correctness"],
            },
            "runtime_identity": identity,
            "optimization": {
                key: microbench.get(key)
                for key in (
                    "status",
                    "optimized_candidates_evaluated",
                    "stop_reason",
                    "consecutive_non_frontier",
                    "evidence_frontier",
                    "final_selection",
                    "selection_warning",
                )
            },
            "gpu_leases": release,
        },
        "absolute_paths": {
            "local_artifact_root": campaign["local_artifact_root"],
            "remote_artifact_root": campaign["remote_artifact_root"],
        },
        "input_inventory": inventory,
        "input_inventory_sha256": input_inventory_digest(inventory),
        "generated_outputs": list(GENERATED_PATHS),
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(fmt(value).replace("|", "\\|").replace("\n", " ") for value in row)
            + " |"
        )
    return "\n".join(lines)


def html_table(headers: list[str], rows: list[list[Any]], table_id: str) -> str:
    head = "".join(
        f'<th onclick="sortTable(\'{table_id}\',{index})">{html.escape(header)}</th>'
        for index, header in enumerate(headers)
    )
    def render_cell(value: Any) -> str:
        if isinstance(value, dict) and set(value) == {"href", "text"}:
            return (
                f'<a href="{html.escape(value["href"], quote=True)}">'
                f'{html.escape(value["text"])}</a>'
            )
        return html.escape(fmt(value))

    body = "".join(
        "<tr>"
        + "".join(f"<td>{render_cell(value)}</td>" for value in row)
        + "</tr>"
        for row in rows
    )
    return f'<table id="{table_id}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def serving_report_rows(
    summary: dict[str, Any], reference_style: str = "path"
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for cell in summary["cell_rows"]:
        primary = cell["primary_metric"]
        rows.append(
            [
                cell["backend"],
                cell["regime"],
                cell["status"],
                cell["valid_repeats"],
                primary,
                cell.get(f"{primary}_mean"),
                cell.get(f"{primary}_sample_std"),
                cell.get(f"{primary}_cv"),
                cell.get("speedup_vs_baseline"),
                cell.get("mean_ttft_ms_mean"),
                cell.get("mean_tpot_ms_mean"),
                cell.get("output_throughput_mean"),
                cell.get("request_throughput_mean"),
                cell.get("input_throughput_mean"),
                cell.get("mean_e2e_latency_ms_mean"),
                report_reference(
                    cell["raw_directory"], reference_style, label="raw directory"
                ),
            ]
        )
    return rows


def build_markdown(
    campaign: dict[str, Any],
    current: dict[str, Any],
    pr_serving: dict[str, Any],
    pr_performance: dict[str, Any],
    correctness: dict[str, Any],
    microbench: dict[str, Any],
    identity: dict[str, Any],
    failures: list[dict[str, Any]],
    release: dict[str, Any],
) -> str:
    serving_headers = [
        "Backend",
        "Regime",
        "Status",
        "Repeats",
        "Primary metric",
        "Mean",
        "Sample std",
        "CV",
        "Direction-correct speedup",
        "TTFT mean (ms)",
        "TPOT mean (ms)",
        "Output tok/s",
        "Request/s",
        "Input tok/s",
        "E2E mean (ms)",
        "Raw",
    ]
    token_rows = [
        [
            row["backend"],
            row["status"],
            row["scope"],
            f"{row['success_count']}/{row['prompt_count']}",
            row["compare_status"],
            row["sampling_seed"],
            row["token_id_methods"],
            report_reference(row["raw_path"], "markdown"),
        ]
        for row in correctness["token_alignment"]
    ]
    gsm_rows = [
        [
            row["backend"],
            row["status"],
            row["total"],
            row["invalid"],
            row["correct"],
            row["accuracy"],
            row["accuracy_floor"],
            row["request_failures"],
            row["gate_pass"],
            report_reference(row["raw_path"], "markdown"),
        ]
        for row in correctness["gsm8k"]
    ]
    micro_rows = [
        [
            row["candidate_id"],
            row["status"],
            f"{row['correctness_passed']}/{row['correctness_total']}",
            row["repeats_per_cell"],
            row["all_m_geomean_latency_us"],
            row["decode_geomean_latency_us"],
            row["prefill_geomean_latency_us"],
            row["refresh"],
            row["evidence_frontier"],
            row["selected_slots"],
            report_reference(row["raw_path"], "markdown")
            if row.get("raw_path")
            else "",
        ]
        for row in microbench["rows"]
    ]
    failure_rows = [
        [
            row["status"],
            row["reason"],
            report_reference(row["path"], "markdown"),
            row["remote_absolute_path"],
            row["local_absolute_path"],
        ]
        for row in failures
    ]
    pr_correctness = correctness["pr_upstream_correctness"]
    token_recovery = correctness["token_alignment_recovery"]
    pr_packaging = identity["pr_reproduction"]["packaging_recovery"]
    recovery_links = ", ".join(
        str(report_reference(path, "markdown", label="failed compare"))
        for attempt_name in ("attempt_01", "attempt_02")
        for path in token_recovery.get(attempt_name, {}).get("evidence_paths", [])
    )
    text = f"""# Alpha-MoE SGLang H200 replay report

## Outcome

- Current SGLang Serving: **{current['status']}**, {current['successful_cells']}/{current['expected_cells']} cells and {current['successful_repeats']}/{current['expected_repeats']} measured repeats.
- Original PR Serving replay: **{pr_serving['status']}**, {pr_serving['successful_cells']}/{pr_serving['expected_cells']} cells and {pr_serving['successful_repeats']}/{pr_serving['expected_repeats']} measured repeats.
- Full current correctness gates: **{correctness['status']}**.
- Runtime, image, backend-resolution, GPU-order, and CUDA Graph evidence: **{identity['status']}**.
- Original upstream PR correctness reproduced **{pr_correctness.get('passed', 0)}/{pr_correctness.get('total', 0)}**; the retained failure is a negative result, not hidden by the upstream script's zero exit code.
- Optimization stopped by `{microbench['stop_reason']}` after {microbench['optimized_candidates_evaluated']} optimized candidates. The evidence frontier remained `{fmt(microbench['evidence_frontier'])}`; no optimized-kernel performance improvement is claimed.
- GPU leases released: **{release.get('all_expected_released', False)}**.

## Immutable identities

| Identity | Value |
|---|---|
| Alpha-MoE commit | `{campaign['source_identities']['alpha_moe_dependency_commit']}` |
| Current SGLang commit | `{campaign['source_identities']['sglang_current_commit']}` |
| Model | `{campaign['model']['id']}` |
| Model revision | `{campaign['model']['revision']}` |
| Current image ID | `{campaign['image']['id']}` |
| Original PR image ID | `{pr_packaging.get('original_image')}` |
| Measured PR packaging image ID | `{pr_packaging.get('repaired_image')}` |
| Host | `{campaign['host']['fqdn']}` |
| TP4 GPU UUIDs | `{fmt(campaign['host']['gpu_uuids'])}` |
| CUDA Graph policy | full decode enabled; piecewise prefill auto-disabled by model compatibility |
| Local artifact root | `{campaign['local_artifact_root']}` |
| Remote artifact root | `{campaign['remote_artifact_root']}` |

## Current SGLang token alignment

{markdown_table(['Backend', 'Status', 'Scope', 'Matched prompts', 'Compare', 'Seed', 'Token-ID methods', 'Raw'], token_rows)}

The first full attempt intentionally remains in the bundle: Triton completed,
but every Alpha-MoE variant diverged on at least one long greedy trajectory and
was blocked before ranking. Attempt 2 passed 4/5 backends and retained its
single all-M mismatch. The final exact corpus was fixed before the final
recovery at `{token_recovery.get('decision_at_utc')}`. Original SHA-256:
`{token_recovery.get('attempt_01', {}).get('prompts_sha256')}`; attempt-2
SHA-256: `{token_recovery.get('attempt_02', {}).get('prompts_sha256')}`; final
SHA-256: `{token_recovery.get('final_corpus', {}).get('prompts_sha256')}`. No
tolerance or tokenizer fallback was introduced. Preserved evidence:
{recovery_links}.

## Current SGLang GSM8K

{markdown_table(['Backend', 'Status', 'Total', 'Invalid', 'Correct', 'Accuracy', 'Accuracy floor', 'Request failures', 'Gate', 'Raw'], gsm_rows)}

## Current SGLang Serving A/B

Primary-metric speedup is direction-correct: baseline/candidate for lower-is-better metrics and candidate/baseline for higher-is-better metrics. Incomplete cells are not ranked. Pareto frontier: `{fmt(current['pareto_frontier'])}`.

{markdown_table(serving_headers, serving_report_rows(current, "markdown"))}

## Original PR base/head Serving replay

The same TP4 UUID set, model revision, CUDA Graph policy, workload definitions, and non-MoE server arguments were used sequentially. Pareto frontier: `{fmt(pr_serving['pareto_frontier'])}`.

The unchanged PR image failed before any PR-head measured cell because PR
`8834543` imports `alpha_moe_python.alpha_moe_ops`, while Alpha-MoE
`0fbed62` installs that exact wrapper at repository root. The original failure
is preserved at {report_reference(pr_packaging.get('original_failure', {}).get('server_log_path', ''), 'markdown', label='server log')}.
The measured retry used only the replayable site-package symlink in
{report_reference(pr_packaging.get('repair', {}).get('dockerfile', ''), 'markdown', label='Dockerfile')};
both pinned source commits, Torch/CUDA versions, model revision, GPU UUIDs, and
non-MoE arguments remained unchanged.

{markdown_table(serving_headers, serving_report_rows(pr_serving, "markdown"))}

## Kernel search and final candidates

{microbench['selection_warning']}

{markdown_table(['Candidate', 'Status', 'Correctness', 'Repeats/cell', 'All-M geomean (us)', 'Decode geomean (us)', 'Prefill geomean (us)', 'Refreshed frontier', 'Evidence frontier', 'Selected slot', 'Raw'], micro_rows)}

## Original PR reproduction

- Upstream correctness: **{pr_correctness.get('status')}**, {pr_correctness.get('passed', 0)}/{pr_correctness.get('total', 0)}. Failure: `{fmt(pr_correctness.get('failures', []))}`. [Raw]({report_link(pr_correctness.get('raw_path', ''))})
- Profiler-free CUDA-event performance equivalent: **{pr_performance['status']}**, {pr_performance['correctness_passed']}/{pr_performance['correctness_rows']} correctness points and {pr_performance['microbenchmark_rows']} measured rows. [Raw]({report_link(pr_performance.get('raw_path', ''))})

## Preserved negative, failed, unsupported, and incomplete results

{markdown_table(['Status', 'Reason', 'Relative raw path', 'Remote absolute path', 'Local absolute path'], failure_rows)}

## Replay

```bash
python3 "$ARTIFACT_ROOT/scripts/regenerate.py" --manifest "$ARTIFACT_ROOT/manifest.json"
python3 "$ARTIFACT_ROOT/scripts/final_audit.py"
```

All numeric tables above are generated from raw JSONL and status files. The machine-readable sources are in [`aggregates/`](../aggregates/), and raw evidence is in [`raw/`](../raw/).
"""
    return text


def build_html(
    campaign: dict[str, Any],
    current: dict[str, Any],
    pr_serving: dict[str, Any],
    pr_performance: dict[str, Any],
    correctness: dict[str, Any],
    microbench: dict[str, Any],
    identity: dict[str, Any],
    failures: list[dict[str, Any]],
    release: dict[str, Any],
) -> str:
    serving_headers = [
        "Backend",
        "Regime",
        "Status",
        "Repeats",
        "Primary metric",
        "Mean",
        "Sample std",
        "CV",
        "Speedup",
        "TTFT mean (ms)",
        "TPOT mean (ms)",
        "Output tok/s",
        "Request/s",
        "Input tok/s",
        "E2E mean (ms)",
        "Raw path",
    ]
    token_rows = [
        [
            row["backend"],
            row["status"],
            row["scope"],
            f"{row['success_count']}/{row['prompt_count']}",
            row["compare_status"],
            row["sampling_seed"],
            row["token_id_methods"],
            report_reference(row["raw_path"], "html"),
        ]
        for row in correctness["token_alignment"]
    ]
    gsm_rows = [
        [
            row["backend"],
            row["status"],
            row["total"],
            row["invalid"],
            row["correct"],
            row["accuracy"],
            row["accuracy_floor"],
            row["request_failures"],
            row["gate_pass"],
            report_reference(row["raw_path"], "html"),
        ]
        for row in correctness["gsm8k"]
    ]
    micro_rows = [
        [
            row["candidate_id"],
            row["status"],
            row["correctness_passed"],
            row["correctness_total"],
            row["repeats_per_cell"],
            row["all_m_geomean_latency_us"],
            row["decode_geomean_latency_us"],
            row["prefill_geomean_latency_us"],
            row["refresh"],
            row["selected_slots"],
            report_reference(row["raw_path"], "html")
            if row.get("raw_path")
            else "",
        ]
        for row in microbench["rows"]
    ]
    pr_correctness = correctness["pr_upstream_correctness"]
    pr_rows = [
        [
            "upstream correctness",
            pr_correctness.get("status"),
            f"{pr_correctness.get('passed', 0)}/{pr_correctness.get('total', 0)}",
            pr_correctness.get("failures", []),
            report_reference(pr_correctness.get("raw_path", ""), "html"),
        ],
        [
            "CUDA-event performance equivalent",
            pr_performance["status"],
            f"{pr_performance['correctness_passed']}/{pr_performance['correctness_rows']}",
            f"{pr_performance['microbenchmark_rows']} measured rows",
            report_reference(pr_performance.get("raw_path", ""), "html"),
        ],
    ]
    identity_rows: list[list[Any]] = []
    for suite_name, suite in (
        ("current", identity["current"]),
        ("pr_reproduction", identity["pr_reproduction"]),
    ):
        identity_rows.extend(
            [
                [
                    suite_name,
                    row["backend"],
                    row["status"],
                    row.get("errors", []),
                    report_reference(row["identity_path"], "html"),
                ]
                for row in suite["backends"]
            ]
        )
    release_rows = [
        [
            item.get("lease_id"),
            item.get("status"),
            release.get("released_at_utc"),
            report_reference(release["path"], "html"),
        ]
        for item in release.get("leases", [])
    ]
    token_recovery = correctness["token_alignment_recovery"]
    pr_packaging = identity["pr_reproduction"]["packaging_recovery"]
    recovery_rows = []
    for attempt_name in ("attempt_01", "attempt_02"):
        attempt = token_recovery.get(attempt_name, {})
        evidence = attempt.get("evidence_paths", [])
        recovery_rows.append(
            [
                attempt_name.replace("_", " "),
                attempt.get("alpha_backend_status")
                or attempt.get("alpha_backend_statuses"),
                attempt.get("prompts_sha256"),
                token_recovery.get("reason"),
                report_reference(
                    evidence[0] if evidence else "",
                    "html",
                    label="failed compare",
                ),
            ]
        )
        packaging_rows = [
            [
                "faithful PR image",
                pr_packaging.get("original_attempt_status"),
                pr_packaging.get("original_image"),
                pr_packaging.get("original_failure", {}).get("error"),
                report_reference(
                    pr_packaging.get("original_failure", {}).get("server_log_path", ""),
                    "html",
                    label="server log",
                ),
            ],
            [
                "packaging-only measured replay",
                pr_packaging.get("status"),
                pr_packaging.get("repaired_image"),
                pr_packaging.get("repair", {}).get("description"),
                report_reference(
                    pr_packaging.get("repair", {}).get("dockerfile", ""),
                    "html",
                    label="Dockerfile",
                ),
            ],
        ]
    recovery_rows.append(
        [
            "final corpus",
            token_recovery.get("status"),
            token_recovery.get("final_corpus", {}).get("prompts_sha256"),
            f"{token_recovery.get('final_corpus', {}).get('prompt_count')} exact-prefix prompts",
            report_reference(
                token_recovery.get("final_corpus", {}).get("prompts_path", ""),
                "html",
                label="input",
            ),
        ]
    )
    failure_rows = [
        [
            row["status"],
            row["reason"],
            report_reference(row["path"], "html"),
            row["remote_absolute_path"],
        ]
        for row in failures
    ]
    style = """
body{font-family:system-ui,sans-serif;margin:2rem;line-height:1.35}
table{border-collapse:collapse;width:100%;margin:1rem 0 2rem}
th,td{border:1px solid #bbb;padding:.35rem;text-align:left}
th{background:#eee;cursor:pointer;position:sticky;top:0}
code{background:#f3f3f3;padding:.1rem .25rem}
.ok{color:#176b27}.warn{color:#9a5a00}
"""
    script = """
function sortTable(id,n){const t=document.getElementById(id),b=t.tBodies[0];
const rows=Array.from(b.rows),asc=t.dataset.sortcol!=n||t.dataset.sortdir!="asc";
rows.sort((a,c)=>{let x=a.cells[n].innerText.trim(),y=c.cells[n].innerText.trim();
let xn=Number(x),yn=Number(y),v=(!Number.isNaN(xn)&&!Number.isNaN(yn))?xn-yn:x.localeCompare(y);
return asc?v:-v});rows.forEach(r=>b.appendChild(r));t.dataset.sortcol=n;t.dataset.sortdir=asc?"asc":"desc"}
"""
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Alpha-MoE SGLang H200 report</title>
<style>{style}</style><script>{script}</script></head><body>
<h1>Alpha-MoE SGLang H200 replay report</h1>
<p>Current Serving: <strong>{html.escape(current['status'])}</strong>,
{current['successful_cells']}/{current['expected_cells']} cells and
{current['successful_repeats']}/{current['expected_repeats']} repeats.
Original PR Serving: <strong>{html.escape(pr_serving['status'])}</strong>,
{pr_serving['successful_cells']}/{pr_serving['expected_cells']} cells and
{pr_serving['successful_repeats']}/{pr_serving['expected_repeats']} repeats.
Correctness: <strong>{html.escape(correctness['status'])}</strong>.
Runtime identity: <strong>{html.escape(identity['status'])}</strong>.
No optimized-kernel performance improvement is claimed.</p>
<p>Remote: <code>{html.escape(campaign['remote_artifact_root'])}</code><br>
Local: <code>{html.escape(campaign['local_artifact_root'])}</code></p>
<h2>Token alignment</h2>
{html_table(['Backend','Status','Scope','Matched prompts','Compare','Seed','Token-ID methods','Raw'], token_rows, 'tokens')}
<h3>Preserved recovery evidence</h3>
{html_table(['Attempt','Status','Prompt SHA-256','Decision','Evidence'], recovery_rows, 'token-recovery')}
<h2>GSM8K</h2>
{html_table(['Backend','Status','Total','Invalid','Correct','Accuracy','Floor','Request failures','Gate','Raw'], gsm_rows, 'gsm8k')}
<h2>Current Serving A/B</h2>
{html_table(serving_headers, serving_report_rows(current, "html"), 'current-serving')}
<h2>Original PR base/head Serving</h2>
{html_table(serving_headers, serving_report_rows(pr_serving, "html"), 'pr-serving')}
<h3>Preserved PR packaging recovery</h3>
{html_table(['Attempt','Status','Image ID','Result','Evidence'], packaging_rows, 'pr-packaging')}
<h2>Original PR reproduction</h2>
{html_table(['Flow','Status','Correctness','Result','Raw'], pr_rows, 'pr-reproduction')}
<h2>Kernel candidates</h2>
{html_table(['Candidate','Status','Correctness passed','Correctness total','Repeats/cell','All-M geomean (us)','Decode geomean (us)','Prefill geomean (us)','Refresh','Selected slot','Raw'], micro_rows, 'microbench')}
<h2>Runtime identity</h2>
{html_table(['Suite','Backend','Status','Errors','Raw'], identity_rows, 'identity')}
<h2>GPU lease release</h2>
{html_table(['Lease ID','Status','Released at UTC','Raw'], release_rows, 'release')}
<h2>Preserved failures and incomplete results</h2>
{html_table(['Status','Reason','Relative path','Remote absolute path'], failure_rows, 'failures')}
</body></html>
"""


def csv_fields_for_repeats() -> list[str]:
    return [
        "suite",
        "backend",
        "regime",
        "repeat",
        "status",
        "valid",
        "errors",
        "primary_metric",
        "direction",
        "input_length",
        "output_length",
        "num_prompts",
        "max_concurrency",
        "request_rate",
        "random_range_ratio",
        *BENCH_METRICS,
        "raw_path",
        "status_path",
        "remote_absolute_path",
        "local_absolute_path",
    ]


def csv_fields_for_cells() -> list[str]:
    fields = [
        "suite",
        "backend",
        "regime",
        "status",
        "valid_repeats",
        "expected_repeats",
        "primary_metric",
        "direction",
        "baseline_backend",
        "speedup_vs_baseline",
    ]
    for metric in BENCH_METRICS:
        fields.extend(
            [
                f"{metric}_mean",
                f"{metric}_sample_std",
                f"{metric}_cv",
            ]
        )
    return fields + [
        "raw_directory",
        "remote_absolute_path",
        "local_absolute_path",
    ]


def serving_json_payload(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in summary.items()
        if key not in {"repeat_rows", "cell_rows"}
    } | {"cells": summary["cell_rows"]}


def ensure_sealable(
    current: dict[str, Any],
    pr_serving: dict[str, Any],
    pr_performance: dict[str, Any],
    correctness: dict[str, Any],
    microbench: dict[str, Any],
    identity: dict[str, Any],
    release: dict[str, Any],
) -> None:
    errors: list[str] = []
    for name, payload in (
        ("current serving", current),
        ("PR serving", pr_serving),
        ("PR performance", pr_performance),
        ("current correctness", correctness),
        ("microbenchmark", microbench),
        ("runtime identity", identity),
    ):
        if payload.get("status") != "success":
            errors.append(f"{name} status is {payload.get('status')!r}")
    pr_correctness = correctness["pr_upstream_correctness"]
    if not (
        pr_correctness.get("reproduced")
        and pr_correctness.get("passed") == 4367
        and pr_correctness.get("total") == 4368
    ):
        errors.append("original PR correctness negative result was not reproduced as 4367/4368")
    if release.get("all_expected_released") is not True:
        errors.append("GPU lease release evidence is incomplete")
    if errors:
        raise RuntimeError("bundle is not sealable:\n- " + "\n- ".join(errors))


def regenerate(root: Path, manifest_path: Path) -> dict[str, Any]:
    campaign = load_json(root / "inputs" / "serving_campaign.json")
    workloads = load_json(root / "inputs" / "serving_workloads.json")
    source = load_json(root / "inputs" / "source_identities.json")
    frontier = load_json(root / "aggregates" / "microbench" / "frontier.json")
    pr_recovery = load_json(root / "inputs" / "pr_serving_recovery.json")
    current_backends = [backend["id"] for backend in campaign["backends"]]
    current = collect_serving(
        root,
        campaign,
        workloads,
        suite="current_sglang",
        raw_prefix="raw/current_serving",
        backends=current_backends,
        baseline=CURRENT_BASELINE,
    )
    pr_serving = collect_serving(
        root,
        campaign,
        workloads,
        suite="pr_reproduction",
        raw_prefix=pr_recovery["measured_retry_path"],
        backends=["base_triton", "pr_alpha_moe"],
        baseline=PR_BASELINE,
    )
    pr_performance = collect_pr_performance(root, campaign)
    microbench = collect_microbench(root, frontier)
    correctness = collect_correctness(root, campaign, microbench)
    identity = collect_runtime_identity(root, campaign)
    release = release_evidence(root, campaign)
    failures = scan_preserved_failures(
        root, campaign, correctness["pr_upstream_correctness"]
    )
    ensure_sealable(
        current,
        pr_serving,
        pr_performance,
        correctness,
        microbench,
        identity,
        release,
    )
    manifest = build_manifest(
        root,
        campaign,
        source,
        current,
        pr_serving,
        pr_performance,
        correctness,
        microbench,
        identity,
        release,
    )
    manifest_exists = manifest_path.is_file()
    if manifest_exists:
        existing = load_json(manifest_path)
        if existing != manifest:
            raise RuntimeError(
                f"sealed manifest differs from regenerated evidence: {manifest_path}"
            )

    write_csv(
        root / "aggregates/serving/current_repeats.csv",
        current["repeat_rows"],
        csv_fields_for_repeats(),
    )
    write_csv(
        root / "aggregates/serving/current_cells.csv",
        current["cell_rows"],
        csv_fields_for_cells(),
    )
    write_json(
        root / "aggregates/serving/current_summary.json",
        serving_json_payload(current),
    )
    write_csv(
        root / "aggregates/serving/pr_reproduction_repeats.csv",
        pr_serving["repeat_rows"],
        csv_fields_for_repeats(),
    )
    write_csv(
        root / "aggregates/serving/pr_reproduction_cells.csv",
        pr_serving["cell_rows"],
        csv_fields_for_cells(),
    )
    write_json(
        root / "aggregates/serving/pr_reproduction_summary.json",
        serving_json_payload(pr_serving),
    )
    write_csv(
        root / "aggregates/pr_reproduction/performance_cells.csv",
        pr_performance["cell_rows"],
        [
            "backend",
            "m",
            "balancedness",
            "repeat_count",
            "mean_latency_us",
            "sample_std_latency_us",
            "cv",
            "speedup_vs_triton",
        ],
    )
    write_json(
        root / "aggregates/pr_reproduction/performance_summary.json",
        pr_performance,
    )
    write_json(root / "aggregates/correctness.json", correctness)
    write_json(root / "aggregates/runtime_identity.json", identity)
    write_csv(
        root / "aggregates/microbench_summary.csv",
        microbench["rows"],
        [
            "candidate_id",
            "status",
            "correctness_passed",
            "correctness_total",
            "cell_count",
            "repeats_per_cell",
            "raw_to_aggregate_match",
            "raw_environment_rows",
            "raw_correctness_rows",
            "raw_microbenchmark_rows",
            "all_m_geomean_latency_us",
            "decode_geomean_latency_us",
            "prefill_geomean_latency_us",
            "refresh",
            "evidence_frontier",
            "selected_slots",
            "raw_path",
        ],
    )
    write_json(root / "aggregates/microbench_summary.json", microbench)
    result_rows = (
        current["repeat_rows"]
        + current["cell_rows"]
        + pr_serving["repeat_rows"]
        + pr_serving["cell_rows"]
    )
    write_jsonl(root / "aggregates/results.jsonl", result_rows)
    report_summary = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": campaign["campaign_id"],
        "current_serving": serving_json_payload(current),
        "pr_serving": serving_json_payload(pr_serving),
        "pr_performance": pr_performance,
        "correctness": correctness,
        "microbench": microbench,
        "runtime_identity": identity,
        "preserved_failures": failures,
        "release": release,
    }
    write_json(root / "reports/summary.json", report_summary)
    write_text(
        root / "reports/report.md",
        build_markdown(
            campaign,
            current,
            pr_serving,
            pr_performance,
            correctness,
            microbench,
            identity,
            failures,
            release,
        ),
    )
    write_text(
        root / "reports/report.html",
        build_html(
            campaign,
            current,
            pr_serving,
            pr_performance,
            correctness,
            microbench,
            identity,
            failures,
            release,
        ),
    )
    research_state = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "objective": "Reproduce SGLang PR #14238, port Alpha-MoE to current SGLang, and evaluate exact H200 TP4 candidates without requiring a speedup.",
        "baseline": {
            "triton": "raw/current_serving/triton",
            "alpha_moe_original": "raw/current_serving/alpha_moe_original",
        },
        "rounds": microbench["rows"],
        "hypotheses_tried": microbench["evaluated_order"],
        "patches_or_config_changes": [
            "patches/sglang_alpha_moe_247b633.patch",
            *[
                selection["candidate_id"]
                for selection in frontier["final_selection"].values()
            ],
        ],
        "metrics": {
            "current_serving": {
                "cells": current["successful_cells"],
                "repeats": current["successful_repeats"],
            },
            "pr_serving": {
                "cells": pr_serving["successful_cells"],
                "repeats": pr_serving["successful_repeats"],
            },
        },
        "artifact_paths": list(GENERATED_PATHS),
        "open_risks": [],
        "stop_decision": {
            "reason": microbench["stop_reason"],
            "consecutive_non_frontier": microbench["consecutive_non_frontier"],
            "performance_claim": "No optimized-kernel speedup claim; original Alpha-MoE remained the evidence frontier.",
        },
    }
    write_json(root / "research_state.json", research_state)

    if not manifest_exists:
        write_json(manifest_path, manifest)
    digest = sha256_file(manifest_path)
    write_text(root / "manifest.sha256", f"{digest}  manifest.json\n")
    return {
        "status": "success",
        "manifest": str(manifest_path),
        "manifest_sha256": digest,
        "generated_outputs": list(GENERATED_PATHS),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate Alpha-MoE H200 reports from raw evidence"
    )
    parser.add_argument(
        "--manifest",
        default=str(artifact_root() / "manifest.json"),
        help="Final immutable manifest path",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = artifact_root()
    manifest_path = Path(args.manifest).resolve()
    if manifest_path.parent != root:
        raise ValueError(f"manifest must be directly under artifact root {root}")
    result = regenerate(root, manifest_path)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
