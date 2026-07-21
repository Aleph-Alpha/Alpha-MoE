#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
INVALID = -9999999
DEFAULT_STOP = ["Question", "Assistant:", "<|separator|>"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row must be a JSON object")
            rows.append(row)
    return rows


def write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl_new(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def get_one_example(lines: list[dict[str, Any]], i: int, include_answer: bool) -> str:
    ret = f"Question: {lines[i]['question']}\nAnswer:"
    if include_answer:
        ret += f" {lines[i]['answer']}"
    return ret


def get_few_shot_examples(lines: list[dict[str, Any]], k: int) -> str:
    return "".join(get_one_example(lines, i, True) + "\n\n" for i in range(k))


def get_answer_value(answer_str: str) -> int | float:
    answer_str = answer_str.replace(",", "")
    numbers = re.findall(r"-?\d+\.?\d*", answer_str)
    if len(numbers) < 1:
        return INVALID
    try:
        value = ast.literal_eval(numbers[-1])
    except (SyntaxError, ValueError):
        return INVALID
    return value if isinstance(value, (int, float)) else INVALID


def build_eval_records(
    lines: list[dict[str, Any]],
    num_shots: int = 5,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if len(lines) <= num_shots:
        raise ValueError(
            f"dataset must contain more than {num_shots} rows, got {len(lines)}"
        )
    few_shot_prompt = get_few_shot_examples(lines, num_shots)
    eval_lines = lines[num_shots:]
    if limit is not None:
        eval_lines = eval_lines[:limit]

    records: list[dict[str, Any]] = []
    for offset, row in enumerate(eval_lines):
        label = get_answer_value(str(row["answer"]))
        if label == INVALID:
            raise ValueError(f"invalid label at dataset index {offset + num_shots}")
        question = f"Question: {row['question']}\nAnswer:"
        records.append(
            {
                "eval_index": offset,
                "dataset_index": offset + num_shots,
                "question": row["question"],
                "label": label,
                "prompt": few_shot_prompt + question,
            }
        )
    return records


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("server returned non-object JSON")
    return parsed


def extract_completion_text(response: dict[str, Any]) -> str:
    text = response.get("text")
    if isinstance(text, str):
        return text
    if isinstance(text, list) and text and isinstance(text[0], str):
        return text[0]
    if isinstance(response.get("output"), str):
        return str(response["output"])
    raise ValueError(f"cannot find generated text in response keys {sorted(response)}")


def extract_chat_text(response: dict[str, Any]) -> tuple[str, str | None]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("chat response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("chat response choice is not an object")
    message = first.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("chat response choice has no message.content")
    finish_reason = first.get("finish_reason")
    return message["content"], finish_reason if isinstance(finish_reason, str) else None


def build_completion_payload(record: dict[str, Any], max_tokens: int, seed: int) -> dict[str, Any]:
    return {
        "text": record["prompt"],
        "sampling_params": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": max_tokens,
            "stop": DEFAULT_STOP,
            "sampling_seed": seed,
        },
        "stream": False,
    }


def build_chat_payload(
    record: dict[str, Any],
    *,
    model: str,
    max_tokens: int,
    seed: int,
    chat_template_kwargs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": record["prompt"]}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": chat_template_kwargs,
    }


def evaluate_one(
    record: dict[str, Any],
    base_url: str,
    mode: str,
    model: str,
    max_tokens: int,
    seed: int,
    chat_template_kwargs: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    if mode == "chat":
        url = base_url.rstrip("/") + "/v1/chat/completions"
        payload = build_chat_payload(
            record,
            model=model,
            max_tokens=max_tokens,
            seed=seed,
            chat_template_kwargs=chat_template_kwargs,
        )
    elif mode == "completion":
        url = base_url.rstrip("/") + "/generate"
        payload = build_completion_payload(record, max_tokens=max_tokens, seed=seed)
    else:
        raise ValueError(f"unsupported GSM8K mode {mode!r}")
    started = utc_now()
    start_perf = time.perf_counter()
    finish_reason: str | None = None
    try:
        response = post_json(url, payload, timeout=timeout)
        if mode == "chat":
            response_text, finish_reason = extract_chat_text(response)
        else:
            response_text = extract_completion_text(response)
        extracted = get_answer_value(response_text)
        valid = extracted != INVALID
        status = "success" if valid else "invalid"
        error = None
    except Exception as exc:  # explicit raw failed record, never converted to success
        response = None
        response_text = ""
        extracted = INVALID
        valid = False
        status = "failed"
        error = repr(exc)
    elapsed = time.perf_counter() - start_perf
    return {
        "record_type": "gsm8k_example",
        "status": status,
        "request_failure": status == "failed",
        "invalid": not valid,
        "correct": bool(valid and extracted == record["label"]),
        "eval_index": record["eval_index"],
        "dataset_index": record["dataset_index"],
        "label": record["label"],
        "extracted_answer": extracted,
        "response_text": response_text,
        "raw_response": response,
        "finish_reason": finish_reason,
        "mode": mode,
        "sampling_seed": seed,
        "request_url": url,
        "error": error,
        "started_at_utc": started,
        "elapsed_s": elapsed,
    }


def summarize_results(
    rows: list[dict[str, Any]],
    *,
    backend: str,
    model: str,
    model_revision: str,
    data_path: Path,
    output_jsonl: Path,
    max_tokens: int,
    concurrency: int,
    mode: str,
    requested_total: int,
    limit: int | None,
    sampling_seed: int,
) -> dict[str, Any]:
    total = len(rows)
    invalid = sum(1 for row in rows if row["invalid"])
    request_failures = sum(1 for row in rows if row["request_failure"])
    correct = sum(1 for row in rows if row["correct"])
    return {
        "schema_version": 1,
        "record_type": "gsm8k_summary",
        "status": "success" if total > 0 else "failed",
        "scope": "smoke" if limit is not None else "full",
        "mode": mode,
        "backend": backend,
        "model": model,
        "model_revision": model_revision,
        "dataset_path": str(data_path),
        "dataset_sha256": sha256_file(data_path),
        "output_jsonl": str(output_jsonl),
        "created_at_utc": utc_now(),
        "num_shots": 5,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "sampling_seed": sampling_seed,
        "concurrency": concurrency,
        "requested_total": requested_total,
        "limit": limit,
        "total": total,
        "valid": total - invalid,
        "invalid": invalid,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "request_failures": request_failures,
        "parse_invalid": invalid - request_failures,
    }


def cmd_fetch(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    download_path = output.with_name(output.name + ".download")
    if download_path.exists():
        raise FileExistsError(f"refusing to overwrite existing download: {download_path}")
    with urllib.request.urlopen(GSM8K_URL, timeout=args.timeout) as response:
        data = response.read()
    download_path.write_bytes(data)
    digest = sha256_file(download_path)
    if args.expected_sha256 and digest != args.expected_sha256:
        raise ValueError(
            f"downloaded dataset SHA-256 {digest} != expected {args.expected_sha256}"
        )
    download_path.replace(output)
    print(json.dumps({"path": str(output), "sha256": digest}, sort_keys=True))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    data_path = Path(args.data_path)
    digest = sha256_file(data_path)
    rows = read_jsonl(data_path)
    payload = {"path": str(data_path), "sha256": digest, "rows": len(rows)}
    if args.expected_sha256:
        payload["expected_sha256"] = args.expected_sha256
        payload["match"] = digest == args.expected_sha256
        if not payload["match"]:
            print(json.dumps(payload, sort_keys=True))
            return 1
    print(json.dumps(payload, sort_keys=True))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    output_jsonl = Path(args.output_jsonl)
    summary_path = Path(args.summary)
    if output_jsonl.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite GSM8K raw output or summary")

    data_path = Path(args.data_path)
    dataset_sha = sha256_file(data_path)
    if dataset_sha != args.expected_dataset_sha256:
        raise ValueError(
            f"dataset SHA-256 {dataset_sha} != expected {args.expected_dataset_sha256}"
        )
    lines = read_jsonl(data_path)
    if args.expected_dataset_rows and len(lines) != args.expected_dataset_rows:
        raise ValueError(
            f"dataset rows {len(lines)} != expected {args.expected_dataset_rows}"
        )
    requested_total = len(lines) - 5
    records = build_eval_records(lines, num_shots=5, limit=args.limit)
    if args.expected_total and args.limit is None and len(records) != args.expected_total:
        raise ValueError(f"eval total {len(records)} != expected {args.expected_total}")

    rows: list[dict[str, Any] | None] = [None] * len(records)
    chat_template_kwargs = {"enable_thinking": not args.disable_thinking}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        future_to_index = {
            pool.submit(
                evaluate_one,
                record,
                args.base_url,
                args.mode,
                args.model,
                args.max_tokens,
                args.seed,
                chat_template_kwargs,
                args.timeout,
            ): idx
            for idx, record in enumerate(records)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            idx = future_to_index[future]
            rows[idx] = future.result()
    result_rows = [row for row in rows if row is not None]

    write_jsonl_new(output_jsonl, result_rows)
    summary = summarize_results(
        result_rows,
        backend=args.backend,
        model=args.model,
        model_revision=args.model_revision,
        data_path=data_path,
        output_jsonl=output_jsonl,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        mode=args.mode,
        requested_total=requested_total,
        limit=args.limit,
        sampling_seed=args.seed,
    )
    summary["expected_dataset_sha256"] = args.expected_dataset_sha256
    summary["chat_template_kwargs"] = chat_template_kwargs if args.mode == "chat" else None
    write_json_new(summary_path, summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "success" else 1


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def cmd_aggregate(args: argparse.Namespace) -> int:
    artifact_root = Path(args.artifact_root)
    campaign = load_json(Path(args.campaign))
    backends = [backend["id"] for backend in campaign["backends"]]
    summaries: dict[str, dict[str, Any]] = {}
    missing = []
    for backend in backends:
        path = artifact_root / "raw" / "current_serving" / backend / "gsm8k_summary.json"
        if path.is_file():
            summaries[backend] = load_json(path)
        else:
            missing.append(backend)
    if missing:
        raise FileNotFoundError(f"missing GSM8K summaries for backends: {missing}")

    if "triton" not in summaries:
        raise FileNotFoundError("missing triton GSM8K baseline summary")
    baseline_accuracy = float(summaries["triton"]["accuracy"])
    checks = {}
    for backend in backends:
        summary = summaries[backend]
        if backend == "triton":
            passed = (
                summary.get("status") == "success"
                and summary.get("scope") == "full"
                and summary.get("mode") == "chat"
                and int(summary["invalid"]) == 0
            )
        else:
            passed = (
                summary.get("status") == "success"
                and summary.get("scope") == "full"
                and summary.get("mode") == "chat"
                and int(summary["invalid"]) == 0
                and float(summary["accuracy"]) >= baseline_accuracy - args.tolerance
            )
        checks[backend] = {
            "accuracy": float(summary["accuracy"]),
            "invalid": int(summary["invalid"]),
            "scope": summary.get("scope"),
            "mode": summary.get("mode"),
            "passed": passed,
        }
    payload = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "baseline_backend": "triton",
        "baseline_accuracy": baseline_accuracy,
        "tolerance": args.tolerance,
        "checks": checks,
        "status": "success" if all(item["passed"] for item in checks.values()) else "failed",
    }
    if args.output:
        write_json_new(Path(args.output), payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "success" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replayable GSM8K evaluator for SGLang chat completions")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser("fetch", help="Explicitly download the official GSM8K test JSONL")
    fetch.add_argument("--output", required=True)
    fetch.add_argument("--expected-sha256")
    fetch.add_argument("--timeout", type=float, default=120.0)
    fetch.set_defaults(func=cmd_fetch)

    verify = subparsers.add_parser("verify", help="Verify a local GSM8K JSONL")
    verify.add_argument("--data-path", required=True)
    verify.add_argument("--expected-sha256")
    verify.set_defaults(func=cmd_verify)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate all non-few-shot GSM8K rows")
    evaluate.add_argument("--data-path", required=True)
    evaluate.add_argument("--base-url", default="http://127.0.0.1:30100")
    evaluate.add_argument("--backend", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--model-revision", required=True)
    evaluate.add_argument("--mode", choices=("chat", "completion"), default="chat")
    evaluate.add_argument("--output-jsonl", required=True)
    evaluate.add_argument("--summary", required=True)
    evaluate.add_argument("--concurrency", type=int, default=64)
    evaluate.add_argument("--max-tokens", type=int, default=2048)
    evaluate.add_argument("--seed", type=int, default=20260720)
    evaluate.add_argument("--timeout", type=float, default=600.0)
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--expected-dataset-rows", type=int, default=1319)
    evaluate.add_argument("--expected-total", type=int, default=1314)
    evaluate.add_argument("--expected-dataset-sha256", required=True)
    evaluate.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Diagnostic only: omit chat_template_kwargs enable_thinking=true in chat mode.",
    )
    evaluate.set_defaults(func=cmd_evaluate)

    aggregate = subparsers.add_parser("aggregate", help="Aggregate per-backend GSM8K summaries")
    aggregate.add_argument("--artifact-root", required=True)
    aggregate.add_argument("--campaign", required=True)
    aggregate.add_argument("--output")
    aggregate.add_argument("--tolerance", type=float, default=0.01)
    aggregate.set_defaults(func=cmd_aggregate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
