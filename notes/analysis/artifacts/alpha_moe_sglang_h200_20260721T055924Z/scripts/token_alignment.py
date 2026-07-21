#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CAMPAIGN_SERVER_TOKEN_METHODS = {
    "server_output_ids",
    "server_output_token_logprobs",
    "server_completion_token_logprobs",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def write_jsonl_new(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("server returned non-object JSON")
    return parsed


def extract_text(response: dict[str, Any]) -> str:
    text = response.get("text")
    if isinstance(text, str):
        return text
    if isinstance(text, list) and text and isinstance(text[0], str):
        return text[0]
    if isinstance(response.get("output"), str):
        return str(response["output"])
    raise ValueError(f"cannot find generated text in response keys {sorted(response)}")


def _list_of_ints(value: Any) -> list[int] | None:
    if isinstance(value, list) and all(isinstance(item, int) for item in value):
        return list(value)
    return None


def _ids_from_logprob_rows(rows: Any) -> list[int] | None:
    if not isinstance(rows, list):
        return None
    token_ids: list[int] = []
    for row in rows:
        token_id: int | None = None
        if isinstance(row, dict):
            for key in ("token_id", "id", "token"):
                value = row.get(key)
                if isinstance(value, int):
                    token_id = value
                    break
        elif isinstance(row, (list, tuple)):
            if len(row) >= 2 and isinstance(row[1], int):
                token_id = row[1]
            else:
                ints = [item for item in row if isinstance(item, int)]
                if ints:
                    token_id = ints[-1]
        if token_id is None:
            return None
        token_ids.append(token_id)
    return token_ids


def server_token_ids(response: dict[str, Any]) -> tuple[list[int] | None, str | None]:
    ids = _list_of_ints(response.get("output_ids"))
    if ids is not None:
        return ids, "server_output_ids"
    meta = response.get("meta_info")
    search_roots = [response]
    if isinstance(meta, dict):
        search_roots.insert(0, meta)
    direct_keys = (
        "output_ids",
        "output_token_ids",
        "completion_token_ids",
        "generated_token_ids",
        "token_ids",
    )
    for root in search_roots:
        if not isinstance(root, dict):
            continue
        for key in direct_keys:
            ids = _list_of_ints(root.get(key))
            if ids is not None:
                return ids, f"server_{key}"
    for root in search_roots:
        if not isinstance(root, dict):
            continue
        for key in ("output_token_logprobs", "completion_token_logprobs"):
            ids = _ids_from_logprob_rows(root.get(key))
            if ids is not None:
                return ids, f"server_{key}"
    return None, None


def load_tokenizer(tokenizer_path: str | None) -> Any | None:
    if not tokenizer_path:
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore
    except Exception:
        return None
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def local_token_ids(tokenizer: Any | None, text: str) -> list[int] | None:
    if tokenizer is None:
        return None
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_payload(prompt: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "text": prompt["text"],
        "sampling_params": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": int(prompt["max_new_tokens"]),
            "sampling_seed": seed,
        },
        "stream": False,
        "return_logprob": True,
        "logprob_start_len": -1,
    }


def capture_prompt(
    prompt: dict[str, Any],
    *,
    backend: str,
    base_url: str,
    seed: int,
    tokenizer: Any | None,
    allow_local_tokenizer_fallback: bool,
    timeout: float,
) -> dict[str, Any]:
    payload = build_payload(prompt, seed=seed)
    started = utc_now()
    start_perf = time.perf_counter()
    try:
        response = post_json(base_url.rstrip("/") + "/generate", payload, timeout=timeout)
        output_text = extract_text(response)
        token_ids, method = server_token_ids(response)
        if token_ids is None and allow_local_tokenizer_fallback:
            token_ids = local_token_ids(tokenizer, output_text)
            method = "local_tokenizer_encode" if token_ids is not None else None
        status = "success" if token_ids is not None else "unsupported"
        error = (
            None
            if token_ids is not None
            else "no server token IDs; local tokenizer fallback is disabled unless explicitly opted in"
        )
    except Exception as exc:  # explicit raw failed record
        response = None
        output_text = ""
        token_ids = None
        method = None
        status = "failed"
        error = repr(exc)
    return {
        "record_type": "token_alignment_prompt",
        "backend": backend,
        "prompt_id": prompt["id"],
        "category": prompt.get("category"),
        "max_new_tokens": int(prompt["max_new_tokens"]),
        "sampling_seed": seed,
        "status": status,
        "output_text": output_text,
        "output_token_ids": token_ids,
        "token_id_method": method,
        "raw_response": response,
        "error": error,
        "started_at_utc": started,
        "elapsed_s": time.perf_counter() - start_perf,
    }


def summarize_capture(
    rows: list[dict[str, Any]],
    *,
    backend: str,
    prompts_path: Path,
    output_jsonl: Path,
    model: str,
    model_revision: str,
    requested_prompt_count: int,
    limit: int | None,
    sampling_seed: int,
    allow_local_tokenizer_fallback: bool,
) -> dict[str, Any]:
    failures = [row for row in rows if row["status"] != "success"]
    methods = sorted({row["token_id_method"] for row in rows if row.get("token_id_method")})
    campaign_server_methods_only = bool(rows) and set(methods).issubset(
        CAMPAIGN_SERVER_TOKEN_METHODS
    )
    return {
        "schema_version": 1,
        "record_type": "token_alignment_summary",
        "status": "success" if not failures and campaign_server_methods_only else "failed",
        "scope": "smoke" if limit is not None else "full",
        "backend": backend,
        "model": model,
        "model_revision": model_revision,
        "prompts_path": str(prompts_path),
        "prompts_sha256": sha256_file(prompts_path),
        "output_jsonl": str(output_jsonl),
        "created_at_utc": utc_now(),
        "requested_prompt_count": requested_prompt_count,
        "prompt_count": len(rows),
        "actual_prompt_count": len(rows),
        "limit": limit,
        "sampling_seed": sampling_seed,
        "success_count": len(rows) - len(failures),
        "failure_count": len(failures),
        "failed_prompt_ids": [row["prompt_id"] for row in failures],
        "token_id_methods": methods,
        "campaign_server_token_methods_allowed": sorted(CAMPAIGN_SERVER_TOKEN_METHODS),
        "campaign_server_token_methods_only": campaign_server_methods_only,
        "allow_local_tokenizer_fallback": allow_local_tokenizer_fallback,
    }


def cmd_run(args: argparse.Namespace) -> int:
    output_jsonl = Path(args.output_jsonl)
    summary_path = Path(args.summary)
    if output_jsonl.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite token-alignment output or summary")
    prompts_path = Path(args.prompts)
    prompts_sha256 = sha256_file(prompts_path)
    if (
        args.expected_prompts_sha256 is not None
        and prompts_sha256 != args.expected_prompts_sha256
    ):
        raise ValueError(
            f"prompt corpus SHA-256 {prompts_sha256} != "
            f"{args.expected_prompts_sha256}"
        )
    corpus = load_json(prompts_path)
    prompts = corpus.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompt corpus must contain a non-empty prompts list")
    requested_prompt_count = len(prompts)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >= 1")
        prompts = prompts[: args.limit]
    tokenizer = (
        load_tokenizer(args.tokenizer_path) if args.allow_local_tokenizer_fallback else None
    )
    rows = [
        capture_prompt(
            prompt,
            backend=args.backend,
            base_url=args.base_url,
            seed=args.seed,
            tokenizer=tokenizer,
            allow_local_tokenizer_fallback=args.allow_local_tokenizer_fallback,
            timeout=args.timeout,
        )
        for prompt in prompts
    ]
    write_jsonl_new(output_jsonl, rows)
    summary = summarize_capture(
        rows,
        backend=args.backend,
        prompts_path=prompts_path,
        output_jsonl=output_jsonl,
        model=args.model,
        model_revision=args.model_revision,
        requested_prompt_count=requested_prompt_count,
        limit=args.limit,
        sampling_seed=args.seed,
        allow_local_tokenizer_fallback=args.allow_local_tokenizer_fallback,
    )
    write_json_new(summary_path, summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "success" else 1


def indexed_success_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        prompt_id = str(row.get("prompt_id"))
        if prompt_id in indexed:
            raise ValueError(f"duplicate prompt_id {prompt_id!r} in {path}")
        indexed[prompt_id] = row
    return indexed


def compare_candidate(
    baseline_path: Path, candidate_path: Path
) -> dict[str, Any]:
    baseline = indexed_success_rows(baseline_path)
    candidate = indexed_success_rows(candidate_path)
    mismatches: list[dict[str, Any]] = []
    missing = sorted(set(baseline) - set(candidate))
    extra = sorted(set(candidate) - set(baseline))
    for prompt_id in sorted(set(baseline) & set(candidate)):
        base_row = baseline[prompt_id]
        cand_row = candidate[prompt_id]
        base_ids = base_row.get("output_token_ids")
        cand_ids = cand_row.get("output_token_ids")
        if not isinstance(base_ids, list) or not isinstance(cand_ids, list):
            mismatches.append(
                {
                    "prompt_id": prompt_id,
                    "reason": "missing_token_ids",
                    "baseline_status": base_row.get("status"),
                    "candidate_status": cand_row.get("status"),
                }
            )
        elif base_ids != cand_ids:
            mismatches.append(
                {
                    "prompt_id": prompt_id,
                    "reason": "token_id_mismatch",
                    "baseline_len": len(base_ids),
                    "candidate_len": len(cand_ids),
                    "first_mismatch_index": next(
                        (
                            i
                            for i, (left, right) in enumerate(zip(base_ids, cand_ids))
                            if left != right
                        ),
                        min(len(base_ids), len(cand_ids)),
                    ),
                }
            )
    return {
        "candidate_jsonl": str(candidate_path),
        "prompt_count": len(baseline),
        "missing_prompt_ids": missing,
        "extra_prompt_ids": extra,
        "mismatches": mismatches,
        "status": "success" if not missing and not extra and not mismatches else "failed",
    }


def cmd_compare(args: argparse.Namespace) -> int:
    output = Path(args.output_summary)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    baseline_path = Path(args.baseline_jsonl)
    comparisons = [
        compare_candidate(baseline_path, Path(candidate))
        for candidate in args.candidate_jsonl
    ]
    payload = {
        "schema_version": 1,
        "record_type": "token_alignment_compare",
        "created_at_utc": utc_now(),
        "baseline_jsonl": str(baseline_path),
        "comparisons": comparisons,
        "status": "success" if all(item["status"] == "success" for item in comparisons) else "failed",
    }
    write_json_new(output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "success" else 1


def cmd_aggregate(args: argparse.Namespace) -> int:
    artifact_root = Path(args.artifact_root)
    campaign = load_json(Path(args.campaign))
    baseline = artifact_root / "raw" / "current_serving" / "triton" / "token_alignment.jsonl"
    if not baseline.is_file():
        raise FileNotFoundError("missing triton token alignment baseline")
    baseline_summary = (
        artifact_root / "raw" / "current_serving" / "triton" / "token_alignment_summary.json"
    )
    if not baseline_summary.is_file():
        raise FileNotFoundError("missing triton token alignment summary")
    candidate_paths = []
    summary_paths = [baseline_summary]
    missing = []
    for backend in campaign["backends"]:
        backend_id = backend["id"]
        if backend_id == "triton":
            continue
        path = artifact_root / "raw" / "current_serving" / backend_id / "token_alignment.jsonl"
        summary_path = (
            artifact_root
            / "raw"
            / "current_serving"
            / backend_id
            / "token_alignment_summary.json"
        )
        if path.is_file() and summary_path.is_file():
            candidate_paths.append(path)
            summary_paths.append(summary_path)
        else:
            missing.append(backend_id)
    if missing:
        raise FileNotFoundError(f"missing token alignment artifacts for backends: {missing}")
    summaries = [load_json(path) for path in summary_paths]
    summary_failures = [
        summary.get("backend")
        for summary in summaries
        if summary.get("status") != "success" or summary.get("scope") != "full"
    ]
    comparisons = [compare_candidate(baseline, path) for path in candidate_paths]
    payload = {
        "schema_version": 1,
        "record_type": "token_alignment_aggregate",
        "created_at_utc": utc_now(),
        "baseline_jsonl": str(baseline),
        "comparisons": comparisons,
        "summary_failures": summary_failures,
        "status": "success"
        if comparisons
        and not summary_failures
        and all(item["status"] == "success" for item in comparisons)
        else "failed",
    }
    if args.output:
        write_json_new(Path(args.output), payload)
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "success" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic SGLang token alignment capture")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Capture one backend's prompt outputs")
    run.add_argument("--prompts", required=True)
    run.add_argument("--expected-prompts-sha256")
    run.add_argument("--base-url", default="http://127.0.0.1:30100")
    run.add_argument("--backend", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--model-revision", required=True)
    run.add_argument("--tokenizer-path")
    run.add_argument("--output-jsonl", required=True)
    run.add_argument("--summary", required=True)
    run.add_argument("--seed", type=int, default=20260720)
    run.add_argument("--timeout", type=float, default=600.0)
    run.add_argument("--limit", type=int)
    run.add_argument(
        "--allow-local-tokenizer-fallback",
        action="store_true",
        help="Diagnostic only: locally re-encode output text if server token IDs are absent.",
    )
    run.set_defaults(func=cmd_run)

    compare = subparsers.add_parser("compare", help="Compare candidates against a baseline JSONL")
    compare.add_argument("--baseline-jsonl", required=True)
    compare.add_argument("--candidate-jsonl", nargs="+", required=True)
    compare.add_argument("--output-summary", required=True)
    compare.set_defaults(func=cmd_compare)

    aggregate = subparsers.add_parser("aggregate", help="Compare all backend artifacts in a campaign")
    aggregate.add_argument("--artifact-root", required=True)
    aggregate.add_argument("--campaign", required=True)
    aggregate.add_argument("--output")
    aggregate.set_defaults(func=cmd_aggregate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
