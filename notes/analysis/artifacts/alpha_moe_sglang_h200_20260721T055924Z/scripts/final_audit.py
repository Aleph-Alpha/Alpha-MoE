#!/usr/bin/env python3
"""Fail-closed final audit for the Alpha-MoE SGLang H200 replay bundle."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


EXPECTED_IDENTITIES = {
    "alpha_moe": "0fbed62bdda3702fd5d4b8c497e68746f0304c3a",
    "sglang_base": "9325f94534e820be725fc5fb036258afaf12f6ea",
    "sglang_pr": "883454397186d15dbca0931d7c42733f7facfc8d",
    "sglang_current": "247b633718da744f6eb9769439a13124d113a72e",
    "model_revision": "1a28d48a94e799860201879be67616b9e21c4bd2",
    "current_image": "sha256:d7d640d02c9dec9f47d8a353c17c6f8db55c74d5c567150f8f0ba06eda585c70",
    "base_image": "sha256:579dbf86345a4d3d8a6b9835f39bf70ab8f980212d706193643cb959324c4d6e",
    "pr_original_image": "sha256:1f5411bbeae47a22235b1509f198e338f4de666e45faa637c65b7f8d9b5c036a",
    "pr_image": "sha256:bc19cef2e9e971120219b81cb5a90b13b79480b9732bdc0bf97eb4364ac95f1e",
}


def artifact_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_json(path: Path, value: Any) -> None:
    text = canonical_json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8", newline="\n")


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def file_hashes(root: Path, paths: list[str]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in paths:
        path = root / relative
        hashes[relative] = sha256_file(path) if path.is_file() else "MISSING"
    return hashes


def audit_manifest(root: Path, manifest: dict[str, Any], errors: list[str]) -> None:
    manifest_path = root / "manifest.json"
    hash_path = root / "manifest.sha256"
    require(hash_path.is_file(), "missing manifest.sha256", errors)
    if hash_path.is_file():
        expected = hash_path.read_text(encoding="utf-8").split()[0]
        require(
            expected == sha256_file(manifest_path),
            "manifest.sha256 does not match manifest.json",
            errors,
        )
    require(manifest.get("status") == "sealed", "manifest is not sealed", errors)
    inventory = manifest.get("input_inventory", [])
    for row in inventory:
        path = root / row["path"]
        require(path.is_file(), f"manifest inventory missing {row['path']}", errors)
        if path.is_file():
            require(
                path.stat().st_size == row["bytes"],
                f"inventory byte size changed for {row['path']}",
                errors,
            )
            require(
                sha256_file(path) == row["sha256"],
                f"inventory SHA-256 changed for {row['path']}",
                errors,
            )
    digest_data = "".join(
        f"{row['sha256']}  {row['bytes']}  {row['path']}\n" for row in inventory
    ).encode("utf-8")
    require(
        hashlib.sha256(digest_data).hexdigest()
        == manifest.get("input_inventory_sha256"),
        "manifest input inventory digest mismatch",
        errors,
    )


def audit_identities(root: Path, manifest: dict[str, Any], errors: list[str]) -> None:
    source = manifest["source_identities"]
    campaign = load_json(root / "inputs" / "serving_campaign.json")
    require(
        source["alpha_moe"]["commit"] == EXPECTED_IDENTITIES["alpha_moe"],
        "Alpha-MoE commit mismatch",
        errors,
    )
    require(
        source["sglang"]["reproduction_base"] == EXPECTED_IDENTITIES["sglang_base"],
        "SGLang reproduction base mismatch",
        errors,
    )
    require(
        source["sglang"]["pr_head"] == EXPECTED_IDENTITIES["sglang_pr"],
        "SGLang PR head mismatch",
        errors,
    )
    require(
        source["sglang"]["port_target"] == EXPECTED_IDENTITIES["sglang_current"],
        "current SGLang commit mismatch",
        errors,
    )
    require(
        campaign["model"]["revision"] == EXPECTED_IDENTITIES["model_revision"],
        "model revision mismatch",
        errors,
    )
    require(
        campaign["image"]["id"] == EXPECTED_IDENTITIES["current_image"],
        "current image ID mismatch",
        errors,
    )
    require(
        campaign["server"]["cuda_graph_policy"]["full_decode_graph"] == "enabled",
        "full decode CUDA Graph was not fixed enabled",
        errors,
    )
    require(
        campaign["server"]["cuda_graph_policy"]["piecewise_prefill_graph"]
        == "auto_disabled_by_model",
        "piecewise CUDA Graph policy mismatch",
        errors,
    )
    require(
        len(campaign["host"]["gpu_uuids"]) == 4
        and len(set(campaign["host"]["gpu_uuids"])) == 4,
        "TP4 GPU UUID identity is incomplete",
        errors,
    )


def audit_pr_packaging_recovery(root: Path, errors: list[str]) -> None:
    recovery = load_json(root / "inputs" / "pr_serving_recovery.json")
    require(
        recovery.get("status") == "success",
        "PR packaging recovery is not successful",
        errors,
    )
    require(
        recovery.get("original_image") == EXPECTED_IDENTITIES["pr_original_image"],
        "faithful PR image identity mismatch",
        errors,
    )
    require(
        recovery.get("repaired_image") == EXPECTED_IDENTITIES["pr_image"],
        "measured PR image identity mismatch",
        errors,
    )
    for relative in (
        recovery.get("original_failure", {}).get("campaign_status_path"),
        recovery.get("original_failure", {}).get("server_log_path"),
        recovery.get("repair", {}).get("dockerfile"),
        recovery.get("repair", {}).get("build_status_path"),
    ):
        require(
            isinstance(relative, str) and (root / relative).is_file(),
            f"missing PR packaging recovery evidence {relative!r}",
            errors,
        )
    build = load_json(root / recovery["repair"]["build_status_path"])
    require(
        build.get("status") == "success"
        and build.get("base_image") == EXPECTED_IDENTITIES["pr_original_image"]
        and build.get("image_id") == EXPECTED_IDENTITIES["pr_image"],
        "PR packaging shim build identity mismatch",
        errors,
    )


def audit_serving(root: Path, errors: list[str]) -> None:
    current = load_json(root / "aggregates" / "serving" / "current_summary.json")
    pr = load_json(
        root / "aggregates" / "serving" / "pr_reproduction_summary.json"
    )
    require(current["status"] == "success", "current Serving is incomplete", errors)
    require(
        current["successful_cells"] == current["expected_cells"] == 25,
        "current Serving does not contain 25/25 cells",
        errors,
    )
    require(
        current["successful_repeats"] == current["expected_repeats"] == 75,
        "current Serving does not contain exactly 75 valid repeats",
        errors,
    )
    require(
        all(
            cell["status"] == "success"
            and cell["valid_repeats"] == cell["expected_repeats"] == 3
            for cell in current["cells"]
        ),
        "one or more current Serving cells are not 3/3",
        errors,
    )
    require(pr["status"] == "success", "PR Serving replay is incomplete", errors)
    require(
        pr["successful_cells"] == pr["expected_cells"] == 10,
        "PR Serving replay does not contain 10/10 cells",
        errors,
    )
    require(
        pr["successful_repeats"] == pr["expected_repeats"] == 30,
        "PR Serving replay does not contain exactly 30 valid repeats",
        errors,
    )
    require(
        all(
            cell["status"] == "success"
            and cell["valid_repeats"] == cell["expected_repeats"] == 3
            for cell in pr["cells"]
        ),
        "one or more PR Serving cells are not 3/3",
        errors,
    )


def audit_runtime_identity(root: Path, errors: list[str]) -> None:
    identity = load_json(root / "aggregates" / "runtime_identity.json")
    require(
        identity.get("status") == "success",
        "runtime identity aggregate is incomplete",
        errors,
    )
    current = identity.get("current", {})
    require(
        current.get("status") == "success"
        and len(current.get("backends", [])) == 5
        and all(row.get("status") == "success" for row in current["backends"]),
        "current runtime/image/backend/GPU identity failed",
        errors,
    )
    pr = identity.get("pr_reproduction", {})
    require(
        pr.get("status") == "success"
        and len(pr.get("backends", [])) == 2
        and all(row.get("status") == "success" for row in pr["backends"]),
        "PR runtime/image/backend/GPU identity failed",
        errors,
    )
    for section in (current, pr):
        for key in ("campaign_status_path", "preflight_status_path"):
            require(
                (root / section[key]).is_file(),
                f"missing runtime evidence {section[key]}",
                errors,
            )
        for backend in section["backends"]:
            for key in (
                "identity_path",
                "backend_status_path",
            ):
                require(
                    (root / backend[key]).is_file(),
                    f"missing runtime evidence {backend[key]}",
                    errors,
                )
            if "resolution_path" in backend:
                require(
                    (root / backend["resolution_path"]).is_file(),
                    f"missing backend resolution evidence {backend['resolution_path']}",
                    errors,
                )


def audit_correctness(root: Path, errors: list[str]) -> None:
    correctness = load_json(root / "aggregates" / "correctness.json")
    require(
        correctness["status"] == "success",
        "current correctness aggregate is incomplete",
        errors,
    )
    require(
        len(correctness["token_alignment"]) == 5
        and all(
            row["status"] == "success"
            and row["scope"] == "full"
            and row["success_count"] == row["prompt_count"]
            and row["compare_status"] in {"baseline", "success"}
            and row["raw_consistent"] is True
            and (root / row["raw_path"]).is_file()
            for row in correctness["token_alignment"]
        ),
        "token alignment gate failed for one or more current backends",
        errors,
    )
    require(
        len(correctness["gsm8k"]) == 5
        and all(
            row["status"] == "success"
            and row["scope"] == "full"
            and row["invalid"] == 0
            and row["request_failures"] == 0
            and row["gate_pass"] is True
            and row["raw_consistent"] is True
            and (root / row["raw_path"]).is_file()
            for row in correctness["gsm8k"]
        ),
        "GSM8K gate failed for one or more current backends",
        errors,
    )
    require(
        len(correctness["kernel"]) == 5
        and all(
            row["status"] in {"reference", "success"}
            and row["correctness_passed"] == row["correctness_total"] == 40
            and row["atol"] == 0.02
            and row["rtol"] == 0.1
            for row in correctness["kernel"]
        ),
        "kernel correctness gate failed",
        errors,
    )
    recovery = correctness["token_alignment_recovery"]
    attempts = [
        recovery.get("attempt_01", {}),
        recovery.get("attempt_02", {}),
    ]
    final = recovery.get("final_corpus", {})
    final_prompts = root / final.get("prompts_path", "")
    final_prompt_payload = load_json(final_prompts) if final_prompts.is_file() else {}
    require(
        recovery.get("status") == "fixed_before_final_recovery_run"
        and all(
            (root / attempt.get("prompts_path", "")).is_file()
            and sha256_file(root / attempt["prompts_path"])
            == attempt.get("prompts_sha256")
            and all(
                (root / path).is_file()
                for path in attempt.get("evidence_paths", [])
            )
            for attempt in attempts
        )
        and final_prompts.is_file()
        and sha256_file(final_prompts) == final.get("prompts_sha256")
        and final.get("temperature") == 0.0
        and final.get("token_id_policy") == "server-returned token IDs only"
        and len(final_prompt_payload.get("prompts", [])) == final.get("prompt_count") == 7
        and final_prompt_payload.get("sampling", {}).get("temperature") == 0.0
        and all(
            row["prompt_count"] == final.get("prompt_count")
            for row in correctness["token_alignment"]
        ),
        "token-alignment recovery evidence is incomplete or inconsistent",
        errors,
    )
    pr = correctness["pr_upstream_correctness"]
    require(
        pr.get("reproduced")
        and pr.get("status") == "failed"
        and pr.get("passed") == 4367
        and pr.get("total") == 4368
        and pr.get("failed") == 1,
        "original PR correctness negative result does not match 4367/4368",
        errors,
    )


def audit_microbench(root: Path, errors: list[str]) -> None:
    summary = load_json(root / "aggregates" / "microbench_summary.json")
    require(summary["status"] == "success", "microbenchmark summary incomplete", errors)
    require(
        summary["evaluated_order"]
        == [
            "alpha_moe_original",
            "c01_prefill_stage3",
            "c02_prefill_stage5",
            "c03_prefill_bn64_wn4",
        ],
        "microbenchmark evaluation order mismatch",
        errors,
    )
    require(
        summary["stop_reason"] == "three_consecutive_non_frontier"
        and summary["consecutive_non_frontier"] == 3,
        "optimization stop rule mismatch",
        errors,
    )
    require(
        all(
            row["status"] == "success"
            and row["correctness_passed"] == row["correctness_total"] == 40
            and row["cell_count"] == 40
            and row["repeats_per_cell"] == 3
            and row["raw_to_aggregate_match"] is True
            and row["raw_environment_rows"] == 1
            and row["raw_correctness_rows"] == 40
            and row["raw_microbenchmark_rows"] == 240
            and (root / row["raw_path"]).is_file()
            for row in summary["rows"]
        ),
        "candidate microbenchmark repeat or correctness counts are invalid",
        errors,
    )
    require(
        summary["evidence_frontier"] == ["alpha_moe_original"],
        "evidence frontier no longer matches the recorded negative optimization result",
        errors,
    )
    perf = load_json(
        root / "aggregates" / "pr_reproduction" / "performance_summary.json"
    )
    require(
        perf["status"] == "success"
        and perf["correctness_rows"] == perf["correctness_passed"] == 36
        and perf["microbenchmark_rows"] == 216
        and perf["cell_count"] == 72
        and all(row["repeat_count"] == 3 for row in perf["cell_rows"]),
        "PR CUDA-event performance reproduction is incomplete",
        errors,
    )


def audit_reports(root: Path, manifest: dict[str, Any], errors: list[str]) -> None:
    markdown_path = root / "reports" / "report.md"
    html_path = root / "reports" / "report.html"
    require(markdown_path.is_file(), "missing Markdown report", errors)
    require(html_path.is_file(), "missing HTML report", errors)
    if markdown_path.is_file():
        markdown = markdown_path.read_text(encoding="utf-8")
        require(
            "](../raw/" in markdown,
            "Markdown report has no clickable relative raw links",
            errors,
        )
        for absolute in manifest["absolute_paths"].values():
            require(
                absolute in markdown,
                f"Markdown report omits absolute artifact root {absolute}",
                errors,
            )
    if html_path.is_file():
        html_text = html_path.read_text(encoding="utf-8")
        require(
            "sortTable" in html_text and "<table" in html_text,
            "HTML report is not sortable",
            errors,
        )
        require(
            'href="../raw/' in html_text,
            "HTML report has no clickable relative raw links",
            errors,
        )
        for absolute in manifest["absolute_paths"].values():
            require(
                absolute in html_text,
                f"HTML report omits absolute artifact root {absolute}",
                errors,
            )


def audit_release(root: Path, errors: list[str]) -> None:
    campaign = load_json(root / "inputs" / "serving_campaign.json")
    release = load_json(root / "raw" / "fleet" / "final_release.json")
    expected = set(campaign["host"]["lease_ids"])
    released = {
        str(row.get("lease_id"))
        for row in release.get("leases", [])
        if row.get("status") == "released"
    }
    require(
        release.get("status") == "success" and released == expected,
        "not all campaign GPU leases have safe release evidence",
        errors,
    )


def audit_idempotence(
    root: Path, manifest: dict[str, Any], errors: list[str]
) -> dict[str, Any]:
    generated = list(manifest["generated_outputs"]) + [
        "manifest.json",
        "manifest.sha256",
    ]
    before = file_hashes(root, generated)
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "regenerate.py"),
            "--manifest",
            str(root / "manifest.json"),
        ],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    require(
        completed.returncode == 0,
        f"regenerate.py failed during idempotence audit: {completed.stdout}",
        errors,
    )
    after = file_hashes(root, generated)
    changed = sorted(path for path in generated if before.get(path) != after.get(path))
    require(not changed, f"regeneration changed sealed outputs: {changed}", errors)
    return {
        "command": [
            sys.executable,
            "scripts/regenerate.py",
            "--manifest",
            "manifest.json",
        ],
        "exit_code": completed.returncode,
        "changed_outputs": changed,
    }


def main() -> int:
    root = artifact_root()
    errors: list[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        print(json.dumps({"status": "failed", "errors": ["missing manifest.json"]}))
        return 1
    manifest = load_json(manifest_path)
    audit_manifest(root, manifest, errors)
    audit_identities(root, manifest, errors)
    audit_pr_packaging_recovery(root, errors)
    audit_serving(root, errors)
    audit_runtime_identity(root, errors)
    audit_correctness(root, errors)
    audit_microbench(root, errors)
    audit_reports(root, manifest, errors)
    audit_release(root, errors)
    idempotence = audit_idempotence(root, manifest, errors)
    result = {
        "schema_version": 1,
        "status": "success" if not errors else "failed",
        "campaign_id": manifest.get("campaign_id"),
        "manifest_sha256": sha256_file(manifest_path),
        "checks": {
            "manifest_and_inventory": "success" if not errors else "see errors",
            "identities": "checked",
            "current_serving_cells": 25,
            "current_serving_repeats": 75,
            "pr_serving_cells": 10,
            "pr_serving_repeats": 30,
            "gsm8k_backends": 5,
            "token_alignment_backends": 5,
            "leases_released": 4,
            "regeneration_idempotence": idempotence,
        },
        "errors": errors,
    }
    write_json(root / "reports" / "final_audit.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
