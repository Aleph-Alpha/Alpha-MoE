#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def canonical_json(payload: object) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_exact(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Refusing to overwrite non-identical file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate preregistered Alpha-MoE configs")
    parser.add_argument("--artifact-root", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    artifact_root = Path(args.artifact_root).resolve()
    search_plan_path = artifact_root / "search_plan.json"
    original_path = (
        artifact_root / "inputs" / "moe_jit_512_256_2048_original.json"
    )
    output_dir = artifact_root / "candidates"

    search_plan = json.loads(search_plan_path.read_text(encoding="utf-8"))
    original = json.loads(original_path.read_text(encoding="utf-8"))
    original_canonical = canonical_json(original)

    manifest_candidates = []
    for planned in search_plan["optimization_review"]["candidate_schedule"]:
        candidate_id = planned["id"]
        candidate = json.loads(json.dumps(original))
        for token_count, values in planned["mutations"].items():
            block_m, block_n, warp_n, stages = values
            candidate[token_count] = {
                "block_m": block_m,
                "block_n": block_n,
                "warp_n": warp_n,
                "stages": stages,
            }

        candidate_content = canonical_json(candidate)
        config_relative = Path("candidates") / f"{candidate_id}.json"
        diff_relative = Path("candidates") / f"{candidate_id}.diff"
        config_path = artifact_root / config_relative
        diff_path = artifact_root / diff_relative

        diff = "".join(
            difflib.unified_diff(
                original_canonical.decode("utf-8").splitlines(keepends=True),
                candidate_content.decode("utf-8").splitlines(keepends=True),
                fromfile="inputs/moe_jit_512_256_2048_original.json",
                tofile=config_relative.as_posix(),
            )
        ).encode("utf-8")
        write_exact(config_path, candidate_content)
        write_exact(diff_path, diff)

        manifest_candidates.append(
            {
                "id": candidate_id,
                "hypothesis": planned["hypothesis"],
                "mutations": planned["mutations"],
                "config_path": config_relative.as_posix(),
                "config_sha256": sha256_bytes(candidate_content),
                "diff_path": diff_relative.as_posix(),
                "diff_sha256": sha256_bytes(diff),
            }
        )

    manifest = {
        "schema_version": 1,
        "source_config": "inputs/moe_jit_512_256_2048_original.json",
        "source_config_sha256": sha256_bytes(original_path.read_bytes()),
        "search_plan": "search_plan.json",
        "search_plan_sha256": sha256_bytes(search_plan_path.read_bytes()),
        "candidates": manifest_candidates,
    }
    write_exact(output_dir / "manifest.json", canonical_json(manifest))
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
