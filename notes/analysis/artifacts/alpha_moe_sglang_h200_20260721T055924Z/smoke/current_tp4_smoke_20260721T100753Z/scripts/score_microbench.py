#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable


BACKENDS = ("triton", "alpha_moe")
BASELINE_ID = "alpha_moe_original"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score Alpha-MoE candidate results")
    parser.add_argument("--artifact-root", required=True)
    return parser.parse_args()


def geomean(values: Iterable[float]) -> float:
    values = list(values)
    if not values or any(value <= 0 or not math.isfinite(value) for value in values):
        raise ValueError(f"Invalid geomean inputs: {values}")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def raw_path_for(artifact_root: Path, candidate_id: str) -> Path:
    return artifact_root / "raw" / f"{candidate_id}_microbench.jsonl"


def cell_key(row: dict) -> tuple[int, float]:
    return int(row["m"]), float(row["balancedness"])


def summarize_candidate(
    artifact_root: Path,
    candidate_id: str,
    m_values: list[int],
    balancedness_values: list[float],
) -> dict:
    raw_path = raw_path_for(artifact_root, candidate_id)
    rows = read_jsonl(raw_path)
    expected_cells = {
        (m, balancedness)
        for m in m_values
        for balancedness in balancedness_values
    }

    correctness_rows = [
        row for row in rows if row.get("record_type") == "correctness"
    ]
    correctness = {cell_key(row): bool(row["passed"]) for row in correctness_rows}
    duplicate_correctness = len(correctness_rows) != len(correctness)

    measurements: dict[tuple[str, int, float], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("record_type") != "microbenchmark":
            continue
        measurements[
            (str(row["backend"]), int(row["m"]), float(row["balancedness"]))
        ].append(float(row["latency_us"]))

    cells: dict[str, dict] = {}
    repeat_errors = []
    for backend in BACKENDS:
        for m, balancedness in sorted(expected_cells):
            key = (backend, m, balancedness)
            values = measurements.get(key, [])
            if len(values) != 3:
                repeat_errors.append(
                    {
                        "backend": backend,
                        "m": m,
                        "balancedness": balancedness,
                        "actual": len(values),
                        "expected": 3,
                    }
                )
                continue
            mean = statistics.mean(values)
            sample_std = statistics.stdev(values)
            cv = sample_std / mean
            cells[f"{backend}|{m}|{balancedness:.1f}"] = {
                "backend": backend,
                "m": m,
                "balancedness": balancedness,
                "repeats_us": values,
                "mean_us": mean,
                "sample_std_us": sample_std,
                "cv": cv,
            }

    complete = (
        set(correctness) == expected_cells
        and not duplicate_correctness
        and not repeat_errors
    )
    correctness_pass = complete and all(correctness.values())

    return {
        "candidate_id": candidate_id,
        "raw_path": raw_path.relative_to(artifact_root).as_posix(),
        "complete": complete,
        "correctness_pass": correctness_pass,
        "correctness_passed": sum(correctness.values()),
        "correctness_total": len(correctness),
        "duplicate_correctness": duplicate_correctness,
        "repeat_errors": repeat_errors,
        "cells": cells,
    }


def get_cell(summary: dict, backend: str, m: int, balancedness: float) -> dict:
    return summary["cells"][f"{backend}|{m}|{balancedness:.1f}"]


def slot_metrics(summary: dict, slots: dict[str, list[int]], balancedness: list[float]) -> dict:
    metrics = {}
    for slot, m_values in slots.items():
        alpha_values = [
            get_cell(summary, "alpha_moe", m, routing)["mean_us"]
            for m in m_values
            for routing in balancedness
        ]
        triton_values = [
            get_cell(summary, "triton", m, routing)["mean_us"]
            for m in m_values
            for routing in balancedness
        ]
        metrics[slot] = {
            "alpha_moe_geomean_latency_us": geomean(alpha_values),
            "triton_geomean_latency_us": geomean(triton_values),
            "triton_over_alpha_speedup": geomean(triton_values)
            / geomean(alpha_values),
            "cell_count": len(alpha_values),
        }
    return metrics


def compare_slot(
    candidate: dict,
    incumbent: dict,
    m_values: list[int],
    balancedness_values: list[float],
    policy: dict,
    mutated_m_values: set[int],
) -> dict:
    active = []
    active_mutated = []
    supporting = []
    regressions = []
    silent = []
    candidate_active_means = []
    incumbent_active_means = []

    for m in m_values:
        for balancedness in balancedness_values:
            candidate_cell = get_cell(candidate, "alpha_moe", m, balancedness)
            incumbent_cell = get_cell(incumbent, "alpha_moe", m, balancedness)
            if (
                candidate_cell["cv"] > policy["silent_cell_cv_threshold"]
                or incumbent_cell["cv"] > policy["silent_cell_cv_threshold"]
            ):
                silent.append({"m": m, "balancedness": balancedness})
                continue

            active.append({"m": m, "balancedness": balancedness})
            candidate_active_means.append(candidate_cell["mean_us"])
            incumbent_active_means.append(incumbent_cell["mean_us"])
            if m not in mutated_m_values:
                continue
            active_mutated.append({"m": m, "balancedness": balancedness})
            improvement = (
                incumbent_cell["mean_us"] - candidate_cell["mean_us"]
            ) / incumbent_cell["mean_us"]
            regression = -improvement
            max_cv = max(candidate_cell["cv"], incumbent_cell["cv"])
            strict_improvement_dominance = max(
                candidate_cell["repeats_us"]
            ) < min(incumbent_cell["repeats_us"])
            strict_regression_dominance = min(
                candidate_cell["repeats_us"]
            ) > max(incumbent_cell["repeats_us"])

            supports = (
                improvement >= policy["minimum_mean_improvement"]
                and (
                    strict_improvement_dominance
                    or (
                        improvement
                        >= policy["minimum_effect_for_repeat_overlap_path"]
                        and improvement
                        >= policy["effect_to_cv_multiplier"] * max_cv
                    )
                )
            )
            regresses = (
                regression >= policy["cell_regression_threshold"]
                and (
                    strict_regression_dominance
                    or regression >= policy["effect_to_cv_multiplier"] * max_cv
                )
            )
            evidence = {
                "m": m,
                "balancedness": balancedness,
                "improvement": improvement,
                "candidate_cv": candidate_cell["cv"],
                "incumbent_cv": incumbent_cell["cv"],
                "strict_repeat_dominance": strict_improvement_dominance,
            }
            if supports:
                supporting.append(evidence)
            if regresses:
                regressions.append(evidence)

    active_improvement = (
        geomean(incumbent_active_means) - geomean(candidate_active_means)
    ) / geomean(incumbent_active_means)
    required_support = math.ceil(len(active_mutated) / 2)
    has_large_single_cell = any(
        cell["improvement"] >= policy["minimum_effect_for_single_cell_refresh"]
        for cell in supporting
    )
    refresh = (
        bool(active_mutated)
        and
        active_improvement >= policy["minimum_slot_geomean_improvement"]
        and (len(supporting) >= required_support or has_large_single_cell)
        and not regressions
    )
    return {
        "incumbent_id": incumbent["candidate_id"],
        "active_cell_count": len(active),
        "active_mutated_cell_count": len(active_mutated),
        "silent_cells": silent,
        "active_geomean_improvement": active_improvement,
        "supporting_cells": supporting,
        "supporting_cell_count": len(supporting),
        "required_supporting_cell_count": required_support,
        "regression_cells": regressions,
        "refresh": refresh,
    }


def pareto_frontier(valid: list[dict], objective_names: list[str]) -> list[str]:
    frontier = []
    for candidate in valid:
        candidate_metrics = candidate["metrics"]
        dominated = False
        for other in valid:
            if other["candidate_id"] == candidate["candidate_id"]:
                continue
            other_metrics = other["metrics"]
            no_worse = all(
                other_metrics[name]["alpha_moe_geomean_latency_us"]
                <= candidate_metrics[name]["alpha_moe_geomean_latency_us"]
                for name in objective_names
            )
            strictly_better = any(
                other_metrics[name]["alpha_moe_geomean_latency_us"]
                < candidate_metrics[name]["alpha_moe_geomean_latency_us"]
                for name in objective_names
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate["candidate_id"])
    return frontier


def main() -> int:
    args = parse_args()
    artifact_root = Path(args.artifact_root).resolve()
    search_plan = json.loads(
        (artifact_root / "search_plan.json").read_text(encoding="utf-8")
    )
    balancedness = [float(value) for value in search_plan["routing_balancedness"]]
    slots = {
        "decode_small": [int(value) for value in search_plan["m_values"]["decode_small"]],
        "prefill_large": [
            int(value) for value in search_plan["m_values"]["prefill_large"]
        ],
        "all": [int(value) for value in search_plan["m_values"]["all"]],
    }
    objective_names = ["decode_small", "prefill_large", "all"]
    policy = search_plan["optimization_review"]["refresh_evidence_policy"]
    schedule = [
        planned["id"]
        for planned in search_plan["optimization_review"]["candidate_schedule"]
    ]
    mutated_m_by_id = {
        planned["id"]: {int(value) for value in planned["mutations"]}
        for planned in search_plan["optimization_review"]["candidate_schedule"]
    }

    available_ids = [BASELINE_ID] + [
        candidate_id
        for candidate_id in schedule
        if raw_path_for(artifact_root, candidate_id).is_file()
    ]
    summaries = {}
    evaluated = []
    evidence_frontier_ids = [BASELINE_ID]
    consecutive_non_frontier = 0
    stop_reason = None

    for candidate_id in available_ids:
        summary = summarize_candidate(
            artifact_root,
            candidate_id,
            slots["all"],
            balancedness,
        )
        if summary["complete"]:
            summary["metrics"] = slot_metrics(summary, slots, balancedness)

        if candidate_id == BASELINE_ID:
            summary["refresh"] = True
            summary["refresh_slots"] = []
            summary["slot_comparisons"] = {}
            if not summary["correctness_pass"]:
                raise RuntimeError("Immutable baseline is incomplete or incorrect.")
        elif not summary["complete"] or not summary["correctness_pass"]:
            summary["refresh"] = False
            summary["refresh_slots"] = []
            summary["slot_comparisons"] = {}
            consecutive_non_frontier += 1
        else:
            comparisons = {}
            refresh_slots = []
            for slot in objective_names:
                incumbent_id = min(
                    evidence_frontier_ids,
                    key=lambda prior_id: summaries[prior_id]["metrics"][slot][
                        "alpha_moe_geomean_latency_us"
                    ],
                )
                comparison = compare_slot(
                    summary,
                    summaries[incumbent_id],
                    slots[slot],
                    balancedness,
                    policy,
                    mutated_m_by_id[candidate_id],
                )
                comparisons[slot] = comparison
                if comparison["refresh"]:
                    refresh_slots.append(slot)

            no_other_slot_regression = all(
                not comparison["regression_cells"]
                and comparison["active_geomean_improvement"]
                > -policy["slot_regression_threshold"]
                for comparison in comparisons.values()
            )
            summary["slot_comparisons"] = comparisons
            summary["refresh_slots"] = refresh_slots
            summary["refresh"] = bool(refresh_slots) and no_other_slot_regression
            if summary["refresh"]:
                evidence_frontier_ids.append(candidate_id)
                consecutive_non_frontier = 0
            else:
                consecutive_non_frontier += 1

        summary["consecutive_non_frontier_after"] = consecutive_non_frontier
        summaries[candidate_id] = summary
        evaluated.append(summary)

        if (
            candidate_id != BASELINE_ID
            and consecutive_non_frontier
            >= search_plan["stop_rule"]["consecutive_non_frontier_limit"]
        ):
            stop_reason = "three_consecutive_non_frontier"
            break

    valid = [candidate for candidate in evaluated if candidate["correctness_pass"]]
    pure_frontier = pareto_frontier(valid, objective_names)
    ranking = {
        slot: [
            candidate["candidate_id"]
            for candidate in sorted(
                valid,
                key=lambda item: item["metrics"][slot][
                    "alpha_moe_geomean_latency_us"
                ],
            )
        ]
        for slot in objective_names
    }
    optimized_ranking = {
        slot: [
            candidate_id
            for candidate_id in ranked
            if candidate_id != BASELINE_ID
        ]
        for slot, ranked in ranking.items()
    }
    selection_slots = [
        ("all", "alpha_moe_all_m"),
        ("decode_small", "alpha_moe_decode"),
        ("prefill_large", "alpha_moe_prefill"),
    ]
    selected_ids: set[str] = set()
    final_selection = {}
    for slot, backend_id in selection_slots:
        candidate_id = next(
            (
                ranked_id
                for ranked_id in optimized_ranking[slot]
                if ranked_id not in selected_ids
            ),
            None,
        )
        final_selection[backend_id] = {
            "slot": slot,
            "candidate_id": candidate_id,
            "status": "selected" if candidate_id is not None else "incomplete",
        }
        if candidate_id is not None:
            selected_ids.add(candidate_id)

    aggregate_dir = artifact_root / "aggregates" / "microbench"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    for candidate in evaluated:
        output = aggregate_dir / f"{candidate['candidate_id']}.json"
        output.write_text(
            json.dumps(candidate, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    frontier_payload = {
        "schema_version": 1,
        "evaluated_order": [
            candidate["candidate_id"] for candidate in evaluated
        ],
        "evidence_frontier": evidence_frontier_ids,
        "pure_metric_pareto_frontier": pure_frontier,
        "ranking": ranking,
        "optimized_candidate_ranking": optimized_ranking,
        "final_selection": final_selection,
        "selection_warning": "Selection ranks complete correct candidates by raw slot geomean. No optimized candidate met the stricter evidence-frontier refresh gate.",
        "consecutive_non_frontier": consecutive_non_frontier,
        "stop_reason": stop_reason,
    }
    (aggregate_dir / "frontier.json").write_text(
        json.dumps(frontier_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(frontier_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
