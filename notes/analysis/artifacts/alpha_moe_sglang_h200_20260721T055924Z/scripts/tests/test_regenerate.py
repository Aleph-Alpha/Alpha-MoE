from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "regenerate.py"
SPEC = importlib.util.spec_from_file_location("regenerate", SCRIPT)
assert SPEC and SPEC.loader
regenerate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(regenerate)


class StatisticsTests(unittest.TestCase):
    def test_sample_statistics_use_three_raw_repeats(self) -> None:
        result = regenerate.sample_stats([1.0, 2.0, 3.0])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["mean"], 2.0)
        self.assertEqual(result["sample_std"], 1.0)
        self.assertEqual(result["cv"], 0.5)

    def test_speedup_respects_metric_direction(self) -> None:
        self.assertEqual(regenerate.direction_speedup(10.0, 5.0, "lower"), 2.0)
        self.assertEqual(regenerate.direction_speedup(10.0, 20.0, "higher"), 2.0)


class ReportRenderingTests(unittest.TestCase):
    def test_report_references_are_clickable(self) -> None:
        path = "raw/current_serving/triton/interactive/repeat_01/bench.jsonl"
        markdown = regenerate.report_reference(path, "markdown")
        html_reference = regenerate.report_reference(path, "html")
        rendered = regenerate.html_table(["Raw"], [[html_reference]], "evidence")

        self.assertEqual(
            markdown,
            "[raw](../raw/current_serving/triton/interactive/repeat_01/bench.jsonl)",
        )
        self.assertIn(
            '<a href="../raw/current_serving/triton/interactive/repeat_01/bench.jsonl">raw</a>',
            rendered,
        )


class StatusSelectionTests(unittest.TestCase):
    def test_latest_successful_attempt_wins_without_hiding_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "backend_status.json"
            path.write_text('{"status":"failed"}\n', encoding="utf-8")
            attempt = path.with_name("backend_status.attempt02.json")
            attempt.write_text(
                '{"status":"success","scope":"full"}\n', encoding="utf-8"
            )

            payload, selected = regenerate.select_status(
                path,
                lambda row: row.get("status") == "success"
                and row.get("scope") == "full",
            )

            self.assertEqual(payload["status"], "success")
            self.assertEqual(selected, attempt)
            self.assertTrue(path.is_file())


class ServingAggregationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.campaign = {
            "remote_artifact_root": "/remote/artifact",
            "local_artifact_root": r"C:\local\artifact",
            "serving": {"seed": 20260720, "warmup_repeats": 1},
        }
        self.workloads = {
            "regimes": [
                {
                    "name": "interactive",
                    "input_length": 64,
                    "output_length": 32,
                    "num_prompts": 4,
                    "max_concurrency": 1,
                    "request_rate": "inf",
                    "random_range_ratio": 1.0,
                    "primary_metric": "mean_ttft_ms",
                    "direction": "lower",
                }
            ]
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_repeat(self, backend: str, repeat: int, ttft: float) -> None:
        repeat_dir = (
            self.root
            / "raw"
            / "current_serving"
            / backend
            / "interactive"
            / f"repeat_{repeat:02d}"
        )
        repeat_dir.mkdir(parents=True)
        output_path = (
            f"/remote/artifact/raw/current_serving/{backend}/interactive/"
            f"repeat_{repeat:02d}/bench.jsonl"
        )
        argv = [
            "python3",
            "-m",
            "sglang.bench_serving",
            "--backend",
            "sglang",
            "--dataset-name",
            "random",
            "--num-prompts",
            "4",
            "--random-input-len",
            "64",
            "--random-output-len",
            "32",
            "--random-range-ratio",
            "1.0",
            "--request-rate",
            "inf",
            "--max-concurrency",
            "1",
            "--seed",
            "20260720",
            "--warmup-requests",
            "1",
            "--flush-cache",
            "--disable-tqdm",
            "--output-details",
            "--tokenize-prompt",
            "--output-file",
            output_path,
        ]
        (repeat_dir / "status.json").write_text(
            json.dumps(
                {
                    "status": "success",
                    "backend": backend,
                    "regime": "interactive",
                    "repeat": repeat,
                    "command_status": "success",
                    "argv": argv,
                }
            ),
            encoding="utf-8",
        )
        row = {metric: 1.0 for metric in regenerate.BENCH_METRICS}
        row["completed"] = 4
        row["mean_ttft_ms"] = ttft
        row.update(
            {
                "backend": "sglang",
                "dataset_name": "random",
                "max_concurrency": 1,
                "random_input_len": 64,
                "random_output_len": 32,
                "num_prompts": 4,
                "seed": 20260720,
                "request_rate": "inf",
                "random_range_ratio": 1.0,
                "errors": ["", "", "", ""],
            }
        )
        (repeat_dir / "bench.jsonl").write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )

    def test_collect_serving_requires_and_aggregates_three_repeats(self) -> None:
        for backend, values in (
            ("triton", [10.0, 11.0, 12.0]),
            ("candidate", [5.0, 6.0, 7.0]),
        ):
            for repeat, value in enumerate(values, 1):
                self.write_repeat(backend, repeat, value)
        result = regenerate.collect_serving(
            self.root,
            self.campaign,
            self.workloads,
            suite="test",
            raw_prefix="raw/current_serving",
            backends=["triton", "candidate"],
            baseline="triton",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["successful_repeats"], 6)
        candidate = next(
            row for row in result["cell_rows"] if row["backend"] == "candidate"
        )
        self.assertEqual(candidate["mean_ttft_ms_mean"], 6.0)
        self.assertEqual(candidate["speedup_vs_baseline"], 11.0 / 6.0)

    def test_collect_serving_rejects_workload_mismatch(self) -> None:
        for repeat in (1, 2, 3):
            self.write_repeat("triton", repeat, 10.0)
        bench_path = (
            self.root
            / "raw/current_serving/triton/interactive/repeat_02/bench.jsonl"
        )
        row = json.loads(bench_path.read_text(encoding="utf-8"))
        row["completed"] = 3
        bench_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        result = regenerate.collect_serving(
            self.root,
            self.campaign,
            self.workloads,
            suite="test",
            raw_prefix="raw/current_serving",
            backends=["triton"],
            baseline="triton",
        )
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["successful_repeats"], 2)

    def test_pareto_excludes_incomplete_backends(self) -> None:
        cells = [
            {
                "backend": "a",
                "regime": "interactive",
                "status": "success",
                "mean_ttft_ms_mean": 5.0,
            },
            {
                "backend": "b",
                "regime": "interactive",
                "status": "success",
                "mean_ttft_ms_mean": 6.0,
            },
            {
                "backend": "missing",
                "regime": "interactive",
                "status": "incomplete",
                "mean_ttft_ms_mean": 1.0,
            },
        ]
        frontier = regenerate.pareto_frontier(
            cells, ["a", "b", "missing"], self.workloads["regimes"]
        )
        self.assertEqual(frontier, ["a"])


class EvidenceConsistencyTests(unittest.TestCase):
    def test_checked_in_microbench_aggregates_match_raw_jsonl(self) -> None:
        root = SCRIPT.parents[1]
        for candidate_id in (
            "alpha_moe_original",
            "c01_prefill_stage3",
            "c02_prefill_stage5",
            "c03_prefill_bn64_wn4",
        ):
            aggregate = regenerate.load_json(
                root / "aggregates" / "microbench" / f"{candidate_id}.json"
            )
            result = regenerate.validate_microbench_raw(root, aggregate)
            self.assertEqual(result["status"], "success", result["errors"])
            self.assertEqual(result["correctness_rows"], 40)
            self.assertEqual(result["microbenchmark_rows"], 240)
            self.assertEqual(result["cell_count"], 80)


if __name__ == "__main__":
    unittest.main()
