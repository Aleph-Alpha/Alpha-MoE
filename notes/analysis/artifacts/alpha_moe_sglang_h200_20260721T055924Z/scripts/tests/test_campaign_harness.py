from __future__ import annotations

import sys
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import gsm8k_eval  # noqa: E402
import run_pr_tp4_serving as pr_serving  # noqa: E402
import run_current_tp4_campaign as campaign  # noqa: E402
import token_alignment  # noqa: E402


class Gsm8kParserTests(unittest.TestCase):
    def test_answer_parser_matches_simple_eval_shape(self) -> None:
        self.assertEqual(gsm8k_eval.get_answer_value("#### 1,234"), 1234)
        self.assertEqual(gsm8k_eval.get_answer_value("answer is -3.5"), -3.5)
        self.assertEqual(gsm8k_eval.get_answer_value("first 10, then 20"), 20)
        self.assertEqual(gsm8k_eval.get_answer_value("no numeric answer"), gsm8k_eval.INVALID)

    def test_eval_records_skip_five_few_shot_examples(self) -> None:
        rows = [
            {"question": f"q{i}", "answer": f"#### {i}"}
            for i in range(8)
        ]
        records = gsm8k_eval.build_eval_records(rows, num_shots=5)
        self.assertEqual([record["dataset_index"] for record in records], [5, 6, 7])
        self.assertTrue(records[0]["prompt"].startswith("Question: q0\nAnswer: #### 0"))
        self.assertIn("Question: q5\nAnswer:", records[0]["prompt"])


class TokenAlignmentTests(unittest.TestCase):
    def test_native_payload_uses_sglang_sampling_seed(self) -> None:
        payload = token_alignment.build_payload(
            {"id": "p", "text": "x", "max_new_tokens": 2},
            seed=20260720,
        )
        sampling_params = payload["sampling_params"]
        self.assertEqual(sampling_params["sampling_seed"], 20260720)
        self.assertNotIn("seed", sampling_params)

    def test_extracts_server_token_ids_before_tokenizer_fallback(self) -> None:
        ids, method = token_alignment.server_token_ids(
            {"output_ids": [101, 202, 303], "meta_info": {"output_token_ids": [9]}}
        )
        self.assertEqual(ids, [101, 202, 303])
        self.assertEqual(method, "server_output_ids")

    def test_extracts_logprob_token_ids(self) -> None:
        ids, method = token_alignment.server_token_ids(
            {"meta_info": {"output_token_logprobs": [[-0.1, 11, "a"], [-0.2, 12, "b"]]}}
        )
        self.assertEqual(ids, [11, 12])
        self.assertEqual(method, "server_output_token_logprobs")

    def test_run_rejects_prompt_corpus_hash_mismatch_before_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prompts = root / "prompts.json"
            prompts.write_text(
                '{"prompts":[{"id":"p","text":"x","max_new_tokens":1}]}',
                encoding="utf-8",
            )
            args = Namespace(
                prompts=str(prompts),
                output_jsonl=str(root / "output.jsonl"),
                summary=str(root / "summary.json"),
                expected_prompts_sha256="0" * 64,
            )
            with self.assertRaisesRegex(ValueError, "prompt corpus SHA-256"):
                token_alignment.cmd_run(args)

    def test_local_tokenizer_fallback_is_explicit_diagnostic_only(self) -> None:
        original_post = token_alignment.post_json

        class FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1, 2, 3]

        try:
            token_alignment.post_json = lambda *args, **kwargs: {"text": "abc"}  # type: ignore[assignment]
            row = token_alignment.capture_prompt(
                {"id": "p", "text": "x", "max_new_tokens": 2},
                backend="triton",
                base_url="http://server",
                seed=20260720,
                tokenizer=FakeTokenizer(),
                allow_local_tokenizer_fallback=False,
                timeout=1.0,
            )
            self.assertEqual(row["status"], "unsupported")

            row = token_alignment.capture_prompt(
                {"id": "p", "text": "x", "max_new_tokens": 2},
                backend="triton",
                base_url="http://server",
                seed=20260720,
                tokenizer=FakeTokenizer(),
                allow_local_tokenizer_fallback=True,
                timeout=1.0,
            )
            self.assertEqual(row["status"], "success")
            self.assertEqual(row["token_id_method"], "local_tokenizer_encode")
        finally:
            token_alignment.post_json = original_post  # type: ignore[assignment]


class Gsm8kRequestShapeTests(unittest.TestCase):
    def test_chat_payload_and_response_shape(self) -> None:
        record = {"prompt": "Question: 1+1?\nAnswer:", "label": 2, "eval_index": 0, "dataset_index": 5}
        payload = gsm8k_eval.build_chat_payload(
            record,
            model="Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
            max_tokens=2048,
            seed=20260720,
            chat_template_kwargs={"enable_thinking": True},
        )
        self.assertEqual(payload["messages"], [{"role": "user", "content": record["prompt"]}])
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["seed"], 20260720)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})

        completion_payload = gsm8k_eval.build_completion_payload(
            record, max_tokens=2048, seed=20260720
        )
        self.assertEqual(
            completion_payload["sampling_params"]["sampling_seed"], 20260720
        )
        self.assertNotIn("seed", completion_payload["sampling_params"])

        text, finish_reason = gsm8k_eval.extract_chat_text(
            {"choices": [{"message": {"content": "The answer is 2"}, "finish_reason": "stop"}]}
        )
        self.assertEqual(text, "The answer is 2")
        self.assertEqual(finish_reason, "stop")

    def test_evaluate_one_uses_chat_completions_endpoint(self) -> None:
        captured: dict[str, object] = {}
        original_post = gsm8k_eval.post_json
        try:
            def fake_post(url: str, payload: dict[str, object], timeout: float) -> dict[str, object]:
                captured["url"] = url
                captured["payload"] = payload
                return {"choices": [{"message": {"content": "#### 7"}, "finish_reason": "stop"}]}

            gsm8k_eval.post_json = fake_post  # type: ignore[assignment]
            row = gsm8k_eval.evaluate_one(
                {"prompt": "p", "label": 7, "eval_index": 0, "dataset_index": 5},
                "http://server",
                "chat",
                "model-name",
                2048,
                20260720,
                {"enable_thinking": True},
                1.0,
            )
        finally:
            gsm8k_eval.post_json = original_post  # type: ignore[assignment]
        self.assertEqual(captured["url"], "http://server/v1/chat/completions")
        self.assertEqual(row["status"], "success")
        self.assertEqual(row["finish_reason"], "stop")


class CampaignPlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = campaign.load_json(ARTIFACT_ROOT / "inputs" / "serving_campaign.json")
        self.workloads = campaign.load_json(ARTIFACT_ROOT / "inputs" / "serving_workloads.json")

    def test_dry_run_plan_enumerates_all_backend_cells_and_repeats(self) -> None:
        plan = campaign.build_plan(
            self.campaign,
            self.workloads,
            backends=self.campaign["backends"],
            phases=list(campaign.DEFAULT_PHASES),
            regimes=[regime["name"] for regime in self.workloads["regimes"]],
            repeats=[1, 2, 3],
        )
        by_kind: dict[str, int] = {}
        for step in plan:
            by_kind[step.kind] = by_kind.get(step.kind, 0) + 1
        self.assertEqual(by_kind["backend_launch"], 5)
        self.assertEqual(by_kind["token_alignment_run"], 5)
        self.assertEqual(by_kind["gsm8k_eval"], 5)
        self.assertEqual(by_kind["serving_repeat"], 25 * 3)

    def test_docker_run_quotes_multi_uuid_gpu_request(self) -> None:
        argv = campaign.docker_run_argv(
            self.campaign, self.campaign["backends"][0]
        )
        gpus_index = argv.index("--gpus")
        gpu_uuids = ",".join(self.campaign["host"]["gpu_uuids"])
        self.assertEqual(argv[gpus_index + 1], f'"device={gpu_uuids}"')

    def test_allow_smoke_serving_rejects_unsafe_combinations(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires --token-alignment-limit"):
            campaign.validate_smoke_serving_selection(
                allow_smoke_serving=True,
                token_alignment_limit=None,
                gsm8k_limit=None,
                backend_ids=["triton"],
                phase_names=list(campaign.DEFAULT_PHASES),
                regime_names=["interactive"],
                repeats=[1],
            )
        with self.assertRaisesRegex(ValueError, "exactly one selected backend"):
            campaign.validate_smoke_serving_selection(
                allow_smoke_serving=True,
                token_alignment_limit=1,
                gsm8k_limit=20,
                backend_ids=["triton", "alpha_moe_original"],
                phase_names=list(campaign.DEFAULT_PHASES),
                regime_names=["interactive"],
                repeats=[1],
            )
        with self.assertRaisesRegex(ValueError, "exactly one selected regime"):
            campaign.validate_smoke_serving_selection(
                allow_smoke_serving=True,
                token_alignment_limit=1,
                gsm8k_limit=20,
                backend_ids=["triton"],
                phase_names=list(campaign.DEFAULT_PHASES),
                regime_names=["interactive", "long_prefill"],
                repeats=[1],
            )
        with self.assertRaisesRegex(ValueError, "exactly one selected repeat"):
            campaign.validate_smoke_serving_selection(
                allow_smoke_serving=True,
                token_alignment_limit=1,
                gsm8k_limit=20,
                backend_ids=["triton"],
                phase_names=list(campaign.DEFAULT_PHASES),
                regime_names=["interactive"],
                repeats=[1, 2],
            )

    def test_allow_smoke_serving_plans_one_repeat_and_marks_smoke_gate(self) -> None:
        plan = campaign.build_plan(
            self.campaign,
            self.workloads,
            backends=[self.campaign["backends"][0]],
            phases=list(campaign.DEFAULT_PHASES),
            regimes=["interactive"],
            repeats=[1],
            token_alignment_limit=1,
            gsm8k_limit=20,
            allow_smoke_serving=True,
        )
        by_kind: dict[str, int] = {}
        for step in plan:
            by_kind[step.kind] = by_kind.get(step.kind, 0) + 1
        self.assertEqual(by_kind["serving_repeat"], 1)
        self.assertEqual(by_kind["token_alignment_run"], 1)
        self.assertEqual(by_kind["gsm8k_eval"], 1)

        with tempfile.TemporaryDirectory(dir=str(ARTIFACT_ROOT / "raw")) as tmp:
            tmp_root = Path(tmp)
            backend_dir = tmp_root / "raw" / "current_serving" / "triton"
            backend_dir.mkdir(parents=True)
            (backend_dir / "token_alignment.jsonl").write_text(
                '{"prompt_id":"p","status":"success","output_token_ids":[1],"token_id_method":"server_output_ids"}\n',
                encoding="utf-8",
            )
            (backend_dir / "token_alignment_summary.json").write_text(
                '{"backend":"triton","status":"success","scope":"smoke","success_count":1,'
                '"prompt_count":1,"campaign_server_token_methods_only":true,'
                f'"prompts_sha256":"{self.campaign["inputs"]["token_alignment_prompts"]["sha256"]}",'
                f'"sampling_seed":{self.campaign["token_alignment"]["seed"]}}}\n',
                encoding="utf-8",
            )
            (backend_dir / "gsm8k_summary.json").write_text(
                '{"backend":"triton","status":"success","scope":"smoke","mode":"chat",'
                f'"invalid":0,"dataset_sha256":"{self.campaign["inputs"]["gsm8k"]["sha256"]}",'
                '"accuracy":1.0}\n',
                encoding="utf-8",
            )
            gate = campaign.serving_correctness_gate(
                tmp_root,
                self.campaign,
                "triton",
                smoke_scope=True,
                allow_smoke_serving=True,
            )
            self.assertEqual(gate["phase"], "smoke_success")
            self.assertIn("diagnostic only", gate["warning"])

        skipped = campaign.serving_correctness_gate(
            ARTIFACT_ROOT,
            self.campaign,
            "triton",
            smoke_scope=True,
            allow_smoke_serving=False,
        )
        self.assertEqual(skipped["status"], "incomplete")

    def test_backend_resolution_requires_exact_alpha_config(self) -> None:
        backend = self.campaign["backends"][2]
        server_info = {
            "moe_runner_backend": "alpha_moe",
            "alpha_moe_config": campaign.remote_join(
                self.campaign["remote_artifact_root"], backend["alpha_moe_config"]
            ),
            "tp_size": 4,
            "dtype": "bfloat16",
            "max_running_requests": 32,
            "context_length": 16384,
            "mem_fraction_static": 0.85,
            "quantization": "fp8",
            "disable_shared_experts_fusion": True,
            "cuda_graph_bs": [1, 2, 4, 8],
            "cuda_graph_max_bs": 8,
            "disable_cuda_graph": False,
            "disable_piecewise_cuda_graph": True,
        }
        result = campaign.validate_backend_resolution(
            server_info, backend, self.campaign, ARTIFACT_ROOT
        )
        self.assertEqual(result["status"], "success")
        bad = dict(server_info)
        bad["alpha_moe_config"] = "/wrong/config.json"
        result = campaign.validate_backend_resolution(
            bad, backend, self.campaign, ARTIFACT_ROOT
        )
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["errors"])

    def test_backend_resolution_supports_decode_wrapped_server_info(self) -> None:
        backend = self.campaign["backends"][0]
        server_info = {
            "decode": [
                {
                    "moe_runner_backend": "triton",
                    "alpha_moe_config": None,
                    "tp_size": 4,
                    "dtype": "bfloat16",
                    "max_running_requests": 32,
                    "context_length": 16384,
                    "mem_fraction_static": 0.85,
                    "quantization": "fp8",
                    "disable_shared_experts_fusion": True,
                    "cuda_graph_bs": [1, 2, 4, 8],
                    "cuda_graph_max_bs": 8,
                    "disable_cuda_graph": False,
                    "disable_piecewise_cuda_graph": True,
                }
            ]
        }
        result = campaign.validate_backend_resolution(
            server_info, backend, self.campaign, ARTIFACT_ROOT
        )
        self.assertEqual(result["status"], "success")

    def test_exact_benchmark_command_shape(self) -> None:
        backend = self.campaign["backends"][0]
        regime = self.workloads["regimes"][0]
        docker_argv = campaign.docker_run_argv(self.campaign, backend)
        self.assertEqual(docker_argv[:2], ["sudo", "docker"])
        self.assertIn(self.campaign["image"]["id"], docker_argv)
        self.assertIn("--shm-size", docker_argv)
        self.assertIn("HF_HUB_OFFLINE=1", docker_argv)
        self.assertIn("--quantization fp8", docker_argv[-1])

        bench = campaign.bench_argv(self.campaign, backend, regime, 1)
        self.assertEqual(bench[:4], ["sudo", "docker", "exec", campaign.container_name(self.campaign, "triton")])
        for flag in ("--served-model-name", "--tokenizer", "--tokenize-prompt", "--flush-cache"):
            self.assertIn(flag, bench)
        self.assertEqual(bench[bench.index("--warmup-requests") + 1], "1")

        token = campaign.token_run_argv(self.campaign, backend, limit=2)
        self.assertEqual(token[token.index("--limit") + 1], "2")
        self.assertEqual(
            token[token.index("--expected-prompts-sha256") + 1],
            self.campaign["inputs"]["token_alignment_prompts"]["sha256"],
        )
        gsm = campaign.gsm8k_argv(self.campaign, backend, limit=3)
        self.assertEqual(gsm[gsm.index("--mode") + 1], "chat")
        self.assertEqual(gsm[gsm.index("--limit") + 1], "3")

    def test_host_preflight_rejects_busy_or_wrong_gpu(self) -> None:
        image = (
            '[{"Id":"sha256:d7d640d02c9dec9f47d8a353c17c6f8db55c74d5c567150f8f0ba06eda585c70",'
            '"Config":{"Labels":{"org.opencontainers.image.revision":"247b633718da744f6eb9769439a13124d113a72e",'
            '"ai.alpha-moe.commit":"0fbed62bdda3702fd5d4b8c497e68746f0304c3a"}}}]'
        )
        gpu_rows = "\n".join(
            [
                "0, GPU-fea36592-5efe-1473-93d5-fb4234732d1c, NVIDIA H200, 140000, 0, 0, 570.0",
                "1, GPU-4d59ba77-214f-8497-b3d5-633c2daec974, NVIDIA H200, 140000, 4096, 0, 570.0",
                "2, GPU-4ef95a9f-42e7-d269-9750-3a01ba92edb4, NVIDIA H200, 140000, 0, 0, 570.0",
                "3, GPU-09be9e7c-fadf-d2d4-69de-f4815fcc22e3, NVIDIA H200, 140000, 0, 0, 570.0",
            ]
        )
        result = campaign.validate_host_preflight(
            self.campaign,
            hostname="mexico2",
            gpu_inventory_text=gpu_rows,
            compute_apps_text="",
            image_inspect_text=image,
        )
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("memory" in error for error in result["errors"]))

    def test_container_identity_uses_labels_not_git_rev_parse(self) -> None:
        labels = {
            self.campaign["docker"]["label_key"]: self.campaign["docker"]["label_value"],
            "org.opencontainers.image.revision": self.campaign["source_identities"]["sglang_current_commit"],
            "ai.alpha-moe.commit": self.campaign["source_identities"]["alpha_moe_dependency_commit"],
        }
        inspect_payload = [{"Image": self.campaign["image"]["id"], "Config": {"Labels": labels}}]
        gpu_rows = "\n".join(
            [
                f"{idx}, {uuid}, NVIDIA H200, 140000"
                for idx, uuid in zip(self.campaign["host"]["gpu_indices"], self.campaign["host"]["gpu_uuids"])
            ]
        )
        runtime = {
            "torch_version": "2.11.0+cu130",
            "torch_cuda": "13.0",
            "alpha_moe_dependency_commit": self.campaign["source_identities"]["alpha_moe_dependency_commit"],
            "stale_env_sglang_build_commit": "99f5a6f-stale",
        }
        result = campaign.validate_container_identity(
            self.campaign,
            self.campaign["backends"][0],
            inspect_text=json.dumps(inspect_payload),
            gpu_inventory_text=gpu_rows,
            runtime_identity_text=json.dumps(runtime),
        )
        self.assertEqual(result["status"], "success")
        self.assertNotIn("sglang_git_commit", result["runtime_identity"])

    def test_benchmark_validation_requires_metric_schema(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(ARTIFACT_ROOT / "raw")) as tmp:
            path = Path(tmp) / "bench.jsonl"
            path.write_text(
                '{"backend":"sglang","dataset_name":"random","completed":4}\n',
                encoding="utf-8",
            )
            result = campaign.validate_bench_output(path, self.workloads["regimes"][0])
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("duration" in error for error in result["errors"]))

    def test_failed_repeat_status_remains_failed(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(ARTIFACT_ROOT / "raw")) as tmp:
            status_path = Path(tmp) / "status.json"
            bench_path = Path(tmp) / "bench.jsonl"
            status_path.write_text('{"status":"failed","errors":["boom"]}\n', encoding="utf-8")
            result = campaign.load_repeat_status(
                status_path, bench_path, self.workloads["regimes"][0]
            )
        self.assertEqual(result["status"], "failed")

    def test_startup_log_requires_model_compatible_graph_markers(self) -> None:
        ok = campaign.validate_startup_log(
            self.campaign,
            "INFO Capture cuda graph bs [1, 2, 4, 8]\n"
            "INFO Disable piecewise CUDA graph because --disable-piecewise-cuda-graph is set\n"
            "warning fallback word is only suspicious\n",
        )
        self.assertEqual(ok["status"], "success")
        self.assertIn("fallback", ok["warning_hits"])
        missing = campaign.validate_startup_log(
            self.campaign, "INFO Capture cuda graph bs [1, 2, 4, 8]\n"
        )
        self.assertEqual(missing["status"], "failed")
        bad = campaign.validate_startup_log(
            self.campaign,
            "Capture cuda graph bs\n"
            "Disable piecewise CUDA graph because --disable-piecewise-cuda-graph is set\n"
            "CUDA graph capture failed",
        )
        self.assertEqual(bad["status"], "failed")

    def test_aggregates_reject_missing_backends(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(ARTIFACT_ROOT / "raw")) as tmp:
            tmp_root = Path(tmp)
            token_dir = tmp_root / "raw" / "current_serving" / "triton"
            token_dir.mkdir(parents=True)
            (token_dir / "token_alignment.jsonl").write_text(
                '{"prompt_id":"p","status":"success","output_token_ids":[1]}\n',
                encoding="utf-8",
            )
            (token_dir / "token_alignment_summary.json").write_text(
                '{"backend":"triton","status":"success","scope":"full"}\n',
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                token_alignment.cmd_aggregate(
                    Namespace(
                        artifact_root=str(tmp_root),
                        campaign=str(ARTIFACT_ROOT / "inputs" / "serving_campaign.json"),
                        output=None,
                    )
                )

            gsm_dir = tmp_root / "raw" / "current_serving" / "triton"
            (gsm_dir / "gsm8k_summary.json").write_text(
                '{"status":"success","accuracy":1.0,"invalid":0}\n',
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                gsm8k_eval.cmd_aggregate(
                    Namespace(
                        artifact_root=str(tmp_root),
                        campaign=str(ARTIFACT_ROOT / "inputs" / "serving_campaign.json"),
                        output=None,
                        tolerance=0.01,
                    )
                )


class PrReproductionPlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = campaign.load_json(ARTIFACT_ROOT / "inputs" / "serving_campaign.json")
        self.workloads = campaign.load_json(ARTIFACT_ROOT / "inputs" / "serving_workloads.json")

    def test_plan_has_two_backends_ten_cells_and_thirty_repeats(self) -> None:
        plan = pr_serving.build_plan(ARTIFACT_ROOT, self.campaign, self.workloads)
        launches = [row for row in plan if row["kind"] == "backend_launch"]
        repeats = [row for row in plan if row["kind"] == "serving_repeat"]
        self.assertEqual(len(launches), 2)
        self.assertEqual(len(repeats), 30)
        self.assertEqual(
            {(row["backend"], row["regime"]) for row in repeats},
            {
                (backend.id, regime["name"])
                for backend in pr_serving.BACKENDS
                for regime in self.workloads["regimes"]
            },
        )

        output_rel = pr_serving.attempt_output_rel(
            "tp4_serving_attempt02_packaging_repair"
        )
        retry = pr_serving.build_plan(
            ARTIFACT_ROOT,
            self.campaign,
            self.workloads,
            output_rel,
        )
        retry_repeats = [row for row in retry if row["kind"] == "serving_repeat"]
        self.assertTrue(
            all(output_rel in row["argv"][-1] for row in retry_repeats)
        )
        with self.assertRaises(ValueError):
            pr_serving.attempt_output_rel("../overwrite")

    def test_base_and_pr_keep_non_moe_server_args_identical(self) -> None:
        base = pr_serving.common_server_argv(pr_serving.BACKENDS[0])
        pr = pr_serving.common_server_argv(pr_serving.BACKENDS[1])
        marker = base.index("--moe-runner-backend")
        self.assertEqual(base[:marker], pr[:marker])
        self.assertEqual(base[marker], pr[marker])
        self.assertEqual(base[marker + 1], "triton")
        self.assertEqual(pr[marker + 1], "alpha_moe")

    def test_pr_docker_gpu_request_preserves_one_csv_argument(self) -> None:
        argv = pr_serving.docker_run_argv(
            ARTIFACT_ROOT, self.campaign, pr_serving.BACKENDS[1]
        )
        gpu_arg = argv[argv.index("--gpus") + 1]
        self.assertEqual(
            gpu_arg,
            '"device=' + ",".join(self.campaign["host"]["gpu_uuids"]) + '"',
        )
        self.assertEqual(
            pr_serving.BACKENDS[1].image,
            pr_serving.REPAIRED_PR_ALPHA_IMAGE,
        )
        self.assertNotEqual(
            pr_serving.ORIGINAL_PR_ALPHA_IMAGE,
            pr_serving.REPAIRED_PR_ALPHA_IMAGE,
        )

    def test_pr_cleanup_ownership_requires_exact_id_and_labels(self) -> None:
        backend = pr_serving.BACKENDS[1]
        container_id = "a" * 64
        payload = [
            {
                "Id": container_id,
                "Config": {
                    "Labels": {
                        "alpha_moe_pr_reproduction": "pr14238",
                        "alpha_moe_pr_backend": backend.id,
                    }
                },
            }
        ]
        self.assertTrue(
            pr_serving.owns_pr_container(payload, backend, container_id)
        )
        self.assertFalse(
            pr_serving.owns_pr_container(payload, backend, "b" * 64)
        )
        payload[0]["Config"]["Labels"]["alpha_moe_pr_backend"] = "base_triton"
        self.assertFalse(
            pr_serving.owns_pr_container(payload, backend, container_id)
        )


if __name__ == "__main__":
    unittest.main()
