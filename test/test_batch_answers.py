"""Verify answer requests, returned token counts and partial-score handling."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.answering import batch_answers as batch
from scripts.answering import evaluate_answers as evaluate


class Day17AnswerTests(unittest.TestCase):
    """Exercise the expensive API path with a local fake response only."""

    def setUp(self) -> None:
        """Provide valid local model options for fake API responses."""
        self.config = {
            "provider": "example", "api_style": "responses",
            "base_url": "https://example.test/v1", "api_key": "temporary-test-key",
            "model": "example-model", "response_format": "json_schema",
            "chat_max_tokens_parameter": "max_tokens",
            "reasoning_effort": "none", "temperature": None, "store": False,
            "max_output_tokens": 128,
            "timeout_seconds": 60, "retry_attempts": 4,
            "limits": {
                "validation_max_new_requests": 10,
                "test_max_new_requests": 150,
            },
        }

    def test_call_uses_stateless_structured_output_and_actual_usage(self) -> None:
        """Keep the answer schema and privacy option, then cache token usage."""
        requests = []
        response = SimpleNamespace(
            id="fake-response", status="completed", output_text='{"answer":"Rosie Mac"}',
            usage=SimpleNamespace(
                input_tokens=1000, output_tokens=20,
                input_tokens_details=SimpleNamespace(cached_tokens=200),
            ),
        )
        client = SimpleNamespace(responses=SimpleNamespace(
            create=lambda **kwargs: (requests.append(kwargs), response)[1]
        ))
        with tempfile.TemporaryDirectory() as directory:
            item = {
                "question_id": "q1", "dataset_index": 1,
                "selected_indices": [0, 1], "prompt": "Question: test",
                "prompt_fingerprint": "fakehash",
                "request_fingerprint": "requesthash",
                "cache_path": Path(directory) / "fakehash.json",
            }
            result = batch.cache_response(item, batch.call_answer(client, item, self.config), self.config)
            self.assertEqual(result["answer"], "Rosie Mac")
            self.assertEqual(result["input_tokens"], 1000)
            self.assertEqual(result["cached_input_tokens"], 200)
            self.assertEqual(result["output_tokens"], 20)
            self.assertNotIn("cost_usd", result)
            self.assertEqual(batch.cached_result(item, self.config), result)
            self.assertNotIn("temporary-test-key", item["cache_path"].read_text(encoding="utf-8"))
        self.assertEqual(len(requests), 1)
        self.assertIs(requests[0]["store"], False)
        self.assertEqual(requests[0]["text"]["format"]["type"], "json_schema")
        self.assertEqual(requests[0]["reasoning"], {"effort": "none"})

    def test_compatible_chat_adapter_and_cache_isolation(self) -> None:
        """Send generic chat parameters and avoid reusing another API cache."""
        config = copy.deepcopy(self.config)
        config.update({"api_style": "chat_completions", "response_format": "json_object", "reasoning_effort": None})
        requests = []
        response = SimpleNamespace(
            id="chat-response",
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content='{"answer":"yes"}'),
            )],
            usage=SimpleNamespace(
                prompt_tokens=100, completion_tokens=10,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: (requests.append(kwargs), response)[1]
        )))
        with tempfile.TemporaryDirectory() as directory:
            item = {
                "question_id": "q2", "dataset_index": 2, "selected_indices": [0],
                "prompt": "Question: yes or no?", "prompt_fingerprint": "prompt-hash",
                "request_fingerprint": batch.request_fingerprint(config, "Question: yes or no?"),
                "cache_path": Path(directory) / "chat.json",
            }
            result = batch.cache_response(item, batch.call_answer(client, item, config), config)
            self.assertEqual(result["answer"], "yes")
            self.assertEqual(result["input_tokens"], 100)
            self.assertEqual(result["output_tokens"], 10)
        self.assertEqual(requests[0]["response_format"], {"type": "json_object"})
        self.assertEqual(requests[0]["max_tokens"], 128)
        self.assertNotIn("store", requests[0])
        self.assertNotIn("reasoning_effort", requests[0])
        self.assertNotEqual(
            batch.request_fingerprint(config, item["prompt"]),
            batch.request_fingerprint(self.config, item["prompt"]),
        )
        schema_config = copy.deepcopy(config)
        schema_config["response_format"] = "json_schema"
        schema_config["chat_max_tokens_parameter"] = "max_completion_tokens"
        arguments = batch.request_arguments(item, schema_config)
        self.assertEqual(arguments["max_completion_tokens"], 128)
        self.assertEqual(arguments["response_format"]["type"], "json_schema")
        self.assertEqual(arguments["response_format"]["json_schema"]["name"], "hotpot_answer_v1")

    def test_partial_scores_and_token_totals(self) -> None:
        """Withhold final scores while a question is pending and total usage."""
        records = [
            {"id": "q1", "answer": "Rosie Mac", "type": "bridge", "level": "easy"},
            {"id": "q2", "answer": "no", "type": "comparison", "level": "medium"},
        ]
        answers = {0: {
            "status": "completed", "answer": "Rosie Mac",
            "input_tokens": "100", "cached_input_tokens": "10", "output_tokens": "5",
        }}
        rows = evaluate.question_rows("primary", [0, 1], records, answers)
        summary = evaluate.summarize("primary", "test", rows, "all")
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["answer_em"], "")
        self.assertEqual(summary["partial_em_completed_only"], 1.0)
        self.assertEqual(summary["total_input_tokens"], 100)
        self.assertEqual(summary["total_output_tokens"], 5)
        self.assertEqual(rows[1]["gold_answer"], "")

    def test_local_api_config_validates_key_and_request_limits(self) -> None:
        """Allow dry runs without a key and enforce frozen sample sizes."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local_api_config.json"
            config = copy.deepcopy(self.config)
            config["api_key"] = ""
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(batch.load_api_config(path)["model"], "example-model")
            with self.assertRaisesRegex(RuntimeError, "Fill api_key"):
                batch.load_api_config(path, require_key=True)
            config["model"] = "new-model"
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(batch.load_api_config(path)["model"], "new-model")
            config["limits"]["validation_max_new_requests"] = 11
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "request limits"):
                batch.load_api_config(path)

    def test_missing_usage_does_not_discard_an_answer(self) -> None:
        """Permit compatible services that omit usage in an API response."""
        response = SimpleNamespace(
            id="fake-without-usage", status="completed",
            output_text='{"answer":"yes"}', usage=None,
        )
        with tempfile.TemporaryDirectory() as directory:
            item = {
                "question_id": "q3", "dataset_index": 3,
                "selected_indices": [0], "prompt_fingerprint": "prompt-hash",
                "request_fingerprint": "request-hash",
                "cache_path": Path(directory) / "answer.json",
            }
            result = batch.cache_response(item, response, self.config)
            self.assertEqual(result["answer"], "yes")
            self.assertIsNone(result["input_tokens"])
            self.assertNotIn("cost_usd", result)

    def test_run_manifest_omits_key_and_rejects_model_change(self) -> None:
        """Keep two answer runs separate without copying API credentials."""
        frozen = {
            "validation_trial_indices_zero_based": [3, 7],
            "test_indices_zero_based": [8],
            "prompt_version": "hotpot_answer_v1",
            "extractor_version": "json_answer_v1",
        }
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run01"
            path = batch.write_run_manifest(run_dir, "val", self.config, frozen)
            self.assertNotIn("temporary-test-key", path.read_text(encoding="utf-8"))
            changed = copy.deepcopy(self.config)
            changed["model"] = "different-model"
            with self.assertRaisesRegex(ValueError, "different settings"):
                batch.write_run_manifest(run_dir, "val", changed, frozen)

    def test_explicit_seed_policies_share_frozen_seed_list(self) -> None:
        """Expose every trained PPO/DQN seed to generation and scoring."""
        self.assertEqual(batch.POLICIES, evaluate.POLICIES)
        for algorithm in ("ppo", "dqn"):
            for seed in (42, 413, 1211):
                spec = batch.explicit_seed_spec(f"{algorithm}_seed{seed}")
                self.assertEqual(spec["seed"], seed)
                self.assertEqual(spec["algorithm"], algorithm)
                self.assertEqual(spec["checkpoint"], "final_model.zip")


if __name__ == "__main__":
    unittest.main()
