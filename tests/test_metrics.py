import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.base_agent import OllamaModelClient
from harness.metrics import MeteredModelClient, RunLogger, normalize_usage


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def logger(self, **kwargs):
        return RunLogger(model="test-model", task_id="dev-task", output_dir=self.root, **kwargs)

    def client(self):
        return OllamaModelClient("test-model", "http://localhost:11434", 0.2, 0.9, 1)

    def test_ollama_success_then_timeout_no_stale_usage(self):
        logger = self.logger()
        raw = self.client()
        metered = MeteredModelClient(raw, logger)
        response = io.BytesIO(json.dumps(dict(response="ok", prompt_eval_count=120, eval_count=30)).encode())
        with patch("urllib.request.urlopen", side_effect=[response, TimeoutError("timeout")]):
            with metered.in_layer("planning"):
                self.assertEqual(metered.complete("prompt", 100), "ok")
            with self.assertRaises(TimeoutError):
                metered.complete("prompt", 100)
        self.assertIsNone(raw.last_usage)
        saved = json.loads(logger.path.read_text())
        self.assertEqual(saved["calls"][1]["status"], "failed")
        self.assertIsNone(saved["calls"][1]["prompt_tokens"])
        summary = logger.finish(status="failed")
        self.assertEqual(summary["total_tokens"], 150)
        self.assertEqual(summary["api_calls"], 2)
        self.assertFalse(summary["usage_complete"])
        self.assertEqual(summary["cost_usd"], 0)
        self.assertEqual(summary["by_layer"]["planning"]["total_tokens"], 150)
        self.assertEqual(metered.layer, "agent")
        self.assertGreaterEqual(summary["wall_seconds"], summary["model_wall_seconds"])
        with self.assertRaises(RuntimeError):
            metered.complete("prompt", 100)

    def test_api_prices_and_failed_cost_unknown(self):
        prices = self.root / "prices.json"
        prices.write_text(json.dumps({"models": {"test-model": {
            "input_usd_per_million": 2, "output_usd_per_million": 8}}}))
        logger = self.logger(compute_source="api", prices_path=prices)
        logger.record_call(layer="edit", usage={"usage": {"prompt_tokens": 1000, "completion_tokens": 250}}, wall_seconds=0.01)
        self.assertAlmostEqual(logger.summary()["cost_usd"], 0.004)
        logger.record_call(layer="recovery", wall_seconds=0.01, error="timeout")
        summary = logger.finish(status="failed")
        self.assertIsNone(summary["cost_usd"])
        self.assertAlmostEqual(summary["known_cost_usd"], 0.004)
        self.assertFalse(summary["cost_complete"])

    def test_unknown_price_not_zero(self):
        logger = self.logger(compute_source="api")
        logger.record_call(layer="edit", usage={"prompt_tokens": 5, "completion_tokens": 3}, wall_seconds=0)
        self.assertIsNone(logger.summary()["cost_usd"])

    def test_malformed_usage_keeps_call_and_unknown_cost(self):
        class BadUsageClient:
            last_usage = {"prompt_tokens": -1, "completion_tokens": 3}
            def complete(self, prompt, max_new_tokens):
                return 'response'
        logger = self.logger(compute_source='api')
        client = MeteredModelClient(BadUsageClient(), logger)
        with self.assertRaises(ValueError):
            client.complete('prompt', 20)
        summary = logger.summary()
        self.assertEqual(summary['api_calls'], 1)
        self.assertEqual(summary['failed_calls'], 1)
        self.assertFalse(summary['usage_complete'])
        self.assertIsNone(summary['cost_usd'])
        self.assertIn('invalid_usage', json.loads(logger.path.read_text())['calls'][0]['error'])

    def test_partial_and_invalid_usage(self):
        self.assertEqual(normalize_usage({"eval_count": 3}), {"prompt_tokens": None, "completion_tokens": 3})
        for value in (-1, True, 1.2, "10"):
            with self.assertRaises(ValueError):
                normalize_usage({"prompt_tokens": value})

    def test_layer_restored_after_exception(self):
        client = MeteredModelClient(self.client(), self.logger())
        with self.assertRaises(ValueError):
            with client.in_layer("recovery"):
                raise ValueError("test")
        self.assertEqual(client.layer, "agent")

    def test_run_isolation_and_no_overwrite(self):
        first = self.logger(run_id="first")
        second = self.logger(run_id="second")
        first.record_call(layer="edit", usage={"prompt_tokens": 2, "completion_tokens": 1}, wall_seconds=0)
        self.assertEqual(second.summary()["api_calls"], 0)
        with self.assertRaises(FileExistsError):
            self.logger(run_id="first")
        with self.assertRaises(ValueError):
            self.logger(run_id="../outside")


if __name__ == "__main__":
    unittest.main()
