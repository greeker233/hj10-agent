import tempfile
import unittest
from pathlib import Path

from harness.metrics import BudgetExceeded, MeteredModelClient, RunLogger


class CountedClient:
    def __init__(self, usage):
        self.usage = usage
        self.calls = []

    def complete(self, prompt, max_new_tokens):
        self.calls.append(max_new_tokens)
        self.last_usage = self.usage
        return 'response'


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.logger = RunLogger(model='fake', task_id='budget-test', output_dir=Path(self.tmp.name))

    def test_exact_limit_allows_response_then_blocks_next_call(self):
        raw = CountedClient(dict(prompt_tokens=6, completion_tokens=4))
        client = MeteredModelClient(raw, self.logger, max_tokens=10)
        self.assertEqual(client.complete('prompt', 256), 'response')
        self.assertEqual(raw.calls, [10])
        with self.assertRaises(BudgetExceeded):
            client.complete('next', 256)
        self.assertEqual(len(raw.calls), 1)
        self.assertEqual(self.logger.summary()['api_calls'], 1)

    def test_overshoot_is_recorded_but_response_not_returned(self):
        raw = CountedClient(dict(prompt_tokens=50, completion_tokens=4))
        client = MeteredModelClient(raw, self.logger, max_tokens=10)
        with self.assertRaises(BudgetExceeded):
            client.complete('large prompt', 256)
        self.assertEqual(self.logger.summary()['total_tokens'], 54)
        self.assertEqual(self.logger.stop_reason, 'token_budget_exceeded_after_response')
        with self.assertRaises(BudgetExceeded):
            client.complete('retry', 256)
        self.assertEqual(len(raw.calls), 1)

    def test_call_limit_shared_by_layers(self):
        raw = CountedClient(dict(prompt_tokens=2, completion_tokens=1))
        client = MeteredModelClient(raw, self.logger, max_calls=1)
        with client.in_layer('edit'):
            client.complete('prompt', 50)
        with client.in_layer('recovery'), self.assertRaises(BudgetExceeded):
            client.complete('retry', 50)
        self.assertEqual(len(raw.calls), 1)

    def test_unknown_tokens_stop_instead_of_assuming_zero(self):
        client = MeteredModelClient(CountedClient(None), self.logger, max_tokens=100)
        with self.assertRaises(BudgetExceeded):
            client.complete('prompt', 50)
        self.assertEqual(self.logger.stop_reason, 'token_usage_unknown')
        self.assertFalse(self.logger.summary()['usage_complete'])

    def test_invalid_budget_rejected(self):
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                MeteredModelClient(CountedClient(None), self.logger, max_tokens=bad)
