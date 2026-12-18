import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from harness.member2_deepseek import RecordedDeepSeekClient
from harness.metrics import BudgetExceeded

class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        key = self.root/'key'
        key.write_text('test-secret-not-real')
        self.client = RecordedDeepSeekClient(self.root/'trace.jsonl', key_path=key)

    def test_usage_protocol_and_no_secret_in_trace(self):
        data = {'usage': {'prompt_tokens':10,'completion_tokens':5,'prompt_cache_hit_tokens':2},
                'model':'deepseek-v4-pro','choices':[{'message':{'content':'<final>ok</final>'},'finish_reason':'stop'}]}
        self.client.opener = Mock()
        self.client.opener.open.return_value = io.BytesIO(json.dumps(data).encode())
        self.assertEqual(self.client.complete('hello',768),'<final>ok</final>')
        request = self.client.opener.open.call_args.args[0]
        self.assertEqual(json.loads(request.data)['thinking'], {'type':'disabled'})
        self.assertNotIn('test-secret', (self.root/'trace.jsonl').read_text())
        self.assertAlmostEqual(self.client.reserved_cny, .000225)
        self.assertEqual(self.client.last_usage['prompt_cache_hit_tokens'],2)

    def test_budget_blocks_before_network(self):
        self.client.opener=Mock()
        with self.assertRaises(BudgetExceeded):
            self.client.complete('x'*200000,768)
        self.client.opener.open.assert_not_called()

    def test_unknown_cost_retained_and_no_retry_or_secret(self):
        self.client.opener=Mock()
        self.client.opener.open.side_effect=RuntimeError('test-secret-not-real')
        with self.assertRaisesRegex(RuntimeError,'DeepSeek request failed: RuntimeError'):
            self.client.complete('hello',768)
        self.assertGreater(self.client.reserved_cny,0)
        self.assertNotIn('test-secret', (self.root/'trace.jsonl').read_text())
        with self.assertRaises(BudgetExceeded):
            self.client.complete('hello',768)
        self.assertEqual(self.client.opener.open.call_count,1)

    def test_thinking_and_structured_payload(self):
        from harness.member2_swe_dev import DialoguePrompt
        self.client.thinking=True
        data={'usage':{'prompt_tokens':10,'completion_tokens':20,'completion_tokens_details':{'reasoning_tokens':15}},'choices':[{'message':{'content':'<final>ok</final>','reasoning_content':'private reasoning'},'finish_reason':'stop'}]}
        self.client.opener=Mock()
        self.client.opener.open.return_value=io.BytesIO(json.dumps(data).encode())
        messages=[dict(role='system',content='protocol'),dict(role='user',content='task')]
        self.client.complete(DialoguePrompt('legacy representation',messages),4096)
        payload=json.loads(self.client.opener.open.call_args.args[0].data)
        self.assertEqual(payload['messages'],messages)
        self.assertEqual(payload['thinking'],{'type':'enabled'})
        self.assertNotIn('temperature',payload)
        trace=(self.root/'trace.jsonl').read_text()
        self.assertNotIn('private reasoning',trace)
        self.assertEqual(self.client.last_usage['completion_tokens'],20)
