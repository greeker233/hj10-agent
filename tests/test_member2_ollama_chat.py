import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from harness.member2_ollama_chat import RecordedOllamaChatClient
from harness.member2_swe_dev import DialoguePrompt

class OllamaChatTests(unittest.TestCase):
    def test_same_messages_are_sent_and_actual_usage_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            c=RecordedOllamaChatClient('qwen3.5:4b','http://localhost:11434',.2,.9,60,trace_path=Path(d)/'trace',seed=42,num_ctx=16384)
            messages=[dict(role='system',content='protocol'),dict(role='user',content='issue')]
            response=dict(message={'content':'<final>done</final>'},prompt_eval_count=20,eval_count=5,done_reason='stop')
            with patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())) as call:
                self.assertEqual(c.complete(DialoguePrompt('text view',messages),768),'<final>done</final>')
            request=call.call_args.args[0]
            self.assertTrue(request.full_url.endswith('/api/chat'))
            payload=json.loads(request.data)
            self.assertEqual(payload['messages'],messages)
            self.assertFalse(payload['think'])
            self.assertEqual(payload['options']['seed'],42)
            self.assertEqual(payload['options']['num_ctx'],16384)
            self.assertEqual(c.last_usage,dict(prompt_tokens=20,completion_tokens=5))
            self.assertEqual(json.loads((Path(d)/'trace').read_text())['messages'],messages)

    def test_failed_call_clears_stale_usage(self):
        with tempfile.TemporaryDirectory() as d:
            c=RecordedOllamaChatClient('model','http://localhost:11434',.2,.9,60,trace_path=Path(d)/'trace')
            c.last_usage={'prompt_tokens':100,'completion_tokens':100}
            with patch('urllib.request.urlopen',side_effect=TimeoutError('timeout')):
                with self.assertRaises(TimeoutError):c.complete('issue',768)
            self.assertIsNone(c.last_usage)
            self.assertIn('error',json.loads((Path(d)/'trace').read_text()))
