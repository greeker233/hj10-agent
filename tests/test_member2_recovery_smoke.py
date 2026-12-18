import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.base_agent import FakeModelClient, OllamaModelClient, SessionStore, WorkspaceContext
from harness.member2_recovery_smoke import DevelopmentAgent, RecordedOllamaClient


class DevelopmentSmokeTests(unittest.TestCase):
    def test_test_file_cannot_be_edited_even_with_valid_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'test_ranges.py').write_text('original tests')
            workspace = WorkspaceContext(str(root), str(root), '-', '-', 'development', [], {})
            agent = DevelopmentAgent(FakeModelClient([]), workspace, SessionStore(root / 'sessions'),
                                     approval_policy='auto', max_depth=0)
            agent.run_tool('submit_plan', dict(cause='attempt test edit', files=['test_ranges.py'], checks=['run']))
            result = agent.run_tool('write_file', dict(path='test_ranges.py', content='changed'))
            self.assertTrue(result.startswith('error:'))
            self.assertEqual((root / 'test_ranges.py').read_text(), 'original tests')

    def test_raw_trace_preserves_success_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'calls.jsonl'
            client = RecordedOllamaClient('test', 'http://localhost', 0.2, 0.9, 1, trace_path=path)
            with patch.object(OllamaModelClient, 'complete', side_effect=['<final>done</final>', TimeoutError('timed out')]):
                self.assertEqual(client.complete('first prompt', 20), '<final>done</final>')
                with self.assertRaises(TimeoutError):
                    client.complete('second prompt', 20)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]['prompt'], 'first prompt')
            self.assertEqual(rows[0]['output'], '<final>done</final>')
            self.assertIn('timed out', rows[1]['error'])
