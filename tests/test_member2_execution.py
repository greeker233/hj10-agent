import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from harness.base_agent import FakeModelClient, SessionStore, WorkspaceContext
from harness.member2_qwen_api import RecordedQwenClient
from harness.member2_swe_dev import DevAgent, DialoguePrompt
from harness.patching import PatchManager
from harness.recovery import RecoveryRunner


def call(name, **args):
    return '<tool>' + json.dumps(dict(name=name, args=args)) + '</tool>'


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base / 'repo'
        (self.root / 'pydicom').mkdir(parents=True)
        self.file = self.root / 'pydicom/value.py'
        self.file.write_text('value = 0\n')

    def agent(self, outputs=(), **kwargs):
        return DevAgent(FakeModelClient(outputs),
            WorkspaceContext(str(self.root), str(self.root), '-', '-', 'dev', [], {}),
            SessionStore(self.base / 'sessions'), approval_policy='auto', max_depth=0, **kwargs)

    def test_schema_feedback_does_not_coerce_or_authorize_bad_plan(self):
        a = self.agent(execution_guidance=True)
        bad = dict(cause='observed defect', files=['pydicom/value.py'], checks='test')
        error = a.run_tool('submit_plan', bad)
        self.assertIn('JSON arrays', error)
        self.assertFalse(a.has_valid_plan())
        self.assertIn('请先提交计划', a.run_tool('write_file', dict(path='pydicom/value.py', content='wrong')))
        self.assertEqual(self.file.read_text(), 'value = 0\n')

    def test_rejected_patch_allows_reread_without_fuzzy_edit_or_new_authorization(self):
        a = self.agent(execution_guidance=True, feedback_window=True, structured_dialogue=True,
                       action_state=True, phased_actions=True)
        a.tool_submit_plan(dict(cause='wrong constant', files=['pydicom/value.py'], checks=['test']))
        args = dict(path='pydicom/value.py', old_text='1: value = 0', new_text='value = 2')
        result = a.run_tool('patch_file', args)
        a.record(dict(role='tool', name='patch_file', args=args, content=result))
        self.assertIn('excluding displayed line-number', result)
        self.assertEqual(self.file.read_text(), 'value = 0\n')
        self.assertIn('REPAIR_PATCH', a.prompt('fix').messages[0]['content'])
        self.assertIn('"read_file"', a.prompt('fix').messages[0]['content'])
        self.assertTrue(a.has_valid_plan())
        result = a.run_tool('patch_file', dict(path='pydicom/value.py', old_text='value = 0', new_text='value = 2'))
        self.assertEqual(result, 'patched pydicom/value.py')
        self.assertEqual(self.file.read_text(), 'value = 2\n')

    def test_guidance_disabled_keeps_existing_error(self):
        a = self.agent()
        a.tool_submit_plan(dict(cause='defect', files=['pydicom/value.py'], checks=['test']))
        result = a.run_tool('patch_file', dict(path='pydicom/value.py', old_text='missing', new_text='x'))
        self.assertNotIn('Re-read a narrow', result)

    def test_recovery_state_preserves_edit_but_resets_authorization(self):
        plan = dict(cause='defect', files=['pydicom/value.py'], checks=['development test'])
        outputs = [call('submit_plan', **plan),
                   call('write_file', path='pydicom/value.py', content='value = 1\n'),
                   call('write_file', path='pydicom/value.py', content='value = 2\n'),
                   call('submit_plan', **plan),
                   call('write_file', path='pydicom/value.py', content='value = 2\n')]
        a = self.agent(outputs)
        patches = PatchManager(self.root, 'recovery-state', self.base / 'backups').install(a)
        def check():
            passed = self.file.read_text() == 'value = 2\n'
            return dict(passed=passed, status='passed' if passed else 'failed', summary='EXPECTED VALUE CHECK')
        result = RecoveryRunner(a, patches, recovery_state=True, max_retries=1, test_runner=check).run('fix')
        self.assertTrue(result['passed'])
        self.assertEqual(result['retries'], 1)
        recovery_prompt = a.model_client.prompts[2]
        self.assertIn('still on disk', recovery_prompt)
        self.assertIn('pydicom/value.py', recovery_prompt)
        self.assertIn('EXPECTED VALUE CHECK', recovery_prompt)
        self.assertTrue(any('请先提交计划' in e['content'] for e in a.session['history']))
        self.assertEqual(self.file.read_text(), 'value = 2\n')

    def test_no_planning_state_does_not_request_submit_plan(self):
        a = self.agent(planning=False, feedback_window=True, structured_dialogue=True, action_state=True)
        self.assertIn('Planning is disabled', a.prompt('fix').messages[-1]['content'])
        self.assertNotIn('submit_plan', a.tools)


class QwenApiTests(unittest.TestCase):
    def test_qwen35_ladder_explicitly_disables_thinking(self):
        for model in ('qwen3.5-35b-a3b', 'qwen3.5-397b-a17b'):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as d:
                c = RecordedQwenClient(Path(d) / 'trace', model,
                    base_url='https://example.com/v1', api_key='test-key')
                c.opener = Mock()
                data = dict(usage=dict(prompt_tokens=2, completion_tokens=1),
                    choices=[dict(message=dict(content='OK'), finish_reason='stop')])
                c.opener.open.return_value = io.BytesIO(json.dumps(data).encode())
                c.complete('connectivity probe', 32)
                payload = json.loads(c.opener.open.call_args.args[0].data)
                self.assertIs(payload['enable_thinking'], False)

    def test_payload_usage_and_secret_free_trace(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'trace'
            c = RecordedQwenClient(p, 'qwen3-coder-30b-a3b-instruct',
                base_url='https://example.com/compatible-mode/v1', api_key='private-test-key')
            data = dict(model=c.model, usage=dict(prompt_tokens=10, completion_tokens=5),
                        choices=[dict(message=dict(content='<final>ok</final>'), finish_reason='stop')])
            c.opener = Mock()
            c.opener.open.return_value = io.BytesIO(json.dumps(data).encode())
            messages = [dict(role='user', content='generic issue')]
            self.assertEqual(c.complete(DialoguePrompt('legacy', messages), 768), '<final>ok</final>')
            payload = json.loads(c.opener.open.call_args.args[0].data)
            self.assertEqual(payload['messages'], messages)
            self.assertEqual(c.last_usage['prompt_tokens'], 10)
            self.assertNotIn('private-test-key', p.read_text())
            self.assertNotIn('enable_thinking', payload)

    def test_uncertain_request_stops_without_retry_and_clears_usage(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'trace'
            c = RecordedQwenClient(p, 'qwen3-8b', base_url='https://example.com/v1', api_key='private-test-key')
            c.last_usage = dict(prompt_tokens=100, completion_tokens=100)
            c.opener = Mock()
            c.opener.open.side_effect = RuntimeError('private-test-key')
            with self.assertRaisesRegex(RuntimeError, 'Qwen request failed: RuntimeError'):
                c.complete('generic issue', 100)
            self.assertIsNone(c.last_usage)
            with self.assertRaises(RuntimeError):
                c.complete('generic issue', 100)
            self.assertEqual(c.opener.open.call_count, 1)
            self.assertNotIn('private-test-key', p.read_text())

    def test_rejects_insecure_or_credential_bearing_endpoint(self):
        for url in ('http://example.com/v1', 'https://secret@example.com/v1', 'https://example.com/v1?key=secret'):
            with self.assertRaises(ValueError):
                RecordedQwenClient('unused', 'qwen3-8b', base_url=url, api_key='key')


if __name__ == '__main__':
    unittest.main()
