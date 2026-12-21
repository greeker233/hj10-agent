import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.base_agent import FakeModelClient, SessionStore, WorkspaceContext
from harness.metrics import MeteredModelClient, RunLogger
from harness.patching import PatchManager
from harness.planning import PlanningAgent
from harness.recovery import RecoveryRunner, run_tests


def tool(name, **args):
    return '<tool>' + json.dumps(dict(name=name, args=args)) + '</tool>'


def repair(value):
    return [tool('submit_plan', cause='wrong value', files=['value.py'], checks=['run unittest']),
            tool('write_file', path='value.py', content=f'value = {value}\n')]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base / 'repo'
        self.root.mkdir()
        (self.root / 'value.py').write_text('value = 0\n')
        (self.root / 'test_value.py').write_text('import unittest\nfrom value import value\nclass Check(unittest.TestCase):\n    def test_value(self):\n        self.assertEqual(value, 2)\n')
        self.command = f'{shlex.quote(sys.executable)} -B -m unittest discover -s . -q'

    def runner(self, outputs, budget=None, **kwargs):
        logger = RunLogger(model='fake', task_id='recovery-dev', output_dir=self.base / 'logs')
        client = MeteredModelClient(FakeModelClient(outputs), logger, **(budget or {}))
        workspace = WorkspaceContext(str(self.root), str(self.root), '-', '-', 'clean', [], {})
        agent = PlanningAgent(client, workspace, SessionStore(self.base / 'sessions'), approval_policy='auto')
        patches = PatchManager(self.root, logger.run_id, self.base / 'backups').install(agent)
        return RecoveryRunner(agent, patches, command=self.command, **kwargs), logger

    def test_wrong_then_correct_with_real_tests_and_metrics(self):
        runner, logger = self.runner(repair(1) + repair(2))
        result = runner.run('Make value equal 2')
        summary = logger.finish(iterations=result['iterations'])
        self.assertTrue(result['passed'])
        self.assertEqual([r['passed'] for r in result['rounds']], [False, True])
        self.assertEqual(result['retries'], 1)
        self.assertEqual(summary['by_layer']['edit']['api_calls'], 2)
        self.assertEqual(summary['by_layer']['recovery']['api_calls'], 2)
        self.assertFalse(summary['usage_complete'])
        self.assertIn('AssertionError', runner.agent.model_client.client.prompts[2])
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 2\n')
        self.assertEqual(sum(e.get('name') == 'write_file' for e in runner.agent.session['history']), 2)

    def test_exhaustion_rolls_back(self):
        runner, _ = self.runner(repair(1) + repair(3), max_retries=1)
        result = runner.run('fix')
        self.assertEqual(result['status'], 'exhausted')
        self.assertEqual(result['iterations'], 2)
        self.assertEqual(result['rollback_status'], 'rolled_back')
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 0\n')

    def test_zero_retries_and_timeout_feedback(self):
        runner, _ = self.runner(repair(1), max_retries=0,
            test_runner=lambda: dict(passed=False, status='timeout', exit_code=None, summary='timeout', wall_seconds=0))
        result = runner.run('fix')
        self.assertEqual(result['iterations'], 1)
        self.assertEqual(result['status'], 'exhausted')

    def test_disabled_does_not_test_or_rollback(self):
        def forbidden():
            raise AssertionError('tests must not run')
        runner, _ = self.runner(repair(1) + ['<final>done</final>'], enabled=False, test_runner=forbidden)
        result = runner.run('fix')
        self.assertIsNone(result['passed'])
        self.assertEqual(result['status'], 'unverified')
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 1\n')

    def test_model_failure_after_wrong_edit_rolls_back(self):
        runner, logger = self.runner(repair(1))
        result = runner.run('fix')
        self.assertEqual(result['status'], 'error')
        self.assertEqual(logger.summary()['failed_calls'], 1)
        self.assertEqual(result['retries'], 1)
        self.assertEqual(result['attempts_started'], 2)
        self.assertEqual(result['iterations'], 1)
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 0\n')

    def test_no_edit_not_success_and_single_use(self):
        runner, _ = self.runner(['<final>done</final>'])
        self.assertEqual(runner.run('fix')['status'], 'no_edit')
        with self.assertRaises(RuntimeError):
            runner.run('again')

    def test_shared_call_budget_stops_recovery_and_rolls_back(self):
        runner, logger = self.runner(repair(1) + repair(2), budget={"max_calls": 2})
        result = runner.run('fix')
        self.assertEqual(result['status'], 'budget')
        self.assertEqual(logger.summary()['api_calls'], 2)
        self.assertEqual(result['retries'], 1)
        self.assertEqual(result['attempts_started'], 2)
        self.assertEqual(result['iterations'], 1)
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 0\n')
        self.assertEqual(result['rollback_status'], 'rolled_back')

    def test_recovery_final_without_edit_still_counts_attempt(self):
        runner, _ = self.runner(repair(1) + ['<final>cannot fix</final>'])
        result = runner.run('fix')
        self.assertEqual((result['status'], result['retries'], result['iterations']), ('no_edit', 1, 1))
        self.assertEqual(result['result_schema_version'], 2)

    def test_rollback_error_is_reported_once_without_false_restoration(self):
        runner, _ = self.runner(repair(1), max_retries=0)
        original_tool = runner.agent.run_tool
        with patch.object(runner.patches, 'rollback', side_effect=OSError('disk unavailable')) as rollback:
            result = runner.run('fix')
        self.assertEqual(rollback.call_count, 1)
        self.assertEqual(result['status'], 'rollback_failed')
        self.assertEqual(result['original_status'], 'exhausted')
        self.assertIn('disk unavailable', result['rollback_error'])
        self.assertEqual(result['rollback_status'], 'active')
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 1\n')
        self.assertIs(runner.agent.run_tool, original_tool)

    def test_token_excess_on_edit_response_never_executes_edit(self):
        runner, logger = self.runner(repair(2), budget={"max_tokens": 10})
        raw = runner.agent.model_client.client
        original_complete = raw.complete
        def counted(prompt, max_new_tokens):
            output = original_complete(prompt, max_new_tokens)
            raw.last_usage = {"prompt_tokens": 4, "completion_tokens": 2}
            return output
        raw.complete = counted
        result = runner.run('fix')
        self.assertEqual(result['status'], 'budget')
        self.assertEqual(result['iterations'], 0)
        self.assertEqual(logger.summary()['total_tokens'], 12)
        self.assertFalse(runner.patches.entries)
        self.assertEqual((self.root / 'value.py').read_text(), 'value = 0\n')

    def test_test_process_timeout_and_tail(self):
        cmd = f'{shlex.quote(sys.executable)} -c "import time; print(123, flush=True); time.sleep(2)"'
        result = run_tests(self.root, cmd, timeout=1)
        self.assertFalse(result['passed'])
        self.assertEqual(result['status'], 'timeout')
        cmd = f'{shlex.quote(sys.executable)} -c "print(\'x\'*5000); print(\'TAIL\'); raise SystemExit(1)"'
        result = run_tests(self.root, cmd, output_limit=200)
        self.assertEqual(result['exit_code'], 1)
        self.assertIn('TAIL', result['summary'])
        self.assertLessEqual(len(result['summary']), 200)


if __name__ == '__main__':
    unittest.main()
