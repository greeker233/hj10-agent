import json
import tempfile
import unittest
from pathlib import Path
from harness.base_agent import FakeModelClient, SessionStore, WorkspaceContext
from harness.planning import PlanningAgent

class CompactContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name).resolve()
        workspace = WorkspaceContext(str(root), str(root), '-', '-', 'clean', [], {})
        self.agent = PlanningAgent(FakeModelClient([]), workspace, SessionStore(root/'sessions'), compact_context=True)

    def test_latest_feedback_preserved_without_mutating_session(self):
        for i in range(20):
            self.agent.record(dict(role='tool', name='read_file', args={'path':f'{i}.py'}, content='x'*3000))
        self.agent.record(dict(role='tool', name='run_tests', args={}, content='LATEST ASSERTION'))
        before = json.dumps(self.agent.session)
        prompt = self.agent.prompt('CURRENT ISSUE')
        self.assertIn('LATEST ASSERTION', prompt)
        self.assertIn('CURRENT ISSUE', prompt)
        self.assertNotIn('0.py', prompt)
        self.assertEqual(json.dumps(self.agent.session), before)
        self.assertLess(len(prompt), 10000)

    def test_repeated_plan_guides_edit_and_new_task_clears_authorization(self):
        plan = dict(cause='bug', files=['a.py'], checks=['test'])
        self.agent.run_tool('submit_plan', plan)
        self.assertIn('already accepted', self.agent.run_tool('submit_plan', plan))
        self.assertIn('Accepted active plan', self.agent.prompt('fix'))
        self.agent.model_client.outputs = ['<final>done</final>']
        self.agent.ask('new task')
        self.assertIn('No active plan', self.agent.prompt('new task'))

    def test_default_keeps_original_prompt(self):
        self.agent.compact_context = False
        self.assertIn('Transcript:', self.agent.prompt('fix'))
        self.assertIn(self.agent.prefix, self.agent.prompt('fix'))
