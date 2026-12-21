import json
import tempfile
import unittest
from pathlib import Path
from harness.base_agent import FakeModelClient, SessionStore, WorkspaceContext
from harness.member2_swe_dev import DevAgent

class FeedbackWindowTests(unittest.TestCase):
    def test_full_recent_result_and_latest_error_survive_without_history_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=DevAgent(FakeModelClient([]), WorkspaceContext(d,d,'-','-','clean',[],{}), SessionStore(root/'sessions'), feedback_window=True)
            for i in range(10):
                a.record(dict(role='tool',name='read_file',args={'path':str(i)},content='x'*3500+' END'+str(i)))
            a.record(dict(role='tool',name='read_file',args={},content='LATEST ERROR'))
            old=json.dumps(a.session)
            text=a.history_text()
            self.assertIn('END9',text)
            self.assertIn('LATEST ERROR',text)
            self.assertNotIn('END0',text)
            self.assertLessEqual(len(text),12000)
            self.assertEqual(old,json.dumps(a.session))
            a.feedback_window=False
            self.assertNotIn('END9',a.history_text())

    def test_dialogue_has_tool_roles_and_latest_feedback(self):
        with tempfile.TemporaryDirectory() as d:
            a=DevAgent(FakeModelClient([]), WorkspaceContext(d,d,'-','-','clean',[],{}), SessionStore(Path(d)/'sessions'), feedback_window=True, structured_dialogue=True)
            a.record(dict(role='tool', name='read_file', args={'path':'a.py'},content='SOURCE END'))
            prompt=a.prompt('Fix issue')
            self.assertEqual(prompt.messages[0]['role'],'system')
            self.assertEqual(prompt.messages[1],dict(role='user',content='Fix issue'))
            self.assertIn('read_file',prompt.messages[2]['content'])
            self.assertEqual(prompt.messages[2]['role'],'assistant')
            self.assertIn('SOURCE END',prompt.messages[-1]['content'])
            a.structured_dialogue=False
            self.assertFalse(hasattr(a.prompt('Fix issue'),'messages'))

    def test_action_state_uses_observations_and_active_plan(self):
        with tempfile.TemporaryDirectory() as d:
            a=DevAgent(FakeModelClient([]), WorkspaceContext(d,d,'-','-','clean',[],{}), SessionStore(Path(d)/'sessions'), feedback_window=True, structured_dialogue=True, action_state=True)
            a.record(dict(role='user',content='task'))
            for start in (1,20):
                a.record(dict(role='tool',name='read_file',args={'path':'a.py','start':start},content='observed source'))
            self.assertIn('now submit_plan',a.prompt('task').messages[-1]['content'])
            a.tool_submit_plan(dict(cause='diagnosis',files=['a.py'],checks=['test']))
            self.assertIn('Next make the planned minimal edit',a.prompt('task').messages[-1]['content'])
            a.record(dict(role='user',content='next task'))
            a.plan=None
            a.plan_paths=set()
            self.assertNotIn('now submit_plan',a.prompt('next task').messages[-1]['content'])

    def test_phase_prompts_require_plan_then_edit_without_inventing_answer(self):
        with tempfile.TemporaryDirectory() as d:
            a=DevAgent(FakeModelClient([]), WorkspaceContext(d,d,'-','-','clean',[],{}), SessionStore(Path(d)/'sessions'), feedback_window=True, structured_dialogue=True, action_state=True, phased_actions=True)
            a.record(dict(role='user',content='generic issue'))
            for start in (1,10):
                a.record(dict(role='tool',name='read_file',args={'path':'source.py','start':start},content='source'))
            prompt=a.prompt('generic issue')
            self.assertIn('workflow phase: PLAN',prompt.messages[0]['content'])
            self.assertIn('insufficient',prompt.messages[0]['content'])
            self.assertNotIn('PersonName',json.dumps(prompt.messages))
            a.tool_submit_plan(dict(cause='model diagnosis',files=['source.py'],checks=['tests']))
            self.assertIn('workflow phase: EDIT',a.prompt('generic issue').messages[0]['content'])
