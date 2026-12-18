import json
import tempfile
import unittest
from pathlib import Path

from harness.base_agent import FakeModelClient, SessionStore, WorkspaceContext
from harness.planning import PlanningAgent, validate_plan


def call(name, **args):
    return '<tool>' + json.dumps(dict(name=name, args=args)) + '</tool>'


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.plan = dict(cause="wrong constant", files=["a.py"], checks=["read back a.py"])

    def agent(self, outputs=(), **kwargs):
        workspace = WorkspaceContext(str(self.root), str(self.root), "-", "-", "clean", [], {})
        return PlanningAgent(FakeModelClient(outputs), workspace, SessionStore(self.root / "sessions"),
                             approval_policy="auto", max_steps=8, **kwargs)

    def test_schema(self):
        self.assertTrue(validate_plan(self.plan))
        for bad in (None, {}, dict(self.plan, files=[]), dict(self.plan, checks=[""]),
                    dict(self.plan, cause=" "), dict(self.plan, files="a.py")):
            self.assertFalse(validate_plan(bad))

    def test_two_rejected_edits_then_plan_and_edit(self):
        edit = call("write_file", path="a.py", content="value = 1\n")
        agent = self.agent([edit, edit, call("submit_plan", **self.plan), edit, '<final>done</final>'])
        self.assertEqual(agent.ask("Fix a.py"), "done")
        self.assertEqual((self.root / "a.py").read_text(), "value = 1\n")
        history = agent.session["history"]
        errors = [e for e in history if e["role"] == "tool" and "请先提交计划" in e["content"]]
        self.assertEqual(len(errors), 2)
        accepted = next(i for i,e in enumerate(history) if e["content"].startswith("Accepted plan:"))
        edited = next(i for i,e in enumerate(history) if e["content"].startswith("wrote a.py"))
        self.assertLess(accepted, edited)
        persisted = json.loads(agent.session_path.read_text())
        self.assertEqual(persisted["history"], history)

    def test_no_planning_and_isolation(self):
        agent = self.agent(planning=False)
        self.assertNotIn("submit_plan", agent.tools)
        self.assertTrue(agent.run_tool("write_file", {"path": "a.py", "content": "ok"}).startswith("wrote"))
        self.assertIn("请先提交计划", self.agent().run_tool("write_file", {"path": "b.py", "content": "no"}))

    def test_scope_and_path_validation(self):
        agent = self.agent()
        for path in ("../outside.py", str(self.root / "a.py"), "."):
            self.assertIn("error:", agent.run_tool("submit_plan", dict(self.plan, files=[path])))
        agent.run_tool("submit_plan", self.plan)
        self.assertIn("outside the accepted plan", agent.run_tool("write_file", {"path": "b.py", "content": "no"}))
        self.assertFalse((self.root / "b.py").exists())

    def test_plan_cannot_override_approval_or_readonly(self):
        agent = self.agent(read_only=True)
        agent.run_tool("submit_plan", self.plan)
        self.assertIn("approval denied", agent.run_tool("write_file", {"path": "a.py", "content": "no"}))

    def test_new_task_and_reset_require_new_plan(self):
        agent = self.agent(['<final>done</final>'])
        agent.run_tool("submit_plan", self.plan)
        agent.ask("new task")
        self.assertFalse(agent.has_valid_plan())
        agent.run_tool("submit_plan", self.plan)
        agent.reset()
        self.assertFalse(agent.has_valid_plan())


if __name__ == "__main__":
    unittest.main()
