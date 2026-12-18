import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from harness.base_agent import FakeModelClient, SessionStore, WorkspaceContext
from harness.patching import PatchManager
from harness.planning import PlanningAgent


class PatchingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        self.file = self.root / "a.py"
        self.file.write_bytes(b"value = 0\r\n")
        self.file.chmod(0o744)
        self.manager = PatchManager(self.root, "test", self.base / "backups")

    def agent(self, planning=False, read_only=False):
        workspace = WorkspaceContext(str(self.root), str(self.root), "-", "-", "clean", [], {})
        agent = PlanningAgent(FakeModelClient([]), workspace, SessionStore(self.base / "sessions"),
                              planning=planning, read_only=read_only, approval_policy="auto")
        self.manager.install(agent)
        return agent

    def test_multiple_edits_restore_exact_bytes_and_mode(self):
        original = hashlib.sha256(self.file.read_bytes()).hexdigest()
        agent = self.agent()
        for old, new in (("value = 0", "value = 1"), ("value = 1", "value = 2")):
            self.assertTrue(agent.run_tool("patch_file", dict(path="a.py", old_text=old, new_text=new)).startswith("patched"))
        self.manager.rollback("test")
        self.assertEqual(hashlib.sha256(self.file.read_bytes()).hexdigest(), original)
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o744)
        self.manager.rollback()
        self.assertIn("rolled back", agent.run_tool("write_file", dict(path="a.py", content="no")))

    def test_new_file_and_nested_directories_removed(self):
        agent = self.agent()
        agent.run_tool("write_file", dict(path="new/deep/b.py", content="first"))
        agent.run_tool("write_file", dict(path="new/deep/b.py", content="second"))
        self.manager.rollback()
        self.assertFalse((self.root / "new").exists())

    def test_all_failure_categories_persist_before_backup(self):
        agent = self.agent()
        self.file.write_text("same same")
        cases = [("a.py", "missing"), ("a.py", "same"), ("../outside.py", "x"), ("missing.py", "x")]
        for path, old in cases:
            self.assertTrue(agent.run_tool("patch_file", dict(path=path, old_text=old, new_text="x")).startswith("error:"))
        data = json.loads((self.manager.directory / "manifest.json").read_text())
        self.assertEqual([f["reason"] for f in data["failures"]],
                         ["old_text_not_found", "old_text_multiple_matches", "path_outside_workspace", "file_not_found"])
        self.assertEqual(data["files"], {})
        self.assertTrue(all("old_text_summary" in f and "file" in f for f in data["failures"]))

    def test_planning_reject_does_not_backup_then_accept_does(self):
        agent = self.agent(planning=True)
        edit = dict(path="a.py", content="value = 1\n")
        self.assertIn("请先提交计划", agent.run_tool("write_file", edit))
        self.assertFalse(self.manager.entries)
        agent.run_tool("submit_plan", dict(cause="wrong value", files=["a.py"], checks=["read back"]))
        self.assertTrue(agent.run_tool("write_file", edit).startswith("wrote"))
        self.manager.rollback()
        self.assertEqual(self.file.read_bytes(), b"value = 0\r\n")

    def test_approval_denial_no_backup(self):
        agent = self.agent(read_only=True)
        self.assertIn("approval denied", agent.run_tool("write_file", dict(path="a.py", content="no")))
        self.assertFalse(self.manager.entries)

    def test_symlink_replacement_blocks_rollback(self):
        self.manager.backup("a.py")
        self.file.unlink()
        outside = self.base / "outside.py"
        outside.write_text("do not touch")
        self.file.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.manager.rollback()
        self.assertEqual(outside.read_text(), "do not touch")

    def test_corrupt_backup_preflight_changes_nothing(self):
        agent = self.agent()
        agent.run_tool("write_file", dict(path="new.py", content="new"))
        agent.run_tool("write_file", dict(path="a.py", content="edited"))
        (self.manager.directory / "files/a.py").write_text("corrupt")
        with self.assertRaises(ValueError):
            self.manager.rollback()
        self.assertEqual(self.file.read_text(), "edited")
        self.assertTrue((self.root / "new.py").exists())

    def test_multiple_files_restore_without_removing_untracked_neighbor(self):
        second = self.root / 'b.py'
        second.write_bytes(b'original b\n')
        before = {p.name: p.read_bytes() for p in (self.file, second)}
        agent = self.agent()
        for name in ('a.py', 'b.py', 'new/generated.py'):
            self.assertTrue(agent.run_tool('write_file', dict(path=name, content='changed')).startswith('wrote'))
        neighbor = self.root / 'new/other.txt'
        neighbor.write_text('external file')
        self.manager.rollback()
        for name, data in before.items():
            self.assertEqual((self.root / name).read_bytes(), data)
        self.assertFalse((self.root / 'new/generated.py').exists())
        self.assertEqual(neighbor.read_text(), 'external file')

    def test_run_id_and_backup_location(self):
        with self.assertRaises(ValueError):
            PatchManager(self.root, "../escape", self.base / "backups")
        with self.assertRaises(ValueError):
            PatchManager(self.root, "internal", self.root / "backups")
        with self.assertRaises(FileExistsError):
            PatchManager(self.root, "test", self.base / "backups")
        with self.assertRaises(ValueError):
            self.manager.rollback("other")


if __name__ == "__main__":
    unittest.main()
