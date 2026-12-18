"""Offline handoff checks. Model replies are scripted. Git, BM25 and tests are real."""
import io
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.base_agent import FakeModelClient
from harness.cli import build_arg_parser, run_task

ROOT = Path(__file__).resolve().parents[1]


def tool(name, **args):
    return '<tool>' + json.dumps(dict(name=name, args=args)) + '</tool>'


PLAN = tool("submit_plan", cause="wrong sign", files=["calc.py"], checks=["unittest"])
FIX = tool("patch_file", path="calc.py", old_text="return a - b", new_text="return a + b")
WRONG = tool("patch_file", path="calc.py", old_text="return a - b", new_text="return a * b")
REPAIR = tool("patch_file", path="calc.py", old_text="return a * b", new_text="return a + b")
DONE = "<final>Done</final>"


class Script(FakeModelClient):
    last_usage = {"prompt_tokens": 11, "completion_tokens": 3}


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.source = self.repo / "calc.py"
        self.original = "def add(a, b):\n    return a - b\n"
        self.source.write_text(self.original)
        (self.repo / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\nclass Check(unittest.TestCase):\n"
            "    def test_sum(self):\n        self.assertEqual(add(3, 4), 7)\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "Fixture")
        self.issue = self.base / "dev-sum.txt"
        self.issue.write_text("The add function returns the wrong sum.")
        self.out = self.base / "candidate.diff"
        self.command = f"{shlex.quote(sys.executable)} -B -m unittest -q"

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)

    def invoke(self, outputs, *flags):
        args = build_arg_parser().parse_args([
            "--task", str(self.issue), "--cwd", str(self.repo), "--output", str(self.out),
            "--test-command", self.command, "--config", str(ROOT / "configs/default.json"), *flags])
        self.client = None if outputs is None else Script(outputs)
        result = run_task(args, self.client)
        self.assertEqual(result, json.loads(self.out.with_suffix(".json").read_text()))
        self.events = [json.loads(line) for line in self.out.with_suffix(".log").read_text().splitlines()]
        self.assertEqual({e["run_id"] for e in self.events}, {result["run_id"]})
        return result

    def test_six_variants_and_applicable_diffs(self):
        for name in ("full", "no-map", "no-retrieval", "no-planning", "no-recovery", "bare"):
            with self.subTest(name=name):
                planning = name not in ("bare", "no-planning")
                recovery = name not in ("bare", "no-recovery")
                flags = [] if name == "full" else ["--" + name]
                r = self.invoke(([PLAN] if planning else []) + [FIX, DONE], *flags)
                self.assertEqual(r["status"], "completed", r["error"])
                self.assertEqual(r["config"], name)
                self.assertEqual(r["recovery"]["status"], "passed" if recovery else "unverified")
                prompt = self.client.prompts[0]
                self.assertEqual("Repository map (" in prompt, name not in ("bare", "no-map"))
                self.assertEqual("ranked by BM25" in prompt, name not in ("bare", "no-retrieval"))
                self.assertEqual("submit_plan" in prompt, planning)
                self.assertIn("run_tests(", prompt)
                self.assertNotIn("run_shell(", prompt)
                self.assertIn("+    return a + b", self.out.read_text())
                self.source.write_text(self.original)
                self.git("apply", "--check", str(self.out))
                self.assertEqual(self.git("status", "--porcelain").stdout, b"")

    def test_failure_repair_and_ledger(self):
        r = self.invoke([FIX, PLAN, WRONG, PLAN, REPAIR])
        self.assertEqual(r["status"], "completed", r["error"])
        self.assertEqual(r["patch_failures"][0]["reason"], "planning_rejected")
        self.assertEqual([x["passed"] for x in r["recovery"]["rounds"]], [False, True])
        self.assertIn("AssertionError", self.client.prompts[3])
        self.assertEqual(r["recovery"]["retries"], 1)
        self.assertNotIn("return a * b", self.out.read_text())
        m = r["metrics"]
        self.assertEqual(m["total_tokens"], 70)
        self.assertEqual(m["by_layer"]["planning"]["api_calls"], 1)
        self.assertEqual(m["by_layer"]["recovery"]["api_calls"], 2)
        self.assertEqual(json.loads(Path(r["ledger_path"]).read_text())["calls"], m["calls"])
        self.assertEqual(len([e for e in self.events if e["event"] == "model_call"]), 5)
        self.assertIsNone(m["resolved"])
        self.assertIsNone(m["regressions"])

    def test_failures_restore_and_export_nothing(self):
        for status, flags in (("exhausted", ["--recovery-rounds", "0"]),
                              ("budget", ["--max-calls", "2"]),
                              ("model_error", [])):
            with self.subTest(status=status):
                r = self.invoke([PLAN, WRONG], *flags)
                self.assertEqual(r["status"], status, r["error"])
                self.assertEqual(r["rollback_status"], "rolled_back")
                self.assertEqual(self.source.read_text(), self.original)
                self.assertEqual(self.out.read_bytes(), b"")
                self.assertEqual(r["metrics"]["api_calls"], 3 if status == "model_error" else 2)

    def test_threshold_keeps_raw_output_without_applying_it(self):
        r = self.invoke([PLAN, FIX], "--max-tokens", "20")
        self.assertEqual(r["status"], "budget")
        self.assertEqual(r["metrics"]["total_tokens"], 28)
        self.assertEqual(self.source.read_text(), self.original)
        self.assertEqual([e["raw_output"] for e in self.events if e["event"] == "model_call"], [PLAN, FIX])

    def test_local_seed_and_missing_usage(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"response":"ok"}')) as request:
            r = self.invoke(None, "--model-profile", "weak")
        options = json.loads(request.call_args.args[0].data)["options"]
        self.assertEqual((options["seed"], options["num_ctx"]), (42, 16384))
        self.assertEqual(r["model"], "qwen3.5:9b")
        self.assertEqual(r["status"], "budget")
        self.assertFalse(r["metrics"]["usage_complete"])

    def test_dev_api_profile_no_live_requests(self):
        for name in ("medium", "strong"):
            with self.subTest(name=name):
                r = self.invoke([DONE], "--model-profile", name)
                self.assertEqual(r["compute_source"], "api")
                self.assertEqual(r["status"], "empty_patch")
                self.assertIsNone(r["metrics"]["cost_usd"])

    def test_untrusted_shell_and_existing_file_replacement_denied(self):
        r = self.invoke([tool("run_shell", command="echo x > extra"),
                         tool("write_file", path="calc.py", content="changed"), DONE], "--bare")
        self.assertEqual(r["status"], "empty_patch")
        self.assertFalse((self.repo / "extra").exists())
        self.assertEqual(self.source.read_text(), self.original)

    def test_new_file_only_without_test_side_effects(self):
        create = tool("write_file", path="new.py", content="x = 1\n")
        r = self.invoke([create], "--no-planning", "--test-command", "echo test > temporary.txt")
        self.assertEqual(r["status"], "completed")
        self.assertNotIn("temporary.txt", self.out.read_text())
        (self.repo / "new.py").unlink()
        self.git("apply", "--check", str(self.out))

    def test_task_timeout_during_check_rolls_back(self):
        from harness.cli import TaskTimeoutError
        with patch("harness.base_agent.MiniAgent.tool_run_shell", side_effect=TaskTimeoutError("expired")):
            r = self.invoke([PLAN, FIX])
        self.assertEqual(r["status"], "timeout")
        self.assertEqual(r["rollback_status"], "rolled_back")
        self.assertEqual(self.source.read_text(), self.original)
        self.assertEqual(self.out.read_bytes(), b"")

    def test_dirty_tree_refused(self):
        self.source.write_text("unrelated work")
        r = self.invoke([FIX], "--bare")
        self.assertEqual(r["status"], "error")
        self.assertEqual(self.client.prompts, [])
        self.assertEqual(self.source.read_text(), "unrelated work")


if __name__ == "__main__":
    unittest.main()
