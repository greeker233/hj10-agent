"""Verify the shipped evidence offline, without submitting issues or starting models."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class HandoffTests(unittest.TestCase):
    def test_member1_first_prompts(self):
        manifest = read(ROOT / "tasks/manual_sample/manifest.json")
        self.assertEqual(len(manifest), 5)
        for item in manifest:
            log = ROOT / "results/manual_sample" / (item["instance_id"] + ".log")
            events = map(json.loads, log.read_text(encoding="utf-8").splitlines())
            prompt = next(e["prompt"] for e in events if e["event"] == "model_call")
            snippets = prompt.partition("Relevant code snippets ranked by BM25:")[2].split("Memory:")[0]
            for target in item["expected_files"]:
                self.assertIn(target, snippets, item["instance_id"])

    def test_member2_call_ledgers(self):
        indexes = ("member2_transfer_20261029", "member2_friday_20261030", "member2_qwen35_ladder_20261030")
        dev = ROOT / "results/dev"
        seen = set()
        for name in indexes:
            for item in read(dev / (name + ".json"))["runs"]:
                run = item["run_id"]
                seen.add(run)
                ledger = read(dev / run / "ledger.json")
                self.assertEqual(run, ledger["summary"]["run_id"])
                self.assertEqual(len(ledger["calls"]), item.get("calls", item.get("api_calls")))
                tokens = sum(c["prompt_tokens"] + c["completion_tokens"] for c in ledger["calls"])
                self.assertEqual(tokens, item.get("tokens", item.get("total_tokens")))
                self.assertIsNone(ledger["summary"]["resolved"])
                self.assertTrue(read(dev / run / "verification.json"))
        self.assertEqual(len(seen), 15)

    def test_real_local_diff_changes_failing_test_to_pass(self):
        data = ROOT / "results/integration"
        result = read(data / "real.json")
        calls = [e for e in map(json.loads, (data / "real.log").read_text().splitlines())
                 if e["event"] == "model_call"]
        self.assertEqual(result["metrics"]["api_calls"], len(calls))
        self.assertEqual(result["metrics"]["total_tokens"],
                         sum(e["prompt_tokens"] + e["completion_tokens"] for e in calls))
        self.assertEqual(result["config"], "full")
        self.assertIn("Repository map (", calls[0]["prompt"])
        self.assertIn("ranked by BM25", calls[0]["prompt"])
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder) / "demo"
            shutil.copytree(ROOT / "examples/clamp", repo)
            def check():
                return subprocess.run([sys.executable, "-B", "-m", "unittest", "-q"], cwd=repo,
                                      capture_output=True, text=True)
            self.assertIn("AssertionError", check().stderr)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "apply", str(data / "real.diff")], cwd=repo, check=True)
            self.assertEqual((repo / "test_ranges.py").read_bytes(),
                             (ROOT / "examples/clamp/test_ranges.py").read_bytes())
            after = check()
            self.assertEqual(after.returncode, 0, after.stderr)
