"""Replay the saved local clamp patch in a disposable directory. No network or model."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    if not shutil.which("git"):
        raise SystemExit("Git is required for patch replay.")
    with tempfile.TemporaryDirectory(prefix="hj10-demo-") as temp:
        repo = Path(temp) / "clamp"
        shutil.copytree(root / "examples/clamp", repo)
        patch = root / "results/integration/real.diff"
        tests = repo / "test_ranges.py"
        original = tests.read_bytes()

        def check():
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "-q", "test_ranges"],
                                  cwd=repo, text=True, capture_output=True, timeout=30)

        print("Offline replay of the saved Qwen3.5-9B patch (no new inference)")
        baseline = check()
        if baseline.returncode != 1 or "AssertionError" not in baseline.stderr:
            raise SystemExit("Unexpected baseline test result\n" + baseline.stderr)
        print("1/3  Original clamp fails the bounds test as expected.")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=repo, check=True)
        subprocess.run(["git", "apply", str(patch)], cwd=repo, check=True)
        if tests.read_bytes() != original:
            raise SystemExit("The patch changed the test file.")
        print("2/3  Applied real.diff in a temporary repository. Test file unchanged.")
        after = check()
        if after.returncode or "Ran 1 test" not in after.stderr:
            raise SystemExit("Unexpected patched test result\n" + after.stderr)
        print("3/3  PASS. The same test now passes.")


if __name__ == "__main__":
    main()
