"""成员二真实模型开发验收；独立入口，不替代成员一的批处理 CLI。"""
import argparse
import json
import shlex
import sys
from pathlib import Path

from .base_agent import OllamaModelClient, SessionStore, WorkspaceContext
from .metrics import MeteredModelClient, RunLogger
from .planning import PlanningAgent
from .patching import PatchManager
from .recovery import RecoveryRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.5:0.8b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--no-planning", action="store_true")
    parser.add_argument("--no-recovery", action="store_true")
    parser.add_argument("--recovery-rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=100000)
    parser.add_argument("--max-calls", type=int, default=24)
    args = parser.parse_args()
    if args.recovery_rounds < 0:
        parser.error("--recovery-rounds must be non-negative")
    if args.max_tokens < 1 or args.max_calls < 1:
        parser.error("--max-tokens and --max-calls must be positive")
    logger = RunLogger(model=args.model, task_id="synthetic-member2-smoke",
                       config=("development-no-planning" if args.no_planning else "development-planning")
                       + ("-no-recovery" if args.no_recovery else "-recovery"))
    root = (Path("results/dev") / logger.run_id).resolve()
    root.mkdir(parents=True)
    target = root / "example.py"
    target.write_text("value = 0\n")
    (root / "test_example.py").write_text(
        "import unittest\nfrom example import value\nclass Check(unittest.TestCase):\n"
        "    def test_value(self):\n        self.assertEqual(value, 1)\n")
    workspace = WorkspaceContext(str(root), str(root), "-", "-", "development", [], {})
    raw = OllamaModelClient(args.model, args.host, 0.2, 0.9, 60)
    client = MeteredModelClient(raw, logger, max_tokens=args.max_tokens, max_calls=args.max_calls)
    agent = PlanningAgent(client, workspace, SessionStore(root / "sessions"),
                          planning=not args.no_planning, approval_policy="auto", max_steps=6,
                          max_new_tokens=256, max_depth=0)
    # 开发验收只允许改这个隔离目录中的示例文件，不需要任意 shell 执行。
    del agent.tools["run_shell"]
    agent.prefix = agent.build_prefix()
    patches = PatchManager(root, logger.run_id).install(agent)
    recovery = RecoveryRunner(agent, patches, enabled=not args.no_recovery,
                              max_retries=args.recovery_rounds,
                              command=f"{shlex.quote(sys.executable)} -B -m unittest discover -s . -q")
    try:
        recovery_result = recovery.run("Read example.py. Change value from 0 to 1. Do not modify test_example.py. Submit a plan before editing if submit_plan is available.")
        answer = recovery_result["detail"]
    except Exception:
        try:
            patches.rollback()
        finally:
            logger.finish(status="failed")
        raise
    succeeded = target.read_text().strip() == "value = 1" and recovery_result["passed"] is not False
    if not succeeded and recovery_result["status"] != "rollback_failed":
        patches.rollback()
    summary = logger.finish(status="completed" if succeeded else "failed", iterations=recovery_result["iterations"])
    evidence = dict(development_only=True, file_check_passed=succeeded,
                    answer=answer, summary=summary, session=str(agent.session_path),
                    backup_manifest=str(patches.directory / "manifest.json"),
                    recovery=recovery_result,
                    rollback_status=patches.status)
    (root / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(f"Evidence: {root / 'evidence.json'}")
    return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
