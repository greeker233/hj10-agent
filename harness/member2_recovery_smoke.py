"""成员二双文件真实恢复开发验收；不使用正式题集、隐藏测试或模拟模型输出。"""
import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

from .base_agent import OllamaModelClient, SessionStore, WorkspaceContext, now
from .metrics import MeteredModelClient, RunLogger
from .patching import PatchManager
from .planning import PlanningAgent
from .recovery import RecoveryRunner, run_tests


ISSUE = '''Fix both small modules in this development repository.
clamp.py: clamp(value, low, high) must return the nearest value in the inclusive
interval [low, high]. Inputs satisfy low <= high.
contains.py: contains(value, low, high) must return True exactly when value is
in that inclusive interval, otherwise False. Inputs satisfy low <= high.
Use this order: read clamp.py, read contains.py, submit a plan, then edit one
source file using patch_file or write_file. Do not repeatedly read unchanged
files. After an accepted plan, take an edit action instead of reading again.
Only clamp.py and contains.py may be edited. Development tests run automatically
after each successful edit; use any failing-test feedback to finish the repair.
'''
TEST_SOURCE = '''import unittest
from clamp import clamp
from contains import contains

class RangeTests(unittest.TestCase):
    def test_clamp(self):
        for value, expected in [(-2, 0), (0, 0), (3, 3), (5, 5), (8, 5)]:
            with self.subTest(value=value):
                self.assertEqual(clamp(value, 0, 5), expected)

    def test_contains(self):
        for value, expected in [(-2, False), (0, True), (3, True), (5, True), (8, False)]:
            with self.subTest(value=value):
                self.assertIs(contains(value, 0, 5), expected)
'''


class DevelopmentAgent(PlanningAgent):
    """仅用于本开发验收：禁止 shell/子代理，只允许修改两个源文件。"""
    def run_tool(self, name, args):
        if name in ('write_file', 'patch_file'):
            try:
                target = self.path(args['path'])
                allowed = {self.root / 'clamp.py', self.root / 'contains.py'}
                if target not in allowed:
                    return 'error: development test permits edits only to clamp.py and contains.py'
            except (KeyError, TypeError, ValueError) as exc:
                return f'error: invalid development edit path: {exc}'
        return super().run_tool(name, args)


class RecordedOllamaClient(OllamaModelClient):
    """本开发任务额外保留请求与原始模型文本，明确调用真实性。"""
    def __init__(self, *args, trace_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_path = Path(trace_path)

    def complete(self, prompt, max_new_tokens):
        row = dict(created_at=now(), model=self.model, prompt=prompt,
                   max_new_tokens=max_new_tokens)
        try:
            output = super().complete(prompt, max_new_tokens)
            row.update(output=output, usage=self.last_usage)
            return output
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            with self.trace_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen3.5:4b')
    parser.add_argument('--host', default='http://127.0.0.1:11434')
    parser.add_argument('--max-tokens', type=int, default=20000)
    parser.add_argument('--max-calls', type=int, default=16)
    parser.add_argument('--recovery-rounds', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=8)
    parser.add_argument('--compact-context', action='store_true')
    args = parser.parse_args()
    if args.max_tokens < 1 or args.max_calls < 1 or args.recovery_rounds < 0 or args.max_steps < 1:
        parser.error('invalid budget')
    logger = RunLogger(model=args.model, task_id='member2-two-file-recovery', config='development-recovery-week2')
    output = (Path('results/dev') / logger.run_id).resolve()
    root = output / 'repo'
    root.mkdir(parents=True)
    (root / 'clamp.py').write_text('def clamp(value, low, high):\n    return value\n')
    (root / 'contains.py').write_text('def contains(value, low, high):\n    return False\n')
    tests = root / 'test_ranges.py'
    tests.write_text(TEST_SOURCE)
    before = {p.name: digest(p) for p in root.glob('*.py')}
    (output / 'issue.txt').write_text(ISSUE)
    command = f'{shlex.quote(sys.executable)} -B -m unittest discover -s . -q'
    baseline = run_tests(root, command)
    raw = RecordedOllamaClient(args.model, args.host, 0.2, 0.9, 60,
                               trace_path=output / 'model_calls.jsonl')
    client = MeteredModelClient(raw, logger, max_tokens=args.max_tokens, max_calls=args.max_calls)
    workspace = WorkspaceContext(str(root), str(root), '-', '-', 'development', [], {})
    agent = DevelopmentAgent(client, workspace, SessionStore(output / 'sessions'),
                             compact_context=args.compact_context,
                             approval_policy='auto', max_steps=args.max_steps, max_new_tokens=384, max_depth=0)
    del agent.tools['run_shell']
    agent.prefix = agent.build_prefix()
    patches = PatchManager(root, logger.run_id).install(agent)
    if baseline['passed']:
        result = dict(status='invalid_baseline', passed=False, iterations=0, rounds=[])
    else:
        result = RecoveryRunner(agent, patches, max_retries=args.recovery_rounds,
                                command=command).run(ISSUE)
    unchanged_tests = digest(tests) == before['test_ranges.py']
    accepted = bool(result['passed'] and unchanged_tests)
    # 不能将“最终通过”误当成已触发恢复；单独验证先失败再通过。
    recovered = accepted and len(result['rounds']) >= 2 and not result['rounds'][0]['passed']
    summary = logger.finish(status='completed' if accepted else 'failed', iterations=result['iterations'])
    evidence = dict(development_only=True, simulated_model=False, injected_fault_after_model=False,
                    scenario='two_file_incremental_repair', issue=ISSUE,
                    effective_config=dict(model=args.model, temperature=0.2, top_p=0.9,
                        seed=None, max_steps_per_attempt=args.max_steps, max_new_tokens=384, **{k:v for k,v in vars(args).items() if k != 'model'}),
                    baseline=baseline, recovery=result, recovery_observed=recovered,
                    test_file_unchanged=unchanged_tests, before_sha256=before,
                    after_sha256={p.name:digest(p) for p in root.glob('*.py')},
                    summary=summary, session=str(agent.session_path),
                    raw_model_trace=str(raw.trace_path), backup_manifest=str(patches.directory / 'manifest.json'))
    path = output / 'evidence.json'
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps(dict(run_id=logger.run_id, status=result['status'], recovery_observed=recovered,
                         tests_unchanged=unchanged_tests, iterations=result['iterations'],
                         attempts_started=result.get('attempts_started'), retries=result.get('retries'),
                         api_calls=summary['api_calls'], total_tokens=summary['total_tokens'],
                         wall_seconds=summary['wall_seconds'], evidence=str(path)), ensure_ascii=False, indent=2))
    return 0 if recovered else 1


if __name__ == '__main__':
    raise SystemExit(main())
