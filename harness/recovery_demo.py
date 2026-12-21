"""确定性模型响应 + 真实 unittest 进程，验收恢复/耗尽/关闭三条路径。"""
import json
import shlex
import sys
from pathlib import Path

from .base_agent import FakeModelClient, SessionStore, WorkspaceContext
from .metrics import MeteredModelClient, RunLogger
from .patching import PatchManager
from .planning import PlanningAgent
from .recovery import RecoveryRunner


def repair(value):
    calls = [('submit_plan', dict(cause='incorrect value', files=['value.py'], checks=['run development unittest'])),
             ('write_file', dict(path='value.py', content=f'value = {value}\n'))]
    return ['<tool>' + json.dumps(dict(name=name, args=args)) + '</tool>' for name,args in calls]


def main():
    for scenario, outputs, enabled in (
        ('self-heal', repair(1) + repair(2), True),
        ('exhausted', repair(1) + repair(3), True),
        ('disabled', repair(1) + ['<final>done</final>'], False),
    ):
        logger = RunLogger(model='scripted-no-real-tokens', task_id='recovery-demo-' + scenario, config='development')
        output = (Path('results/dev') / logger.run_id).resolve()
        root = output / 'repo'
        root.mkdir(parents=True)
        (root / 'value.py').write_text('value = 0\n')
        (root / 'test_value.py').write_text('import unittest\nfrom value import value\nclass Check(unittest.TestCase):\n    def test_value(self):\n        self.assertEqual(value, 2)\n')
        workspace = WorkspaceContext(str(root), str(root), '-', '-', 'development', [], {})
        client = MeteredModelClient(FakeModelClient(outputs), logger)
        agent = PlanningAgent(client, workspace, SessionStore(output / 'sessions'), approval_policy='auto')
        patches = PatchManager(root, logger.run_id).install(agent)
        command = f'{shlex.quote(sys.executable)} -B -m unittest discover -s . -q'
        result = RecoveryRunner(agent, patches, enabled=enabled, max_retries=1, command=command).run('Make value equal 2.')
        expected = {'self-heal': ('passed', 'value = 2\n'), 'exhausted': ('exhausted', 'value = 0\n'), 'disabled': ('unverified', 'value = 1\n')}
        assert (result['status'], (root / 'value.py').read_text()) == expected[scenario]
        summary = logger.finish(status='failed' if result['passed'] is False else 'completed', iterations=result['iterations'] if enabled else None)
        evidence = dict(development_only=True, simulated_model=True, real_test_process=True,
                        scenario=scenario, result=result, metrics=summary,
                        session=str(agent.session_path), backup_manifest=str(patches.directory / 'manifest.json'))
        path = output / 'evidence.json'
        path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
        print(f'{scenario}: {result["status"]}; evidence: {path}')


if __name__ == '__main__':
    main()
