"""One pinned SWE-bench Lite dev task; native development checks, not official scoring."""
import hashlib
import argparse
import difflib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from .base_agent import SessionStore, WorkspaceContext
from .member2_recovery_smoke import RecordedOllamaClient, digest
from .metrics import MeteredModelClient, RunLogger
from .patching import PatchManager
from .planning import PlanningAgent
from .recovery import RecoveryRunner, run_tests


TASK = 'pydicom__pydicom-1139'
BASE = 'b9fb05c177b685bf683f7f57b2d57374eb7d882d'
REPRO = '''import unittest
from pydicom import Dataset
from pydicom.valuerep import PersonName

class IssueReproduction(unittest.TestCase):
    def test_issue_membership(self):
        ds = Dataset()
        ds.PatientName = 'SomeName'
        self.assertTrue('S' in ds.PatientName)
        self.assertFalse('Z' in ds.PatientName)

    def test_iteration(self):
        for text in ('SomeName', 'Family^Given', ''):
            with self.subTest(text=text):
                self.assertEqual(list(PersonName(text)), list(text))

if __name__ == '__main__':
    unittest.main(verbosity=2)
'''


class DialoguePrompt(str):
    def __new__(cls, text, messages):
        obj = super().__new__(cls, text)
        obj.messages = messages
        return obj


class DevAgent(PlanningAgent):
    def __init__(self, *args, feedback_window=False, structured_dialogue=False, action_state=False, phased_actions=False, **kwargs):
        self.phased_actions = phased_actions
        self.action_state = action_state
        self.structured_dialogue = structured_dialogue
        self.feedback_window = feedback_window
        super().__init__(*args, **kwargs)

    def prompt(self, user_message):
        text = super().prompt(user_message)
        if not self.structured_dialogue:
            return text
        messages = [dict(role='system', content=self.prefix),
                    dict(role='user', content=user_message)]
        # Same recent result window, but explicit conversational roles.
        selected, size = [], 0
        for item in reversed(self.session['history']):
            if item['role'] == 'user':
                continue
            label = item['role']
            if label == 'tool':
                label += ':' + item['name'] + ' ' + json.dumps(item.get('args', {}))
            block = '[' + label + ']\n' + str(item['content'])
            if size + len(block) + 2 > 12000:
                break
            selected.append(item)
            size += len(block) + 2
        for item in reversed(selected):
            if item['role'] == 'tool':
                if item['name'] in self.tools:
                    messages.append(dict(role='assistant', content='<tool>' + json.dumps(
                        dict(name=item['name'], args=item.get('args', {}))) + '</tool>'))
                messages.append(dict(role='user', content='Tool/runtime feedback (' + item['name'] + '):\n' + str(item['content'])))
            else:
                messages.append(dict(role='assistant', content=str(item['content'])))
        if self.action_state:
            events = self.session['history']
            start = max((i for i,e in enumerate(events) if e['role']=='user'), default=-1)
            events = events[start+1:]
            reads = [e for e in events if e.get('name')=='read_file' and not str(e['content']).startswith('error:')]
            misses = [e.get('args',{}).get('pattern','') for e in events if e.get('name')=='search' and e['content']=='(no matches)']
            state = 'Execution state: ' + str(len([e for e in events if e.get('name') in self.tools])) + ' tool steps used in this attempt. '
            state += 'Already read: ' + json.dumps([e.get('args') for e in reads]) + '. '
            state += 'Searches with no matches: ' + json.dumps(misses) + '. '
            state += 'Do not restart the investigation or repeat these searches. Issue names can differ from the checked-out code; reason from observed source. '
            if not self.planning_enabled:
                state += 'Planning is disabled. Inspect the relevant source and make the minimal supported edit.'
            elif self.has_valid_plan():
                state += 'Active approved plan: ' + json.dumps(self.plan) + '. Next make the planned minimal edit; tests run automatically.'
            elif len(reads) >= 2:
                state += 'No approved plan yet. You have inspected source: now submit_plan with your best supported diagnosis, files and checks, then edit. If a specific critical detail is missing, read only that missing range instead of restarting search.'
            else:
                state += 'No approved plan yet. Locate and inspect the relevant source, then submit_plan before editing.'
            messages.append(dict(role='user', content=state))
            if self.phased_actions and (self.has_valid_plan() or len(reads) >= 2):
                recent_tools = [e for e in events if e.get('role') == 'tool' and e.get('name') in self.tools]
                patch_rejected = bool(self.execution_guidance and recent_tools
                    and recent_tools[-1].get('name') == 'patch_file'
                    and 'old_text must occur exactly once' in str(recent_tools[-1].get('content', '')))
                if patch_rejected and self.has_valid_plan():
                    phase = 'REPAIR_PATCH'
                    names = ('read_file', 'patch_file', 'write_file')
                    instruction = ('The last exact patch was rejected; no edit happened. Read a narrow '
                                   'source range to obtain literal old_text, then retry within the approved '
                                   'plan. Do not guess whitespace or copy displayed line numbers.')
                elif self.has_valid_plan():
                    phase = 'EDIT'
                    names = ('patch_file', 'write_file')
                    instruction = 'Apply the smallest supported source change from your approved plan now. Do not restart investigation.'
                else:
                    phase = 'PLAN'
                    names = ('submit_plan',)
                    instruction = 'Use the source already observed to state your diagnosis and verification plan now. Do not restart investigation.'
                schema = {name: self.tools[name]['schema'] for name in names}
                messages[0] = dict(role='system', content=self.prefix + '\n\nCurrent bounded workflow phase: ' + phase + '. Only these tools are available in this phase: ' + json.dumps(schema) + '. Return exactly one tool call. If evidence is genuinely insufficient, return a final answer explaining the missing evidence instead of inventing a fix.')
                messages.append(dict(role='user', content=instruction))
        return DialoguePrompt(text, messages)

    def history_text(self):
        if not self.feedback_window:
            return super().history_text()
        # Keep complete recent tool results (already bounded by base run_tool).
        # Drop oldest blocks instead of clipping the tail containing newest feedback.
        blocks, size = [], 0
        for item in reversed(self.session['history']):
            if item['role'] == 'user':
                continue  # Current request is included separately by prompt().
            label = item['role']
            if label == 'tool':
                label += ':' + item['name'] + ' ' + json.dumps(item.get('args', {}))
            block = '[' + label + ']\n' + str(item['content'])
            if size + len(block) + 2 > 12000:
                break
            blocks.append(block)
            size += len(block) + 2
        return '\n\n'.join(reversed(blocks)) or '- empty'

    def run_tool(self, name, args):
        if name in ('write_file', 'patch_file'):
            try:
                rel = self.path(args['path']).relative_to(self.root)
                if (not rel.parts or rel.parts[0] != 'pydicom'
                        or 'tests' in rel.parts or rel.suffix != '.py'):
                    return 'error: only pydicom source .py files outside tests may be edited'
            except (KeyError, TypeError, ValueError) as exc:
                return f'error: invalid development edit path: {exc}'
        return super().run_tool(name, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from .member2_dev_cases import CASES
    parser.add_argument('--task-id', choices=[TASK, *CASES], default=TASK)
    parser.add_argument('--max-tokens', type=int, default=30000)
    parser.add_argument('--provider', choices=['ollama', 'deepseek', 'qwen-api'])
    parser.add_argument('--model-profile', choices=['weak', 'medium', 'strong'])
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--num-ctx', type=int)
    parser.add_argument('--execution-guidance', action='store_true')
    parser.add_argument('--recovery-state', action='store_true')
    parser.add_argument('--no-planning', action='store_true')
    parser.add_argument('--no-recovery', action='store_true')
    parser.add_argument('--feedback-window', action='store_true')
    parser.add_argument('--structured-dialogue', action='store_true')
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--action-state', action='store_true')
    parser.add_argument('--phased-actions', action='store_true')
    args = parser.parse_args()
    profile_path = Path(__file__).resolve().parents[1] / 'configs/member2_models.json'
    profile_config = json.loads(profile_path.read_text())
    profile = profile_config['profiles'].get(args.model_profile, {})
    if args.model_profile and (args.model or args.provider):
        parser.error('use --model-profile or explicit --provider/--model, not both')
    args.provider = args.provider or profile.get('provider', 'ollama')
    model = args.model or profile.get('model') or ('deepseek-v4-pro' if args.provider == 'deepseek' else 'qwen3.5:4b')
    seed = args.seed if args.seed is not None else profile.get('seed')
    num_ctx = args.num_ctx if args.num_ctx is not None else profile.get('num_ctx')
    if args.provider == 'deepseek' and (model != 'deepseek-v4-pro' or seed is not None or num_ctx is not None):
        parser.error('DeepSeek adapter supports deepseek-v4-pro with no seed/num_ctx override')
    if args.provider == 'qwen-api' and not (args.model_profile or args.model):
        parser.error('qwen-api requires an explicit --model or --model-profile medium')
    if num_ctx is not None and (args.provider != 'ollama' or num_ctx < 1024):
        parser.error('--num-ctx requires Ollama and a value >= 1024')
    if args.no_planning and args.phased_actions:
        parser.error('--phased-actions requires planning; omit it with --no-planning')
    if not 1 <= args.max_tokens <= 100000:
        parser.error('--max-tokens must be in [1, 100000]')
    if args.phased_actions and not args.action_state:
        parser.error('--phased-actions requires --action-state')
    if args.action_state and not args.structured_dialogue:
        parser.error('--action-state requires --structured-dialogue')
    if args.thinking and args.provider != 'deepseek':
        parser.error('--thinking currently requires DeepSeek')
    max_output = 4096 if args.thinking else 768
    if args.structured_dialogue and not args.feedback_window:
        parser.error('structured dialogue requires --feedback-window')
    # Check explicit API configuration before creating an unfinished run/ledger.
    qwen_client = None
    if args.provider == 'qwen-api':
        from .member2_qwen_api import RecordedQwenClient
        qwen_client = RecordedQwenClient(Path('unbound-model-trace'), model, seed=seed)
    inputs = Path('results/dev/swe_lite_inputs').resolve()
    case = CASES.get(args.task_id, dict(base_commit=BASE, source_dir='pydicom',
        regression='pydicom/tests/test_valuerep.py', repro=REPRO))
    source = inputs / case['source_dir']
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True)
    if commit != case['base_commit'] or dirty:
        raise RuntimeError('Source must be clean and at the pinned base commit')
    task = next(row for row in json.loads((inputs / 'dev_inputs.json').read_text())
                if row['instance_id'] == args.task_id)
    if task['base_commit'] != case['base_commit']:
        raise RuntimeError('Unexpected dataset base commit')
    python = inputs / 'venv/bin/python'
    logger = RunLogger(model=model, task_id=args.task_id, config='member2-swe-lite-dev-native',
                       compute_source='local' if args.provider == 'ollama' else 'api')
    output = Path('results/dev', logger.run_id).resolve()
    output.mkdir(parents=True)
    snapshot = output / 'harness_snapshot'
    snapshot.mkdir()
    for src in Path(__file__).parent.glob('*.py'):
        shutil.copy2(src, snapshot / src.name)
    (output / 'source_hashes.json').write_text(json.dumps({
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.iterdir()}, indent=2))
    (output / 'model_profiles_snapshot.json').write_text(json.dumps(profile_config, indent=2))
    root = output / 'repo'
    # Do not expose Git history (which contains later fixes) to the repair model.
    shutil.copytree(source, root, ignore=shutil.ignore_patterns('.git', '__pycache__', '.pytest_cache'))
    tests = output / 'issue_repro.py'
    tests.write_text(case['repro'])
    test_hash = digest(tests)
    before = {str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file()}
    (output / 'task.json').write_text(json.dumps(task, indent=2))
    env = 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. '
    repro_cmd = env + shlex.quote(str(python)) + ' -B ' + shlex.quote(str(tests))
    regression_cmd = (env + shlex.quote(str(python))
                      + ' -B -m pytest -p no:cacheprovider -q ' + shlex.quote(case['regression']))
    check_index = 0

    def check():
        nonlocal check_index
        check_index += 1
        repro = run_tests(root, repro_cmd, output_limit=20000)
        regression = run_tests(root, regression_cmd, output_limit=20000)
        detail = dict(reproduction=repro, existing_regression=regression)
        (output / f'checks-{check_index}.json').write_text(json.dumps(detail, indent=2))
        diff = []
        for p in sorted(root.rglob('*.py')):
            rel = p.relative_to(root)
            old = source / rel
            if not old.exists() or old.read_bytes() != p.read_bytes():
                diff.extend(difflib.unified_diff(
                    old.read_text().splitlines(True) if old.exists() else [],
                    p.read_text().splitlines(True), fromfile='a/' + str(rel), tofile='b/' + str(rel)))
        (output / f'patch-{check_index}.diff').write_text(''.join(diff))
        passed = repro['passed'] and regression['passed'] and digest(tests) == test_hash
        return dict(passed=passed, status='passed' if passed else 'failed',
                    summary=('Issue reproduction:\n' + repro['summary'][-1400:]
                             + '\nExisting regression:\n' + regression['summary'][-600:]))

    baseline = check()
    details = json.loads((output / 'checks-1.json').read_text())
    issue = (task['problem_statement'] + '\n\nDevelopment run: investigate using search/read tools, '
             'submit a plan, then edit source. Do not repeat unchanged reads. '
             'Only pydicom source Python files outside tests may be edited. '
             'Tests run automatically after each edit: the issue membership example, '
             'iteration over the name characters (including empty names), and existing '
             'pydicom/tests/test_valuerep.py tests. No shell or delegation in this development run.')
    if args.task_id != TASK:
        issue = (task['problem_statement'] + '\n\nDevelopment run: investigate using search/read tools, '
                 'submit a plan, then edit source. Do not repeat unchanged reads. '
                 'Only pydicom source Python files outside tests may be edited. '
                 'Tests run automatically after each edit: ' + case['description'] + '; existing '
                 + case['regression'] + '. No shell or delegation in this development run.')
    if args.no_planning:
        issue = issue.replace('submit a plan, then edit source.',
                              'planning is disabled; edit source after investigation.')
    if args.no_recovery:
        issue = issue.replace('Tests run automatically after each edit:',
                              'Automatic post-edit tests and feedback are disabled. Development check descriptions:')
    (output / 'issue.txt').write_text(issue)
    if args.provider == 'deepseek':
        from .member2_deepseek import RecordedDeepSeekClient
        raw = RecordedDeepSeekClient(output / 'model_calls.jsonl', thinking=args.thinking)
    elif args.provider == 'qwen-api':
        raw = qwen_client
        raw.trace_path = output / 'model_calls.jsonl'
    else:
        from .member2_ollama_chat import RecordedOllamaChatClient
        client_type = RecordedOllamaChatClient if args.structured_dialogue or seed is not None or num_ctx is not None else RecordedOllamaClient
        options = dict(seed=seed, num_ctx=num_ctx) if client_type is RecordedOllamaChatClient else {}
        raw = client_type(model, 'http://127.0.0.1:11434', 0.2, 0.9, 60,
                                   trace_path=output / 'model_calls.jsonl', **options)
    client = MeteredModelClient(raw, logger, max_tokens=args.max_tokens, max_calls=12)
    agent = DevAgent(client, WorkspaceContext.build(root), SessionStore(output / 'sessions'),
                     planning=not args.no_planning, execution_guidance=args.execution_guidance,
                     phased_actions=args.phased_actions, action_state=args.action_state, structured_dialogue=args.structured_dialogue, feedback_window=args.feedback_window, approval_policy='auto', max_steps=8, max_new_tokens=max_output, max_depth=0)
    del agent.tools['run_shell']
    agent.prefix = agent.build_prefix()
    patches = PatchManager(root, logger.run_id).install(agent)
    if baseline['passed'] or not details['existing_regression']['passed']:
        result = dict(status='invalid_baseline', passed=False, iterations=0, rounds=[])
    else:
        result = RecoveryRunner(agent, patches, enabled=not args.no_recovery,
                                recovery_state=args.recovery_state, max_retries=1, test_runner=check).run(issue)
    after = {str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file()}
    summary = logger.finish(status='completed' if result['passed'] is not False else 'failed',
                            iterations=result['iterations'])
    evidence = dict(development_only=True, official_resolved=None, split='dev', task=task,
                    baseline=baseline, recovery=result, summary=summary,
                    effective_config=dict(model_profile=args.model_profile, planning=not args.no_planning,
                                          recovery=not args.no_recovery, execution_guidance=args.execution_guidance,
                                          recovery_state=args.recovery_state, num_ctx=num_ctx,
                                          phased_actions=args.phased_actions, action_state=args.action_state, structured_dialogue=args.structured_dialogue, feedback_window=args.feedback_window, model=model, provider=args.provider, thinking=args.thinking, max_calls=12, max_tokens=args.max_tokens,
                                          max_steps=8, max_new_tokens=max_output, max_retries=1,
                                          temperature=None if args.thinking else 0.2, top_p=None if args.thinking else 0.9, seed=seed,
                                          compact_context=False, shell=False, max_depth=0),
                    python=str(python), checks=dict(reproduction=repro_cmd, regression=regression_cmd),
                    test_file_unchanged=digest(tests) == test_hash,
                    before_sha256=before, after_sha256=after, all_files_restored=before == after,
                    raw_model_trace=str(raw.trace_path), session=str(agent.session_path),
                    recovery_observed=bool(result['passed'] and len(result['rounds']) > 1
                                           and not result['rounds'][0]['passed']))
    if args.provider == 'deepseek':
        evidence['billing'] = dict(currency='CNY', authorized_limit=1,
            conservative_reserved_total=raw.reserved_cny, actual_invoice=None,
            note='Peak all-cache-miss estimate; uncertain calls retain reservation; not an account-wide hard cap',
            rates_per_million=dict(input_miss=9, output=27),
            source='https://api-docs.deepseek.com/zh-cn/quick_start/pricing/')
    (output / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps(dict(run_id=logger.run_id, status=result['status'], summary=summary,
                         evidence=str(output / 'evidence.json')), ensure_ascii=False, indent=2))
    return 0 if result['passed'] is not False else 1


if __name__ == '__main__':
    raise SystemExit(main())
