"""
测试驱动恢复层（负责人：成员二）
================================

任务定位
--------
每次补丁后自动运行测试，把失败信息压缩后回喂给模型，让它带着反馈再修，
最多重试 N 轮（configs 里 budgets.recovery_rounds，默认 3）。
对应消融开关：layers.recovery；关闭时补丁打完即结束，不做自动验证。

对应手册章节：§2.5

需要完成的任务
--------------
1. run_tests(repo_root: str) -> dict：在目标仓库里跑 pytest
   （通过基座的 run_shell 工具执行，命令示例：python -m pytest -x -q），
   返回 {"passed": bool, "summary": 截断后的失败输出}。
2. 恢复循环：测试失败 → 把 summary 塞回会话历史 → 模型再修 → 再测，
   直到通过或达到轮数上限。轮数用尽时调用 patching.rollback 并记为失败。
3. 与计量的配合：每轮重试都是一次模型调用，确认 metrics.py 能正确累计
   （恢复轮次往往是最烧 token 的环节，它的账必须记清）。

参考资料
--------
- 思想来源：Reflexion 论文（arXiv:2303.11366）——把环境反馈变成下一轮提示，
  读摘要和第 3 节即可，半小时内能读完；
- 测试输出太长时用基座的 clip()（base_agent.py 第 54 行）截断；
- 失败输出建议只保留最后一段 traceback，塞全量 traceback 会浪费上下文。

完成标准
--------
- 构造一个"第一遍补丁有错、第二遍能修好"的玩具任务，确认循环能自愈；
- layers.recovery = false 时一次失败即停；
- 轮数上限生效，日志里能看到每一轮的测试结论。
"""

import json
import re
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from .base_agent import MiniAgent, clip, now
from .metrics import BudgetExceeded


def run_tests(repo_root, command="python -m pytest -x -q", timeout=60, output_limit=2000):
    """只运行调用方提供的开发测试命令；不得传入隐藏评测测试。"""
    if not isinstance(output_limit, int) or output_limit < 100:
        raise ValueError("output_limit must be at least 100")
    started = time.perf_counter()
    try:
        # 复用基座 shell 实现，不通过模型可自行选参数的工具入口。
        output = MiniAgent.tool_run_shell(SimpleNamespace(root=Path(repo_root).resolve()),
                                         {"command": command, "timeout": timeout})
        match = re.match(r"exit_code: (-?\d+)\n", output)
        exit_code = int(match.group(1)) if match else None
        status = "passed" if exit_code == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        exit_code, status = None, "timeout"
        def decode(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        output = f"Test timeout after {timeout}s\n{decode(exc.stdout)}\n{decode(exc.stderr)}"
    except TimeoutError:
        raise
    except Exception as exc:
        exit_code, status = None, "error"
        output = f"{type(exc).__name__}: {exc}"
    # 保留尾部 traceback，同时单独保存退出码，不让截断改变通过判定。
    summary = output if len(output) <= output_limit else "[earlier output omitted]\n" + output[-(output_limit - 25):]
    return dict(passed=status == "passed", status=status, exit_code=exit_code,
                summary=clip(summary, output_limit), wall_seconds=time.perf_counter() - started)


class _PatchChecked(Exception):
    def __init__(self, result):
        self.result = result


class RecoveryRunner:
    """每次成功编辑后测试；N 表示首次编辑失败后最多再修 N 次。"""

    def __init__(self, agent, patches, *, enabled=True, max_retries=3,
                 command="python -m pytest -x -q", timeout=60, test_runner=None,
                 recovery_state=False):
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if getattr(agent, "patch_manager", None) is not patches:
            raise ValueError("install this patch manager on the agent first")
        self.agent, self.patches = agent, patches
        self.enabled, self.max_retries = enabled, max_retries
        self.command = command
        self.recovery_state = recovery_state
        self.test_runner = test_runner or (lambda: run_tests(agent.root, command, timeout))
        self.rounds = []
        self.attempts_started = 0
        self.used = False

    def _record(self, name, content):
        self.agent.record(dict(role="tool", name=name, args={}, content=content, created_at=now()))

    def _failure(self, status, detail):
        original_status = status
        rollback_error = None
        try:
            self.patches.rollback()
        except Exception as exc:
            rollback_error = f"{type(exc).__name__}: {exc}"
            self._record("rollback", f"error: {rollback_error}")
            status = "rollback_failed"
        else:
            self._record("rollback", "Restored files tracked by patch manager.")
        return dict(result_schema_version=2, status=status, original_status=original_status,
                    rollback_error=rollback_error, passed=False, iterations=len(self.rounds),
                    attempts_started=self.attempts_started,
                    retries=max(0, self.attempts_started - 1), rounds=self.rounds, detail=detail,
                    rollback_status=self.patches.status)

    def run(self, issue):
        if self.used:
            raise RuntimeError("RecoveryRunner is single-use")
        self.used = True
        original = self.agent.run_tool
        def checked(name, args):
            result = original(name, args)
            if name not in ("write_file", "patch_file") or result.startswith("error:"):
                return result
            # ask() 将被中断，所以先保存它通常会保存的编辑轨迹。
            self.agent.record(dict(role="tool", name=name, args=args, content=result, created_at=now()))
            self.agent.note_tool(name, args, result)
            verdict = self.test_runner()
            self.rounds.append(dict(iteration=len(self.rounds) + 1, **verdict))
            self._record("run_tests", f"status: {verdict['status']}\n{verdict['summary']}")
            raise _PatchChecked(verdict)
        if self.enabled:
            self.agent.run_tool = checked
        try:
            if not self.enabled:
                self.attempts_started = 1
                answer = self.agent.ask(issue)
                return dict(result_schema_version=2, status="unverified", passed=None,
                            attempts_started=1, iterations=None, retries=0,
                            rounds=[], detail=answer, rollback_status=self.patches.status)
            prompt = issue
            for attempt in range(self.max_retries + 1):
                self.attempts_started += 1
                self._record("recovery_attempt", f"attempt_started: {self.attempts_started}; retry: {attempt}")
                client = self.agent.model_client
                context = client.in_layer("edit" if attempt == 0 else "recovery") if hasattr(client, "in_layer") else nullcontext()
                try:
                    with context:
                        answer = self.agent.ask(prompt)
                except _PatchChecked as event:
                    if event.result["passed"]:
                        return dict(result_schema_version=2, status="passed", passed=True,
                                    attempts_started=self.attempts_started, iterations=len(self.rounds),
                                    retries=attempt, rounds=self.rounds, detail="Development tests passed after edit.",
                                    rollback_status=self.patches.status)
                    if attempt == self.max_retries:
                        return self._failure("exhausted", "Recovery retry limit reached.")
                    prompt = (issue + "\n\nThe previous edit failed development tests. "
                              "Inspect and revise your plan, then make the next repair.\n"
                              + event.result["summary"])
                    if self.recovery_state:
                        edits = [e for e in self.agent.session['history']
                                 if e.get('name') in ('write_file', 'patch_file')
                                 and not str(e.get('content', '')).startswith('error:')]
                        latest = edits[-1] if edits else {}
                        # Observed actions only: never infer a correct file or a fix.
                        prompt += ("\n\nRecovery state (observed, not a repair suggestion):\n"
                                   + json.dumps(dict(
                                       completed_test_rounds=len(self.rounds),
                                       latest_successful_edit=dict(tool=latest.get('name'),
                                           path=latest.get('args', {}).get('path')),
                                       previous_plan=getattr(self.agent, 'plan', None)), ensure_ascii=False)
                                   + "\nThe previous edit is still on disk; it has not been rolled back. "
                                   "Use the current source and failing checks to finish or correct the repair. "
                                   "Avoid restarting unrelated searches. Planning authorization resets for "
                                   "this new attempt: submit an updated plan before editing when planning "
                                   "is enabled. Previous plans in history do not authorize this attempt.")
                else:
                    return self._failure("no_edit", "Agent ended without a successful edit: " + answer)
        except BudgetExceeded as exc:
            self._record("budget", str(exc))
            return self._failure("budget", str(exc))
        except Exception as exc:
            return self._failure("timeout" if isinstance(exc, TimeoutError) else "error",
                                 f"{type(exc).__name__}: {exc}")
        finally:
            self.agent.run_tool = original
