"""
变更规划层（负责人：成员二）
================================

任务定位
--------
强制模型"先想清楚再动手"：任何文件编辑发生之前，模型必须先提交一份结构化计划，
计划校验通过后才放行编辑工具。这是纯提示词工程 + 一个校验闸门，不需要外部依赖。
对应消融开关：configs 里 layers.planning；关闭时模型可以直接编辑。

对应手册章节：§2.3

需要完成的任务
--------------
1. PLAN_TEMPLATE：一段注入提示词的文本，要求模型在首次编辑前输出 JSON 计划：
   {"cause": "疑似原因", "files": ["要改的文件"], "checks": ["改完怎么验证"]}
   注意措辞：给的是通用框架，不能含任何具体任务的答案。
2. validate_plan(plan: dict) -> bool：三个字段齐全、files 非空才算通过。
3. 接入点：在 base_agent 的 run_tool() 执行 write_file/patch_file 之前调用
   has_valid_plan()；没交计划就返回错误提示"请先输出计划"，让模型下一轮补上。
   （实现提示：可以用一个模块级状态记录"本次任务是否已有有效计划"。）
4. 计划原文写入会话历史（base_agent 的 record 机制），供第 6 周分析
   "计划质量与成功率的关系"。

参考资料
--------
- 思路来源：Agentless 论文"先定位再修复"的分阶段流程，arXiv:2407.01489；
- 接入位置参考：base_agent.py 第 496 行 run_tool()、第 615 行 parse()。

完成标准
--------
- 开启本层后，日志里每次编辑前都有对应的有效计划；
- layers.planning = false 时模型可直接编辑，无闸门；
- 模型连续两次不交计划时，错误提示能引导它补上（观察日志确认不自爆）。
"""

import copy
import json
from pathlib import Path

from .base_agent import MiniAgent, now


PLAN_TEMPLATE = '''Before editing, submit a plan using the submit_plan tool:
<tool>{"name":"submit_plan","args":{"cause":"suspected cause","files":["relative/path.py"],"checks":["verification command or procedure"]}}</tool>
Investigate with read/search tools first when needed. Use non-empty strings and
repository-relative file paths. Edit only files listed in the accepted plan.
Submit an updated plan if the scope changes. A plan is required for each new task.
Do not use run_shell to bypass the edit planning requirement.
'''


def validate_plan(plan):
    if not isinstance(plan, dict):
        return False
    if not isinstance(plan.get("cause"), str) or not plan["cause"].strip():
        return False
    return all(isinstance(plan.get(key), list) and bool(plan[key])
               and all(isinstance(item, str) and item.strip() for item in plan[key])
               for key in ("files", "checks"))


class PlanningAgent(MiniAgent):
    """可选规划层；规划状态不放在模块全局，调用 ask() 即开始新的任务。"""

    def __init__(self, *args, planning=True, compact_context=False, execution_guidance=False, **kwargs):
        self.planning_enabled = planning
        self.compact_context = compact_context
        self.execution_guidance = execution_guidance
        self.plan = None
        self.plan_paths = set()
        super().__init__(*args, **kwargs)

    def build_tools(self):
        tools = super().build_tools()
        if self.planning_enabled:
            tools["submit_plan"] = {
                "schema": {"cause": "str", "files": "list[str]", "checks": "list[str]"},
                "risky": False,
                "description": "Submit or update the required change plan before editing.",
                "run": self.tool_submit_plan,
            }
        return tools

    def build_prefix(self):
        prefix = super().build_prefix()
        return prefix + "\n\n" + PLAN_TEMPLATE if self.planning_enabled else prefix

    def validate_tool(self, name, args):
        if name == "submit_plan" and self.planning_enabled:
            if not validate_plan(args):
                detail = "cause must be non-empty; files/checks must be non-empty lists of strings"
                if self.execution_guidance:
                    detail += ('; keep files and checks as JSON arrays, even for one item. Example: '
                               '{"cause":"observed defect","files":["relative/path.py"],'
                               '"checks":["run development tests"]}. Put all fields inside args; '
                               'correct your own plan and resubmit. No edit was executed.')
                raise ValueError(detail)
            for filename in args["files"]:
                if Path(filename).is_absolute():
                    raise ValueError("plan files must be repository-relative")
                path = self.path(filename)
                if path.is_dir():
                    raise ValueError("plan must name files, not directories")
            return
        return super().validate_tool(name, args)

    def tool_submit_plan(self, args):
        self.validate_tool("submit_plan", args)
        self.plan = copy.deepcopy(args)
        self.plan_paths = {self.path(filename) for filename in args["files"]}
        # 独立记录确保后续每次编辑均可追溯到接受的计划。
        self.record({"role": "assistant", "content": "Accepted plan: " + json.dumps(self.plan, ensure_ascii=False),
                     "created_at": now()})
        return "Plan accepted. You may edit the listed files and run the proposed checks."

    def has_valid_plan(self):
        return validate_plan(self.plan)

    def run_tool(self, name, args):
        if self.compact_context and name == "submit_plan" and self.has_valid_plan() and args == self.plan:
            return "error: this plan is already accepted; use patch_file or write_file next, or submit a changed plan"
        if self.planning_enabled and name in ("write_file", "patch_file"):
            if not self.has_valid_plan():
                return "error: 请先提交计划。Use submit_plan with cause, files, checks before editing."
            try:
                path = self.path(args["path"])
            except (KeyError, TypeError, ValueError) as exc:
                return f"error: invalid edit path: {exc}"
            if path not in self.plan_paths:
                return "error: file is outside the accepted plan; submit an updated plan first"
        result = super().run_tool(name, args)
        if (self.execution_guidance and name == "patch_file" and result.startswith("error:")
                and "old_text must occur exactly once" in result):
            result += ("\nNo edit was executed. Re-read a narrow range of the target file. "
                       "Copy old_text exactly from source, excluding displayed line-number prefixes; "
                       "preserve indentation and newlines. Include enough surrounding source for "
                       "one unique match. Do not repeat the rejected patch or guess whitespace. "
                       "The accepted plan remains active within this attempt.")
        return result

    def prompt(self, user_message):
        if not self.compact_context:
            return super().prompt(user_message)
        # 仅压缩发送给模型的视图；完整 session 和原始调用轨迹保持不变。
        tools = "\n".join(f"{name}: {json.dumps(tool['schema'])}" for name, tool in self.tools.items())
        events = []
        for item in self.session["history"]:
            if item["role"] == "user":
                continue  # 当前请求已单独提供，包含最新失败反馈。
            if item.get("name") == "recovery_attempt":
                continue
            content = str(item["content"])
            if content.startswith("Accepted plan:"):
                continue  # 活跃计划单独发送，旧计划不充当授权。
            if item["role"] == "tool":
                label = item["name"] + " " + json.dumps(item.get("args", {}), ensure_ascii=False)
            else:
                label = item["role"]
            text = label[:500] + "\n" + content[-1400:]
            if not events or events[-1] != text:
                events.append(text)
        state = ("Planning disabled." if not self.planning_enabled else
                 "No active plan. Submit a plan before editing." if not self.has_valid_plan() else
                 "Accepted active plan: " + json.dumps(self.plan, ensure_ascii=False)
                 + "\nNext action: edit a listed file. Do not resubmit the same plan or repeatedly read unchanged code.")
        return "\n\n".join([
            "You are a coding agent. Use workspace tools. Return exactly one tool call or final answer.\n"
            '<tool>{"name":"tool_name","args":{...}}</tool> or <final>answer</final>.\n'
            "For multiline edits encode newlines as JSON escapes. Never invent tool results.",
            "Tools:\n" + tools,
            self.workspace.text(),
            PLAN_TEMPLATE if self.planning_enabled else "",
            state, "Recent tool feedback (older events omitted):\n" + "\n\n".join(events[-6:])[-6000:],
            "Current request:\n" + user_message,
        ])

    def ask(self, user_message):
        self.plan = None
        self.plan_paths = set()
        return super().ask(user_message)

    def reset(self):
        self.plan = None
        self.plan_paths = set()
        super().reset()
