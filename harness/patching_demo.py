"""离线回滚演示：真实规划/补丁工具，使用确定性脚本，不调用模型。"""
import hashlib
import json
import uuid
from pathlib import Path

from .base_agent import FakeModelClient, SessionStore, WorkspaceContext
from .patching import PatchManager
from .planning import PlanningAgent


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def main():
    run_id = "rollback-" + uuid.uuid4().hex[:12]
    output = (Path("results/dev") / run_id).resolve()
    root = output / "repo"
    root.mkdir(parents=True)
    (root / "example.py").write_bytes(b"value = 0\r\n")
    before = snapshot(root)
    workspace = WorkspaceContext(str(root), str(root), "-", "-", "development", [], {})
    agent = PlanningAgent(FakeModelClient([]), workspace, SessionStore(output / "sessions"), approval_policy="auto")
    manager = PatchManager(root, run_id).install(agent)
    actions = []
    def run(name, **args):
        result = agent.run_tool(name, args)
        actions.append(dict(tool=name, args=args, result=result))
        return result
    run("submit_plan", cause="development rollback demonstration", files=["example.py", "new/generated.py"], checks=["compare SHA256 after rollback"])
    assert run("patch_file", path="example.py", old_text="missing", new_text="1").startswith("error:")
    for old, new in (("value = 0", "value = 1"), ("value = 1", "value = 2")):
        assert run("patch_file", path="example.py", old_text=old, new_text=new).startswith("patched")
    assert run("write_file", path="new/generated.py", content="temporary = True\n").startswith("wrote")
    edited = snapshot(root)
    manager.rollback()
    after = snapshot(root)
    assert before == after
    assert not (root / "new").exists()
    evidence = dict(development_only=True, run_id=run_id, rollback_passed=True,
                    before=before, edited=edited, after=after, actions=actions,
                    backup_manifest=str(manager.directory / "manifest.json"))
    path = output / "evidence.json"
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(f"回滚验收通过：文件 SHA256 完全恢复，新建文件和空目录已删除。\n证据：{path}")


if __name__ == "__main__":
    main()
