"""
增量补丁与备份回滚（负责人：成员二）
================================

任务定位
--------
所有文件修改的统一出入口：改前自动备份，失败整体回滚，失败原因留档。
基座已有精确替换逻辑（patch_file），本模块在它外面包一层"安全保障 + 失败留档"。
注意：补丁机制是所有消融配置共用的编辑方式，不在消融开关之列（见手册 §3.6）。

对应手册章节：§2.4

需要完成的任务
--------------
1. backup(path)：每次 write_file / patch_file 执行前，把原文件复制为 .bak
   （建议备份目录 results/backups/<run_id>/，保持目录结构）。
2. rollback(run_id)：把某次运行改过的所有文件还原到改动前；要处理
   "补丁新建了文件"的情况（回滚 = 删除该文件）。
3. 失败留档：每次补丁失败记录一条 JSON：{文件, 失败原因, 模型的 old_text 摘要}。
   失败原因至少区分：原文未出现 / 原文出现多次 / 路径越界 / 文件不存在。
   这些数据是第 6 周失败案例分类（analysis/failure_taxonomy.py）的原材料。
4. 接入点：包装 base_agent 的 tool_write_file / tool_patch_file（第 821、828 行），
   用组合而非修改原函数的方式接入。

参考资料
--------
- 基座现成的替换逻辑：base_agent.py 第 828 行 tool_patch_file
  （已含"old_text 必须恰好出现一次"的防误伤校验，直接复用）；
- 备份回滚思路可参考 git stash 的语义，但我们自己实现，不依赖 git 状态。

完成标准
--------
- 故意触发一个失败补丁和一个成功补丁，回滚后仓库恢复到运行前状态
  （用文件哈希逐一比对验证）；
- 失败记录 JSON 字段齐全，能直接喂给失败分类脚本。
"""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PatchManager:
    """一任务一实例；串行编辑，备份目录必须位于目标仓库之外。"""

    def __init__(self, repo_root, run_id, backup_dir="results/backups"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("invalid run_id")
        self.root = Path(repo_root).resolve()
        self.run_id = run_id
        self.directory = (Path(backup_dir) / run_id).resolve()
        if self.directory == self.root or self.root in self.directory.parents:
            raise ValueError("backup directory must be outside the target repository")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.entries = {}
        self.failures = []
        self.status = "active"
        self._save()

    def _save(self):
        path = self.directory / "manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(run_id=self.run_id, repo_root=str(self.root),
                                             status=self.status, files=self.entries,
                                             failures=self.failures), ensure_ascii=False, indent=2))
        temporary.replace(path)

    def _path(self, raw):
        candidate = Path(raw)
        candidate = candidate if candidate.is_absolute() else self.root / candidate
        # 不跟随符号链接，避免编辑与回滚指向不同对象。
        lexical = Path(os.path.abspath(candidate))
        if lexical == self.root or self.root not in lexical.parents:
            raise ValueError("path escapes workspace")
        if any(p.is_symlink() for p in (lexical, *lexical.parents) if p != self.root and self.root in p.parents):
            raise ValueError("symlink paths are not supported")
        resolved = lexical.resolve()
        if self.root not in resolved.parents:
            raise ValueError("path escapes workspace")
        return resolved

    def backup(self, raw):
        if self.status != "active":
            raise RuntimeError("transaction already rolled back")
        path = self._path(raw)
        key = str(path.relative_to(self.root))
        if key in self.entries:
            return
        if path.exists() and not path.is_file():
            raise ValueError("edit target is not a regular file")
        parents = []
        parent = path.parent
        while parent != self.root and not parent.exists():
            parents.append(str(parent.relative_to(self.root)))
            parent = parent.parent
        entry = dict(existed=path.exists(), new_directories=parents)
        if entry["existed"]:
            destination = self.directory / "files" / key
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            entry["sha256"] = _digest(destination)
        self.entries[key] = entry
        self._save()  # 备份清单落盘成功后才允许原工具执行。

    def record_failure(self, name, args, message):
        args = args if isinstance(args, dict) else {}
        if "found 0" in message:
            reason = "old_text_not_found"
        elif "old_text must occur exactly once" in message:
            reason = "old_text_multiple_matches"
        elif "escapes workspace" in message:
            reason = "path_outside_workspace"
        elif "symlink" in message:
            reason = "symlink_path"
        elif "path is not a file" in message:
            try:
                reason = "not_regular_file" if self._path(args.get("path", "")).exists() else "file_not_found"
            except ValueError:
                reason = "path_outside_workspace"
        elif "计划" in message or "accepted plan" in message:
            reason = "planning_rejected"
        elif "approval denied" in message:
            reason = "approval_denied"
        else:
            reason = "edit_error"
        self.failures.append(dict(tool=name, file=str(args.get("path", "")), reason=reason,
                                  old_text_summary=str(args.get("old_text", ""))[:200], message=message))
        self._save()

    def install(self, agent):
        """组合包装真实编辑工具；外层捕获校验/规划/审批阶段的拒绝。"""
        if Path(agent.root).resolve() != self.root:
            raise ValueError("agent repository does not match transaction")
        if getattr(agent, "patch_manager", None) is not None:
            raise ValueError("agent already has a patch manager")
        for name in ("write_file", "patch_file"):
            original = agent.tools[name]["run"]
            def guarded(args, original=original):
                self.backup(args["path"])
                return original(args)
            agent.tools[name]["run"] = guarded
        original_run = agent.run_tool
        def run_tool(name, args):
            result = original_run(name, args)
            if name in ("write_file", "patch_file") and result.startswith("error:"):
                self.record_failure(name, args, result)
            return result
        agent.run_tool = run_tool
        agent.patch_manager = self
        return self

    def rollback(self, run_id=None):
        if run_id is not None and run_id != self.run_id:
            raise ValueError("run_id mismatch")
        if self.status == "rolled_back":
            return
        # 全量预检后再动文件，缺失/损坏备份时不开始还原。
        for key, entry in self.entries.items():
            target = self._path(key)
            if target.exists() and not target.is_file():
                raise ValueError(f"rollback target is not a file: {key}")
            if entry["existed"]:
                source = self.directory / "files" / key
                if not source.is_file() or _digest(source) != entry["sha256"]:
                    raise ValueError(f"backup missing or corrupt: {key}")
        for key, entry in self.entries.items():
            target = self._path(key)
            if entry["existed"]:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.directory / "files" / key, target)
            elif target.exists():
                target.unlink()
        directories = {d for entry in self.entries.values() for d in entry["new_directories"]}
        for relative in sorted(directories, key=lambda d: len(Path(d).parts), reverse=True):
            directory = self._path(relative)
            if directory.exists():
                try:
                    directory.rmdir()  # 只移除空目录，不删除外部新增内容。
                except OSError:
                    pass
        self.status = "rolled_back"
        self._save()
