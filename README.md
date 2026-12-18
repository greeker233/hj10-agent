# HJ10 — 小模型编程智能体脚手架（内部开发仓库）

**成员一 + 成员二整合版 · 2026-12-17**　请先读 [成员三交接说明](HANDOFF.md)。

基线为 [greeker233/hj10-agent 的 3ed2170](https://github.com/greeker233/hj10-agent/commit/3ed217045c9c32a516709f30e6558b92ecde0552)。统一入口为 `python -m harness.cli`。可离线复核检索、补丁、恢复和账本。成员二的三档开发记录位于 `docs/`，仅记录独立开发状态，使用整合入口请以本页和交接说明为准。

详细背景、实验逻辑与验收标准见配套文档《HJ10 内部手册》。

## 无需模型的快速演示

安装 Python 3.9+ 和 Git 后，在包含本文件的目录执行 `python3 -m harness.demo`。它会在临时仓库运行原始测试、应用已保存的 Qwen3.5-9B 补丁并重新测试。看到 `3/3  PASS` 表示回放成功。此命令不下载依赖、不调用模型。下方的快速开始用于验证完整程序。

## 目录结构与文件分工

```
hj10-agent/
├── README.md                      ← 本文件（全员共同维护）
├── configs/
│   └── default.json               ← 运行配置：模型、开关、预算（全员）
├── harness/                       ← 智能体本体
│   ├── base_agent.py              ← 基座（fork 自 mini-coding-agent，勿大改）
│   ├── cli.py                     ← [成员一] 批处理入口：读 issue → 跑 → 出补丁
│   ├── repo_map.py                ← [成员一] 仓库地图层（--no-map 关闭）
│   ├── retrieval.py               ← [成员一] 符号检索层（--no-retrieval 关闭）
│   ├── planning.py                ← [成员二] 变更规划层（--no-planning 关闭）
│   ├── patching.py                ← [成员二] 增量补丁 + 备份回滚
│   ├── recovery.py                ← [成员二] 测试驱动恢复层（--no-recovery 关闭）
│   └── metrics.py                 ← [成员二] 计量系统（token/成本/时间，按层归因）
├── evaluation/                    ← 评测设施
│   ├── select_tasks.py            ← [成员三] 从 SWE-bench Verified 筛选任务集
│   ├── literature_anchors.py      ← [成员三] 重算文献系统在子集上的成绩
│   ├── run_benchmark.py           ← [成员三] 批量评测运行器（调 harness 跑题集）
│   └── score.py                   ← [成员三] 判分：注入测试补丁、统计解决率/回归
├── analysis/                      ← 第 6 周分析脚本
│   ├── failure_taxonomy.py        ← [成员一] 失败轨迹归类统计
│   ├── cost_pareto.py             ← [成员二] 成本—性能帕累托图
│   └── model_ladder.py            ← [成员三] 模型阶梯与文献对比图
└── results/
    └── summary.csv                ← 实验总表（成员三维护，列定义见手册 §3.7）
```

## 开发约定

1. 每人只改自己负责的文件；需要改动别人的文件时先沟通，走 Pull Request。
2. 每层脚手架必须能用 `configs/default.json` 里的开关关闭（消融实验依赖这一点）。
3. 调提示词只用开发任务；正式题集只跑最终实验。
4. 每跑一次正式实验，立刻把结果追加进 `results/summary.csv`（列定义见手册 §3.7）。

## 快速开始

在解压后的项目根目录运行。需要 Git 和 Python 3.9 或更新版本。首次安装需要下载依赖，测试无需启动模型或提供密钥。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m harness.cli --help
```

[交接说明](HANDOFF.md) 提供真实运行示例、六种消融选项、错误处理与总表映射。请用独立的 Git 仓库副本作为目标。不要把本项目或含隐藏评测数据的目录作为目标。

## 当前范围

- 已验证 75 项测试。可用 `python -m unittest discover -s tests -p 'test_handoff_evidence.py' -v` 单独复核随包证据。
- `results/integration/` 记录本地 Qwen3.5-9B 在自建开发题的真实运行。`examples/clamp/` 是修改前、测试预期失败的初始样例。
- `evaluation/`、`analysis/` 仍是各自的任务说明。正式任务选择、容器判分、批量调度及结果分析未纳入本次整合。未填写正式总表。
