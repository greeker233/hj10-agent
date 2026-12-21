# HJ10｜成员一、二交给成员三

2026-12-17 · 单题入口已整合 · 正式评测待接入

**先从项目根目录运行下面的自检。** 你可以直接使用 GitHub 克隆的项目或 ZIP 内的完整项目。如果已有自己的评测分支，先看第 5 节，保留你写过的评测代码和总表。

## 0. 离线回放

在含有 `harness/` 的项目根目录运行 `python3 -m harness.demo`。只需要 Python 3.9+ 和 Git。程序在临时目录中展示原测试失败、保存的补丁应用成功、同一测试通过。此步骤不调用模型，也不验证 BM25 和新推理。完整集成测试见第 1 节，真实推理见第 2 节。

## 1. 先验证安装

macOS / Linux 需要 Git 和 Python 3.9+。以下命令只在安装阶段下载依赖，测试不调用外部模型。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

预期为 **75 项通过**。快速复核随包证据可用下面一条命令。它会检查成员一的 5 份首轮提示、成员二的 15 份账本，并在临时仓库中验证自建题先失败、应用已保存的真实补丁后通过。

```bash
python -m unittest discover -s tests -p 'test_handoff_evidence.py' -v
```

## 2. 跑通一题

默认配置沿用成员一的本地 Ollama `qwen3:8b`。下例复现本次联调用的 `qwen3.5:9b`。启动 Ollama，确认 `ollama list` 中有对应权重，缺少时可用 `ollama pull qwen3.5:9b` 下载。模型输出可能变化。

```bash
work=$(mktemp -d)
cp -R examples/clamp "$work/repo"
git -C "$work/repo" init -q
git -C "$work/repo" add ranges.py test_ranges.py
git -C "$work/repo" -c user.name=Demo -c user.email=demo@example.invalid commit -qm "Fixture"

python -m harness.cli \
  --task results/integration/issue.txt --task-id dev-clamp \
  --cwd "$work/repo" --output "$work/output/candidate.diff" \
  --model qwen3.5:9b --test-command 'python3 -B -m unittest -q' \
  --max-calls 8 --max-tokens 30000 --timeout 240
cat "$work/output/candidate.json"
```

**批量接入时**，每个题目、模型、配置和重复轮次都使用独立、干净、检出到 `base_commit` 的 Git 仓库根目录和唯一输出路径。成功运行会修改目标副本，同名输出会覆盖。正式评分在另一份干净副本应用补丁，避免重复应用。建议用隔离容器运行测试，并在调度器设置进程级超时。不要把凭据、参考解、隐藏测试或抽查清单放进模型可读的目标目录。

- `--task` 仅传 UTF-8 issue 文本，`--task-id` 传 SWE-bench 的 `instance_id`。核对 JSON 中的 `base_commit` 和预期提交一致。
- `--test-command` 由评测方指定，按目标仓库准备可见的开发检查和依赖。默认使用当前 Python 执行 `-m pytest -x -q`。可见测试在目标根目录运行，单次默认 60 秒，`--test-timeout` 支持 1–120 秒。只使用可信命令，测试可能执行仓库代码。
- 指定 `--output results/runs/<配置>/<模型>/<题号>/<重复轮次>/candidate.diff`，该路径须在目标仓库外。标准输出末行是 JSON，`metrics` 指向同名结果 JSON，`patch` 和 `log` 指向预测补丁和逐行日志。调用时先读状态，再取结果。

## 3. 实验开关与模型

从随包 `configs/default.json` 出发，每种配置只加表中对应参数。

| config | 追加参数 | 行为 |
|---|---|---|
| full | 无 | 地图、BM25、规划、自动测试恢复全开 |
| no-map | `--no-map` | 不注入仓库地图 |
| no-retrieval | `--no-retrieval` | 不注入 BM25 片段 |
| no-planning | `--no-planning` | 编辑前无需提交计划 |
| no-recovery | `--no-recovery` | 不自动测、不回喂，保留候选补丁 |
| bare | `--bare` | 关闭以上四层 |

所有组共用读文件、搜索、编辑和主动调用固定测试的能力。已有文件必须用 `patch_file` 精确替换，新文件用 `write_file`。不向模型开放任意 shell 或子代理。开启恢复后，每次成功编辑立刻测试，失败后重新规划，默认最多追加 3 轮。多文件修改的中间状态也可能触发测试。失败回滚仅覆盖补丁管理器记录的文件，测试产生的文件要随目标副本一起清理。

| 选项 | 实际配置 | 本次验证范围 |
|---|---|---|
| 不传模型参数 | 本地 `qwen3:8b` | 保留成员一配置和历史抽查 |
| `--model-profile weak` | 本地 `qwen3.5:9b` | 同型号本次通过 `--model` 真实调用 |
| `--model-profile medium` | API `qwen3.5-35b-a3b` | 本次仅离线测试 |
| `--model-profile strong` | API `qwen3.5-397b-a17b` | 本次仅离线测试 |

三档来自 `configs/member2_models.json`，属于开发配置，正式矩阵需统一选型。不要将 `--model-profile` 与 `--model` 或 `--host` 混用。API 选项会产生费用，使用本人私下配置的 `HJ10_QWEN_BASE_URL` 与 `HJ10_QWEN_API_KEY`，或本机私有配置。密钥不放入仓库或测试容器。未配置美元单价时 `cost_usd=null`，本地 API 支出为 0。历史独立入口和统一入口的提示方式有差异，不能混算实验结果。

## 4. 对接判分和总表

只对 `status=completed` 的非空补丁尝试正式评分。正式测试补丁由评测端在独立环境注入。开发检查的 `recovery.passed` 不可填入 `resolved`。

| 顶层 status | 处理 |
|---|---|
| completed | 有候选补丁。查看 `recovery.status` 区分 passed 和 unverified |
| empty_patch | 无有效补丁，保留失败样本和计量 |
| exhausted / budget | 恢复轮数或预算用尽，核查回滚与 `metrics.stop_reason` |
| model_error / timeout / error | 保留日志，区分模型、超时和环境问题，不让单题中止整批 |
| rollback_failed | 隔离该工作副本并保留现场，禁止复用 |
| running 或结果缺失 | 运行未完整结束，不能作为已完成记录跳过 |

退出码 0 包含 completed 和 empty_patch，1 表示其他运行失败，2 表示参数或输出初始化失败。批处理不要只看退出码。每次生成独立 `run_id`，断点续跑用题号、模型、配置、预算和重复序号等稳定字段定位原结果。

| results/summary.csv 列 | 从 candidate.json 取值 |
|---|---|
| run_id, config, model, task_id, compute_source | 同名顶层字段 |
| iterations | `metrics.iterations`，自动编辑后完成的测试次数，关闭恢复时可为空 |
| prompt_tokens, completion_tokens, api_calls, cost_usd | `metrics` 下的同名字段，检查 `usage_complete` 和 `cost_complete`。未知值保留为空，已知部分和留在账本 |
| wall_seconds | 顶层总耗时，包含初始化及流程开销 |
| resolved, regressions | 由成员三的独立判分器填入，未判分留空 |

`candidate.log` 是 JSONL，含导航内容、模型输入输出和会话事件。输出目录下 `logs/` 是逐调用账本，`sessions/` 是会话，`backups/` 存备份与失败原因。正式总表由评测端维护，读取模板时跳过以 `#` 开头的说明行。单题入口不自动追加 CSV。

- `metrics.by_layer` 按调用统计。首轮可解析的 submit_plan 调用归 planning，其他首轮调用归 edit，追加轮全部归 recovery。地图、检索在本地构建，用时见日志，它们的提示词 token 已包含在模型输入中，不能再加一次或精确拆算。
- `recovery.retries` 是已进入的追加尝试次数，`metrics.api_calls` 是实际调用次数。默认每轮 8 个工具步骤，`--max-calls` 限制整题调用次数，`--max-tokens` 默认 100000。最后一个在途响应可能使累计用量超额，保留用量并拦截响应。缺失用量时停止。
- `--timeout` 在支持 SIGALRM 的主线程中约束导航和智能体阶段，其他平台或线程仍需要外部进程超时。运行失败时保留原始状态，不将环境错误直接解释为模型能力。

## 5. 代码与证据清单

成员一基线为 [greeker233/hj10-agent · 3ed2170](https://github.com/greeker233/hj10-agent/commit/3ed217045c9c32a516709f30e6558b92ecde0552)。统一入口在 `harness/cli.py`，导航在 `repo_map.py` 和 `retrieval.py`，成员二主模块为 `planning.py`、`patching.py`、`recovery.py`、`metrics.py`。本次还补齐了 Ollama seed 传递和缺失用量处理。

**已有评测分支时**，若拿到组内交接 ZIP，可在自己的工作分支用压缩包外层的 `member1-to-integrated.patch` 合并。先确认已有成员一基线，再执行以下命令。若检查报冲突，请对照完整项目手动合并有差异的文件。此补丁不修改 `evaluation/`、`analysis/` 或 `results/summary.csv`。直接使用整合项目无需再打补丁。

```bash
git apply --check /path/to/member1-to-integrated.patch
git apply /path/to/member1-to-integrated.patch
```

| 位置 | 内容及结论 |
|---|---|
| `tasks/manual_sample/`、`results/manual_sample/` | 成员一的 5 个 SWE-bench Verified 抽查。首轮提示命中 5/5，仅 1 个非空 diff。历史日志中的开关不证明当时已执行规划和恢复。manifest 含目标文件，仅用于离线核对 |
| `results/dev/`、`docs/member2_*.md` | 成员二 3 份历史索引、15 次开发账本、核验记录及非空阶段补丁。含预算失败与恢复样例。原仓库副本、完整快照和早期工作笔记留在成员二本地 |
| `results/integration/`、`examples/clamp/` | 本次真实整合运行。Qwen3.5-9B 共 5 次调用，输入 7100、输出 394 token，耗时 39.62 秒，首次编辑后通过。历史绝对路径是运行快照，实际文件按包内相对路径查看 |
| `tests/test_integration.py` | 六种配置、失败再修、耗尽回滚、预算、超时与补丁导出。模型回复使用脚本，Git、检索和开发测试实际执行 |

GitHub 的自动下载 ZIP 只有项目本身。若通过 Fork 协作，可从同一基线审查并合并 PR，无需单独的 .patch 文件。

`harness/member2_swe_dev.py` 是历史独立开发入口，依赖本机旧的 `results/dev/swe_lite_inputs/` 数据、指定提交的源码副本和虚拟环境。交接包和 GitHub 均不包含这些副本。统一入口、离线自检和演示不依赖它们。正式题集与判分环境另行准备。

以上证据均未经过 SWE-bench 官方判分。下一步由成员三对接任务选择、隔离环境、批量调度、独立评分和总表。建议先用开发集跑通一题的输入、预测补丁、评分与落表，再启动正式矩阵。
