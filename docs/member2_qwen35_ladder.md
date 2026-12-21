# Qwen3.5 三档开发验收（2026-10-30）

本次开发使用同一系列：本地qwen3.5:9b、百炼qwen3.5-35b-a3b、百炼qwen3.5-397b-a17b。独立配置在configs/member2_models.json；历史DeepSeek与其他代际的开发记录保留，不改写。9B为本地量化，后两档为API MoE，不能将差异全部解释为参数量。

## 运行条件

同一道SWE-bench Lite dev题pydicom__pydicom-1694、相同固定base_commit、原始issue及自建复现测试；不提供gold patch或官方新增测试。不启用模型shell或子代理。保留完整近期反馈、结构化消息、动作状态、PLAN/EDIT阶段、执行纠错与恢复状态引导。

预算：每次尝试8工具步、最多12次模型调用、30000累计token停止阈值、1次恢复重试、输出上限768；temperature=0.2、top_p=0.9。本地seed42/16K上下文，API不设置seed。修题请求均明确关闭思考。先前短连接在添加Qwen3.5非思考控制前已启动，响应包含reasoning_tokens；这两次仅作连接证据，独立记录用量，不能当非思考对照或与修题费用混为一笔。推理正文不进入日志。

客户端新增3.5的明确非思考参数，61项测试通过。未修改其他成员的导航、入口或判分代码。

## 已结束的API开发题

| 档位 | run_id | 开发验收 | 调用 | 输入/输出token | 总token | 秒 |
|---|---|---|---:|---|---:|---:|
| 中35B | 1c832c1063d342d288826402e9604543 | passed | 4 | 11081 / 431 | 11512 | 19.41 |
| 大397B | 35be3d7f8a3141fa9ccaab9f952ca535 | passed | 4 | 14488 / 418 | 14906 | 20.64 |

两者均首次编辑后通过，iterations=1、retries=0，不是恢复成功样本。passed仅指自建复现及选定原仓库JSON测试，不是官方resolved。

API北京官方原价：单请求输入不超过128K时，中档输入0.4/输出3.2元每百万token，大档输入1.2/输出7.2元每百万token。逐调用估算及哈希复核在每轮verification.json；不是账户实际账单。通用美元账本仍保持null，避免伪造汇率。

来源：https://help.aliyun.com/zh/model-studio/qwen3-5-35b-a3b

来源：https://help.aliyun.com/zh/model-studio/qwen3-5-397b-a17b

## 本地9B与最终核查

本地qwen3.5:9b下载完成并实跑1694通过。run_id=821d01a76874465499d7bd65f01ae321，4次调用、输入11159/输出524/总计11683 token，70.76秒；首次编辑通过，retries=0。自建复现2项和原仓库JSON测试26项均通过，只有dataset.py变化，验收测试未变。

三轮初始源码全部文件哈希、issue字节及复现脚本逐字一致，调用数/token与账本一致、当前源码/测试及源码快照核验通过。所有成功都是开发检查通过，官方resolved未评测，且单题单次不能估计稳定解决率。三轮均未触发恢复，不能证明恢复层的边际收益。

Ollama记录模型digest为d63f830f28d515fefea546f213fca7a75e9dd5176ef51a6deabc952d1c99a911，runner=mlx、format=safetensors；运行时上下文16384，报告加载约7.8GB。其details未返回精确参数规模/量化类型，不伪写Q4_K_M；完整模型元数据保存在本轮ollama_runtime.json。

该记录对应成员二当时的独立开发环境，成员一的 Qwen3-8B 抽查另存于 results/manual_sample/。

API两轮修题费用估计合计0.0262068元，另两次短连接估计0.0016712元，总计0.027878元；未读取实际账单或余额。短连接的reasoning_tokens已包含在completion_tokens，未重复累加。

新增API两档显式关闭思考的回归用例，当前62项测试通过。最终索引为results/dev/member2_qwen35_ladder_20261030.json，每轮verification.json保存复核。此次完成的是同系列三档的首次开发验收；下一步再做固定配置复跑和其他开发题，不把单题成功扩写为正式模型阶梯结论。
