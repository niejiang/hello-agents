# 评测（evals）

单元测试（`tests/`）用假模型检查代码逻辑是否正确；评测用真实模型检查 agent 完成任务的**质量**。
修改提示词、工具或模型后，用同一套评测集复测，才能说清楚改动是变好了还是变差了。

## 目录

| 路径 | 说明 | 是否提交 |
|---|---|---|
| `run_eval.py` | 运行评测、判分、与基线对比 | 是 |
| `graders.py` | 判分规则 | 是 |
| `snapshot.py` | 把被分析项目固定到指定提交并导出快照 | 是 |
| `prices.yaml` | 各模型价格，用于估算费用 | 是 |
| `suites/codechat.yaml` | 公开评测集：分析本项目自身（固定在提交 0675dd8） | 是 |
| `suites/local/` | 私有评测集（如公司项目），含业务代码信息 | **否**（已忽略） |
| `.snapshots/` | 导出的项目快照 | 否 |
| `runs/` | 每次运行的完整记录（回答、工具调用、用量、判分明细） | 否 |

## 用法

在项目根目录执行：

```bash
# 跑完整评测集（被测模型用 .env；判分模型用 .env.judge，不存在时也用 .env）
# .env.judge 与 .env 同一模型但固定关闭思考，避免被测配置变化时判分标准跟着变
.venv/bin/python evals/run_eval.py evals/suites/codechat.yaml

# 只跑部分题目，每题跑 3 次观察波动
.venv/bin/python evals/run_eval.py evals/suites/local/private.yaml --only Q7,Q9 --repeat 3

# 与某次运行对比（改动前后）
.venv/bin/python evals/run_eval.py evals/suites/local/private.yaml --baseline evals/runs/private-xxx.json

# 修改了判分规则后，只重新判分，不再调用被测模型（省钱）
.venv/bin/python evals/run_eval.py evals/suites/local/private.yaml --rescore evals/runs/private-xxx.json

# 换被测模型或判分模型；--judge-env none 表示只用代码判分
.venv/bin/python evals/run_eval.py SUITE --env .env.deepseek --judge-env .env

# 查看各仓库当前提交（更新固定版本前使用）
.venv/bin/python evals/run_eval.py SUITE --heads
```

## 评测集的组成

每道题包含：

- `question`：问题。`{project}` 会替换为快照中的项目路径。
- `session`：可选。相同取值的题目共用一个会话，用于多轮追问。
- `reference`：参考事实，供模型判分时使用，也方便人工核对。
- `checks`：检查项，每项带权重 `weight`（默认 1）。题目得分 = 各项得分的加权平均 × 10。

### 检查项

**能用代码判断的，尽量用代码判断。** 代码判分稳定、免费、可重复；模型判分也会有波动，只用于语义类要点。

| 检查项 | 写法 | 判断方式 |
|---|---|---|
| 数字 | `number: 59` | 回答中出现独立的 59（159、5.59 不算） |
| 结论数字 | `claimed_number: {pattern: 正则, expect: 59}` | 只看结论句（正则第一个分组是数字），全部等于期望值才得分；用于区分“结论是 59”和“过程中提到 59” |
| 关键词 | `contains_all` / `contains_any` / `not_contains` | 不区分大小写；`contains_all` 按命中比例给分 |
| 正则 | `regex` / `not_regex` | 如 `'UserController\.java:27[3-9]'` |
| 引用真实性 | `citations_valid: 2` | 回答中的“路径:行号”在快照中存在且行号不超出文件；数字表示至少需要几处引用 |
| 调用次数 | `max_tool_calls: 12` | 不超过上限得 1 分，不到两倍得 0.5 分，否则得 0 分 |
| 第一个工具 | `first_tool: open_project` | 第一次调用必须是该工具 |
| 模型判分 | `judge: [要点1, 要点2]` | 判分模型对照 `reference` 逐条给出 0 / 0.5 / 1 分；默认权重等于要点数 |

## 固定被分析项目的版本

标准答案只对某个代码版本成立。如果直接分析工作目录，代码一改，答案就可能失效，前后两次的分数也就没有了可比性。

因此评测集在 `project.repos` 中为每个仓库写明提交号。运行时用 `git archive` 导出这些提交中的已跟踪文件，作为快照。
快照与工作区是否有未提交修改、日志或依赖缓存都无关。换了提交号就会导出新的快照，更新提交后需要重新核对标准答案。

## 注意事项

- **波动**：同一题多跑几次分数可能不同。只跑一次时，相差 0.5 分以内不算改进；需要下结论时用 `--repeat`。
- **过拟合**：不要针对某道题的标准答案去写提示词。可以留几道题平时不看，作为检验。
- **判分模型偏差**：被测模型和判分模型相同时，判分模型可能偏向自己的表述方式。重要结论可以换一个判分模型复核，并人工抽查 `runs/` 中的判分理由。
- **数据安全**：评测会把被分析项目的代码片段发送给模型服务。私有项目的评测集和运行记录不要提交到公开仓库。
