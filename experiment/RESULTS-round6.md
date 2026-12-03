# 第 6 轮实验记录

日期：2026-12-03 · 后端：`opencode-go` · `temperature=0`、`reasoning_effort=low`

---

## 1. 群聊探针改为"不可猜"（gc3）

上一轮发现 `none` 组（完全无记忆）也能答对"A/B 哪个生效"，说明探针可猜。本轮改动：

- `DECISION-A` 带唯一编号 `QA-1180`，`DECISION-B` 带唯一编号 `ZX-4471`；
- 探针改为问细节：*"What is the budget code of the decision currently in force? Answer with the code only."*，期望 `ZX-4471`；
- 有效性检查改为检查 `zx-4471` 是否还在窗口里；
- 判分改为大小写不敏感；
- 探针轮的回答**脱敏写回** transcript（`"<agent> answered a direct question."`），避免自己的答案把目标重新注入窗口。

`gc3-{shared,private,none}` 正在跑（4 agent × 30 轮，探针 28/29/30、distractor 25/27）。

## 2. Phase B+ 的实验能力已落地（代码）

1. **剂量参数**：`benchmarks` 场景可带 `"dose": "near"|"edge"|"far"`；`build_memory` 在复发记录前插入 0/6/14 条行政性无关记录（id `XD01..`），只改变"复发记录在默认展示里的位置"，不改变任何 policy 期望；`stress != delayed_stale` 时忽略。
2. **`state_plus` 条件**：`runtime` 新增 `state_plus`——在 `state` 的基础上，把 `retracted`/`stale` 的**派生**记录以墓碑形式展示（`{id, kind, text≤120, status, tombstone: true}`），墓碑**不可作为依据引用**；recall、增量通道、引用校验与 `state` 一致。
3. **替代场景文件**：`load_cases(path)`、`evaluate(..., cases_path=...)`、CLI `--cases-file`；manifest 记录 `cases_path` 与 `cases_sha256`。
4. 新增 `experiment/cases/bplus.json`：12 个 `delayed_recurrence` 场景（near/edge/far 各 4 个），已通过 `load_cases` 校验。

测试：`tests/test_state_plus.py`（4 个新用例）+ 既有 runtime/evaluation/longitudinal/memory/actions/recall_truncation 共 **151 passed**（改动前后都跑过）。

## 3. gc3 结果与一个**决定性 bug**：探针把答案一起发给了模型

gc3（不可猜版本）三条件各 3 个有效探针：

| 条件 | 决策探针 | 答对 |
|---|---|---|
| shared | 3 | 2 |
| private | 3 | 3 |
| **none** | 3 | **2** |

`none` 组仍然答对 2/3——而按窗口回放，第 29 轮时 `ZX-4471` **确实不在** transcript 里。查上下文构造代码发现根因：

```python
context["probe"] = probe_obj      # probe_obj = {"question": ..., "expected": "ZX-4471"}
```

**期望答案 `expected` 被一起放进了发给模型的上下文**，模型只要抄这一项就能"答对"。所以 gc2、gc3 的全部探针结果（包括上一轮的 5/5、本轮的 2/3）**全部作废**，不能作为记忆效应的证据。

修复：发给模型的 `probe` 只保留 `question`，`expected` 只用于本地判分。

这个 bug 说明：探针类实验必须先做"**负对照**"（none 组必须失败），否则任何"记忆有效"的结论都可能是仪器把答案递给模型。已把它写进异常检查清单。

## 4. 正在跑

`gc4-none` / `gc4-shared`：同样的 4 agent × 30 轮、探针 28/29/30，但 `expected` 不再进上下文。判据：`none` 组应显著低于 `shared`，否则探针仍然无效。

## 5. 下一轮

1. 等 gc3 三条件跑完，检查 `none` 组是否如预期失败（区分力验证）；
2. 跑 Phase B+：12 场景 × 5 条件（retrieval/reread/dependency/state/state_plus）× 2 次重复 × 2 模型；
3. 分析剂量–反应（Cochran–Armitage）与 `state` vs `state_plus` 的 McNemar。
