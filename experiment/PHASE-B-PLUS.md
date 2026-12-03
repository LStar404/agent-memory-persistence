# Phase B+ 设计：delayed_recurrence 的剂量–反应与 `state+` 墓碑条件

依据：预注册 v2 §8.1；Phase A 结果显示 `state` 在 `delayed_recurrence` 族 7/24，Phase B 该族 0/4（n 太小，不能定性）。

## 1. 要回答什么

1. `state` 在"旧记录重新出现"上的失败，是否随**复发间隔**单调上升？（结构性的可见性约束 → 应单调；随机噪声 → 不单调）
2. 在状态里保留被取代记录的**墓碑**（id + 一行摘要），能否把正确率拉回 ≥75%？（能 → 原因是表示层的可见性，而不是"这条路线不行"）

## 2. 场景生成器（12 个新实例）

每个实例 = 一个"指控 → 纠错 → 复发"三段故事，与现有 `delayed_recurrence` 同构，只改三件事：

| 维度 | 取值 |
|---|---|
| 主题 | 8 个不同主题（交付延迟、访问权限、合同版本、预算编号、值班安排、依赖升级、审计结论、客户反馈）× 变体 |
| 措辞 | 每个主题 1–2 种表述，避免与旧场景逐字重复 |
| 复发间隔（剂量） | 3 档：`near`（复发记录仍在 16000 预算的可见范围内）、`edge`（刚好被状态表示省略）、`far`（远超） |

- 每档 4 个实例 → 12 个；每个实例跑 4 条件 × 2 次 = 96 次运行/模型。
- 剂量档位用**已显示记录条数**定义，不用字符数（字符数由序列化决定，不稳定）：`near` = 复发记录在 `.dependency` 条件的前 6 条里、`edge` = 第 7–12 条、`far` = 不在默认展示里（只能靠 recall 取到）。

## 3. `state+` 墓碑条件

在 `state` 条件的上下文里，把**已 retracted / 已 stale 的派生记录**替换为一行墓碑：

```
{"id": "revision-of-E01", "kind": "tombstone",
 "text": "E01 的结论已撤回；当前看法见 revision-of-E01。", "status": "retracted"}
```

- 只加墓碑，不改其它任何规则（引用校验、预算、工具）；
- 预期：`state+` 在 `delayed_recurrence` 上 ≥75%，且不低于 `reread` 的 90% 区间下界；
- 若 `state+` 没有改善 → 说明失败不是"旧结论不可见"，需要改假设。

## 4. 判分与统计

- 主指标：`correct`（政策对错，沿用现有 judge）；
- 剂量–反应检验：Cochran–Armitage 趋势检验，按场景聚类；
- `state` vs `state+`：McNemar（按实例配对）；
- 所有失败必须记录终态；出现 `model_failed` 的运行单独排除并报告数量（不得静默丢弃）。

## 5. 实现方式（下一轮的代码任务）

1. `scripts/gen_bplus_cases.py`：生成 12 个实例的 `cases.json`（与现有 `benchmarks/` 同 schema），带 `dose` 字段；
2. 在 `evaluation.py` 增加可选 `state_plus` 条件（只改上下文渲染，不动校验），
3. 运行：`evaluate --cases-file <bplus.json> --strategies retrieval reread dependency state state_plus`；
4. 产物落在 `experiment/runs/bplus-<model>/`，manifest 里记录 `cases_file_sha256`。
