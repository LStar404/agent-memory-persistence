# 第 9 轮实验记录

日期：2026-12-03 · 模型：`deepseek-v4.1-flash`

---

## 1. Phase B+ 反事实条件 `state_evidence`：**确认机制**

同一个 12 场景数据集、同 4 次重复、同模型，只改了一件事：在 `state` 的每条结论后面附**一行证据预览**（`support_summary`，证据 id + 前 80 字，仅展示、不可引用）。

| 条件 | 正确 | near | edge | far |
|---|---|---|---|---|
| state | 4/48（8.3%） | 0/16 | 1/16 | 3/16 |
| state_plus（墓碑） | 3/48（6.3%） | 2/16 | 0/16 | 1/16 |
| **state_evidence（证据预览）** | **46/48（95.8%）** | 15/16 | 16/16 | 15/16 |

**结论**：`state` 的失败机制是**证据不可见**，不是"被撤回的结论不可见"。
- 墓碑（`state_plus`）完全没有帮助（3/48）；
- 只加一行证据预览（`state_evidence`）就把正确率从 8% 提到 96%，且不再随剂量变化（near/edge/far 15–16/16）——因为一旦证据可见，"复发记录离得多远"就不再重要。

这是目前最清晰的一条机制结论：**"只给结论"这种记忆表示本身会让模型无法支撑需要证据字段的政策；补一行来源摘要即可修复，而不需要放弃"结论优先"。**

实现要点：`support_summary` 只用于展示；出现在其中的证据 id **仍不可引用**（有回归测试），要引用必须走 `recall`。

## 2. 群聊多场景（scenario 2 / 3）

| 场景 | shared | private | none |
|---|---|---|---|
| 1（`ZX-4471`） | 3/3 | 3/3 | 0/3 |
| 2（`KT-8842`） | 3/3 | 2/3 | **0/3** |
| 3（`PY-2206`） | 3/3 | 跑批中 | 跑批中 |

每个条件 120 条消息、约 118 次调用；`none` 组在两个场景上都是 0/3，`shared` 两个场景都是 3/3。distractor 探针在所有组都是 2/2，说明差异不是一般能力。

按预注册判据（`none` ≤ 2/72、记忆组高 ≥20pp 且 CI 下界 >0），目前的方向明确，但每条对话只有 3 个探针、每个条件只有 2–3 条对话，**仍然只能算 pilot**。

## 3. 代码新增（本轮）

- `state_evidence` 条件（runtime + evaluation + CLI + `tests/test_state_evidence.py` 6 个用例）：展示证据预览、不扩大可引用集合、与 `state` 的默认 memory/增量通道逐项一致；
- 群聊 `--scenario {1,2,3,4}`：四套语义不同的剧情（不同措辞、不同编码、不同无关话题池），manifest 记录场景与编码。

测试：`tests/test_state_evidence.py` + runtime/evaluation/recall/state_plus 共 **110 passed**。

## 4. 下一轮

1. 补齐 scenario 3 的 private/none，补 scenario 4 三条件；
2. Phase B+ 的 `state_evidence` 在 qwen 上复跑（确认不是 deepseek 特例）；
3. 把 `state_evidence` 加进正式对比表（与 retrieval/reread/dependency 同一批），检查它是否达到"列清单"三条件的水平。
