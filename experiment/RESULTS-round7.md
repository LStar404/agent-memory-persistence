# 第 7 轮实验记录

日期：2026-12-03 · 后端：`opencode-go` · `deepseek-v4.1-flash`

---

## 1. 群聊探针：连续三个仪器 bug，最后一个找到后首次出现**有效区分**

### bug 1（上一轮已修）：探针答案写回 transcript
`DECISION-B` 被原样写回，目标永远留在窗口里 → 测的是上下文。

### bug 2（本轮）：`expected` 被一起发给模型
构造上下文时用了整个 `probe_obj`，其中含 `{"question":..., "expected": "ZX-4471"}` → 模型抄答案。`none` 组（无记忆）也答对 2/3。**这一条使 gc2、gc3 的全部探针结果作废。**

### bug 3（本轮）：recall 结果从未进入模型输入
`recall_hits` 在模型调用**之后**才计算并存进 trace，上下文里的 `memory` 只是 `memory_context_for_model(store)`（最后 5 条）。所以模型即使"检索"到了含 `ZX-4471` 的记录，也看不到它——shared 组照样答错。

修复：
- 发给模型的 `probe` 只保留 `question`；
- 探针轮在上下文里**预取**一次关键词检索（`search_recall(store, "budget")`，最多 5 条）并入 `memory`；`none` 条件没有 store，得不到任何东西；
- distractor 判分改为大小写不敏感（模型把 `agent-3` 答成 `Agent-3` 曾导致全错）。

### 修复后的首次有效结果（`gc5`，同 1 个场景、4 agent × 30 轮、各 118 次调用 0 失败）

| 条件 | 决策探针 | distractor 探针 |
|---|---|---|
| **shared**（共享记忆） | **3/3** | 2/2 |
| **private**（各自记忆） | **3/3** | 2/2 |
| **none**（无记忆） | **0/3** | 2/2 |

`none` 组的回答是"No budget code is available in the provided context"；shared/private 三次都答 `ZX-4471`；三组的 distractor 探针都是 2/2 —— 差异来自记忆而不是一般能力。

`private` 为什么也能答对：agent-0 在第 21 轮（B 刚宣布）把"DECISION-B (plan Beta, budget ZX-4471) is current"写进了**自己**的 store，探针轮的预取检索命中了自己写的那条——这是"私有记忆跨窗口保存事实"的正常路径，不是泄漏。

按预注册判据（`none` ≤ 2/72、记忆组需高出 ≥20pp 且 CI 下界 >0）：
- 当前 `none` = 0/3、`shared` = 3/3、`private` = 3/3，方向正确且负对照为 0；
- 但每条对话只有 3 个探针、目前只有 1 条对话/条件，**还不能下结论**，它证明的是"仪器现在有区分力"。

## 2. Phase B+ 能力（上一轮已写代码，本轮补全运行入口）

- `--cases-file` 已可用，`experiment/cases/bplus.json` 12 个场景（near/edge/far 各 4）通过校验；
- 已按复核意见确定分析口径（写入预注册 v3）：
  - 剂量–反应用 Cochran–Armitage，但 **n=8/格只能检出 >50pp 的效应**；因此 `state` / `state_plus` 两个条件跑 **4 次重复**（n=16/格），其余三条件 2 次；
  - `state` vs `state_plus` 只报**汇总**（全部剂量合并）的 McNemar，分层结果仅描述性；
  - "state_plus 不劣于 reread" 一律写成"95% CI 为 [X,Y]，不排除最多 ~20pp 的劣势"。

## 3. 正在跑

`gc5-private`（同参数），用于补齐三条件对照。

## 4. 下一轮

1. 读 gc5-private，形成三条件的完整对照；
2. 跑 Phase B+（12 场景 × 5 条件，state/state_plus 各 4 重复，两个模型）；
3. 若时间允许，把群聊扩到 3–5 个场景（每条件），按"每对话 3 探针"的单位做配对统计。
