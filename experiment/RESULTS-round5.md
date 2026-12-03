# 第 5 轮实验记录

日期：2026-12-03 · 后端：`opencode-go` · `temperature=0`、`reasoning_effort=low`、`EXPERIMENT_MAX_TOKENS=6000`

---

## 1. 两模型 Phase A 全部完成（各 384 次）

无干扰记录、16000 字符上下文预算、16 场景 × 4 条件 × 6 次重复。

| 条件 | deepseek-v4.1-flash | Wilson 95% CI | qwen3.8-flash | Wilson 95% CI |
|---|---|---|---|---|
| retrieval | **96/96** | 0.96–1.00 | 88/96（8 次 `verification_failed`） | 0.84–0.96 |
| reread | **96/96** | 0.96–1.00 | 95/96 | 0.94–1.00 |
| dependency | **96/96** | 0.96–1.00 | **96/96** | 0.96–1.00 |
| **state** | **58/96（60.4%）** | 0.50–0.70 | **50/96（52.1%）** | 0.42–0.62 |

### 成本（按每个正确答案折算，`总调用数 ÷ 正确次数`）

| 条件 | deepseek | qwen |
|---|---|---|
| retrieval | 1.09 | 1.94 |
| reread | 1.13 | 1.24 |
| dependency | 1.05 | 1.18 |
| **state** | **2.29** | **2.86** |

→ 在两个后端上，`state` 都是**正确率最低且单位成本最高**。它并没有用更少的调用换来更低正确率；它的"省"只体现在原始总调用数上，按正确答案折算后是其他条件的两倍左右。

### 族级（每族 24 次）

| 族 | deepseek state | qwen state |
|---|---|---|
| verified_revision | 17/24 | 12/24 |
| denial_calibration | 19/24 | 12/24 |
| independent_support | 15/24 | 17/24 |
| **delayed_recurrence** | **7/24** | **9/24** |

其余三条件在两个模型上几乎都满分（qwen 的 retrieval 在 `delayed_recurrence` 20/24，是唯一一处明显下滑）。

### 结论（受限于这两种 flash 级模型）

1. 原论文"四条件各 96/96"的主表结论**不能在两个 flash 后端上复现**：`dependency` 两个后端都满分，但 `state` 掉到 50–60%。
2. 差异集中在 `delayed_recurrence`（两个后端都是 ~30–38%），与 Phase B 的族级结果一致。
3. `state` 的失败在两个后端都是**静默的**（deepseek 全 completed；qwen 也全 completed），下游拿不到错误信号。
4. qwen 的 `retrieval` 出现 8 次 `verification_failed`——这是**校验器拒绝**，不是策略错；它在该后端上更容易引用失效记录。

## 2. Phase C 探针设计修复

上一轮发现 shared/private 的 5/5 探针全对是**假阳性**：`DECISION-B` 一直留在 3000 字符窗口里，agents 还会互相复述它。

已修（`scripts/run_groupchat.py`）：
1. 脚本化话题：1–20 轮讨论项目，21 轮起讨论与决策无关的事（办公室植物、午饭、会议室、天气、咖啡店）；
2. 决策探针前检查目标 id 是否仍在窗口内，是则**不发探针**、记 `probe_skip="still_in_window"`；
3. 发言 300 字符上限（记 `say_truncated`）；
4. transcript 补 `omitted_messages` / `probe_skip` / `say_truncated`；
5. summary 补 `probe_skipped_still_in_window`。

用 8 轮短跑验证机制：探针正常发出、`omitted_messages` 正确记录、0 失败。

## 3. 群聊三条件首轮（gc2）：工具链稳，但探针**仍无区分力**

4 agent × 30 轮/条对话（120 条消息），三条件各 1 条对话，**各 118 次调用、0 失败**：

| 条件 | 有效决策探针 | 答对 | 被跳过（目标仍在窗口） | distractor |
|---|---|---|---|---|
| shared | 1 | 1 | 2 | 2/2 |
| private | 1 | 1 | 2 | 2/2 |
| **none** | 1 | **1** | 2 | 2/2 |

两个问题：
1. 第 28 轮探针的正确回答本身（`DECISION-B`）被写回 transcript，导致 29、30 轮又被判"目标在窗口内"而跳过 → 每条对话只剩 1 个有效探针。
2. 更严重：**`none` 条件（完全无记忆）也答对了**。说明这个探针可以被"猜"——只有 A、B 两个决策，B 是较晚出现的，模型按"最新即当前"就能蒙对，不需要任何记忆。

修复（已做一半）：
- 探针回答改为**脱敏写回**（`"<agent> answered a direct question."`），保留"这一轮确实发生过"的结构事实、不再把目标 id 注入窗口；
- 待做：**把探针改成不可猜的形式** —— 让 `DECISION-B` 携带一个唯一细节（例如预算编号 `ZX-4471`），探针问该细节；无记忆的模型无法凭空编出这个编号。这是下一轮的第一件事。

## 4. 下一轮

1. 读 gc2 三条件的有效探针结果，判断方向；
2. 按 `PHASE-B-PLUS.md` 落地 `delayed_recurrence` 剂量–反应与 `state+` 墓碑条件（需要新场景生成器 + `state_plus` 条件）。
