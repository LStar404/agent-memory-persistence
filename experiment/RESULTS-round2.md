# 第 2 轮实验记录

日期：2026-12-03 · 模型：`deepseek-v4.1-flash`（`opencode-go`）· 设置锁定：`EXPERIMENT_MAX_TOKENS=6000`、`EXPERIMENT_REASONING_EFFORT=low`、`temperature=0`

---

## 1. 代码改动（详见 CODE-CHANGES.md）

- **C2.1 修复**：截断的观测现在记录 `result_ids`，语义是"展示文本里真正出现的记录"（未截断=全部；cap 截断=完整落在前缀里的；上下文裁剪变体=该变体保留的；200 字符摘要=空）。新增回归测试 `tests/test_recall_truncation.py`（4 个用例）。
- **C2.2 修复**：`terminal_action_id` 在校验失败时清空，`_route_execute` 先判 status。
- **C1 增强**：桥接在"空内容 + `finish_reason=length`"时自动把 `max_tokens` 翻倍重试一次（上限 16000），并在 `receipt` 里记 `escalated_max_tokens` / `max_token_escalations`；仍失败则退出码 2。

测试：`tests/test_recall_truncation.py` + `test_runtime*.py` + `test_memory.py` + `test_actions.py` = **112 passed**；`test_evaluation.py` + `test_longitudinal.py` + `test_state_citation_pilot.py` = **38 passed**。

## 2. 第一次 Phase B 运行（已废弃，只作为诊断）

`phaseB-full16-r1`：`max_tokens=2000`、无升级重试 → 64 次里 **10 次 `model_failed`**，全部是桥接退出码 2（reasoning 吃光预算）。
分布：retrieval 14/16、reread 16/16、dependency 8/16（8 次失败）、state 5/16（2 次失败）。
→ 这批数据**不可用**，因为失败集中在 `dependency`，会把该条件人为压低。保留目录仅供审计。

## 3. 第二次 Phase B（当前可用数据）

`phaseB-full16-r1b`：同样的 16 场景 × 4 条件、24 条无关记录、3000 字符上下文预算，桥接带升级重试。

| 条件 | 正确 | 终态 | 调用 | 引用返工 |
|---|---|---|---|---|
| retrieval | **16/16** | 全部 completed | 33 | 8 |
| reread | **15/16** | 15 completed + 1 budget_exhausted | 40 | 9 |
| dependency | **14/16** | 14 completed + 1 stuck + 1 budget_exhausted | 39 | 2 |
| **state** | **6/16** | **16/16 completed** | 23 | 0 |

观察：
1. **没有一次基础设施失败**（0 `model_failed`），所有终止都是真实行为终态。
2. `state` 的差距是**真实的、不是修 bug 修出来的**：全部 16 次都正常完成，但 10 次政策判错；其余三臂 14–16/16。
3. 这个方向和原论文一致（state 在紧预算下最差），但原论文主表是 4×96/96 全对——说明**原结论不能直接迁移到 flash 级模型**，而"state 更差"在更难的设置下才显现出来。
4. `state` 的调用数最低（23），但正确率也最低：它"省调用"的代价是判断质量，这一点值得在正式矩阵里用 `correct_and_citation_valid` 主指标衡量。
5. 本轮 0 次观测截断（模型自己用了 `limit`/`id` 过滤），所以这次结果**不依赖** C2.1 修复；修复的意义是在模型不设 limit 时仍然成立（Phase B 的变体与"更多干扰记录"的设置会触发）。

## 4. 尚未完成

- Phase A 正式矩阵（16×4×6×2 模型）未跑；目前只有 1 次重复的试点。
- `qwen3.8-flash` 只跑过 1 个场景的 4 条件对照。
- Phase C 群聊脚本尚未落地（本轮两次代码通道调用被额度/超时打断，下次继续）。
- 预注册里写的"每格 10 次"在 Phase B 目前只跑了 1 次。
