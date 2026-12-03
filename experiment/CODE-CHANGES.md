# 代码改动记录（相对上游 commit `1c94731`）

上游快照：`agent-memory-persistence-main`（LStar404/agent-memory-persistence 的 `main`，2026-11-10 归档版）。
本文件只记录**为了让实验可解释**而做的改动，以及每条改动的验证方式。

---

## C1. `scripts/opencode_bridge.py`（新增）

OpenAI 兼容的 stdin/stdout 桥接，接 `https://opencode.ai/inference/go/v1`，与项目原有 `deepseek_bridge.py` 同一契约。

- 模型由 `EXPERIMENT_MODEL` 指定（必填，不猜默认值）；
- 凭据来自 `OPENCODE_GO_API_KEY` 或 `~/.dsh/.credentials.yaml`，不打印、不落盘；
- 传输层重试 3 次（2s/4s 确定性退避），每次尝试数写进 `receipt.attempts`；
- `EXPERIMENT_MAX_TOKENS`：只抬高不压低请求预算；`EXPERIMENT_REASONING_EFFORT`：`low|medium|high`，写进 `receipt`；
- 空内容 + `finish_reason=length` → **退出码 2**（配置性截断），与真失败区分；
- `receipt` 记录 `max_tokens`、`reasoning_effort`、`attempts`、HTTP 状态与响应 ID；
- `trust_env=False`：忽略本机畸形的 `NO_PROXY`。

**验证**：正常路径 `attempts=1`；503→200 时 `attempts=2`；确定性 404 不重试；持续 500 用尽 3 次后退出。两个模型的真实调用均返回 `usage.source=reported`。

---

## C2. `src/experience_loops/runtime.py`（修两处）

### C2.1 截断后仍可引用（review P1）

**问题**：`_execute` 在结果超 `max_observation_chars` 时把 `observation["result"]` 换成截断字符串；两处证据校验只认 dict，于是模型引用它确实看到过的长 recall 结果时被判引用失效。

**改法**：
- 新增 `MAX_OBSERVATION_IDS = 200`、`_result_record_ids()`、`_observation_record_ids()`、`_visible_record_ids()`；
- `_execute` 在 observation 上记录 `result_ids` / `result_ids_omitted`；
- **语义是"展示文本里真正出现的记录"**：未截断 → 全部；被 cap 截断 → 只保留完整落在展示前缀里的记录；被 `_observation_variants` 裁剪 → 只保留该变体真正保留的记录；200 字符摘要变体 → 空。
- 两处 `recalled` 集合改用 `_observation_record_ids()`。

**为什么不是"全部 ID 都可引用"**：第一版实现就是那样，结果让既有测试 `test_source_state_requires_original_actually_displayed_by_recall[trimmed]` 从 `verification_failed` 变成 `completed`——即模型能引用一条它没看到全文的记录。按"能引用的 = 看到过的"收回后，该测试恢复通过。

### C2.2 终结动作失败后不清除 `terminal_action_id`

**问题**：终结动作的校验失败后，`terminal_action_id` 留在状态里，`_route_execute` 又优先判它，于是模型再提任何 tool 决策都会跳过执行直接进 `verify`，直到 repair 用尽。

**改法**：`_route_execute` 先判 `status != "running" → END`；`_verify` 校验失败时显式清空 `terminal_action_id`。

**验证**：`tests/test_recall_truncation.py`（4 个新用例）+ 既有 `tests/test_runtime.py`、`test_runtime_v2.py`、`test_memory.py`、`test_actions.py`、`test_evaluation.py`、`test_longitudinal.py`、`test_state_citation_pilot.py` 共 150 个用例全绿。

---

## C3. 环境（非代码）

- `.venv` 用 `python -m venv`；依赖从清华镜像安装（本机 pip 配置里有一个失效代理，需 `PIP_CONFIG_FILE=NUL` 绕开）；
- `pip install -e ".[dev]"` 后子进程测试（`test_hard_process_exit_*`）才能导入 `experience_loops`。

## 未做的改动（有意）

- 未改 `Limits` 默认值（`max_observation_chars` 仍是 4000）；
- 未改 `evaluation.py` 的实验参数，Phase A/B/C 的差异全部通过 CLI 参数与桥接环境变量表达，便于事后核对。
