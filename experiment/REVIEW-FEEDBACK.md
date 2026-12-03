# 给作者的反馈：review + 复现实验的结论

这份文件是 review（[agent-memory-persistence-claude-review.md](../agent-memory-persistence-claude-review.md)）和随后 15 轮实验（[RESULTS.md](RESULTS.md)）的**可执行反馈**。所有数字都来自在本机用 `opencode-go` 后端的 `deepseek-v4.1-flash` 与 `qwen3.8-flash` 实跑（`temperature=0`、`reasoning_effort=low`），不使用任何 opus/AWS 路由。

---

## 一、必须先修的（会影响论文结论）

### 1. `state` 臂的失败：机制被定位，但原论文的说法需要改

**你的原表述**（`research-findings.md` §10–11、`research-paper.md` §5）：state 的失败是"策略答对但拿不出依据"，并归因于"只给状态"这条路线本身。

**我们复现到的事实**（16 场景 × 4 条件 × 6 次 × 2 模型）：

| 条件 | deepseek-v4.1-flash | qwen3.8-flash |
|---|---|---|
| retrieval | 96/96 | 88/96 |
| reread | 96/96 | 95/96 |
| dependency | 96/96 | 96/96 |
| **state** | **58/96（60.4%）** | **50/96（52.1%）** |

- 你的主表"四条件各 96/96"**不能迁移到这两个 flash 级后端**；三条"列清单"条件基本复现，`state` 显著下降；
- `state` 的失败**全部以 `completed` 终态返回**（静默），下游没有任何错误信号——这一点比"掉分"更值得写进论文；
- 按每个正确答案折算的调用数，state 反而最贵（2.29 / 2.86 vs 1.05–1.94）。

**机制**（在 12 个新场景、near/edge/far 剂量设计上，deepseek）：

| 条件 | 正确 | 说明 |
|---|---|---|
| state | 4/48 | 只给结论 |
| state_plus（被撤回结论的墓碑） | 3/48 | **无效**，甚至更差 |
| state_filler（一行无关占位文本） | 26/48 | 长度/结构对照 |
| state_evidence_mismatch（真实证据、错位归属） | 41/48 | 配对对照 |
| **state_evidence（每条结论一行真实证据预览）** | **46/48** | |

在主表上同样成立：`state` 58/96 → `state_filler` 63/96 → **`state_evidence` 93/96**（qwen：50/96 → 82/96）。

**可下的结论**：
1. state 的失败**主要不是**"被撤回的结论不可见"（墓碑条件无效）——你论文里"撤回要写替代结论"的方向是对的，但对 state 的失败不构成解释；
2. 失败可以由"在结论旁共置一行真实证据"消除，主要效应来自**上下文里有没有真实证据文本**，结论与证据的**配对**只值 ≤5pp（qwen 上是 0）；
3. **限定**：证据是框架递过去的（零检索成本），这不说明模型具备自主检索能力。

**建议改写的句子**：把"state 表达不足"改为"state 在需要证据支撑的政策上系统性失败，且失败是静默的；在结论旁共置一行证据即可修复，说明瓶颈在证据可及性而非推理"。

### 2. 引用校验与"可见性"不一致（代码问题，影响实验解释）

legacy 路径下 `_evidence_errors` 只按"记录类别"判断可引用，不检查"本轮是否真的展示过"；而 `linked`/`source` 两条策略检查的是 `shown`/`recalled`。同一份数据因此存在两套可见性规则，state 与其它臂的失败原因不可比。建议统一成"看到过才可引用"。

### 3. 截断后的观测不可引用（已在我们这边修好，建议上游也修）

`_execute` 在结果超 `max_observation_chars` 时把 `result` 换成字符串，而校验函数要求 dict。24 条无关记录下 recall 结果平均 12.2 KB、`limit=10` 也有 4,428 字符，全部超限——这会让"模型引用它确实看到的证据"被永久判失效。修法：保存 `result_ids`（展示文本里真正出现的记录），校验用 ID 列表而不是 `result` 的类型。

---

## 二、工程与交付（不影响结论，但影响可复现）

- **无 LICENSE、无 CI**：`pytest` 从未被自动跑过；我们这边跑核心 + 新条件共 169 个用例（全绿），但全量 1249 个在本机 15 分钟内只推进到 ~126 个（`test_actions.py` 那类"模拟崩溃"用例会 spawn 子解释器）。
- **20 个 `audit_companion_*.py`（689 KB）**：任意两个有 289 行逐字相同。修改阈值时极易漏改其余 19 个，直接影响跨批次结论一致性。
- **`docs/` 与 `agent-memory-persistence-polished-docs/docs/` 已分叉**：12 个同名文件内容不同（论文 75 行 vs 60 行），读者无法判断正本。
- **`requirements-lock.txt` 不能重建环境**：它不是安装入口；按 `pyproject.toml` 装出来至少 12 个包版本与 lock 不一致。
- **论文引用的 `runs/*` 大多不在仓库**（在 35 MB 的 `archives/` 里）：交付完整性与"结论可重生成"是两件事，建议分开表述。

---

## 三、我们做了什么（可复用的部分）

| 组件 | 说明 |
|---|---|
| `scripts/opencode_bridge.py` | OpenAI 兼容桥接（stdin/stdout），带传输层重试、推理预算升级、`receipt` 记录实际 max_tokens/effort/attempts |
| `state_evidence` / `state_filler` / `state_evidence_mismatch` 条件 | runtime + evaluation + CLI 全链路，含 12 个单测 |
| `dose` 参数 + `experiment/cases/bplus.json` | 12 个 delayed_recurrence 场景（near/edge/far 各 4） |
| `scripts/run_groupchat.py` | 3–4 agent 群聊实验：三条件（shared/private/none）、脚本化话题、探针有效性检查、脱敏写回、`--scenario 1..4` |
| 仪器审计 | 1,848 次运行的初始档案哈希同构审计（0 违反）；群聊空库哈希核对 |

群聊结论（4 场景 × 3 条件，每对话 120 条消息）：**shared 12/12、private 11/12、none 0/12**，distractor 探针全部正确。这是 pilot（每条件 4 条对话），但**负对照干净**——这条比任何"记忆有效"的数字都更值得你先做：我们最初三次"记忆有效"的结论，全部是仪器把答案递给了模型（探针答案写回 transcript、`expected` 进上下文、recall 命中未进入输入）。

---

## 四、如果要继续这个课题，我建议的下一步

1. 用 `state_evidence` 重跑你的主表（成本与 `state` 相同）：它把 60%→97%，是最便宜的一次"结论升级"；
2. 把"state 的静默失败"单独作为一个指标（终态 `completed` 但判错），你的论文现在缺这个维度；
3. 群聊若要下结论，把对话数提到 ≥12/条件，或按"24 轮 + 1500 字符窗口"重设探针；
4. 不要再用"墓碑"方向修 state——它在两个模型上都更差。

---

## 五、不能声称的部分（我们自己也遵守）

- 没有统计显著性（重复间在 `temperature=0` 下不独立，有效样本是 12–16 个自建场景）；
- 不能说"state 的失败**来自**证据不可及"这种机制性因果，只能说"可由共置真实证据消除"；
- 不能把主表 / 紧预算 / 剂量集三段合并成一个大样本；
- 群聊只是 pilot，不能当记忆效应结论；
- 不能用本结果声称人格或陪伴连续性。
