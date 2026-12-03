# 汇总报告：Experience Loops 复现与扩展（截至第 10 轮）

后端：`opencode-go`（`https://opencode.ai/inference/go/v1`）· 模型：`deepseek-v4.1-flash`、`qwen3.8-flash`
设置：`temperature=0`、`reasoning_effort=low`、`EXPERIMENT_MAX_TOKENS=6000`（均记录在每次调用的 `receipt` 与 manifest）
不使用 opus5.5 / 任何 AWS 路由。

---

## 一、先修的东西（否则实验没有解释力）

| 问题 | 后果 | 处理 |
|---|---|---|
| 桥接 stdout 用平台编码（GBK） | 模型一写非 ASCII 就整场失败 | `ensure_ascii=True` + 子进程 `PYTHONIOENCODING=utf-8` |
| 工具结果截断后无法引用 | 模型引用自己看过的长 recall 结果被判失效 | 记录 `result_ids`（"展示文本里真正出现的记录"），补回归测试 |
| 终结动作失败后路由卡死 | 校验失败后跳过执行直进 verify | `terminal_action_id` 清空 + 路由先判 status |
| 推理预算被 max_tokens 吃光 | `finish_reason=length`、空内容、静默 `model_failed` | 自动翻倍重试（上限 16000）+ 退出码 2 区分 |
| 群聊探针三个仪器 bug | 见下 | 逐个定位并修复 |

群聊的三个仪器 bug（这条教训值得单独记）：**① 探针答案写回 transcript → 目标永远在窗口里；② `expected` 被一起发给模型 → 模型抄答案，`none` 组也能答对；③ recall 命中从未进入模型输入 → "检索到了"不等于"看到了"。** 修好之后 `none` 组从 2/3 掉到 0/3，`shared` 从 0/3 升到 3/3，仪器才第一次有区分力。

---

## 二、原论文主实验的复现（Phase A）

16 场景 × 4 条件 × 6 次重复 = 384 次/模型，无干扰记录、16000 字符上下文预算。

| 条件 | deepseek-v4.1-flash | qwen3.8-flash |
|---|---|---|
| retrieval | 96/96 | 88/96（8 次 `verification_failed`） |
| reread | 96/96 | 95/96 |
| dependency | 96/96 | 96/96 |
| **state** | **58/96（60.4%，Wilson 0.50–0.70）** | **50/96（52.1%，0.42–0.62）** |

- 三个"列清单"条件基本复现；`state`（只给结论、原文按需 recall）在两个模型上都显著下降，且**失败全部以 `completed` 静默收敛**。
- 单位成本（总调用 ÷ 正确次数）：deepseek 1.09 / 1.13 / 1.05 / **2.29**；qwen 1.94 / 1.24 / 1.18 / **2.86**。`state` 不是"省调用换低正确率"，按正确答案折算反而贵一倍。
- 族级：`state` 在 `delayed_recurrence` 上两模型分别 7/24、9/24。

**原论文"四条件各 96/96"的主表结论不能整体迁移到这两个 flash 级后端**，差异集中在 `state` 这一臂。

## 三、Phase B（紧预算 + 干扰记录，24 条无关记录、3000 字符）

deepseek：retrieval 16/16、reread 15/16、dependency 14/16、**state 6/16（全部 completed）**。
族级 `state` 在 `delayed_recurrence` 0/4（n 太小，不作结论）。这批与 Phase A 是**两个混淆同时变化**（预算 + 干扰记录），不合并引用。

## 四、Phase B+：机制定位（12 个新场景，near/edge/far 各 4）

同一 12 场景数据集、4 次重复、两模型，只改记忆表示：

| 条件 | deepseek | qwen | 说明 |
|---|---|---|---|
| retrieval / reread / dependency | 各 24/24 | 未跑 | 基准 |
| state | 4/48（8.3%） | 26/48（54.2%） | 只给结论 |
| state_plus | 3/48（6.3%） | 15/48（31.3%） | 结论 + 被撤回记录的墓碑 → **无效，且更差** |
| state_filler | 26/48（54.2%） | 未跑 | 结论 + 无关占位一行 → 长度/结构对照 |
| **state_evidence** | **46/48（95.8%）** | **48/48（100%）** | 结论 + 每条结论一行真实证据预览 |

**可下的结论（拆开写）：**
1. "结论旁多一行文本"本身在这批场景上值约 **+46pp**（8% → 54%）——非特定效应（长度/结构/注意力）；
2. "这一行是真实证据内容"再值约 **+42pp**（54% → 96%）——这才是证据可及性；
3. `state` 的失败机制**主要不是**"被撤回的结论不可见"（墓碑条件无效），而是**证据内容不可及**；
4. 修复后在两模型上都不再随剂量（near/edge/far）变化——证据一旦可及，复发位置就不再重要；
5. **限定**：证据预览由框架直接共置于结论旁（零检索成本），本结果**不**说明模型具备自主检索/维持证据表征的能力。

### 在**原 16 场景主表**上的验证（两种表示，6 次重复）

| 条件 | deepseek-v4.1-flash | qwen3.8-flash |
|---|---|---|
| state（只给结论） | 58/96（60.4%） | 50/96（52.1%） |
| state_filler（无关占位一行） | 63/96（65.6%，2 次 model_failed） | 未跑 |
| **state_evidence（真实证据一行）** | **93/96（96.9%）** | **82/96（85.4%，3 次 model_failed）** |

关键的新事实：**filler 的贡献强依赖数据集**。

- 在**主表**上，filler 只值 +5pp（60.4% → 65.6%），几乎全部改善（+31pp）来自证据内容；
- 在**新 12 场景剂量集**上，filler 值 +46pp（8.3% → 54.2%），因为那里的基线极低。

所以"约一半改善来自非特定效应"这个说法**只在剂量集上成立**；在主表上证据内容是主要来源。两个数据集不能合并成一句话。

qwen 上 `state_evidence` 把 `delayed_recurrence` 从 9/24 提到 **24/24**——正好是 `state` 表现最差的族。

### 泄漏审计（离线，0 次调用）

对 `state_evidence` 在 16 场景上的全部 96 个首轮上下文做检查：是否存在"policy 字段名 + 期望值"在证据预览里逐字共现——**96/96 都没有**。预览里出现的是证据原文（例如 "Day 3: a signed independent forensic audit …"），不是答案 JSON。所以 96.9% 不是把答案抄进上下文的产物。

### 当前因果强度的分档

### 错配证据对照（`state_evidence_mismatch`，剂量集 12 场景 × 4 次）

| 条件 | deepseek | qwen | 上下文里有什么 |
|---|---|---|---|
| state | 4/48 | 26/48 | 只有结论 |
| state_filler | 26/48（54.2%） | 未跑 | 结论 + 无关占位行 |
| **state_evidence_mismatch** | **41/48（85.4%）** | **48/48（100%）** | 结论 + 真实证据行，但**归属错位**（轮转一位） |
| state_evidence | 46/48（95.8%） | 48/48（100%） | 结论 + 真实证据行，归属正确 |

**结果：错配版本几乎追平（deepseek 85% vs 96%；qwen 100% vs 100%），远高于 filler（54%）。**

怎么读：

1. 这**不能**证明"证据内容不重要"——轮转只改了归属，**上下文里出现的证据行集合完全不变**，所以它测的是"结论与证据的配对"是否必要，不是"有没有证据内容"。
2. 正确的分解（deepseek 剂量集）：**只有结论 8% → 无关占位 54% → 真实证据但错配 85% → 真实证据且配对 96%**；qwen 上是 54% → 100% → 100%，配对完全不贡献。
3. 所以此前"证据内容特异性"的说法要降级为：**主要效应来自"上下文里有没有真实证据文本"，配对的精确性只贡献 ≤5pp（deepseek）、0（qwen），且不显著**。
4. filler 与 mismatch 的差距（54% vs 85%）说明"像证据的文本"还不够，必须是真实证据记录的**内容**。

| 档位 | 现状 |
|---|---|
| 强 | 框架共置真实证据可把 state 的失败从 60%→97%（主表）、8%→96%（剂量集）、54%→100%（qwen 剂量集）；两模型一致 |
| 中 | 修复对复发距离不敏感；配对正确性只贡献 ≤5pp |
| 弱 | 非特定效应（一行无关文本）的大小随基线变化：主表 +5pp / 剂量集 +46pp |
| 已排除 | "任何一行占位文本就够"（filler 54%-ish）；"把答案抄进上下文"（96/96 上下文无字段名+值共现） |
| 仍不能声称 | 不能说"失败**来自**证据不可及"这种机制性因果；只能说"可由共置真实证据消除，且效应主要来自证据文本的存在而非配对" |

## 五、群聊扩展（3–4 个 agent 长对话）

4 agent × 30 轮/对话（120 条消息）、每条件 118 次调用、探针在 28/29/30 轮（目标已离开 3000 字符窗口）、distractor 25/27 轮。

| 场景 | shared | private | none |
|---|---|---|---|
| 1（`ZX-4471`） | 3/3 | 3/3 | 0/3 |
| 2（`KT-8842`） | 3/3 | 2/3 | 0/3 |
| 3（`PY-2206`） | 3/3 | 3/3 | 0/3 |
| 4（`VW-5098`） | 3/3 | 3/3 | 0/3 |
| 合计 | **12/12** | 11/12 | **0/12** |

distractor 探针全部正确（每对话 2 个）。负对照干净，但**分析单位是对话**，每条件 4 条对话远低于预注册的 24 条，目前只能算 pilot；shared 与 private 的差别（12/12 vs 11/12）在天花板附近，无法区分。

## 六、初始状态同构的验证（不是口头承诺）

**离线审计**（0 次模型调用）：对实验目录下全部 **1,848 次运行**的 `initial_memory` 取规范化 SHA-256，按"场景 × 条件"分组检查：

- 同一格（同场景同条件）的所有重复：**哈希全同**；
- 同一场景的**所有条件**：初始档案**哈希全同**（即四种/五种表示从同一份档案出发）；
- 违反这两条的格子：**0 个**。

群聊侧：每个对话的 `--output` 必须是空目录，`MemoryStore` 在运行时才创建；全部 21 个对话的第一条消息 `memory_hits` 均为 0，`none` 条件的最终记忆哈希在场景 2/3/4 上完全一致（空库哈希 `4f53cda18c2b`），shared/private 因场景而异——与"共享/私有/无记忆"的定义一致。

**无效数据清单（保留目录、不进入统计）**：

| 目录 | 作废原因 |
|---|---|
| `gc-pilot-*`、`gc-smoke*` | 探针把答案写回 transcript；`expected` 未修 |
| `gc2-*` | `expected` 被发进模型上下文（模型抄答案，none 也答对） |
| `gc3-*` | recall 命中未进入模型输入（检索到≠看到） |
| `phaseB-full16-r1` | 10 次 reasoning 截断集中在 dependency，条件间不可比 |

## 七、不能声称的部分

- 不能声称统计显著性（多数格子 n=8–96，且按场景聚类后更小，重复之间在 temperature=0 下也不独立）；
- 不能声称"记忆提高了陪伴连续性/人格连续性"——这里只测了政策判断与探针检索；
- 不能把 Phase A / Phase B / Phase B+ 的结果合并成一个大样本（设置不同）；
- 不能把群聊的 4 条对话结果当成记忆效应结论；
- 不能把 `state_evidence` 的结果解释为"模型学会了检索"（证据是框架递过去的）；
- 不能说"state 的失败**来自**证据不可及"——目前只能说"可以由框架共置证据消除，且部分效应与证据内容相关"，因果定向还缺错配证据对照。

## 八、复现命令

```powershell
# 主表（两模型各 384 次）
python -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 `
  --output runs/phaseA --command .venv\Scripts\python.exe scripts\opencode_bridge.py

# 主表上的表示对照
python -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 `
  --strategies state state_filler state_evidence --output runs/main-table-representations `
  --command .venv\Scripts\python.exe scripts\opencode_bridge.py

# Phase B+（12 场景 × 剂量）
python -m experience_loops.cli evaluate --historical-backend --cases-file experiment\cases\bplus.json `
  --cases 12 --repeats 4 --strategies state state_plus state_evidence state_filler `
  --output runs/bplus --command .venv\Scripts\python.exe scripts\opencode_bridge.py

# 群聊
python scripts/run_groupchat.py --output runs/gc --condition shared --agents 4 --turns 30 `
  --probe-turns 28 29 30 --distractor-probe-turns 25 27 --scenario 1 `
  --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash
```

环境：`.venv` + `pip install -e ".[dev]"`（本机需 `PIP_CONFIG_FILE=NUL` 绕开失效代理）；群聊需要 `PYTHONIOENCODING=utf-8`（脚本已自动设置）。
