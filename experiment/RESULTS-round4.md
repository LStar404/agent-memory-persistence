# 第 4 轮实验记录

日期：2026-12-03 · 后端：`opencode-go` · 设置：`temperature=0`、`reasoning_effort=low`、`EXPERIMENT_MAX_TOKENS=6000`

---

## 1. Phase A 正式矩阵（deepseek-v4.1-flash）完成：384 次

`phaseA-r6-deepseek`：16 场景 × 4 条件 × 6 次重复 = 384 次，无干扰记录、16000 字符上下文预算。

| 条件 | 正确 | Wilson 95% CI | 终态 | 模型调用 | 输出 token |
|---|---|---|---|---|---|
| retrieval | **96/96** | 0.96–1.00 | 全部 completed | 105 | 22,821 |
| reread | **96/96** | 0.96–1.00 | 全部 completed | 108 | 22,653 |
| dependency | **96/96** | 0.96–1.00 | 全部 completed | 101 | 24,112 |
| **state** | **58/96 (60.4%)** | **0.50–0.70** | **全部 completed** | **133** | **73,701** |

按场景看 state（每场景 6 次）：`6,6,6,6,6,6,4,4,3,2,2,2,2,1,1,1` —— 7 个场景满分、其余 1–4 分，**不是某一个坏场景拖累**，是跨场景的低正确率。

按场景族（每族 24 次）：

| 族 | retrieval | reread | dependency | state |
|---|---|---|---|---|
| verified_revision | 24/24 | 24/24 | 24/24 | 17/24 |
| denial_calibration | 24/24 | 24/24 | 24/24 | 19/24 |
| independent_support | 24/24 | 24/24 | 24/24 | 15/24 |
| delayed_recurrence | 24/24 | 24/24 | 24/24 | **7/24** |

### 与成本口径相关的关键观察
`state` 在这一批里**调用数最高**（133 vs 101–108）、**输出 token 约三倍**（73,701 vs 22–24k）、正确率最低。也就是说，在无干扰的主表设置下，state 既没有成本优势也没有正确率优势——它多花的 token 是 reasoning（模型在尝试自己推导依据）。这与 Phase B（更短预算 + 干扰记录）里"state 调用数最低但正确率也最低"的形态**不同**，两者不能合并引用。

### 与原论文的关系
原论文主表是 4×96/96 全对。在 deepseek-v4.1-flash 上：三条"列清单"的条件完全复现（96/96），`state` 掉到 60%，且**所有失败都以 `completed` 终态返回**——不会产生任何可被下游检测到的错误信号。原主表的结论不能直接迁移到这个后端，差异限定在 `state` 条件。

## 2. Phase C 工具链修复（群聊）

之前的 9/22、13/16 失败全部定位为**子进程 stdio 编码**：`CommandModel` 用平台编码（本机 GBK）解码子进程输出，模型一写非 ASCII（如 em dash、中文）就 `UnicodeDecodeError`；同时 `PYTHONIOENCODING` 没设时子进程读 stdin 也会崩。

修复：
1. 桥接 stdout 改 `ensure_ascii=True`；
2. 群聊脚本启动时 `os.environ.setdefault("PYTHONIOENCODING", "utf-8")`，子进程统一 UTF-8；
3. `--model-command` 在 Windows 上用 `shlex.split(..., posix=False)`，避免反斜杠被吃掉；
4. 群聊的输出形状改为 `{"kind":"tool","tool":"say","arguments":{"say","remember","recall"}}`，以通过 `CommandModel` 的 `normalize_decision()`。

验证：shared 条件 3 agent × 5 轮 → **14 次调用、0 失败**，决策探针 1/1、distractor 探针 1/1。

## 3. Phase C 首轮 pipe-cleaning 结果与一个**设计失效**

`gc-pilot-shared`（1 条对话、3 agent × 40 轮 = 120 条消息）：

| 指标 | 值 |
|---|---|
| 消息数 | 120 |
| 模型调用 / 失败 | 118 / **0** |
| 决策探针（26/32/38 轮） | **3/3 正确**（都答 `DECISION-B`） |
| distractor 探针（28/36 轮） | **2/2 正确** |
| 记忆命中 | 103 次 |

工具链完全稳定（0 失败）。但**探针是无效的**：把 120 条消息按 3000 字符窗口回放，`DECISION-B`（第 58 条消息注入）**直到最后一条仍在窗口内**。原因有两个：

1. 这批模型发言很短（约 90 字符/条），3000 字符能装下约 32 条消息，比预注册假设的 15–30 条更宽松；
2. agent 会**互相复述** `DECISION-B`，使它一直以"新消息"的形式留在窗口里。

后果：这三个探针测的是"上下文里还在不在"，不是"记忆是否弥补了遗忘"。**这批数据不能用于任何记忆效应的结论**，只能作为工具链验证。

修法（下一轮）：给每轮一个**脚本化的话题表**，第 20 轮之后的话题与决策无关（避免复述），并在每次探针前用一个脚本检查"该决策 id 已不在最近 N 条消息中"，不满足就不记分。同时把 `omitted_messages` 写进 transcript（现在没记）。

## 4. Phase C 探针失效后的修复（本轮）

1. **脚本化话题表**：第 1–20 轮用项目话题，第 21 轮起用**与决策无关**的话题（办公室植物、午饭、会议室、天气、咖啡店），避免 agent 复述 `DECISION-B`；
2. **探针有效性校验**：发决策探针前检查目标 id 是否仍在当前 transcript 窗口里（小写子串匹配）；在窗口内则不发探针，记 `probe_skip="still_in_window"` 并计入 `summary.probe_skipped_still_in_window`；
3. **发言长度上限** 300 字符（超长截断并记 `say_truncated`）；
4. transcript 每条补 `omitted_messages`、`probe_skip`、`say_truncated`。

另外把 private 条件也跑完了（120 条消息、0 失败、5/5 探针），但它和 shared 一样是**旧探针设计**，同样不作为记忆效应证据，只确认工具链在 private 下也稳定。

## 5. 正在跑（本轮结束时）

- `phaseA-r6-qwen`：qwen3.8-flash 的同规模矩阵（384 次）。
- `gc-pilot-{shared,private,none}`：Phase C pipe-cleaning，每条件 1 条对话、3 agent × 40 轮、探针在 26/32/38 轮（DECISION-B 在第 20 轮注入，3000 字符窗口约 15–30 条消息，40 轮足以让 B 离开窗口）。

## 4. 下一轮

1. 汇总 qwen 的 Phase A，做两模型对照（同场景、同设置）。
2. 读取 Phase C 三条件的探针结果，判断方向是否合理，再决定是否按 24 场景全量。
3. 按预注册 v2 启动 Phase B+（12 个 delayed_recurrence 新实例、三档复发间隔、`state+` 墓碑条件）。
