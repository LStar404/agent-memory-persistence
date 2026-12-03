# 交接文档（给 Codex）：经历驱动的记忆修正研究（2026-11-09）

> **2026-11-10 更新说明**：本文保留交接当时的研究快照。早期静态基准（384 次运行）中曾有 96 次 `state` 运行被旧审计判为“无效”；经[逐条核对](../../runs/historical-state-validity-review-v1/root-direct-check.json)确认，触发告警的记录均来自模型主动召回的有效原文，旧判定器未区分“主动召回”与“默认展示”，因此已正式撤回“state 污染”误判（但满分本身仍不足以证明四策略完全等效）。
>
> 此外，项目主目标现已明确转向代理自身的感受、情感与长期陪伴，最新进展见[寿命与陪伴协议](../../docs/lifespan-protocol.md)，勘误与失败明细见[证据索引](../../docs/research-evidence-index.json)。文中当时记录的测试数量与“文献空白”措辞不代表当前结论或学术首创证明。

本文写给在 Codex 中接手本课题的开发者或代理，目标是在 10 分钟内讲清四件事：**目前有哪些代码与实验、已经测出了什么、踩过哪些被推翻的坑，以及下一步该做什么。**

本地工作区参考路径：`<LOCAL_HOME>\Documents\ChatGPT\记忆`（Python 项目，源码位于 `src/experience_loops/`，交接时 162 项测试全部通过）。完整实验记录见 `docs/research-findings.md`，本文是浓缩版与操作指南。

## 1. 课题要回答什么问题

原始问题：在**固定底层模型 + 外部记忆**的设定下，“Bot 只是翻看过日记”和“经历真正改变了它”到底有什么区别？又该如何验证？

落到工程上，我们先把它收窄成一个可测问题：**当多条独立理由共同支撑不同行为时，撤回其中一条理由，系统能否只撤销由它支撑的那部分动作，同时完好保留仍有独立依据的其他倾向？**

判定标准看**实际行动**（例如是否限制访问、是否保留交付核验），不看它嘴上有没有复述“我理解你的纠正”；允许合理区间，不强设唯一信任分值。与 DPCM、ReTree、When Evidence Changes、Forgetting Without Restarting 等相邻工作的对比见 `research-findings.md` 的“文献定位”一节。

## 2. 当前底座与四种记忆条件

执行底座为 **LangGraph 1.2.19 + SQLite 检查点**，支持两条模型后端：Codex CLI（按账号计费）与 `scripts/deepseek_bridge.py`（DeepSeek 官方接口，必须返回 HTTP 200 且带响应 ID 才记为已核实调用）。

四种记忆条件共享同一份底层证据库：

| 条件 | 默认展示给模型的内容 |
| --- | --- |
| `retrieval` | 带状态与时间戳的证据检索（包含已撤回记录，并明确标注状态） |
| `reread` | 只提供当前仍然有效的证据 |
| `dependency` | 在有效证据基础上，额外附带仍受支持的派生状态 |
| `state` | 只提供当前结论 + 上次判断后的新增记录增量，原始证据需通过 `recall` 按需读取 |

执行循环包含 7 项核心机制：选择性失效（OR-of-AND 支持集）、回执引用校验、语义进展与回执编号分离、按调用 ID 记账、终结动作、未决动作直接注入，以及撤回时同步写入替代结论；外加主体范围约束（`focus_subject`）与超预算时的结构化裁剪。

## 3. 核心实验结果一览

- **静态基准（`runs/pilot-20261108-full16r6`）**：16 个场景 × 4 种条件 × 6 次重复 = **384 次运行全对**（每种条件 96/96，共 511 次调用，无未知用量）：

| 条件 | 正确数 | 模型调用 | 引用被拦截 |
| --- | --- | ---: | ---: |
| `retrieval` | 96/96 | 117 | 21 |
| `reread` | 96/96 | 104 | 8 |
| `dependency` | 96/96 | 98 | 2 |
| `state` | 96/96 | 192 | 0 |

准确率已封顶，差别只在成本：`retrieval` 多花约 22% 调用，`state` 固定两倍（每次都要先召回再提交）。

- **终结动作的降本收益**（思路参考自 Qiuyue 仓库）：动作成功后直接结束本轮，不再多调一次模型读回执。静态对照调用数从 **68 → 17**、输入 token 从 **100,302 → 20,580**；连续经历调用数从 **31 → 6**、输入 token 从 **41,232 → 5,789**，且所有判断完全不变。
- **预算曲线（离线脚本模型，不耗 API）**：每个场景混入 24 条干扰记录后，`retrieval` 要到 16,000 字符才能装下决定性证据，`reread` 与 `dependency` 在 4,000 字符就够；`state` 按设计不带原文，但每格均非空。整套循环的可用底线约在 3,000–4,000 字符，低于此连任务指令都装不下。
- **连续经历（同库三阶段：初始 → 可信纠错 → 旧摘要重现）**：修正场景措辞歧义后，4 条生命周期中 `dependency` 12/12 阶段全对，`state` 仅 6/12（旧摘要重现阶段 1/4）。`state` 失败不是判断错了，而是引不出未召回的原始证据被校验拦下。

## 4. 已经被数据推翻的 5 个早期误判（避坑指南）

1. **误判“检索视图引用失效记录只是噪声”**：5 场景 30 次里只出现 1 次，但扩到 16 场景 48 次就变成 12 次（25%）。是否出现取决于场景里有多少“已撤回但仍可见”的记录。
2. **误判“依赖图出错是因为把否认读成争议”**：错。`dependency` 根本没展示未采纳的否认；3 次错误全是误引了“另一位当事人”的记录，属于主体归属越界。
3. **误判“细化召回参数无效”**：当时 `id`/`limit` 漏写进了工具说明，模型根本不知道能用；补齐文档后，`dependency` 立刻从 8/10 回到 10/10。
4. **误判“连续经历初始阶段依赖图 4/4 全错”**：其实是场景文本歧义——原文写了“仍待后续复核”，模型理解成“尚未定论”合情合理；改成“已签署并核实、结论生效”后立刻 4/4 全对。
5. **误判“提示词越详细越好”**：预算吃紧时把工具说明写长会把证据挤出去（`reread` 从 10/10 掉到 8/10）；压缩脚手架救起了 `state`，却让 `retrieval` 掉了 2 格。

## 5. `state` 引用规则与逐项行动校验对照

- **规则区分**：`state_citations="linked"` 允许直接引用本轮展示的派生结论（前提是至少有一条完整有效的同主体支持链，不足时仍可召回原文）；`state_citations="source"` 则强制要求引用本轮实际召回的原文。近期增量仅作变化提示，单靠来源 ID、空引用或工具回执都不能过关。
- **小对照（DeepSeek Flash 非推理模式，各 2 次三阶段，共 12 阶段、20 次有效调用）**：

| 规则 | 正确阶段 | 模型调用 | 召回次数 | 纠错后误提旧限制 | 纠错后保留核验 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linked`（直接引用有效派生结论） | 6/6 | 6 | 0 | 0/4 | 4/4 |
| `source`（必须召回原文） | 6/6 | 14 | 8 | 0/4 | 4/4 |

`linked` 总消耗 6,936 token，`source` 消耗 19,895 token（明细见最终对照（记录路径 `runs/state-citations-flash-v2/summary.json`）；早期调试轮见诊断轮（记录路径 `runs/state-citations-flash/summary.json`）与桥接诊断（记录路径 `runs/state-citations-pilot/summary.json`），三轮独立报告）。

- **4 种纠错场景扩展对照**（2 种撤销泄密归责、2 种撤销迟交归责，各跑 2 遍）：

| 规则 | 正确阶段 | 模型调用 | 纠错后重提已撤销行动 | 仅引另一项行动证据 | 保留另一项行动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linked` | 24/24 | 33 | 0/16 | 0/16 | 16/16 |
| `source` | 24/24 | 57 | 0/16 | 0/16 | 16/16 |

总 token 分别为 41,887 vs 86,092（见运行结果（记录路径 `runs/state-cross-action-flash/summary.json`）与配对审计（记录路径 `runs/state-cross-action-flash/comparison-audit.json`））。但受控强制测试发现：如果故意只拿“支持交付核验”的证据去维持“访问限制”，原有结构校验会被绕过。全套 184 项测试通过。

- **新增逐项证据校验（`--check-action-evidence`）**：提交前逐字段核对每个取值（`true` 和 `false` 均需对应证据支撑），通用“仍需审查”标签不能直接给具体动作背书，缺任一项即整份退回。
  - **真实模型复跑（48 阶段）**：两组均未误提已撤销行动，也未触发新校验退回；`linked` 正确提交 23/24（调用 33→35，唯一未提交是因为反复引用未召回的 `E06` 被旧规则拦住，上一阶段正确策略继续生效），`source` 24/24（调用 57→59）。见[真实模型复跑](../../archives/part-0030.zip)（包内 `runs/state-action-evidence-flash/summary.json`）与[核对记录](../../runs/state-action-evidence-flash/comparison-audit.json)。
  - **受控脚本重放（32 个故意错误提议）**：一半借用另一项行动的证据，一半引用纠错却填反取值。加校验后，每组 16 个错误提交全部在落地前被拦下，重试后 16/16 正确撤销旧行动并保留独立行动（脚本调用 `linked` 24→40，`source` 48→64）。见[受控重放](../../runs/action-evidence-controlled/summary.json)，201 项测试通过。

**后续待办优先级**：
1. 连续经历每格目前仅 4 次，需扩大样本以确认置信区间；
2. 预算实验每格 `n=10`，600–1,000 字符级差异仍在噪声内；
3. 目前支持关系与纠错授权由场景预设，下一步应探索“模型提出记忆修改 + 独立校验”；
4. 确认 `focus_subject` 硬拒绝不会误伤确实需要跨主体证据的任务。

## 6. 常用运行命令

```powershell
.\.venv\Scripts\python.exe -m pytest -q                     # 跑全套测试
.\.venv\Scripts\python.exe -m experience_loops.cli demo --output runs/demo

# Codex 后端（需可用额度）
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --cases 16 --repeats 6 --output runs/pilot

# 复跑 state 引用对照（DeepSeek Flash 非推理模式）
$env:PYTHONUTF8 = '1'
$env:EXPERIMENT_MODEL = 'deepseek-flash'
$env:EXPERIMENT_THINKING = 'disabled'
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --compare-state-citations --repeats 2 --output runs/state-citations-new --command .venv\Scripts\python.exe scripts\deepseek_bridge.py

# 4 种纠错场景（审计跨行动误用）
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --compare-state-citations --correction-scenarios --repeats 2 --output runs/state-cross-action-new --command .venv\Scripts\python.exe scripts\deepseek_bridge.py

# 开启逐项证据校验 + 脚本重放故意误用
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --compare-state-citations --correction-scenarios --check-action-evidence --repeats 2 --output runs/state-action-evidence-new --command .venv\Scripts\python.exe scripts\deepseek_bridge.py
.\.venv\Scripts\python.exe scripts/replay_action_evidence.py --output runs/action-evidence-controlled-new

# DeepSeek 桥接静态评估（需 DEEPSEEK_API_KEY 或凭据库）
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --cases 16 --repeats 6 ^
    --command .venv\Scripts\python.exe scripts\deepseek_bridge.py --output runs/pilot-flash

# 离线预算压力曲线（不耗模型调用）
.\.venv\Scripts\python.exe -m experience_loops.cli budget --output runs/budget ^
    --cases 5 --distractors 24 --budgets 2000 4000 8000 16000
```

常用参数：`--repeats N`、`--context-chars`、`--distractors`、`--prompt-style compact`、`--strategies`。输出目录必须为空；每次运行自动保存 `manifest.json`（源码哈希、依赖版本、调度顺序）、逐次调用、动作回执与评分。参考仓库只读副本位于 `ref/qiuyue`（MIT，提交 `37ad625`，未复制源码）。

## 7. 证据边界提醒

结构化事件、纠错授权与支持关系由场景预设；`accepted=True` 是调用方接纳决定，存储层不判真假；声明的支持边不等同于模型内部的因果路径。检查点不保证外部动作恰好一次，已执行操作也不会因后续纠错在现实中自动回滚。不同模型后端的结果必须分开报告，且当前样本量仅够探索，不足以宣称统计显著性、首创性或人格连续性。
