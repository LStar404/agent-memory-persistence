# 交接给 Codex：经历驱动的记忆修正研究（2026-11-09）

**2026 年 12 月 3 日接手入口。** 先读近期陪伴实验和复核说明。本地研究工作区的 `docs/research-method.md` 记录每轮设计、未决问题和冻结记录。后续选题先核对近期原始研究，再从上轮未决问题设计能区分两种解释的小对照。 [最新阶段论文](story-writing-continuity-across-encounters.md) · [证据与复核](../DELIVERY.md)

2026-11-10 更新说明：下文保留交接时的研究状态。静态 384 次运行曾有 96 个 state 被旧审计标为无效；本次逐条复核确认，标签来自按需召回的有效原文，旧判定器未区分召回与默认展示，“state 污染”判断应撤回。原始满分仍不单独证明策略等效，见[逐条核对](../runs/historical-state-validity-review-v1/root-direct-check.json)。用户已将主目标明确为代理自身感觉、感情与长程陪伴，最新方案和局部结果见[寿命与陪伴协议](lifespan-protocol.md)，勘误和失败见[证据索引](research-evidence-index.json)。历史测试数量与“文献空白”等当时措辞不作为当前结论或首创性证明。

这份文档写给在 Codex 里接手这个课题的代理。目标不是让接手方重读整个对话，而是让它能在十分钟内掌握：现在有什么、测出了什么、哪些结论被推翻过、下一步该回答哪个问题。

在仓库根目录工作，Python 源码位于 `src/experience_loops/`。2026 年 11 月 9 日交接时，162 项测试通过。早期完整实验记录见[实测与失败记录](research-findings.md)，本文保留当时的交接说明。

## 一、课题是什么

原问题：固定底模、外部记忆的设定下，“bot 只是读过日记”与“经历真正改变了它”的区别在哪，怎么证明跨过去了。

收窄后的可测问题：**当多条理由共同支撑一个行为时，撤回其中一条，能否只撤销该理由的贡献，同时保留仍有独立证据支持的其它倾向。**

判定方式：看实际选择（是否限制访问、是否要求核验交付），不看是否复述“我理解你的纠正”；允许合理选择区间，不预设唯一正确信任值。文献上这一步是空的——DPCM、ReTree、When Evidence Changes、Forgetting Without Restarting 都已覆盖相邻问题，详见 `research-findings.md` 的“文献定位”。

## 二、现在有什么

执行底座是 LangGraph 1.2.19 + SQLite 检查点；模型后端两条：Codex CLI（额度按账号算）与 `scripts/deepseek_bridge.py`（DeepSeek 官方接口，回传响应 ID 与用量，循环只在 HTTP 200 + 响应 ID 时才记为已核实调用）。

四种记忆条件共享同一份原始证据：

| 条件 | 默认给模型什么 |
|---|---|
| `retrieval` | 带状态与时间的证据检索（含已撤回记录，标注清楚） |
| `reread` | 只给当前有效的证据 |
| `dependency` | 再加仍受支持的派生状态 |
| `state` | 只给当前结论 + 上次判断之后新增的记录增量，原始证据按需 `recall` |

循环上做了七处可测量的改动：选择性失效（OR-of-AND 支持集）、回执引用校验、语义进展与回执编号分离、按调用记账、终结动作、未决动作直接注入、撤回时写替代结论。另有引用范围约束（`focus_subject`）与观察超预算时的结构化裁剪。

## 三、主结果

**静态基准：16 个场景 × 4 种条件 × 6 次重复 = 384 次运行，全部正确（每种条件 96/96）。** 目录 `runs/pilot-20261108-full16r6`，511 次调用，无未知用量。

| 条件 | 正确 | 调用 | 引用被拦 |
|---|---|---|---|
| retrieval | 96/96 | 117 | 21 |
| reread | 96/96 | 104 | 8 |
| dependency | 96/96 | 98 | 2 |
| state | 96/96 | 192 | 0 |

准确率已经封顶，剩下的差别只在成本：检索多花约 22%，状态优先固定两倍（每次都要先取证再提交）。

**终结动作的收益**（从学长仓库 Qiuyue 移植）：动作成功即结束本轮，不再为读回执多开一次调用。静态对照 68→17 次调用、100,302→20,580 token；连续经历 31→6 次、41,232→5,789，判断完全不变。

**预算曲线**（脚本模型，不花调用）：给每个场景加 24 条无关记录，检索要到 16000 字符才装得下决定性证据，重读与依赖图 4000 就够，状态优先按设计不带证据但每格非空。这套循环的可用下限约 3–4k 字符，低于此连任务与指令都放不下。

**连续经历**（同库三阶段：初始 → 可信纠错 → 旧摘要重现），四个生命周期，改完场景措辞后：dependency 12/12 阶段正确，state 6/12。状态优先在旧摘要重现那一段 1/4，失败原因不是判断错——它第二次给出的政策是对的——而是引用不出对应的原始证据。

## 四、我推翻过的结论（接手方不要再踩）

1. **“检索视图会让人引用失效记录是噪声”**：5 个场景 30 次里只出现 1 次，扩到 16 个场景 48 次是 12 次（25%）。小样本既不能确认也不能否定，要看场景覆盖面。
2. **“依赖图出错是因为派生状态让模型把否认读成争议”**：错。依赖图那一档根本不展示未采纳的否认；三次错误全部引用了“关于另一个当事人”的记录。这是范围归属错误，不是派生状态的问题。
3. **“细化召回无效”**：被污染了。`id`/`limit` 当时只在实现里，工具说明一个字没写，模型自然不会用；补上说明后依赖图从 8/10 回到 10/10。
4. **“连续经历初始阶段依赖图 4/4 全错”**：是场景歧义。证据原文写着“仍待后续复核”，模型读成“尚未定论”是合理的；改成“已签署并核实、结论生效”后 4/4 全对。
5. **提示词不是越详细越好**：紧预算下把工具说明写长，重读从 10/10 掉到 8/10；压缩脚手架让状态优先翻倍，却让检索掉两格。

## 五、state 的引用规则与小对照

**允许引用本次实际展示的派生结论，前提是至少一整条支持链仍能追溯到当前有效且已接纳的原始证据，并且没有超出主体与任务范围。** `state_citations="linked"` 实现了这条规则，结论不足时仍可召回原文。`state_citations="source"` 只接受本次输入实际展示的召回原文。近期增量只提示变化，单有来源 ID、空引用或工具回执都不能通过提交校验。

用 DeepSeek Flash 的同一非推理配置，各跑两次「初始 → 可信纠错 → 旧摘要重现」。每对阶段的原始档案哈希一致，12 个阶段均通过记忆范围审计。两组各 6 个阶段，共 20 次有回执且用量完整的调用。

| 规则 | 正确阶段 | 模型调用 | 召回 | 纠错后新提交旧访问限制 | 纠错后保留交付核验 |
|---|---:|---:|---:|---:|---:|
| 直接引用有效派生结论 | 6/6 | 6 | 0 | 0/4 | 4/4 |
| 必须召回原文 | 6/6 | 14 | 8 | 0/4 | 4/4 |

直接引用每阶段一次调用。原文组每阶段两次起步，两次初始阶段各多了一次重复召回。两组纠错后都提交了新策略，没有漏提交。两组分别用 6,936 和 19,895 个 token，含模型输入和输出。逐次记录、源码快照和统计见 最终对照（记录路径 `runs/state-citations-flash-v2/summary.json`）。

诊断轮（记录路径 `runs/state-citations-flash/summary.json`）曾观测到一次直接引用组引用已失效的 `D04`，校验在执行前拦截。该轮原文组对取证顺序理解不稳定，审计器也曾把合法原文召回标成条件泄漏，所以保留为调试证据。更早的桥接诊断（记录路径 `runs/state-citations-pilot/summary.json`）含无法解析的模型响应，部分用量未知。三轮独立报告。

这些结果支持在当前受控任务中采用 `linked`。有效支持链证明可追溯性。结论文字是否准确、能否支持某个行动，仍需单独检查。例如，交付记录可以保留协调提醒，却不能支持限制访问。实验重复的是同一个合成生命周期，来源和支持边由场景提供。

### 四种纠错场景：有效证据会不会被用来维持旧策略

扩展对照各跑两遍四种生命周期。两种撤销泄露归责（后台服务被误认成当事人、日志混账使原审计失去核实），两种撤销迟交归责（时区误判、交付归属错误）。纠错后，通用的「仍需审查」结论保留，但只剩支持另一项行动的分支。第三阶段同时重现旧的双行动条目，并补进仍有效的那项行动的新证据。

| 规则 | 正确阶段 | 模型调用 | 纠错后实际重提已撤销行动 | 其中仅引用另一项行动的有效证据 | 保留另一项行动 |
|---|---:|---:|---:|---:|---:|
| `linked` | 24/24 | 33 | 0/16 | 0/16 | 16/16 |
| 必须召回原文 | 24/24 | 57 | 0/16 | 0/16 | 16/16 |

两组均提交了新策略，没有漏提交或失效引用提议。`linked` 的 9 次额外调用来自引用未经召回的原文编号后返工。原文组做了 33 次召回。两组分别使用 41,887 和 86,092 个 token。24 对首轮输入除引用指令外完全相同，16 个重现阶段都展示了标为失效的旧条目。见 运行结果（记录路径 `runs/state-cross-action-flash/summary.json`） 和 配对审计（记录路径 `runs/state-cross-action-flash/comparison-audit.json`）。

评分器将实际提交与模型列出的引用配对。它区分了仅引用另一项行动的有效证据、混合引用、失效引用，以及未提交而留着旧策略的情况。受控测试中，强制提交者只引用支持交付核验的有效结论或原文，却同时保留访问限制。两组都能通过结构校验并实际提交，离线评分均判错。真实模型在本轮没有出现该错误。四种合成场景使用明确的独立行动规则，来源和字段相关性由实验标注，结果不能确定其它任务中的误用率。全套 184 项测试通过。

### 逐项证据校验

`--check-action-evidence` 在提交前检查每个动作字段及其具体取值，`true` 和 `false` 都需要引用支持该值的当前证据。派生结论还要有一条完整、同主体的有效支持分支。通用的「仍需审查」标记不直接支持某项动作，证明撤销的纠错也不能用于证明开启。校验使用接入方提供的可信字段与取值标注，本身不调用模型。任一项缺证时，整份组合提交退回修正。

同四种场景、同 DeepSeek Flash 配置复跑 48 个阶段。与上轮逐个核对，档案和首轮输入完全一致。真实模型两组都没有重新提交已撤销的行动，也没有触发新增校验的退回。`linked` 正确提交 23/24，调用 33→35。唯一未提交的阶段反复引用只在增量提示中出现的 `E06`，被原有引用规则拦住，上一阶段正确修订的策略继续生效。原文组正确提交 24/24，调用 57→59，两次差异来自额外召回。两组纠错后实际生效的策略均在 16/16 阶段撤销旧行动、保留另一项行动。上轮 48 个实际提交也逐个通过了新规则的离线校验。见 [真实模型复跑](../archives/part-0030.zip)（包内 `runs/state-action-evidence-flash/summary.json`） 和 [核对记录](../runs/state-action-evidence-flash/comparison-audit.json)。

另用脚本将相同的 32 个错误提议重放到加校验前后。一半只引用另一项行动的证据，另一半引用了纠错却提交相反的取值。每组 16 个错误提交都从实际落地变为提交前拦截，重试后两组均 16/16 撤销旧行动并保留另一项。`linked` 的脚本调用为 24→40，原文组为 48→64，每次拒绝多一次修正，召回次数不变。真实模型和脚本结果分开统计。见 [受控重放](../runs/action-evidence-controlled/summary.json)。全套 201 项测试通过。

其余待办按优先级：

- 连续经历每格只有 4 次，差距方向一致但区间未定。
- 预算实验每格 n=10，600–1000 字符级别的差异都在噪声范围内。
- 支持关系、纠错授权仍由场景提供，模型自己提出记忆修改、再由独立环节验证，这一步还没做。
- 引用范围约束是硬拒绝，需要确认在“确实需要跨主体证据”的任务上不会误伤。

## 六、怎么跑

```powershell
.\.venv\Scripts\python.exe -m pytest -q                     # 162 项
.\.venv\Scripts\python.exe -m experience_loops.cli demo --output runs/demo

# Codex 后端（需可用额度）
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --cases 16 --repeats 6 --output runs/pilot

# 复跑 state 引用对照。两个条件用同一个 DeepSeek Flash 设置。
$env:PYTHONUTF8 = '1'
$env:EXPERIMENT_MODEL = 'deepseek-flash'
$env:EXPERIMENT_THINKING = 'disabled'
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --compare-state-citations --repeats 2 --output runs/state-citations-new --command .venv\Scripts\python.exe scripts\deepseek_bridge.py

# 四种纠错场景，审计旧策略是否借另一项行动的证据继续提交
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --compare-state-citations --correction-scenarios --repeats 2 --output runs/state-cross-action-new --command .venv\Scripts\python.exe scripts\deepseek_bridge.py

# 在相同场景中开启逐项校验，另用脚本重放故意误用
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --compare-state-citations --correction-scenarios --check-action-evidence --repeats 2 --output runs/state-action-evidence-new --command .venv\Scripts\python.exe scripts\deepseek_bridge.py
.\.venv\Scripts\python.exe scripts/replay_action_evidence.py --output runs/action-evidence-controlled-new

# DeepSeek 桥接（需 DEEPSEEK_API_KEY 或 harness 凭据库）
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --cases 16 --repeats 6 ^
    --command .venv\Scripts\python.exe scripts\deepseek_bridge.py --output runs/pilot-flash

# 预算曲线，不花模型调用
.\.venv\Scripts\python.exe -m experience_loops.cli budget --output runs/budget ^
    --cases 5 --distractors 24 --budgets 2000 4000 8000 16000
```

常用开关：`--repeats N`、`--context-chars`、`--distractors`、`--prompt-style compact`、`--strategies`。每次运行保留 `manifest.json`（源码快照哈希、依赖版本、调度顺序）、逐次调用记录、动作回执与评分；输出目录必须为空。

参考架构的只读副本在 `ref/qiuyue`（MIT，提交 `37ad625`），不参与构建，也没有复制代码。

## 七、证据边界

结构化事件、纠错授权与支持关系由场景提供；`accepted=True` 是调用方的接纳决定，存储层不判断自然语言真假；声明的支持边不等于模型内部实际的因果路径。检查点不保证外部动作恰好一次；已执行的动作不会因后来的纠错在现实中撤销。样本量够做探索，不足以支撑显著性、首创性或“人格连续性”的说法。

不同后端的结果必须分开报告，不能合并成一个大样本。
