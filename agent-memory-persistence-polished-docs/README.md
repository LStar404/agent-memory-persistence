# 🌙 Experience Loops

> 文档润色稿。 [当前仓库首页](../README.md) · [最新论文](../docs/story-writing-continuity-across-encounters.md) · [复核说明](../DELIVERY.md)

![一只小橘猫在月光下把发光的记忆卡片收进相册](../assets/moonlit-memory-cat.jpg)

> 给下一次相遇，留一点昨天的自己。

**Experience Loops** 是一个探索 **AI 长期记忆、自我偏好与持续陪伴** 的实验项目。

大语言模型每次开启新对话，能放进上下文的文字都很有限。我们想研究的是：在不微调底层模型、且单次上下文长度受限的前提下，如何让过去的经历真正参与今天的选择？那些一起聊到一半的话题、它曾经感兴趣的事、或者因为新经历而改变的看法，能不能在下一次对话时自然地延续下去？

[📖 研究论文](docs/research-paper.md) · [🧭 哲学架构](docs/philosophical-agent-architecture.md) · [🧪 实验协议](../docs/lifespan-protocol.md) · [📦 资料解包](DELIVERY.md)

## 🐾 我们想解决什么问题

- **留住自己的关注点**：记录是什么让它感到好奇、欣赏、犹豫或想进一步了解，让它在与人互动时能保留自己的判断，而不是每次从零开始。
- **允许有来历的改变**：过去的喜欢可以延续，也可以因为新经历而修正。重要的是，这种变化能追溯到原因，回头看时说得清来龙去脉。
- **让共同经历延续下去**：读到一半的故事、还没写完的创作、出现分歧后仍愿意继续讨论的话题，都能在记忆里留有位置，下次见面接着往下走。

这个项目的核心问题是**感受、关系与长期陪伴**；在此之前，我们先用一批结构化的工作任务实验，检验记忆存储、引用和纠错等底层机制是否可靠。

## 🧵 记忆如何组织：把五类内容分开存

为了避免把“客观事实”和“事后感想”混为一谈，我们将记忆拆成五类分别保存，既可以相互关联，也允许暂时没想清楚的部分留白：

| 记忆类型 | 记录什么 |
| --- | --- |
| **经历** | 当时发生了什么，自己说过什么、做过什么？ |
| **在意** | 哪个具体细节引发了欣赏、困惑、期待或反感？ |
| **自选意向** | 有哪些事是自己明确愿意继续做下去的？ |
| **自我解释** | 现在回头看，如何理解当时的想法和行为？ |
| **行动与后果** | 后来实际做了什么，又带来了哪些新的结果？ |

> 注：表中的“自己”指实验中的代理（Agent）视角。当前原型已支持保存经历、评价和显式意向，并记录修改、暂停与放弃的过程；这些记录究竟在多大程度上影响了后续连续行为，仍需逐项实验验证。

这套设计有两个基本原则：

1. **只追加、不篡改**：过去的原话和原始事件完整保留，新的理解另写一条新记录；今天改变了主意，昨天的自己依然有迹可循。
2. **后台只做整理，不做决定**：后台程序可以帮忙梳理线索、提示关联，但最终“愿意继续做什么”，必须由代理自己明确表达。

想深入了解这套设计的理论依据，可以阅读[经历与自我修订的哲学架构](docs/philosophical-agent-architecture.md)。

## 🌱 目前的实验进展

- **纠错可以精准局部生效**：在构造的误用测试中，通过逐项核对“某条证据具体支持哪项行动”，系统能准确拦住已经失效的旧策略，同时保留另一项仍有依据的决定，避免“一错全删”。
- **带来源的摘要能省调用，但要看完成率**：在一组历史对照实验中，允许直接引用带来源链接的派生结论（`linked` 模式）确实减少了模型调用次数（35 次 vs 每次重读原文的 59 次）；但该组在纠错后有 1 个阶段未完成新提交（15/16 vs 16/16），因此评估记忆方案时必须同时看成本与任务完成度。
- **评价与意向能留下明确记录**：实验已观察到局部评价修订、主动提出的意向以及后续兼容创作；不过，后续选择究竟是独立受旧记忆驱动，还是受当前对话材料引导，目前尚未完全剥离清楚。

> **研究边界提示**：本项目目前仍处于研究原型阶段。AI 的主观感受、人格连续性以及真实场景下的长期陪伴能力，目前均**未**得到证明。所有小样本发现、失败案例与阴性结果都完整记录在[研究论文](docs/research-paper.md)（未经同行评审）与[证据索引](../docs/research-evidence-index.json)中。

## 📚 文档导航

| 如果你想了解…… | 推荐阅读 |
| --- | --- |
| 记忆设计的理念与哲学框架 | [哲学架构](docs/philosophical-agent-architecture.md) |
| 目前的实验结论与踩坑记录 | [研究论文](docs/research-paper.md) · [实测与失败记录](docs/research-findings.md) |
| 实验怎么分组对照、怎么评分 | [实验协议](../docs/lifespan-protocol.md) · [证据索引](../docs/research-evidence-index.json) |
| 代码实现规范与系统接入方式 | [实现约定](docs/implementation-contract.md) · [接入说明](docs/integration.md) |
| 接手项目并继续后续研究 | [交接文档](docs/handoff-to-codex.md) · [下一步设计](docs/next-self-continuity-design.md) |
| 下载、解包并校验完整实验数据 | [解包与校验说明](DELIVERY.md) |

论文、源码和主要报告可直接在仓库中浏览；选定的实验运行记录打包存放在压缩档案里。如需复现或核验，请先按[解包说明](DELIVERY.md)还原目录（原始记录与脱敏副本分别提供独立校验值）。

## 🛠️ 本地快速体验

环境要求：**Python 3.11+**。创建虚拟环境后，可以先运行一个本地脚本演示（不消耗真实模型 API 额度）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experience_loops.cli demo --output runs/demo
```

**演示场景说明**：设定中，一名角色曾被误指控泄露信息，同时也存在另一条真实的迟交记录。当纠错信息传入后，系统应当撤回因“泄密误判”触发的访问限制，但保留因“迟交”触发的交付核验。演示通过内置脚本模型验证这套局部纠错机制，注意 `--output` 指定的目录必须为空。

## 🔧 技术架构与实现细节

系统执行层基于 **LangGraph 1.2.19 + SQLite 检查点（Checkpoint）**。陪伴原型分别维护三部分数据：逐轮原始对话、带说话人与来源标注的可修订笔记，以及受字节上限约束的近期工作区，供模型按接口回看和整理。

近期基于 Luna 模型的实验将单次完整工作输入严格限制在 **4096 UTF-8 字节**以内（包含指令、工具定义、当前材料和注入的记忆）。这是实验人为设定的工作记忆预算，而非模型本身的上下文窗口上限。

以下是更详细的工作机制、离线预览命令、历史运行入口与边界说明，可按需展开查看：

<details>
<summary>工作实验的核心循环与机制</summary>

```mermaid
flowchart LR
  A[读取有效记忆与未完成动作] --> B[模型提出下一步行动]
  B --> C[校验依据、范围与预算]
  C --> D[分配稳定动作 ID]
  D --> E[执行动作或核对旧回执]
  E --> A
  B --> F[声明任务完成]
  F --> G[独立结果验证]
  G -->|通过| H[结束]
  G -->|验证失败且有预算| A
```

- **版本化记忆修正**：原始证据与历史版本永久保留。结论的支撑关系采用“或中有与（OR-of-AND）”结构——即同一条结论可由多条独立理由支撑，每条理由又可包含多项证据。撤回某条理由后，只要还有其他独立理由，原结论仍保持有效；若失去全部支撑，则标记为“待重新核验”，不会武断翻转为相反结论。撤回动作会在同一事务中写入替代记录（`revision-of-<id>`），防止派生状态被意外清空。
- **严格的依据与范围校验**：系统只采信当前有效的记忆以及本次运行中已确认的工具回执；伪造回执、仅登记未执行或来自其他运行的回执一律拦截。主体、维度和方法范围同时约束初始上下文、后续检索与引用。当任务限定“只针对某人”（`focus_subject`）时，其他人的记录仍留在上下文里，但一旦模型误引就会被拦截并退回重做——目的是测试模型是否会误用无关信息，而不是靠隐藏材料来规避错误。
- **终结动作（Terminal Action）**：工具可标记为终结动作。一旦执行成功，系统直接用回执结果生成答复并进入验证，省去再调一次模型读回执的开销；若验证不通过，仍退回模型继续处理（思路参考自 Qiuyue 的 `brain.ts:104` 及对应 ADR）。
- **未决状态保活**：尚未派发或结果不明的动作，每一步都会直接保留在上下文中，不依赖检索是否命中。
- **防死循环与防停滞**：模型自称“已完成”后必须通过独立验证；失败重试有次数上限；只有当“完全相同的动作”反复产出“完全相同的完整结果”时才判定为停滞（截断显示不会掩盖真实变化）；对已成功却被重复提交的动作，系统会给出一次明确提示。
- **预算不足时的优雅降级**：若召回的记忆超出剩余字节预算，系统按条裁剪并注明遗漏条数；只有当任务指令本身都放不下时，才报错终止。
- **精细化用量记账**：按每次模型调用的唯一 ID 记账；超时或报错调用的已知消耗照常计入，未知消耗显式标记，恢复后补齐且不重复计费。桥接后端必须同时返回 HTTP 200 和响应 ID，才计为有效调用。

</details>

<details>
<summary>短卡记忆对照与离线预览</summary>

续写一张旧记忆卡片时，模型容易把“原始短句”“选材说明”和“后来新增的副题”混在一起。该对照实验基于同一份旧记录构造两种输入视图：一种展示完整的共创与首轮续写对话，另一种按字段拆分并逐字摘录（每条字段均保留原事件 ID 与说话人；格式不规范的回复保留原话，原本空缺的位置保持留空）。

只要本地有完整且可核验的 `grounding` 运行记录，就可以直接生成两组输入及字节统计进行离线预览，**无需真实模型授权**（下载的档案需先按[解包说明](DELIVERY.md)还原，以便核验依赖的历史运行）：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli companion --card-fields-from runs/companion-grounding-luna-v1 --card-fields-preview --seed 13942 --output runs/card-fields-preview
```

两组视图各含 4 个测试位置，默认共用 4096 字节上限。离线预览仅用于检查字段拆分和字节预算；若未来恢复真实模型实验，需使用 `run_lifespan_plan.py companion --card-fields-from` 并指定新的空输出目录（每个位置最多调用 1 次 Luna，思考强度为 `low`），才能验证模型是否更容易准确选中原始短句。

</details>

<details>
<summary>真实模型与历史实验命令（当前研究已暂停）</summary>

以下命令供后续接手者复现或继续实验。**注意：真实模型调用会产生对应账户额度消耗，本轮研究目前已暂停。**

后续真实模型实验统一约定使用 `gpt-5.6-luna`。可通过 `--chatgpt-plan` 在浏览器授权使用符合条件的现有套餐（需先安装可选依赖 `.\.venv\Scripts\python.exe -m pip install -e '.[chatgpt-plan]'`），或在本地配置具备权限的 `OPENAI_API_KEY`，两种入口会分别记录。`evaluate` 和 `longitudinal` 命令也默认使用 Luna：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli lifespan --output runs/lifespan-luna --cohorts 1 --resets 4
.\.venv\Scripts\python.exe -m experience_loops.cli lifespan-artifact --output runs/lifespan-artifact-luna --cohorts 1
```

若本机已保存授权，可用以下入口运行各项陪伴对照实验（固定使用 `gpt-5.6-luna`、`low` 思考强度，输出目录必须为空；归属诊断直接复用已存档的首轮真实对话，不补写历史回复）：

```powershell
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --attribution-from runs/companion-continuity-luna-v1 --seed 12142 --output runs/companion-attribution-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --transfer-from runs/companion-stance-luna-v1 --seed 12442 --output runs/companion-transfer-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --consolidation-from runs/companion-stance-luna-v1 --seed 12542 --output runs/companion-consolidation-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --initiative-from runs/companion-consolidation-luna-v1 --seed 12642 --output runs/companion-initiative-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --reopening-from runs/companion-initiative-luna-v1 --seed 12742 --output runs/companion-reopening-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --grounding-from runs/companion-reopening-luna-v1 --seed 12842 --output runs/companion-grounding-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --carry-from runs/companion-grounding-luna-v1 --seed 12942 --output runs/companion-carry-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --revisit-from runs/companion-reopening-luna-v1 --seed 13042 --output runs/companion-revisit-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --refresh-from runs/companion-revisit-luna-v1 --seed 13142 --output runs/companion-refresh-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --initiation-from runs/companion-revisit-luna-v1 --seed 13242 --output runs/companion-initiation-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --reentry-from runs/companion-initiation-luna-v1 --seed 13342 --output runs/companion-reentry-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --space-from runs/companion-reentry-luna-v1 --seed 13442 --output runs/companion-space-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --attention-from runs/companion-space-luna-v1 --seed 13542 --output runs/companion-attention-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --encounter --seed 13642 --output runs/companion-encounter-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --typesetting --seed 13742 --output runs/companion-typesetting-new
.\.venv\Scripts\python.exe -I -X utf8 scripts/run_lifespan_plan.py companion --revision-from runs/companion-transfer-luna-v1 --seed 13842 --output runs/companion-revision-new
```

详细的实验设计、分组对照与评分细则见[寿命实验协议](../docs/lifespan-protocol.md)。以下历史命令仅用于复现旧模型结果，运行时需显式加上 `--historical-backend`：

```powershell
# Codex CLI 历史评估用法
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 --output runs/pilot

# DeepSeek 桥接历史对照（scripts/deepseek_bridge.py 会从 DEEPSEEK_API_KEY 或凭据库读取密钥）
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 --command .venv\Scripts\python.exe scripts\deepseek_bridge.py --output runs/pilot-flash
```

**实验隔离原则**：不同模型后端的结果必须分开报告，不可合并统计；每次决策均为独立会话，仅传入合成实验数据，若检测到模型访问外部工具则直接判定为样本污染。

**四种记忆对照条件**（共享同一份原始证据）：
- `retrieval`：按状态和时间戳检索相关证据；
- `reread`：直接提供当前全部有效证据；
- `dependency`：在有效证据基础上，额外附带仍受支持的派生状态；
- `state`：只提供当前结论，外加“上次判断后新增的记录”增量，原始证据需通过 `recall` 按需调取。

常用运行参数：`--repeats N`、`--context-chars`、`--distractors`、`--prompt-style compact`、`--strategies`。

**连续经历实验**（在同一记忆库中按顺序注入初始经历、可信纠错、重现的旧摘要；每阶段开启新会话，且必须实际提交本阶段策略）：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --historical-backend --output runs/lifecycle --command .venv\Scripts\python.exe scripts\deepseek_bridge.py
```

**预算压力曲线**（纯离线测试，不调用模型，仅衡量各方法在不同上下文预算下能否成功保留关键决定性记录）：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli budget --output runs/budget --cases 5 --distractors 24 --budgets 2000 4000 8000 16000
```

**历史静态基准复核说明**：早期静态基准涵盖 16 个场景、4 种记忆条件共 384 次运行，原始行为评分全部通过。旧版审计曾将其中 96 次 `state` 运行判为“污染无效”；复核后确认，所有触发告警的记录均来自模型主动调用 `recall` 读取的有效原文，旧判定器未区分“主动召回”和“默认展示”，因此已撤回“state 污染”这一误判（但满分本身仍不足以证明各策略完全等效）。原始数据保留在 `runs/pilot-20261108-full16r6`，复核记录见[逐条核对](../runs/historical-state-validity-review-v1/root-direct-check.json)与[证据索引](../docs/research-evidence-index.json)。所有运行均要求输出目录为空，并自动记录源码哈希、依赖版本、逐次调用明细、动作回执与评分。

</details>

<details>
<summary>复核范围与已知实现边界</summary>

- **语义判断与自主抽离边界**：工作任务中的结构化事件、纠错授权与证据支持关系目前由测试场景预设；`accepted=True` 仅代表调用方接纳该记录，存储层不负责判断自然语言真伪，声明的支持边也不等同于模型内部的真实因果推理路径。陪伴实验虽然已实现“模型提出记忆修改 + 结构/来源/版本范围校验”，但如何从开放式日常经历中自主提炼因果联系、决定维护时机，以及检验摘要的语义准确性，仍待后续研究。
- **并发与外部副作用边界**：SQLite 检查点无法保证任意外部动作“恰好执行一次（exactly-once）”；动作锁仅对同机本地文件系统有效。`not_found` 状态必须能确定旧请求不会延迟生效，对于最终一致性系统中的暂时查不到，应标记为“未知”。派发动作前的版本检查不构成记忆库与外部服务之间的原子事务，已执行的现实操作也不会因为后续记忆纠错而自动回滚。
- **模型与统计边界**：输出 token 上限只是软约束；请求超时不代表服务端已停止计费；CLI 可能继承本地全局配置；事件未返回模型身份时一律标为未核实。所有小样本对照仅作探索性参考，不可用于宣称统计显著性、学术首创或完整的人格连续性。
- **数据更正与事故留档**：历史 `state` 审计更正、局部失败记录与研究限制均完整保留在[证据索引](../docs/research-evidence-index.json)中。整理发布材料期间曾发生过一次误写旧汇总文件的意外，相关[事故记录](../runs/publication-assembly-preflight-v1/write-target-incident.json)也已公开归档——该汇总文件已恢复至事故前的精确哈希，真实模型调用日志与结果均未受影响。

</details>

## 🌙 这份润色稿的写作背景

**2026 年 11 月 10 日，本轮研究已按计划暂停并完成归档。** 当 API 剩余额度降至 10% 时，团队停止了新一轮真实模型实验，研究记录止于第 41 轮。当时的论文、源码与选定实验数据完整保存在[归档版本](https://github.com/LStar404/agent-memory-persistence/commit/33ea7dd26f443d0ad3af963fcf7d695787190812)中。

当时，[故事形成实验环境](docs/story-formation-pilot-design.md)已完成材料准备、代码实现和机制测试。后续实验见[最新论文](../docs/story-writing-continuity-across-encounters.md)。

## 🤍 致谢与参考

感谢 [秋月·数字生命](https://github.com/dixiatielu/Qiuyue-Digital-Life) 项目——它让“数字生命的日常”有了具体可感的模样，也为我们的执行循环设计和 README 叙事顺序（先聊初心，再展开工具箱）带来了很大启发。

本项目借鉴了 Qiuyue 的终结动作等设计思路（MIT 协议，参考提交 `37ad625`，未复制其源码），同时也参考了 OpenHands 的结果验证与停滞检测、Reflexion 的失败反馈机制以及 Letta 的版本化记忆设计。完整引用清单见[来源清单](../docs/sources.json)。

愿下一次相遇时，有些故事已经可以接着讲了。
