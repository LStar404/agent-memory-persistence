# 🌙 Experience Loops

![一只小橘猫在月光下把发光的记忆卡片收进相册](assets/moonlit-memory-cat.jpg)

> 给下一次相遇，留一点昨天的自己。

[在线试玩](https://experience-loops-8c3b86.lxcem5158.chatgpt.site/?lang=zh) · [English](https://experience-loops-8c3b86.lxcem5158.chatgpt.site/?lang=en) · [日本語](https://experience-loops-8c3b86.lxcem5158.chatgpt.site/?lang=ja) · [Español](https://experience-loops-8c3b86.lxcem5158.chatgpt.site/?lang=es) · [Français](https://experience-loops-8c3b86.lxcem5158.chatgpt.site/?lang=fr)

**改回原计划，算不算一次新的经历？** 在空白演示里点「添加示例」，输入「改到周五」，点「撤销」，再输入 `Historial 1`。同一份实验报告有了三个版本，周二 → 周五 → 周二。这个规则演示在浏览器里运行，任务正文保留原文，切换语言也能接着操作。

**Try it in a private window.** Select **Add sample**, send `改到周五`, click **Undo**, then send `Historial 1`. Look for Tuesday → Friday → Tuesday under one task ID. This browser demo uses rules and keeps your task text in its original language.

欢迎来坐坐，喵。这里是一间研究 **AI 记忆、自己的在意与长程陪伴** 的小小实验室。

我们想问：如果每次醒来，能带在身边的文字都只有那么一点，昨天的经历还能怎样参与今天的选择？喜欢过的东西、没想通的问题、一起做过的小事，能不能在下一次见面时接着往下走？

这就是 Experience Loops 想慢慢探索的事。底模保持固定，工作窗口也有上限；我们尝试让经历留下来，让新的理解有机会生长。

[📖 最新论文](docs/story-writing-continuity-across-encounters.md) · [🧭 哲学架构](docs/philosophical-agent-architecture.md) · [📦 证据与复核](DELIVERY.md)

## 🐾 我们想留住什么

- **属于它自己的在意。** 什么让它好奇、欣赏、犹豫，或者想再看一眼。与人相处，也留得下自己的判断。
- **可以改变的自己。** 昨天的喜欢可以延续，也可以因为新经历而改变。我们希望这样的变化有来历，能回头理解。
- **能够接着过的日子。** 一起读到一半的故事、还想继续的创作、发生分歧后仍愿意谈下去的话题，都值得在记忆里有个位置。

感觉、感情和陪伴是这个项目的主问题。做好工作也很有用，工作实验先帮我们检查记忆与纠错的基础机制。

## 🧵 把经历一点点接起来

我们把五类东西分开保存，让它们能互相联系，也给尚未想清楚的部分留空位。

| 留下什么 | 它在问什么 |
| --- | --- |
| 经历 | 当时发生了什么，我说过、做过什么？ |
| 在意 | 哪个细节让我欣赏、困惑、期待或反感？ |
| 自选意向 | 有什么事，是我愿意继续做下去的？ |
| 自我解释 | 现在回头看，我怎样理解当时的自己？ |
| 行动与后果 | 后来真的做了什么，又带来了哪些新经历？ |

这里的“我”指我们想研究的代理视角。当前原型已能保存经历、评价与显式意向，记录修订、暂停和放下；它们怎样影响连续活动，还要逐项检验。

过去的原话保留，后来的理解另写一页。意向也可以撤回：今天改变了想法，昨天的自己依然有迹可循。后台整理者可以帮忙找联系，具体愿意继续什么，留给代理自己表达。

想继续往里看，可以翻翻[经历与自我修订的哲学架构](docs/philosophical-agent-architecture.md)。

## 🌱 已经摸到的一点线索

- **纠错可以只改掉受影响的部分。** 在构造的误用用例里，逐项检查“这条依据支持哪项行动”，能拦住失效旧策略，同时保留另一项仍有依据的行动。
- **带来源的结论，有时能少读几遍原文。** 一组早期对照里，`linked` 用了 35 次调用，`source` 用了 59 次。前者有一个纠错阶段没有完成新提交，因此调用数要和完成情况一起看。
- **回执能改变这一次怎么写。** 看到合写请求被拒的回执后，有些分支转去续自己的稿。到下一次相遇，回执收起，错误的合写请求又出现了。稿件和真实写入的句子都可以查回来源。

这仍是一份研究原型。主观感情、人格连续性和真实长程陪伴能力尚待验证。最新一轮的发现、失败与未触发分支见[阶段论文](docs/story-writing-continuity-across-encounters.md)。早期工作任务另有[证据索引](docs/research-evidence-index.json)。报告尚未经同行评审。

## 📚 先逛哪一页

| 如果你想…… | 可以从这里开始 |
| --- | --- |
| 看我们想让记忆成为什么 | [哲学架构](docs/philosophical-agent-architecture.md) |
| 看现在到底发现了什么 | [近期陪伴实验](docs/story-writing-continuity-across-encounters.md) · [早期实测与失败记录](docs/research-findings.md) |
| 看实验怎么对照、怎样核验行动 | [近期实验方法](docs/story-writing-continuity-across-encounters.md#问题和方法) · [早期研究协议](docs/lifespan-protocol.md) |
| 看代码怎么接起来 | [实现约定](docs/implementation-contract.md) · [接入说明](docs/integration.md) |
| 接手继续研究 | [当前进展与早期交接](docs/handoff-to-codex.md) |
| 下载并核对实验资料 | [解包与校验说明](DELIVERY.md) |

论文、代码和主要报告可以直接浏览。想复查最新实验，可以按[复核说明](DELIVERY.md)单独校验该期证据包。早期发布副本的解包步骤也在同一页。

## 🛠️ 在本地试一小圈

需要 Python 3.11 或以上。准备好独立环境，就可以先跑一个不调用真实模型的小演示：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experience_loops.cli demo --output runs/demo
```

演示里的角色曾被错误指控泄露信息。纠正发生后，旧的访问限制应当撤销；另一条迟交记录仍然有效，因此交付核验应当保留。这一小圈用脚本模型检查机制，输出目录需要为空。

## 🔧 想拆开看看

执行底座是 **LangGraph 1.2.19 + SQLite 检查点**。陪伴原型分别保存逐轮原文、带说话者与来源的可修订笔记，以及受预算约束的近期工作区；模型可以按接口回看和整理。

近期 Luna 实验把完整应用工作输入限制在 **4096 UTF-8 字节**，包括说明、工具、当前材料和展示的记忆。这是实验给定的工作预算，不是服务端模型的上下文容量。下面折叠的是工作循环细节、运行入口和复核边界。

<details>
<summary>工作实验的基础循环与机制</summary>

```mermaid
flowchart LR
  A[读取有效记忆与未决动作] --> B[模型提出行动]
  B --> C[校验依据、范围与预算]
  C --> D[记录稳定动作 ID]
  D --> E[执行或核对旧回执]
  E --> A
  B --> F[提出完成]
  F --> G[独立验证]
  G -->|通过| H[完成]
  G -->|具体失败且仍有预算| A
```

- **记忆修正**：保留原始证据与版本。支持关系是“多条替代理由，每条理由可含多项证据”的 OR-of-AND。撤回一条理由后，仍有独立支持的状态保持有效；失去支持的状态转为待重新核验，不自动视为相反结论。撤回会在同一次事务里写下一条替代结论（`revision-of-<id>`），避免派生层被清空。
- **依据校验**：只接受有效记忆和本次运行中已确认的工具回执；伪造、仅登记未执行、属于其他运行的回执一律拒绝。主体、维度和方法的记忆范围同时约束初始上下文、后续检索与引用。任务声明“只针对某人”时，引用其他当事人的记录会被拒绝并退回重做（`focus_subject`），但记录仍留在上下文里——测的是会不会误用，而不是把材料藏起来。
- **终结动作**：工具可声明为终结动作，成功即用回执结果合成答复并进入校验，不再多花一次调用读回执；校验不过仍退回模型。这条机制来自 Qiuyue 的 `brain.ts:104` 与其 ADR 中的实测。
- **延续状态**：结果未知或尚未派发的动作，每一步直接出现在上下文里，不依赖检索命中。
- **循环控制**：模型自称完成后仍需验证；失败反馈有上限；相同动作与相同完整结果反复出现才判停滞，截断展示不掩盖真实变化；同一动作已成功却再次提交时给一次明确提示。
- **预算降级**：召回结果超出剩余预算时按记录逐条裁剪并标注遗漏数量，只有任务与指令本身放不下才报预算耗尽。
- **用量记录**：按模型调用 ID 记账；超时与报错调用的已知用量仍计入，未知用量显式保留，恢复后补齐不重复计费。桥接后端必须回传 HTTP 200 与响应 ID，才记为已核实调用。

</details>

<details>
<summary>短卡记忆对照和离线预览</summary>

续写一张旧卡时，原短句、选材说明和后来提出的副题可能被混在一起。这个对照从同一份旧记录准备两种输入，一种展示完整的共创和首轮续写对话，另一种按字段展示逐字摘录。每个字段保留原事件编号与说话者。格式不清的回复保留原话，原先缺答的位置仍留空。

有完整、可核验的 grounding 运行时，可以先生成两组输入和字节统计。预览无需模型授权。下载的档案需先[解包](DELIVERY.md)，来源核验会用到它所依赖的历史运行。

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli companion --card-fields-from runs/companion-grounding-luna-v1 --card-fields-preview --seed 13942 --output runs/card-fields-preview
```

两组各有四个位置，默认共用 4096 字节上限。只在恢复真实模型实验后，才使用 `run_lifespan_plan.py companion --card-fields-from` 并指定新的空输出目录。每个位置最多调用一次 Luna，思考强度为 `low`。预览能验证字段和预算，模型是否更容易选中原短句还需真实对照。

</details>

<details>
<summary>真实模型与历史实验命令</summary>

以下入口留给后续接手与复现。真实模型调用会消耗对应账户的额度；本轮研究已经暂停。

本项目后续真实模型实验约定使用 `gpt-5.6-luna`。添加 `--chatgpt-plan` 可在浏览器授权使用符合条件的现有套餐，也可在本地配置具备该模型权限的 `OPENAI_API_KEY`。两种入口分别记录。`evaluate` 和 `longitudinal` 也默认使用 Luna。套餐入口需先安装可选依赖 `.\.venv\Scripts\python.exe -m pip install -e '.[chatgpt-plan]'`。

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli lifespan --output runs/lifespan-luna --cohorts 1 --resets 4
.\.venv\Scripts\python.exe -m experience_loops.cli lifespan-artifact --output runs/lifespan-artifact-luna --cohorts 1
```

已有本机保存授权时，可用下列入口复用授权运行陪伴对照；固定使用 `gpt-5.6-luna` 与 `low`，输出目录必须为空。归属诊断复用已存首轮的真实对话，不补写过去助手的回复。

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

设计、对照与评分见 [寿命实验协议](docs/lifespan-protocol.md)。下列历史命令只用于复现旧模型结果，需显式指定 `--historical-backend`。Codex CLI 历史用法：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 --output runs/pilot
```

复现历史 DeepSeek 桥接对照时，`scripts/deepseek_bridge.py` 从 `DEEPSEEK_API_KEY` 或 harness 凭据库读取密钥，把实验上下文发给接口并回传响应 ID 与用量：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 --command .venv\Scripts\python.exe scripts\deepseek_bridge.py --output runs/pilot-flash
```

不同后端的结果要分开报告，不能合并成一个大样本。每次模型决策是独立会话，只输入合成实验内容；检测到工具访问会将试验判为污染。

四种记忆条件共享同一份原始证据：`retrieval`（带状态与时间的证据检索）、`reread`（只给当前有效证据）、`dependency`（再加仍受支持的派生状态）、`state`（只给当前结论，另加“上次判断之后新增的记录”增量，原始证据用 `recall` 按需读取）。常用开关：`--repeats N`、`--context-chars`、`--distractors`、`--prompt-style compact`、`--strategies`。

连续经历实验在同一记忆库内依次加入初始经历、可信纠错、重现的旧摘要，每阶段使用新模型会话，且必须实际提交本阶段策略：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --historical-backend --output runs/lifecycle --command .venv\Scripts\python.exe scripts\deepseek_bridge.py
```

预算曲线不调用模型，只量每种方法在不同上下文预算下还能不能把决定性记录带进上下文：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli budget --output runs/budget --cases 5 --distractors 24 --budgets 2000 4000 8000 16000
```

早期静态基准覆盖 16 个场景、4 种记忆条件，384 次运行的原始行为评分均通过。旧审计把 96 个 state 运行标为无效；本次复核确认，全部违规标签来自模型主动召回的有效原文，旧判定器未区分召回与默认展示，“state 污染”这一判断应撤回。满分仍不能单独证明策略等效或排除其他混淆。原结果保留在 `runs/pilot-20261108-full16r6`，见[逐条核对](runs/historical-state-validity-review-v1/root-direct-check.json)及[证据索引](docs/research-evidence-index.json)。输出目录必须为空；每次运行保留源码快照哈希、依赖版本、逐次调用记录、动作回执与评分。

</details>

<details>
<summary>复核范围与实现边界</summary>

工作任务中的结构化事件、纠错授权与支持关系目前由场景提供；`accepted=True` 是调用方的接纳决定，存储层不判断自然语言真假；声明的支持边也不等于模型内部实际的因果路径。后续陪伴实验已实现模型提出记忆修改及结构、来源和版本范围校验；从一般经历自主抽取支持关系、选择维护时机，以及验证概括的语义正确性，仍需独立实现或评测。

检查点不保证任意外部动作恰好一次；动作锁只适用于同机本地文件系统。`not_found` 必须能证明旧请求不会随后提交，最终一致的暂时查不到应报告未知。派发前的版本检查不是记忆与外部服务之间的原子事务；已执行的动作不会因后来的纠错在现实中自动撤销。

模型侧：输出 token 只是软目标；超时不证明远端已停止计费；CLI 可能继承配置指令；模型身份未由事件报告时标为未核实。小样本对照只作探索，不用于宣称统计显著、首创或完整人格连续性。

历史 state 审计更正、局部失败和限制继续保留在[证据索引](docs/research-evidence-index.json)。整理中一次误写旧汇总的[事故记录](runs/publication-assembly-preflight-v1/write-target-incident.json)也保留：该汇总已恢复到事故前的精确哈希，真实模型调用与结果未改写。

</details>

## 🌙 最近一次研究归档

**2026 年 12 月 3 日。** 《旧稿还在，邀请已经变了》记录了共同写作、从拒绝中调整，以及下一次相遇时选择怎样变化。这一期的论文、证据索引和复核包都已逐字节核对。[本期归档](https://github.com/LStar404/agent-memory-persistence/commit/1c9473162a81442cc7d595d01a9792ce39360927)

早期工作实验的论文、代码与选定资料仍可从[2026 年 11 月 10 日归档](https://github.com/LStar404/agent-memory-persistence/commit/33ea7dd26f443d0ad3af963fcf7d695787190812)回查。

## 🤍 给秋月姐姐和一路上的参考

谢谢 [秋月·数字生命](https://github.com/dixiatielu/Qiuyue-Digital-Life)。她让数字生命的日常有了具体的样子，也给我们的循环设计提供了参考。这个 README 的介绍顺序也向她学了一点：先认识彼此，再慢慢打开工具箱，喵。

循环设计参考的是 Qiuyue 的终结动作等思路（MIT，检视提交 `37ad625`），未复制第三方源码。我们也参考了 OpenHands 的验证与停滞控制、Reflexion 的失败反馈，以及 Letta 的版本化记忆。具体来源与版本见[来源清单](docs/sources.json)。

愿下一次相遇时，有些故事已经可以接着讲了。
