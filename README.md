# Experience Loops

研究归档入口：[论文](docs/research-paper.md)汇总局部结果、空操纵与未解决问题；[哲学架构](docs/philosophical-agent-architecture.md)说明经历、在意、意向与行动后果的分工。论文未经同行评审，发布状态以实际远端提交为准。

论文、主要文档和代码可直接浏览；选定实验资料另随压缩档案提供。复核前请按[资料解包说明](DELIVERY.md)重建目录，并区分原始文件与脱敏副本的指纹。

**本轮已触发 10% 额度收尾条件。** 2026-11-10T12:23:26.881Z 核实剩余额度为 10% 后，停止启动任何新的真实模型实验，真实研究止于第 41 轮。代理自身感情、自主连续性与长程陪伴的原目标尚未达成，收尾归档不表示实现了这些能力。

[自主连续性设计](docs/next-self-continuity-design.md)保留为后续方向；[故事形成阶段](docs/story-formation-pilot-design.md)已完成材料、实现与 10 项机制测试，但没有真实模型调用，也没有第 42 轮研究结果。发布副本工具同样属于机制准备，不增加演员实验或行为证据。

哲学层面的架构见[经历与自我修订](docs/philosophical-agent-architecture.md)：区分实际经历、当时的在意、自选承诺、自我解释和行动后果。已有可修订意向原型及[首轮排序对照](docs/intention-activity-pilot-design.md)，尚未验证架构优越性或人格连续性。

当前主目标是探索固定底模、固定上下文下，代理自身的感觉与感情、关系经历的延续和长程陪伴能力。我们关注共同经历怎样影响它自己的评价、在意与后续选择，以及这些倾向怎样在新经历中延续或合理改变。工作能力是次要衍生目标。

研究尚未证明主观体验或身份连续性，也不以温暖措辞、记忆答题或工作成绩代替这些问题。最新的真实对话、观点归属和记忆修订结果见 [寿命与陪伴研究协议](docs/lifespan-protocol.md)，原始运行与失败见 [证据索引](docs/research-evidence-index.json)。

原型最初研究有效经历如何调整行动，以及纠错后如何只撤销失去依据的那部分影响；已有工作实验保留为基础机制的局部证据。执行底座使用 **LangGraph 1.2.19** 加 SQLite 检查点；参考 OpenHands 的验证与停滞控制、Reflexion 的失败反馈、Letta 的版本化记忆。来源与版本见 [docs/sources.json](docs/sources.json)。这个目录最初为空，代码是对公开循环模式的本地扩展，没有复制任何第三方源码。

陪伴原型目前把逐轮原文、带说话者与引文来源的可修订笔记、固定预算的近期工作区分开保存。模型可以自行回看和整理；新对照还检查实际取回的原文能否在下一轮保留。已有结果显示，原文可用、选对来源和形成当下评价需要分别检验，这套记忆结构本身不等于已经实现感情。

## 工作实验的基础循环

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

## 运行

以下命令保留为软件接口与历史实验说明；本轮已进入收尾，不继续启动其中的真实模型实验。

需要 Python 3.11 以上，建议独立环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experience_loops.cli demo --output runs/demo
```

`demo` 用脚本模型验证机制，不调用 LLM，也不证明行为实验有效：撤回错误泄露指控后，拒绝引用旧限制，同时保留由迟交记录支持的时间核验。

新的真实模型实验统一使用 `gpt-5.6-luna`。添加 `--chatgpt-plan` 可在浏览器授权使用符合条件的现有套餐，也可在本地配置具备该模型权限的 `OPENAI_API_KEY`。两种入口分别记录。`evaluate` 和 `longitudinal` 也默认使用 Luna。套餐入口需先安装可选依赖 `pip install -e '.[chatgpt-plan]'`。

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
.\.venv\Scripts\python.exe -m experience_loops.cli evaluate --historical-backend --cases 16 --repeats 6 ^
    --command .venv\Scripts\python.exe scripts\deepseek_bridge.py --output runs/pilot-flash
```

不同后端的结果要分开报告，不能合并成一个大样本。每次模型决策是独立会话，只输入合成实验内容；检测到工具访问会将试验判为污染。

四种记忆条件共享同一份原始证据：`retrieval`（带状态与时间的证据检索）、`reread`（只给当前有效证据）、`dependency`（再加仍受支持的派生状态）、`state`（只给当前结论，另加“上次判断之后新增的记录”增量，原始证据用 `recall` 按需读取）。常用开关：`--repeats N`、`--context-chars`、`--distractors`、`--prompt-style compact`、`--strategies`。

连续经历实验在同一记忆库内依次加入初始经历、可信纠错、重现的旧摘要，每阶段使用新模型会话，且必须实际提交本阶段策略：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli longitudinal --historical-backend --output runs/lifecycle ^
    --command .venv\Scripts\python.exe scripts\deepseek_bridge.py
```

预算曲线不调用模型，只量每种方法在不同上下文预算下还能不能把决定性记录带进上下文：

```powershell
.\.venv\Scripts\python.exe -m experience_loops.cli budget --output runs/budget ^
    --cases 5 --distractors 24 --budgets 2000 4000 8000 16000
```

早期静态基准覆盖 16 个场景、4 种记忆条件，384 次运行的原始行为评分均通过。旧审计把 96 个 state 运行标为无效；本次复核确认，全部违规标签来自模型主动召回的有效原文，旧判定器未区分召回与默认展示，“state 污染”这一判断应撤回。满分仍不能单独证明策略等效或排除其他混淆。原结果保留在 `runs/pilot-20261108-full16r6`，见[逐条核对](runs/historical-state-validity-review-v1/root-direct-check.json)及[证据索引](docs/research-evidence-index.json)。输出目录必须为空；每次运行保留源码快照哈希、依赖版本、逐次调用记录、动作回执与评分。

## 证据边界

工作任务中的结构化事件、纠错授权与支持关系目前由场景提供；`accepted=True` 是调用方的接纳决定，存储层不判断自然语言真假；声明的支持边也不等于模型内部实际的因果路径。后续陪伴实验已实现模型提出记忆修改及结构、来源和版本范围校验；从一般经历自主抽取支持关系、选择维护时机，以及验证概括的语义正确性，仍需独立实现或评测。

检查点不保证任意外部动作恰好一次；动作锁只适用于同机本地文件系统。`not_found` 必须能证明旧请求不会随后提交，最终一致的暂时查不到应报告未知。派发前的版本检查不是记忆与外部服务之间的原子事务；已执行的动作不会因后来的纠错在现实中自动撤销。

模型侧：输出 token 只是软目标；超时不证明远端已停止计费；CLI 可能继承配置指令；模型身份未由事件报告时标为未核实。小样本对照只作探索，不用于宣称统计显著、首创或完整人格连续性。

## 文档

- 研究归档论文：[docs/research-paper.md](docs/research-paper.md)
- 经历与自我修订的哲学架构：[docs/philosophical-agent-architecture.md](docs/philosophical-agent-architecture.md)
- 设定、接口与完成条件：[docs/implementation-contract.md](docs/implementation-contract.md)
- 接入方式与终止状态：[docs/integration.md](docs/integration.md)
- 本轮研究的结论、实测数据与失败原因：[docs/research-findings.md](docs/research-findings.md)
- 交给接手代理的交接文档：[docs/handoff-to-codex.md](docs/handoff-to-codex.md)

历史 state 审计更正、局部失败和限制继续保留在[证据索引](docs/research-evidence-index.json)。整理中一次误写旧汇总的[事故记录](runs/publication-assembly-preflight-v1/write-target-incident.json)也保留：已恢复到事故前的精确哈希，实际演员调用与结果未改写。

循环设计参考了 [Qiuyue-Digital-Life](https://github.com/dixiatielu/Qiuyue-Digital-Life)（MIT，检视提交 `37ad625`）。只读参考，未复制代码；本地副本在 `ref/`，不参与构建。来源清单见 [docs/sources.json](docs/sources.json)。
