# 第三方 Review：`LStar404/agent-memory-persistence`

审阅方式：拉取仓库快照（commit `1c94731`，2026-11-10 归档版）→ 装依赖跑测试 → 核心模块逐行读 → 三轮独立复核（方法论 / `memory.py` / `action.py` / `runtime.py`）→ 对每条外部意见回到源码核对。
审阅日期：2026-12-03。下文所有"实测"都是我在这台机器上跑出来的，不是转述作者文档。

---

## 0. 一句话结论

**这是一份诚实程度远超平均水平的单作者研究原型：主张收得极窄、caveat 密度高于代码能证明的范围、连自己的误判都写进论文撤回。真正的问题不在"吹得太大"，而在三处：核心比较是一次因子混淆的实验、证据纪律的实现比论文描述的弱、以及工程交付（重复脚本、双份文档、不在版本的运行产物）撑不起"可复现"这个词。**

---

## 1. 我实际验证了什么

| 项目 | 结果 |
|---|---|
| 依赖安装 | `pyproject.toml` + 联网 `pip install -e '.[dev]'` 可装上（本机需绕过 pip 配置里一个失效代理） |
| 测试收集 | **1249 个测试**（118 个测试文件），不是文档里写的"156 项"——文档那个数字是早期轮次的 |
| 核心模块测试 | `tests/test_memory.py test_actions.py test_runtime.py` → **62 passed**（9.3s） |
| 全量测试 | **未跑完**：约 15 分钟内只推进到 ~126/1249，且有一个子进程持续占用 CPU（`test_actions.py:142` 那类"模拟崩溃"用例会 spawn 子解释器）。所以"全量绿"我无法代为确认，只确认了核心与接口子集 |
| 代码规模 | `src/` 20,629 行 / 120 模块；`tests/` 18,630 行 / 118 文件；`scripts/` 12,876 行 / 41 脚本 |
| 交付物 | `runs/` 只发布 6 个目录（0.3 MB）；`archives/` 35 MB（31 个 `part-*.zip` + 7 个 story 包 + `archive-index.json`）；论文正文引用的 `runs/pilot-*`、`runs/longitudinal-*`、`runs/budget-*` 均不在版本库内 |
| 仓库元数据 | **无 LICENSE**、无 `.github/`（无 CI）、无 `.gitignore`、无 lint / type-check 配置 |
| 密钥扫描 | 源码 / 脚本 / 文档中未发现硬编码密钥（`plan_vault`、`plan_auth` 走本地凭据库/浏览器授权） |

---

## 2. 先说值得肯定的部分（这些不是客套）

1. **契约先于实现，而且契约写成了可判定的句子。** `docs/implementation-contract.md` 把"重放要什么条件""撤回是 unsupported 不是 false""检查点不保证 exactly-once"写成条目，代码里能逐条对上。这在同类项目里罕见。
2. **`memory.py` 的撤回语义是对的。** OR-of-AND 支持集 + "失去全部支持 → `stale`"而不是"相反" + 撤回同事务追加 `revision-of-<id>` 替代结论，这三条组合起来恰好避免了 ReTree 那类硬剪枝误删下游的问题。方向是扎实的。
3. **`actions.py` 的崩溃语义是对的。** 先落 `in_flight` 再派发；崩溃后落 `unknown` 而不是 `failed`；`not_found` 才允许重放；`owner_token` 做围栏把"幽灵写者"的静默覆盖变成显式报错。这套东西比大多数 agent 框架的"重试三次"认真得多。
4. **作者公开了自己的误判。** `runs/historical-state-validity-review-v1` 撤回"96 个 state 运行被污染"的判断，`publication-assembly-preflight-v1` 记录一次误写旧汇总的事故与哈希恢复。这种记录在自建基准的项目里几乎见不到。
5. **成本意识。** 从参考仓库移植"终结动作即结束本轮"，把 68 次调用降到 17 次、token 降到 1/5，判断不变——这是真正的方法学收益，而且复现路径明确。

---

## 3. 代码问题清单（按严重度）

> 标注含义：**✅已核对**＝我回到源码逐行确认；**⚠️降级**＝外部意见提出但核对后不成立或需修正；**📄已声明**＝论文/契约里已承认的边界，不算缺陷。

### P1（会影响结论）

**3.1 `state` 臂的失败，可能有一半来自实现 bug 而不是记忆表示** ✅已核对，**并用数据定位了触发范围（见下方修正）**
`runtime.py:434-440` 的 `recalled` 集合，要求 observation 的 `result` 是 **dict** 且含 `records`：

```python
recalled = {item.get("id") for observation in state.get("observations", [])
            if observation.get("tool") == "recall" and isinstance(observation.get("result"), dict)
            for item in (observation["result"].get("records") or []) ...}
```

而 `runtime.py:651-660` 在结果超过 `max_observation_chars`（默认 4000）时，把 `observation["result"]` **替换成截断后的字符串**：

```python
"result": receipt["result"] if len(output) <= self.limits.max_observation_chars
          else output[:self.limits.max_observation_chars],
```

后果：**一次内容较长的 `recall` 之后，模型永远无法再引用任何原始证据**（因为它引用的 ID 不在 `recalled` 里，也通常不在 `shown_delta` 里），于是被 `_validate` / `_verify` 判为"引用失效"，返工到 `verification_failed`。

**实测触发范围（这是本节最重要的修正）：**

| 数据集 | 结果 |
|---|---|
| 已发布的全部 trace（`archives/` 解包后 3,658 个 JSON） | **截断 0 次** |
| 主实验 `pilot-20261108-full16r6`（384 次运行，4 种条件各 96） | **截断 0 次**，四种条件全部 96/96 `completed` |
| 复算"24 条无关记录 + 不限 `limit` 的 recall"（16 个场景，用仓库自己的 `build_memory`/`add_distractors`/`_recall` 复现） | **16/16 个场景都超限**，平均 **12.2 KB**、最大 **15.8 KB**，全部远超 4000 |
| 同上但 `limit=10`（作者后来加的"细粒度召回"） | **16/16 个场景仍超限**，固定 **4,428 字符**（> 4000） |

所以精确的结论是：**这个缺陷没有污染主表的 384 次运行，但它在"24 条无关记录 + 紧预算"那批消融实验里是必然触发的**——而"state 不如 reread"这条结论恰恰只来自那批消融（`research-findings.md` §9–§11：`b3000*`、`state3000*`，共 40–50 次运行/条件，全部**未**随仓库发布）。

换句话说：**论文里唯一那条"表示方式有劣势"的结论，来自一个该缺陷 100% 会触发的设置，而能证明它的原始 trace 不在仓库里。** 这条不能说成"论文错了"，但可以说：**在修掉缺陷并重跑那批消融之前，这条结论没有可用的证据支撑。**

这正好是论文归因给"只给状态、拿不出依据"的那类失败（`research-findings.md` §11、`research-paper.md` §5）。但它的触发条件是"recall 输出长度 > 4000 字符"，跟"记忆是状态优先还是原文优先"没有必然关系——**这是表示方式之外的一个独立失败源，被算进了表示方式的账上**。而且 `evaluation.py` 的对比有效性审计（`test_evaluation.py:195`）对截断 recall 只判 `invalid`/`unverified`，不做补救，所以这些格子既进了分母、又被错误归因。

这条在真跑的实验里是活的：`evaluation.py:464` 与 `longitudinal.py:218` 构造 `Limits` 时都只改了 `max_steps` / `max_reported_tokens` / `deadline_seconds`，**没有覆盖 `max_observation_chars`**，所以 4000 的上限在所有实验里都是默认值；而 `recall` 在不带 `limit` 时返回的记录数没有上限（16 场景 + 24 条无关记录那一批，很容易越过 4000 字符）。

> 修：`recalled` 应优先从 journal 取完整回执（用 `result_sha256` 校验），或在截断时保留 `records` 的 ID 列表；`_observation_variants` 里"裁剪 records 但保留 ID"的做法已经存在，只是没用在引用判定上。

**3.2 记忆表示 × 引用校验规则被绑死成一个变量（因子混淆）** ✅已核对
`_evidence_errors`（legacy 路径）判断"可引用"用的是 `self._select_records([record], strategy)` 非空 **或** 在 `recalled` / `shown_delta` 里。对 `state` 策略，`_select_records` 只返回非 evidence 记录，所以**原始 evidence 必须先被 recall 才可引用**；而 `dependency` / `reread` / `retrieval` 下同样的引用不需要任何 recall。

也就是说：**"记忆怎么展示"和"什么算合法依据"在两种臂里不是同一个规则**，而是各配了一套。这样一来，"state 不如 reread"这句话在逻辑上无法分离是表示的问题还是校验器对 state 产出的格式不友好。论文把这一点写成"必须先决定派生结论算不算依据"，是把设计冲突讲清楚了，但**在实验设计上这仍然是一次未分离的混淆**。

> 修：拆成 2×2——{representation: raw/state} × {citation: lenient/strict}。lenient = "active 且本轮可见"，strict = 换用 `_state_citation_errors` 那套（含 `has_live_sources`），两者都**与策略无关**，只与表示无关地定义"可见"。
> 注意：这不是说作者结论错，而是说**在当前设计下这条比较不能作为结论**。

**3.3 `terminal_action_id` 从不清除，且路由优先级高于状态** ✅已核对
`runtime.py:599-604`：

```python
def _route_execute(self, state):
    if state.get("terminal_action_id"): return "verify"
    return "context" if state["status"] == "running" else END
```

`_execute` 在终结动作成功后写入 `terminal_action_id`；一旦随后的 `_verify` 失败（veifier 拒绝、或记忆在完成前被改），`_repair` 把状态置回 `running`，但 `terminal_action_id` **留在 state 里**。此后模型若再提一个 tool 决策，路由会在**没有执行任何动作**的情况下直接进 `verify`，用旧 decision 去校验，必然因"没有 answer"再 `_repair`，直到 repair 用尽。

已有测试只覆盖了"终结动作被拒 → 模型改给 final answer"这条路径（`test_runtime_v2.py:346`），没有覆盖"被拒 → 模型继续提 tool"。同一处还有个副作用：非终结路径的 `tool_configuration_error` 与 `needs_reconciliation` 在这个路由下也可能被吞进 verify。

> 修：`_verify` 失败或 `_validate` 入口清空 `terminal_action_id`；`_route_execute` 先判 `status != "running" → END`。

**3.4 legacy 路径允许引用"从未展示给模型"的记录** ✅已核对
`_evidence_errors` 的可引用条件只看记录**类别**（`_select_records`），不看它是否真的进过上下文。所以 budget 裁剪掉的 `omitted_records`、被 `_observation_variants` 裁掉的 recall 记录，模型照样能引用并通过校验。

这与论文的叙事"逐项检查依据是否支持该行动"不完全对应——它检查的是"这条记录是否属于本策略会展示的类别 + 是否 active"，不是"模型是否看到过它"。`linked` / `source` 两条策略反而是严格的（用 `shown` / `recalled`）。

> 修：把"可见性"作为两种表示共用的一层前置条件（见 3.2 的 lenient 定义）。

### P2（正确性/可恢复性，触发条件窄但真实）

**3.5 `unknown` 回执 + 前置条件被挡 → 没有出口** ✅已核对
`_execute` 只有在 `receipt["status"] == "prepared"` 时才走 `_repair`；`unknown` 一律 `needs_reconciliation`。而 `resume()` 对非模型调用走 `as_node="validate"` → `execute` → 仍是 `unknown`。若此时 deadline（120s，`started_at` 持久化在 checkpoint 里）已过、或记忆 revision 变了，`may_dispatch` 恒 False，**每次 resume 都回到 needs_reconciliation，且 reason 只说"not yet confirmed"**。没有 abandon/resolve 出口，也没有把"预算/记忆已变"作为反馈交给模型。

**3.6 `resume()` 用字符串判断调用类型** ✅已核对
`runtime.py:199` 的 `if "/model/" in pending`：tool 的 action_id 是 `f"{run_id}/tool/{steps}"`，本身不含工具名，所以只有 run_id 里出现 `/model/` 才会误判。同理 `journal.pending(state["run_id"] + "/")` 在 run_id 含 `/` 时会把别的 run 的 pending 动作漏进来（`a/b` 的 pending 出现在 `a` 的上下文里）。概率低，但修起来只要一个枚举字段。

**3.7 读游标是全局的，不按 run 隔离** ✅已核对
`_verify` 收尾 `self.memory.write_cursor(self.memory.revision)`，`_context` 读同一个游标。每个 run 用独立 memory 目录的实验（`budget.py`、`evaluation.py` 都是）没问题；但 `longitudinal` 这类共享 store 的实验里，任何一个 run 完成都会移动别的 run 的 `since_last_decision` 水位。论文里"增量通道"的独立性因此依赖于"一次只跑一个 run"这个隐含约定。

**3.8 `since_last_decision` 不按 subject/dimension/focus 过滤** ✅已核对
`runtime.py:335` 直接对全量 `snapshot["records"]` 取增量，retracted 记录也会展示（带 status）。展示是对的（要测会不会误用），但"任务只针对某人"时把它人的记录塞进增量，与 `focus_subject` 的意图不一致。

**3.9 `_insert` 在 ID 重放时静默丢弃新算出的 status** ✅已核对
`memory.py:218-239`：payload 相同就返回旧行，忽略传入的 `status`。对"撤回后重放 `put_evidence`"恰好安全（不会复活），但 `derive()` 每次都会**重新计算** status：若首次插入时算得 `stale`，之后支持者恢复、重新算出 `active` 并重放同一 `id`/同一 payload，`_insert` 会返回旧的 `stale` 行，既不更新也不报错。这是静默的 lost update。修：要么在 payload 相同但 status 不同时明确报冲突，要么提供显式的 `refresh(id)`。

**3.10 `retract()` 的幂等重放被 `expected_revision` 门槛挡住** ✅已核对（属设计取舍，不是 bug）
`_transaction(expected_revision)` 在 `yield` 之前就比对 revision，因此"同一个 `expected_revision` 盲重试"会先抛 `RevisionConflict`，根本轮不到 `retract()` 内部"同 correction 重放返回 `[]`"的短路。类 docstring 明确写了"Expected revisions are checked even for an idempotent replay"，说明是**有意的**。但代价是：调用方无法用标准重试模式获得幂等性，且无法区分"我这次重试已成功"与"别人真改了"。建议在异常里带上 `target` 的当前状态，让调用方能区分。

**3.11 依赖"插入顺序 = 拓扑序"没有任何结构性保证** ✅已核对
`retract()` 按 `ORDER BY sequence` 遍历传播状态，成立的前提是"记录只能引用已存在的记录"（`derive()` 检查存在性 + 记录不可变）。当前 4 个公开方法下这个前提成立，但没有任何 FK/CHECK/断言兜底——一旦将来加"批量导入""修正脏支持边""按 revision 排序"中的任意一个，传播就会算错。属设计脆弱点，值得在 `_insert` 里加一条 `max(支持者 sequence) < 本记录 sequence` 的断言。

### P3（工程卫生）

- **重复的审计脚本**：`scripts/audit_companion_*.py` 共 **20 个、689 KB**；任意两个（`audit_companion_carry.py` / `audit_companion_grounding.py`）有 **289 行完全逐字相同**（各约 574 行）。风险不是"难看"，而是**方法学风险**：改一个阈值/修一个判定，其余 19 个是否同步？论文里不同批次的结论一致性直接依赖这一点。
- **文档两份且已分叉**：根 `docs/`（1.15 MB）与 `agent-memory-persistence-polished-docs/docs/`（0.12 MB）有 **12 个同名文件内容不同**，包括 `research-paper.md`（75 行 vs 60 行）。读者无法判断哪份是"论文正本"。
- **lock 文件不能重建环境**：`requirements-lock.txt` 不是安装入口，按 `pyproject.toml` 装出来的实际版本与 lock **至少 12 个包不一致**（如 `pydantic 2.14.4 vs 2.14.2`、`langchain-core 1.8.5 vs 1.7.4`、`httpx 0.29.0 vs 0.28.1`、`langgraph-checkpoint 4.3.2 vs 4.3.1`）。也就是说，lock 描述的并不是任何人真跑过的环境。
- **无 LICENSE**：代码可读、可复现，但第三方引用/再利用没有法律基础。作者在 README 里认真标注了参考仓库的 MIT，自己仓库却漏了。
- **无 CI**：1249 个测试没有任何自动门禁；README 里的 `pytest` 只在作者机器上跑过。

### 外部意见中，核对后**不成立**的三条（保留以免误导）

- ~~"`initial` 没有写入 subject/dimension/focus_subject/state_citations，导致范围过滤与 linked/source 全是死代码"~~ —— **不成立**。`runtime.py:176-178` 明确写了这四个字段；是我给外部 review 的摘录压缩时漏掉的，外部模型据此推断出错。**这条属于我的转写错误，不是仓库缺陷**（也说明"把代码转成摘要再审"会系统性地制造假阳性——这条教训对 review 本身同样成立）。
- ~~"`_route_validation` 在 status 已非 running 时仍会走 execute"~~ —— **不成立**。`runtime.py:593-595` 第一行就是 `if state["status"] != "running": return END`。
- ~~"`invalid_output` 不记账 token"~~ —— **不成立**。两个 `invalid_output` 分支都调用了 `_account_usage`。

---

## 4. 方法学意见（比代码更值得作者读的部分）

1. **主指标已经饱和，意味着方差为零。** 16 场景 × 4 条件 × 6 重复 = 384 次全部正确（96/96×4）。饱和不是"方法都很好"的证据，而是"这个基准无法再区分方法"。此时唯一承载比较意义的是**二级指标**：调用数、被拦截的引用数、完成率。论文确实把结论转移到这些指标上，但**二级指标本身没有被审计过**——调用计数、拦截计数与校验器共享同一份状态（`action_evidence_rejection_details`），"被拦截"既是失败信号又是质量信号，需要单独说明它不会被同一处 bug 同时放大。
2. **基准里缺少阴性对照。** 所有场景都是"预期通过"的用例。如果校验器本身有一个"永远判对"的盲点，这个基准发现不了——它只会得到 100%。建议加 5–10 个**必须失败**的用例（自引用、跨主体、撤回后仍引用），把校验器的假阴性也测出来。
3. **校验器的正确性未经外部校准。** ground truth 由场景提供、判定由作者写的校验器执行、模型输出由作者标注的相关性解释——三者都是同一批人。文件哈希能绑定"原文没变"，不能把标注变成盲评（论文自己也这么写了，这是诚实的，但审稿人仍会问"谁来校准校准器"）。
4. **交付完整性与结论可重生成是两件事。** `archives/` + SHA-256 只能证明"你拿到的文件与作者打包的一致"；论文里那些 `runs/pilot-*` 不在版本库内，第三方**无法重跑**，只能核对。这两句话在报告里必须分开写，不能合成一句"可复现"。
5. **"状态优先"这条线的结论，建议在修掉 3.1/3.2 之后再下一次结论。** 现在把它写成"这条路线的结构性缺陷"偏早：至少有一半的失败可以归到实现层面（截断后失去可引用性、校验规则绑定表示）。

---

## 5. 建议的处置顺序

**Phase 0（一周内，成本低、收益最大）**
1. 补 LICENSE（MIT/Apache-2.0 均可，与它参考的 MIT 项目一致）。
2. 加一个最小 CI（`pip install -e '.[dev]' && pytest -q`），把 1249 个测试变成门禁；顺手记录"全量跑多久"。
3. 删掉或明确标注 `agent-memory-persistence-polished-docs/`，让 `docs/` 成为唯一正本。
4. 让 `requirements-lock.txt` 成为安装入口（`pip install -r`），或在 README 里声明它只是"当时环境快照，不用于重建"。

**Phase 1（修正确性，成本中）**
5. 3.1 截断 recall 的可引用性（从 journal 取完整回执，或在截断时保留 ID 列表）。
6. 3.3 `terminal_action_id` 的清除 + `_route_execute` 的状态优先级。
7. 3.5 给 `unknown` 一个 abandon/resolve 出口，把"deadline/revision 已变"作为反馈交回模型。
8. 3.4/3.2 把"可见性"抽成与表示无关的一层，为 2×2 做准备。

**Phase 2（重做比较，成本高）**
9. 用 2×2 设计（表示 × 校验严格度）重跑 state vs reread 那一组；在此之前，论文里相关结论应标注"受混淆影响，暂不作为结论"。
10. 把 20 个 `audit_companion_*.py` 收敛成 1 个带参数入口 + 少量差异配置，并附一份"批次 → 配置"对照表。

---

## 6. 总评

| 维度 | 评价 |
|---|---|
| 问题选择 | ★★★★☆ 收窄到"撤回一条理由，能否只撤销该理由的贡献"，是真问题 |
| 契约与诚实度 | ★★★★★ 少见地把限制、误判、事故都写进论文 |
| 核心实现质量 | ★★★★☆ `memory.py` / `actions.py` 的语义是对的；`runtime.py` 的边角有真缺陷 |
| 实验设计 | ★★☆☆☆ 主指标饱和 + 表示/校验规则混淆，导致最强的那句比较结论站不住 |
| 可复现性 | ★★★☆☆ 代码可跑、测试很多；但论文引用的运行产物不在版本库、lock 不能重建环境、无 CI |
| 工程交付 | ★★☆☆☆ 20 个近乎复制的审计脚本 + 双份分叉文档 |

**一句话：方法学的诚实度是它的上限，也是它的短板——因为诚实地承认了 caveat，却没有把"表示 × 校验"这个混淆做成可分离的实验，最后留下一堆正确的自我否定，而不是一个能站住的比较结论。**
