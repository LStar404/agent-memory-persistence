# 从一条新通知到一次意向修订

书馆今天改了规则，原稿必须留馆。昨天想把原稿送给朋友的代理，今天可以保留打算、改送抄本、暂停，或者放下。系统负责让今天的选择有依据、明天还能找到修改经过。**新通知只改变哪些事实还有效。是否修改打算，需要代理另作决定。** 是否真的送出，还需要行动记录。

[离线示例](../experiment/replay_memory_architecture.py)把下面两条路径串起来。实线为已有接口，虚线为示例在宿主程序中完成的交接。旧陪伴实验沿用原协议。

```mermaid
flowchart TD
    archive["SQLite 经历账本<br/>保留原文、修订和依赖"] --> scope["MemoryStore.read_window<br/>按对象和维度限定范围"]
    scope --> index["indexed 目录<br/>编号和维度"]
    scope --> state["state 视图<br/>当前结论和范围内的变化"]
    index --> decide["本次决策输入"]
    state --> decide
    decide -->|请求原文| recall["recall<br/>按编号或最近记录查询"]
    recall --> scope
    recall -->|预算内的完整记录| decide
    decide --> verify["核验版本、引用和工具回执"]
    verify -->|过期| scope
    verify -.本次展示的新通知.-> source["append_source<br/>保存完整来源事件"]
    history["意向事件历史"] --> head["按版本打开意向<br/>正文、范围、状态的来源"]
    head --> revise["显式提出修改"]
    source --> revise
    revise --> guard{"当前版本一致<br/>展示完整且引用可核验"}
    guard -->|通过| append["追加版本，保留旧稿"]
    append --> history
    guard -->|拒绝| unchanged["历史不变"]
    verify -->|已执行的工具| actions["ActionJournal<br/>核对行为与结果"]
```

## 怎样接入

在仓库根目录、已安装项目依赖的 Python 环境中运行。两条命令都不调用外部模型。

```powershell
python experiment/replay_memory_architecture.py
python experiment/benchmark_memory_reads.py
```

示例会在临时目录创建账本，撤回旧通知 `n1`，再让脚本模型打开 `n2`。它把“送原稿”改成“原稿留馆，送抄本”，同时保留第一版。重复提交第一版的修改请求得到 `rejected`，`delivery_performed` 为 `false`。示例的提案预先写好，只检查机制。

| 要实现的行为 | 调用入口 | 生效条件 |
| --- | --- | --- |
| 只看某人某主题的资料 | [ExperienceLoop.run](../src/experience_loops/runtime.py) 的 `subject`、`dimension` | 所有核心策略。调用方指定范围，模型只能进一步缩小 |
| 先看目录，再按需回读 | `loop.run("visit-1", task, strategy="indexed", subject="river", dimension="custody")` | 显式开启。单次评测也可传 `evaluate --strategies indexed`。四个默认对照组和纵向评测保持独立 |
| 追踪上次决策后的变化 | `strategy="state"` 及其变体 | 每个范围分别保存进度，只有通过最终核验才推进 |
| 先打开意向再修改 | [intention_directory、open_intention、revise_opened_intention](../src/experience_loops/companion_intentions.py) | 新宿主显式选用。原有 `apply_expression` 与已归档实验的操作条件保留 |

### 哪些信息能进入输入

[账本查询](../src/experience_loops/memory.py)在一次 SQLite 读事务内获得版本、记录与省略数。有效证据的对象和维度有局部索引。按编号回读无需解码整个账本。多层推论必须在指定范围内至少保留一组完整且仍有效的依据。若“甲与乙同时成立”缺掉乙，就整组移除。另一组独立的依据仍可保留。投影不改原始依赖图。

`subject` 和 `dimension` 决定可读范围，`focus_subject` 只约束可引用对象，供有干扰项的研究使用。省略范围会在整个账本上操作。范围过滤依赖宿主设置与写入标签，无法识别正文里夹带的他人信息。多用户权限、共享事件授权和自定义工具的输出仍由宿主控制。

`state` 以对象和维度的精确组合作为进度键。首次打开时把已有档案当作前史，记录起点并写入检查点。无范围的旧进度仍保留在原表。摘要最多展示最近五条新增记录，每条最多 300 个字符。进度表示上一次核验通过的版本，无法证明所有省略的资料都已阅读。未确认的操作按完整运行编号隔离。

### 哪些信息可以引用

[目录与回读策略](../src/experience_loops/memory_access.py)最多给出六条近期有效证据的编号和维度。目录不含原文。知道更早编号时也能直接查找。核心 `indexed` 允许读取范围内不同来源的证据，默认取最近三条，显式 `limit` 为 1 到 10。Flash 实验的目录只收自有来源，工具和对照条件见[第 91 轮复核](../experiment/memory-read-review.md)。

在核心 `indexed` 中，只有本次输入里完整展示的有效原文能当作记忆依据。放不下就按整条移除。工具曾经返回过、目录里出现过、或有查询回执，都不足以证明原文进入本次输入。账本版本变化后旧查询会从后续输入移出，回执仍供复核。策略允许直接回答，引用合规也不能证明模型是根据该记录作出决定的。

[评测审计](../src/experience_loops/evaluation.py)检查目录字段、展示的记录和编号、内容摘要及提供的回执。若发生裁剪，需要用完整回执重建相同的可见部分。核对行为时还应区分请求读取、见到正文、引用、修订意向和实际履行。

### 修改意向时保留什么

意向目录列出编号、版本和状态，包括暂停或已放下的项目。指定版本打开时，只返回该版本和其正文、适用范围、状态及最近一次修改的来源事件。旧版不会读到未来字段。修订需要当前版本、完整展示的视图和明确的修改提案。引用新通知时，宿主要把同次输入里的完整事件传入 `other_visible_events`，使用宿主事件编号作为 `refs`。匹配存档只能核验内容，实际展示由宿主记录。

三个入口的预算单位不同。核心循环默认限制规范化 JSON 上下文为 16,000 个字符，单次结果为 4,000 个字符。Flash 脚本默认限制上下文为 4,096 个 UTF-8 字节，模型桥接层另计。意向接口的 `cap` 只计算返回的视图。示例先预留任务和通知所占字节，再检查整份修订输入。完整版本放不下时返回所需字节，拒绝只展示半份。

## 这次测到了什么

在本机内存 SQLite 中放入 100 位参与者、共 10,000 条合成记录。每位有 100 条。对同一范围，交替运行全量读取后筛选与新查询各 31 次，每次核对返回值相同。下表为一次运行的中位数。

| 操作 | 全量读取后筛选 | 按范围查询 |
| --- | ---: | ---: |
| 最近六条目录和省略数 | 169.38 ms | 0.41 ms |
| 按编号读取一条早期原文 | 166.10 ms | 0.35 ms |

这个比较只覆盖 Python 与 SQLite 的热读取。全量筛选是等价参照实现。磁盘冷启动、首次建索引、写入开销、模型延迟和答题质量未计入。意向事件仍通过全历史重放校验，不能套用表中的时间。

## 设计依据与下一次验证

- [米哈游的技术访谈](https://news.yxrb.net/2026/1211/7957.html)讨论公共事件与个体知识的区别。这里先验证范围隔离。真正的多人共享还需定义谁见证了某个事件，以及之后谁能看到它。
- [NVIDIA NOOA](https://arxiv.org/html/2611.34147v1)按标记回读归档原文，[Anthropic 的记忆组件研究](https://www.anthropic.com/research/components-of-agent-memory)探讨小索引和按需读取。这里保留了模型是否打开原文的选择，并记录它实际看到的内容。
- [NVIDIA DejaVuBench](https://arxiv.org/html/2612.10884v1#S4.SS1.SSS2)关注规则变化下的经验使用。下一轮可以固定模型、总预算和事件历史，交叉测试规则不变、规则更新、只对另一人例外和无关通知。分别报告旧规则误用、无关意向误改、有效引用和实际行动。当前结果尚不能判定目录组对真实模型更优。
