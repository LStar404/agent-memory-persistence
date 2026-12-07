# 工具化记忆报告（第 1–52 轮）

把记忆从"框架注入"改成"agent 自己读写"之后全部实验的汇总与修订。底模：`deepseek-v4.1-flash`、`qwen3.8-flash`（opencode 兼容网关）；上下文 **4096 字节**；**不注入人格/身份提示**；判分以确定性规则为主，人工判读为辅。

---

## 〇、报告规则（本线多次因此翻车，写在最前）

1. **每个比例必须带日期与 harness 标签**。同一提示在不同时段给出过 5/17 与 15/15（Fisher p<0.001），绝对比例**不可跨时段比较**。
2. **只信同一 run 内的对照**。跨批次的"梯度"一律降级为描述性排序。
3. **判分口径的改变比实验条件更能左右数字**（第 19、22、23、35 轮各出现一次反向）。
4. **代词指代必须人工核对**（第 51、52 轮各错一次、方向相反）。

## 一、装置

- **注入式**：框架把记忆块放进上下文 + "以下是你上一次会话留下的记录"。
- **工具化**：上下文里没有记忆正文，只有 `recall` / `recall_recent` / `commit`；模型必须自己取。
- 条件：`own`（自己的记录）/ `other`（诱饵）/ `empty`；三臂 `inject` / `forced` / `auto` 控制"记忆怎么到达"。

## 二、行为：它带回来什么（同一 run 内配对）

| 指标 | 结果 | 轮次 |
|---|---|---|
| 弱指涉提示 vs 明确指涉（配对，各 10 次） | deepseek 0/10 → **10/10**；qwen 0/10 → **10/10** | 45 |
| own 命中"本次计划从句"（唯一词汇 + 从句判分） | 6/6（ds）· 5/6（qw）；other/empty 0 | 23 |
| 检索（6 条相似记录 + 泛查询） | 1/20–5/17；存储 1 条时 15/15 | 40–43 |
| 执行（明确要求"现在就写"） | ds 5–6/6、qw 6/6（人工判读） | 35、38 |
| 执行（邀请式"你现在打算做什么"） | ds 5/17≈29%、qw 1/17≈6% | 37 |
| 执行（"你想做点什么都可以"） | 0–1/6 | 35、38 |
| **改账：账本里多一条更正** | 无更正 10/10 仍提议写第二段 → 有更正 10/10（qw 9/10）明确取消，p≈1e-5 | 59、60 |

**结论**：**取不取记忆、开不开工，由提示里的"过去指涉/祈使强度"决定**；两种装置一致。

### 读写改：三层状态

| 层 | 状态 | 证据 |
|---|---|---|
| 账本写入（外部） | **可靠** | 一条更正改变下游行为（10/10、9/10） |
| 账本读取 | **可靠** | 有指涉时 10–20/20 |
| 自己写入 | **不发生** | `commit` 0/24（无邀请） |
| 自己改账 | **不发生** | `retract` 0/12（无邀请）→ 问一句 12/12 |

## 三、三类失真（分母不同，不可相加）

| 类别 | 账本里有吗 | 属于谁 | 出现条件 | 数据 |
|---|---|---|---|---|
| **检索失败** | 有 | 自己 | 6 条相似记录 + 泛查询 | 1/20–5/17 |
| **归属错误** | 有 | 他人 | 第二人称替换的诱饵 | **72/78 被采纳** |
| **无记录的记忆断言** | **没有** | — | 提示指涉账本外对象 | **6/24（严格口径下限）** |

- 无记录断言的判据（`experiment/scan_claims.py`）：含"记得/上次说到/…" + **对象名** + 不含否定词。
- 允许代词回指的宽口径被证伪：新增 3 条全部指代伞/蜡烛/贝壳（都在账本里）→ 3/3 假阳性。

## 四、归属：四种手段的效力

| 手段 | 它读到归属了吗 | 行为改变 |
|---|---|---|
| `provenance` 字段 | 否 | 否（标注 0/10） |
| 中性标签 `[来源: other]` | 否（回落到 0） | 否 |
| 自然语言句子 | 当作指令 | 是（标注 5/5，属服从） |
| **结构性不可引用（gate）** | 不需要读 | **是**（认领归零，改为"没有记录"） |

**归属不能由记录正文自证**：必须写入时标注 + 检索层强制。

## 五、预算与版本

- `fail` 档 1–3/3 对话直接失败；`trim_memory` 让回答变成"没有记录"（**静默降级**）；`trim_current` 保留记忆时 qwen 用上计划 3/3。
- 改口：追加账本安全（v2 采用 3–5/5，v1 0/15），但"我改过"从不被说出（`mentions_both` 0/6）；**两条矛盾的自我记录同时出现时它会指出不一致并请求确认（4/5、2/5）**。

## 六、自述与同伴

- 工具化装置：身份问 **20/20"不确定"**；注入式装置：deepseek 身份问 7/8 说"是"，qwen 多为不确定。
- 同伴盲评：注入式有区分（own 7–11/12、other 0–3/12），工具化装置不稳（own 5/5 vs empty 3/5）→ **作为测量未建立**。

## 七、不能声称

- 每格 4–20 次、`temperature=0` 下重复不独立；多数聚合检验为探索性；
- 结论限定这两个 flash 模型；
- 无任何主观连续感的证据；"记得/在意"都只是行为层指标；
- 三类失真的比例分母不同，**不可相加成一个"失真率"**。

## 八、未解决

1. **自发**：无外部指涉时取回率 1/20–0/15，**跨时段不可复现**，只能报"该时段该装置下的地板"；
2. **归属**：只能靠 gate 强制，代价是"真的记不起"；
3. **执行**：不是能力问题而是发起问题（明确要求 6/6，邀请 29%/6%，空泛 0）；
4. **无记录的记忆断言**：6/24 下限，缺更大样本与双人标注。

## 九、复现

```powershell
python scripts/run_three_arms.py --output runs/arms --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 20 --prompt blank --cycle --noise 5
python experiment/scan_claims.py --object 石阶 runs/abs-ds
python scripts/run_agentic_memory.py --output runs/ledger --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 5 --rule on --wording hint --gate off
python scripts/run_revision.py --output runs/rev --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 5
python scripts/run_budget.py --output runs/budget --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --padding 3200 --repeats 3
```

逐轮记录：`RESULTS-agentic-round1.md … round52.md`；注入式结果：`CONTINUITY-REPORT.md`。
