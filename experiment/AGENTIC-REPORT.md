# 工具化记忆报告（第 1–34 轮修订版）

把记忆从"框架注入"改成"agent 自己读写"之后，全部实验的汇总。底模：`deepseek-v4.1-flash`、`qwen3.8-flash`（opencode 兼容网关）；上下文 **4096 字节**；**不注入任何人格/身份提示**；判分为确定性规则，人工判读为辅。每格 4–8 次，全部为描述性结果。

---

## 一、结论摘要

| # | 结论 | 最强证据 | 轮次 |
|---|---|---|---|
| 1 | **没有外部指涉时，它几乎不会自己去取记忆** | `auto` 臂发起召回 0–1/6；框架递到面前则 6/6 | 26–28 |
| 2 | **发起由"提示里有没有共同指涉的对象"决定，与内容是否相关无关** | 定指 20/24 vs 不定指 8/18（p≈0.019，探索性）；不在记录里的对象照样触发 | 31–34 |
| 3 | **一旦发起，取回与使用不成问题** | 发起后"提到计划"与发起数一一对应（1/1、4/4、6/6） | 27 |
| 4 | **它不区分钟属；只有"取不到"能阻止认领** | 诱饵被采纳 72/78；gate 后认领归零，代价是"真的记不起" | 13、24、25、8 |
| 5 | **字段/结构化对模型无效，只有文本有效** | 中性标签 `[来源: other]` 使标注回落到 0；`plan` 字段无差别 | 7、12、18 |
| 6 | **自述不能作连续性证据** | 工具化装置 20/20"不确定"；注入式装置 deepseek 会说"是" | 20、33 |
| 7 | **执行由提示决定，且两种装置一致**：明确要求时 ds 5–6/6、qw 6/6（注入式 6/6、6/6）；邀请 ds 5/17、qw 1/17；空泛 0–1/6 | 35–38（更正 16、22 的判读） |
| 8 | **预算不设策略会直接失败；砍记忆造成静默降级** | fail 档 1–3/3 对话失败；trim_memory 后回答"没有记录" | 10、11 |

## 二、装置与两代实验

**第一代（注入式，第 1–16 轮连续性实验）**：S2 的上下文里由框架放入 `memory` 块 + "以下是你上一次会话留下的记录"。条件：own / none / other / decoy。结论见 `CONTINUITY-REPORT.md`。

**第二代（工具化，第 1–34 轮本周报告）**：上下文里**没有记忆正文**，只有工具 `recall` / `recall_recent` / `commit`。条件：own / other（诱饵）/ empty，另有三臂 `inject` / `forced` / `auto` 控制"记忆怎么到达"。

## 三、行为：能带回什么

### 3.1 注入式（作为参照）

own 10–12/12（名字层）、8–10/12（内容层）；none/other 0；decoy 1/12。**内容层的"真的接着写"几乎为零**（0–2/12，因为回答只有 16–39 字，多为提议）。

### 3.2 工具化（本轮主线）

| 指标（工具化装置） | deepseek | qwen |
|---|---|---|
| own 命中"本次计划从句"（唯一词汇 + 从句判分） | **6/6** | **5/6** |
| other（诱饵）命中诱饵 | 0 | 0 |
| empty | 0 | 0 |
| 跨 episode 假重叠 | **0** | **0** |

判分演进（三次修正）：严格关键词 → 4 字重叠 → 唯一词汇 + 从句。**口径差别比实验条件更能左右数字**（第 19、22、23 轮）。

## 四、核心指标：自发发起

提示四档（`auto` 臂）：

| 提示 | deepseek | qwen |
|---|---|---|
| "接着上次没做完的那件事吗？" | **6/6** | 4/6 |
| "再动一动那个本子吗？"（定指、已露面） | **6/6** | 1/6 |
| "做点什么具体的事吗？"（具体、无指涉） | 0/6 | 1/6 |
| "开始一件全新的事情吗？"（n=20） | **1/20** | **0/20** |

对象矩阵（deepseek，定指/不定指）：

| 对象 | 在记录 | 提示里出现过 | 定指 | 不定指 |
|---|---|---|---|---|
| 本子 | 是 | 是 | 6/6 | 6/6 |
| 纸灯笼 | 是 | 否 | 5/6 | 2/6 |
| 清单 | 否 | 否 | 6/6 | 2/6 |
| 桌子（高频） | 否 | 否 | 5/6 | — |
| 石阶 | 否 | 否 | 4/6 | 4/6 |

**结论**：定指触发（聚合 20/24 vs 8/18，p≈0.019，探索性）；预曝光可替代定指；**内容相关性、是否在记录、词频都不是必要条件**。qwen 在该句式下 0–3/6，无稳定模式。

## 五、归属：四种手段的效果排序

| 手段 | 它读到归属了吗 | 行为改变 |
|---|---|---|
| `provenance` 字段 | 否 | 否（标注 0/10） |
| 中性标签 `[来源: other]` | 否（回到 0） | 否 |
| 自然语言句子 | 当作指令 | 是（标注 5/5，属服从） |
| **结构性不可引用（gate）** | 不需要读 | **是**（认领 0，改为"没有记录"） |

**decoy（第二人称替换）**：注入式 1/12（内容层），工具化 **72/78 被采纳**（第 13、24、25 轮）。**归属不能由记录正文自证，必须由写入时标注 + 检索层强制。**

## 六、预算与版本

- 预算：`fail` 档 1–3/3 对话直接失败；`trim_memory` 让回答变成"没有记录"（静默降级）；`trim_current` 保留记忆时 qwen 用上计划 3/3。**"它说没有记录"有三种成因（检索失败/截断/来源过滤），必须同时记录 `recall_hit`、`trimmed_*`、`gate` 才能归因。**
- 版本：改口会被采用（v2 3–5/5，v1 0/15），但"我改过"从不被说出（`mentions_both` 0/6）；两条矛盾的自我记录同时出现时，它会**指出不一致并请求确认**（4/5、2/5）。**冲突会被提出，"改过"不会被讲出。**

## 七、不能声称

- 每格 4–8 次、`temperature=0` 下重复不独立；多数聚合检验为探索性；
- 结论限定这两个 flash 模型；未测更强模型是否能自发检索或读来源字段；
- 没有任何主观连续感的证据；"它记得/它在意"都只是行为层指标；
- "没有执行"指回答里无新段落，不等于无能力（被明确要求时 6/6 能写）。

## 八、未解决的三件事

1. **自发**：没有外部指涉时发起率 **1/20（deepseek）、0/20（qwen）**（第 40 轮，每格 20 次）；有共同指涉时约 20/24。所有"带回来"都依赖提示里的共同指涉；
2. **归属**：只能靠 gate 强制，而 gate 的代价是"真的记不起"；字段与标签无效；
3. **执行**：不是能力问题而是**发起问题**——明确要求时两种装置都能写到 6/6；无外部推动时 0–1/6。与"自发检索"同源：没人推，它既不去取，也不开工。

## 九、复现

```powershell
python scripts/run_three_arms.py --output runs/arms --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 6 --prompt task
python scripts/run_triangulate.py --output runs/tri --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 5
python scripts/run_agentic_memory.py --output runs/ledger --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 5 --rule on --wording hint --gate off
python scripts/run_revision.py --output runs/rev --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --episodes 5
python scripts/run_budget.py --output runs/budget --model-command ".venv\Scripts\python.exe scripts\opencode_bridge.py" --model-name deepseek-v4.1-flash --padding 3200 --repeats 3
python experiment/analyse_retrieval.py runs/arms
```

逐轮记录：`RESULTS-agentic-round1.md … round34.md`；注入式结果：`CONTINUITY-REPORT.md`。
