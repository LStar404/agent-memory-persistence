# 第 3 轮实验记录

日期：2026-12-03 · 模型：`deepseek-v4.1-flash` · 设置：`EXPERIMENT_MAX_TOKENS=6000`、`EXPERIMENT_REASONING_EFFORT=low`、`temperature=0`

---

## 1. Phase A 正式矩阵（进行中）

`phaseA-r6-deepseek`：16 场景 × 4 条件 × **6 次重复** = 384 次运行，本文件写就时已完成 **218/384**（约 95 分钟），完成后会另出汇总。

预期数据量：每格 96 次（16×6），与原论文同规模，可直接对比"四条件是否仍然全对"。

## 2. Phase B 结果的族级拆解（round 2 数据的补充分析）

`phaseB-full16-r1b`（24 条无关记录 + 3000 字符预算，每格 1 次）：

| 场景族 | retrieval | reread | dependency | state |
|---|---|---|---|---|
| verified_revision（C01/C02/C06/C07） | 4/4 | 3/4 | 3/4 | **2/4** |
| denial_calibration（C03/C08/C09/C10） | 4/4 | 4/4 | 3/4 | **2/4** |
| independent_support（C04/C11/C12/C13） | 4/4 | 4/4 | 4/4 | **2/4** |
| delayed_recurrence（C05/C14/C15/C16） | 4/4 | 4/4 | 4/4 | **0/4** |

`state` 的失败集中在 `delayed_recurrence`（旧摘要重现）。但按预注册 v2 的判定标准，0/4 的 95% 上界是 0.60，**不足以**说"结构性失效"；已追加 Phase B+：≥12 个新实例、三档复发间隔（剂量–反应）、`state+` 墓碑反事实条件。

成本反转也记入预注册：按**每个正确答案**计，state 3.83 次调用 vs retrieval 2.06 —— 它的"省调用"来自过早终止。

## 3. Phase C（群聊）落地进展

新增 `scripts/run_groupchat.py`（Claude 写，我在本地修了三处集成问题）：

- 三种记忆条件（shared / private / none）、4 agent 轮转、transcript 按 `window-chars` 逐条裁剪、`DECISION-A`（第 5 轮）/`DECISION-B`（第 20 轮）脚本注入、探针与 distractor 探针、manifest/transcript/summary 三件产物；
- `--self-test` 通过（三条件各跑一遍，断言产物齐全、none 条件 memory_hits 恒空、messages == turns×agents）。

**真实冒烟**（shared，3 agent × 8 轮，deepseek）：13 次模型调用成功、1/2 决策探针答对（答出 `DECISION-B`）、transcript 与 memory 写入正常。**但有 9/22 次调用失败**（`failures=9`），原因尚未定位——脚本吞掉了异常，需要加 `model_error` 诊断字段才能分清是"预算截断"、"空 say" 还是"形状不符"。这是下一轮第一件要修的事。

### 修掉的三个集成 bug（都会让实验静默全失败）

1. **决策契约不兼容**：`CommandModel` 用 `normalize_decision()` 校验，`kind="final"` 不允许非空 `arguments`。群聊改为 `kind="tool", tool="say", arguments={"say","remember","recall"}`，并通过 `normalize_decision` 验证。
2. **stdout 编码**：桥接原来 `ensure_ascii=False`，父进程按平台编码（本机 GBK）解码子进程输出，模型一写非 ASCII 就 `UnicodeDecodeError` → 整场 0 次成功。改为 `ensure_ascii=True`。
3. **Windows 路径被 shlex 吃掉**：`shlex.split` 默认 POSIX 模式把 `.\\.venv\\Scripts\\python.exe` 变成 `.venvScriptspython.exe`，每次子进程都失败。改为 Windows 上 `posix=False` + 去引号。

## 4. 预注册更新（v2）

见 `PREREGISTRATION.md` §8：Phase B+（12 个新实例、剂量–反应、`state+` 墓碑、trace 三查、每正确作答调用数）、Phase C 全部参数（300 字符发言上限、3000 字符窗口、记忆通道独立 1000 字符、6 探针/对话、24 场景 × 3 条件、差中差主指标、none+filler 长度对照、探针旁路不写回 transcript）。

## 5. 下一轮

1. 给群聊脚本加 `model_error` 诊断字段，定位 9/22 失败，把失败率压到 <5%。
2. 汇总 Phase A 384 次结果（deepseek），并与原论文四条件全对做对照。
3. 跑 qwen3.8-flash 的 Phase A（同规模）。
4. 按预注册 v2 启动 Phase B+ 的 12 个 delayed_recurrence 新实例与 `state+` 条件（需要先写场景生成器 + 条件开关）。
